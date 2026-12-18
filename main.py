"""Point d'entrée principal du pipeline batch PySpark (Parties 1 à 4) avec stockage PostgreSQL."""

import json
from typing import Dict

from pyspark.ml import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from bronze.data_loader import create_spark_session, load_raw_data
from config.config import CONGESTION_LABELS, OUTPUTS_DIR, ensure_directories
from gold.congestion_detection import (
    INTERMEDIATE_ML_COLS,
    apply_congestion_labels,
    detect_congestion_levels,
    train_and_evaluate_congestion_models,
)
from gold.database import (
    initialize_database,
    insert_traffic_data,
    save_analytics_artifact,
    save_model_evaluations,
)
from gold.evaluation import extract_feature_importances
from gold.traffic_prediction import (
    predict_traffic_volume,
    train_and_evaluate_regression_models,
)
from silver.exploration import run_exploratory_analysis
from silver.preprocessing import (
    clean_and_deduplicate_batch,
    save_prepared_splits,
    temporal_train_test_split,
)


def _persist_batch_results_to_postgres(
    train_df: DataFrame,
    test_df: DataFrame,
    reg_model: PipelineModel,
    cls_model: PipelineModel,
    thresholds: Dict[str, float],
) -> int:
    """
    Associe à chaque observation historique (train + test) :
    - ses variables nettoyées et le volume réel ;
    - son niveau de congestion réel (calculé via les seuils de train_df) ;
    - le volume prédit et le niveau de congestion prédit par les meilleurs modèles Spark ML ;
    puis enregistre le tout dans PostgreSQL (`traffic_observations`).
    """
    full_df = train_df.unionByName(test_df)
    full_labeled = apply_congestion_labels(
        full_df, thresholds["q_low"], thresholds["q_high"]
    ).withColumn(
        "congestion_level",
        F.when(F.col("congestion_label") == 0.0, F.lit(CONGESTION_LABELS[0]))
        .when(F.col("congestion_label") == 1.0, F.lit(CONGESTION_LABELS[1]))
        .otherwise(F.lit(CONGESTION_LABELS[2])),
    )

    reg_scored = predict_traffic_volume(reg_model, full_labeled).drop(
        *INTERMEDIATE_ML_COLS
    )
    cls_scored = detect_congestion_levels(cls_model, reg_scored).drop(
        *INTERMEDIATE_ML_COLS
    )

    export_cols = [
        "date_time",
        "holiday",
        "temp",
        "temp_celsius",
        "rain_1h",
        "snow_1h",
        "clouds_all",
        "weather_main",
        "weather_description",
        "traffic_volume",
        "predicted_traffic_volume",
        "congestion_level",
        "predicted_congestion_level",
        "congestion_alert",
    ]
    pdf = cls_scored.select(*export_cols).toPandas()
    inserted = insert_traffic_data(pdf.to_dict(orient="records"), default_source="batch")
    print(f"[DATABASE] {inserted} observations batch enregistrées/mises à jour dans PostgreSQL.")
    return inserted


def main() -> None:
    ensure_directories()
    initialize_database()
    spark = create_spark_session()

    try:
        # Chargement des données depuis le fichier CSV
        raw_df = load_raw_data(spark)

        # Partie 1 : Exploration des données
        eda_summary = run_exploratory_analysis(raw_df, save_summary=True)
        save_analytics_artifact("eda_summary", eda_summary)

        # Partie 2 : Préparation des données et split chronologique sans fuite
        clean_df = clean_and_deduplicate_batch(raw_df)
        train_df, test_df = temporal_train_test_split(clean_df)
        train_df.cache()
        test_df.cache()
        save_prepared_splits(train_df, test_df, raw_df)

        # Partie 3 : Prédiction du volume de trafic (Régression Spark ML)
        best_reg_model, reg_summary = train_and_evaluate_regression_models(
            train_df, test_df
        )
        save_model_evaluations(
            task_type="regression",
            best_model=reg_summary["best_model"],
            metrics_by_model=reg_summary["metrics_by_model"],
            extra={"selection_criterion": reg_summary["selection_criterion"]},
        )

        reg_sample_pred = best_reg_model.transform(test_df.limit(10))
        reg_importances = extract_feature_importances(best_reg_model, reg_sample_pred)
        if reg_importances:
            print("\n--- Variables les plus importantes (Régression) ---")
            for feat, score in reg_importances:
                print(f"  {feat:<28} : {score:.4f}")

        # Partie 4 : Détection de la congestion (Classification Spark ML)
        best_cls_model, cls_summary = train_and_evaluate_congestion_models(
            train_df, test_df
        )
        save_model_evaluations(
            task_type="classification",
            best_model=cls_summary["best_model"],
            metrics_by_model=cls_summary["metrics_by_model"],
            extra={
                "selection_criterion": cls_summary["selection_criterion"],
                "thresholds": cls_summary["thresholds"],
            },
        )

        cls_sample_pred = best_cls_model.transform(test_df.limit(10))
        cls_importances = extract_feature_importances(best_cls_model, cls_sample_pred)
        if cls_importances:
            print("\n--- Variables les plus importantes (Classification) ---")
            for feat, score in cls_importances:
                print(f"  {feat:<28} : {score:.4f}")

        # Enregistrement des observations et prédictions complètes dans PostgreSQL
        _persist_batch_results_to_postgres(
            train_df=train_df,
            test_df=test_df,
            reg_model=best_reg_model,
            cls_model=best_cls_model,
            thresholds=cls_summary["thresholds"],
        )

        # Sauvegarde des métadonnées du split chronologique
        train_count = train_df.count()
        test_count = test_df.count()
        split_meta = {
            "train_count": train_count,
            "test_count": test_count,
            "train_ratio": round(train_count / (train_count + test_count), 4),
            "test_ratio": round(test_count / (train_count + test_count), 4),
        }
        with open(OUTPUTS_DIR / "split_metadata.json", "w", encoding="utf-8") as f:
            json.dump(split_meta, f, indent=2, ensure_ascii=False)
        save_analytics_artifact("split_metadata", split_meta)

        # Sauvegarde des importances pour l'interprétation
        importances_payload = {
            "regression_top_features": reg_importances,
            "classification_top_features": cls_importances,
            "best_regression_model": reg_summary["best_model"],
            "best_classification_model": cls_summary["best_model"],
        }
        with open(OUTPUTS_DIR / "feature_importances.json", "w", encoding="utf-8") as f:
            json.dump(importances_payload, f, indent=2, ensure_ascii=False)
        save_analytics_artifact("feature_importances", importances_payload)

        print("\n" + "=" * 70)
        print("PIPELINE BATCH TERMINÉ AVEC SUCCÈS (SPARK ML + POSTGRESQL)")
        print(f"Résultats JSON disponibles dans : {OUTPUTS_DIR}")
        print("=" * 70)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
