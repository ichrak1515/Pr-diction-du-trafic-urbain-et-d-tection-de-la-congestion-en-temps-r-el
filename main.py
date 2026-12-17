"""Point d'entrée principal du pipeline batch PySpark (Parties 1 à 4)."""

import json

from config.config import OUTPUTS_DIR, ensure_directories
from src.congestion_detection import train_and_evaluate_congestion_models
from src.data_loader import create_spark_session, load_raw_data
from src.evaluation import extract_feature_importances
from src.exploration import run_exploratory_analysis
from src.preprocessing import (
    clean_and_deduplicate_batch,
    save_prepared_splits,
    temporal_train_test_split,
)
from src.traffic_prediction import train_and_evaluate_regression_models


def main() -> None:
    ensure_directories()
    spark = create_spark_session()

    try:
        # Chargement des données
        raw_df = load_raw_data(spark)

        # Partie 1 : Exploration des données
        run_exploratory_analysis(raw_df, save_summary=True)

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
        cls_sample_pred = best_cls_model.transform(test_df.limit(10))
        cls_importances = extract_feature_importances(best_cls_model, cls_sample_pred)
        if cls_importances:
            print("\n--- Variables les plus importantes (Classification) ---")
            for feat, score in cls_importances:
                print(f"  {feat:<28} : {score:.4f}")

        # Sauvegarde des importances pour l'interprétation dans le rapport
        importances_payload = {
            "regression_top_features": reg_importances,
            "classification_top_features": cls_importances,
            "best_regression_model": reg_summary["best_model"],
            "best_classification_model": cls_summary["best_model"],
        }
        with open(OUTPUTS_DIR / "feature_importances.json", "w", encoding="utf-8") as f:
            json.dump(importances_payload, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 70)
        print("PIPELINE BATCH TERMINÉ AVEC SUCCÈS")
        print(f"Résultats JSON disponibles dans : {OUTPUTS_DIR}")
        print("=" * 70)

    finally:
        spark.stop()


if __name__ == "__main__":
    main()
