"""Partie 4 : Détection et catégorisation de la congestion avec Spark ML."""

import json
from typing import Any, Dict, Tuple

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import (
    DecisionTreeClassifier,
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from config.config import (
    CONGESTION_LABELS,
    CONGESTION_QUANTILES,
    MODELS_DIR,
    OUTPUTS_DIR,
    SEED,
    TARGET_CLASSIFICATION_COL,
    TARGET_REGRESSION_COL,
)
from gold.evaluation import (
    compute_confusion_matrix,
    evaluate_classification,
    save_spark_model,
)
from silver.preprocessing import build_feature_stages

INTERMEDIATE_ML_COLS = [
    "weather_main_idx",
    "weather_main_ohe",
    "raw_features",
    "features",
]


def load_best_classification_model() -> PipelineModel:
    """Recharge le meilleur modèle de classification sauvegardé."""
    best_path = MODELS_DIR / "classification" / "best_model"
    if not best_path.exists():
        raise FileNotFoundError(f"Modèle de classification introuvable : {best_path}")
    return PipelineModel.load(str(best_path))


def detect_congestion_levels(model: PipelineModel, df: DataFrame) -> DataFrame:
    """Applique le classifieur et ajoute `predicted_congestion_level` et `congestion_alert`."""
    return (
        model.transform(df)
        .withColumn("predicted_congestion_code", F.col("prediction").cast("int"))
        .withColumn(
            "predicted_congestion_level",
            F.when(F.col("predicted_congestion_code") == 0, F.lit(CONGESTION_LABELS[0]))
            .when(F.col("predicted_congestion_code") == 1, F.lit(CONGESTION_LABELS[1]))
            .otherwise(F.lit(CONGESTION_LABELS[2])),
        )
        .withColumn(
            "congestion_alert",
            F.when(F.col("predicted_congestion_code") == 2, F.lit("ALERTE_CONGESTION"))
            .otherwise(F.lit("NORMAL")),
        )
        .drop("prediction", "rawPrediction", "probability")
    )


def compute_congestion_thresholds(train_df: DataFrame) -> Tuple[float, float]:
    """
    Calcule les seuils de congestion exclusivement sur le jeu d'entraînement (train_df)
    à l'aide des quantiles (q33 et q66), afin d'éviter toute fuite du jeu de test.
    """
    q_low, q_high = train_df.stat.approxQuantile(
        TARGET_REGRESSION_COL, list(CONGESTION_QUANTILES), 0.001
    )
    print(
        f"[CONGESTION] Seuils empiriques calculés sur train_df : "
        f"q{int(CONGESTION_QUANTILES[0] * 100)}={q_low:.2f} | "
        f"q{int(CONGESTION_QUANTILES[1] * 100)}={q_high:.2f}"
    )
    print(
        f"  Règle : 0 ({CONGESTION_LABELS[0]}) si volume <= {q_low:.2f} | "
        f"1 ({CONGESTION_LABELS[1]}) si {q_low:.2f} < volume <= {q_high:.2f} | "
        f"2 ({CONGESTION_LABELS[2]}) si volume > {q_high:.2f}"
    )
    return float(q_low), float(q_high)


def apply_congestion_labels(
    df: DataFrame, q_low: float, q_high: float
) -> DataFrame:
    """
    Crée la variable cible discrète `congestion_label` (0.0, 1.0, 2.0)
    à partir de `traffic_volume` et des seuils calculés sur l'entraînement.
    IMPORTANT : `traffic_volume` n'est jamais utilisé comme feature d'entrée.
    """
    return df.withColumn(
        TARGET_CLASSIFICATION_COL,
        F.when(F.col(TARGET_REGRESSION_COL) <= q_low, 0.0)
        .when(F.col(TARGET_REGRESSION_COL) <= q_high, 1.0)
        .otherwise(2.0),
    )


def train_and_evaluate_congestion_models(
    train_df: DataFrame, test_df: DataFrame
) -> Tuple[PipelineModel, Dict[str, Any]]:
    """
    Entraîne et compare trois classifieurs multiclasses Spark ML :
    1. LogisticRegression (baseline linéaire multinomiale) ;
    2. DecisionTreeClassifier (arbre de décision interprétable) ;
    3. RandomForestClassifier (forêt aléatoire robuste au bruit).

    Retourne le meilleur PipelineModel (selon le F1-score pondéré) et le bilan.
    """
    print("\n" + "=" * 70)
    print("PARTIE 4 — DÉTECTION DE LA CONGESTION (SPARK ML CLASSIFICATION)")
    print("=" * 70)

    q_low, q_high = compute_congestion_thresholds(train_df)
    train_cls = apply_congestion_labels(train_df, q_low, q_high)
    test_cls = apply_congestion_labels(test_df, q_low, q_high)

    print("\n--- Répartition des classes sur train_df ---")
    train_cls.groupBy(TARGET_CLASSIFICATION_COL).count().orderBy(
        TARGET_CLASSIFICATION_COL
    ).show()

    models_spec = {
        "LogisticRegression": LogisticRegression(
            featuresCol="features",
            labelCol=TARGET_CLASSIFICATION_COL,
            maxIter=100,
            regParam=0.05,
            family="multinomial",
        ),
        "DecisionTreeClassifier": DecisionTreeClassifier(
            featuresCol="features",
            labelCol=TARGET_CLASSIFICATION_COL,
            maxDepth=10,
            seed=SEED,
        ),
        "RandomForestClassifier": RandomForestClassifier(
            featuresCol="features",
            labelCol=TARGET_CLASSIFICATION_COL,
            numTrees=100,
            maxDepth=12,
            seed=SEED,
        ),
    }

    results: Dict[str, Dict[str, Any]] = {}
    trained_pipelines: Dict[str, PipelineModel] = {}

    for name, estimator in models_spec.items():
        print(f"\n[CONGESTION] Entraînement du modèle : {name} ...")
        pipeline = Pipeline(stages=build_feature_stages() + [estimator])
        model = pipeline.fit(train_cls)
        predictions = model.transform(test_cls)

        metrics = evaluate_classification(predictions, label_col=TARGET_CLASSIFICATION_COL)
        conf_matrix = compute_confusion_matrix(
            predictions, label_col=TARGET_CLASSIFICATION_COL
        )
        results[name] = {**metrics, "confusion_matrix": conf_matrix}
        trained_pipelines[name] = model

        print(
            f"  -> {name} | Accuracy: {metrics['accuracy']:.4f} | "
            f"Precision: {metrics['weighted_precision']:.4f} | "
            f"Recall: {metrics['weighted_recall']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )
        print("  Matrice de confusion (label réel -> prédiction : effectif) :")
        for row in conf_matrix:
            print(
                f"    Réel={CONGESTION_LABELS.get(int(row['label']), row['label']):<13} | "
                f"Prédit={CONGESTION_LABELS.get(int(row['prediction']), row['prediction']):<13} : {row['count']}"
            )

        model_path = MODELS_DIR / "classification" / name
        save_spark_model(model, model_path)

    best_name = max(results, key=lambda m: results[m]["f1"])
    best_model = trained_pipelines[best_name]
    best_path = MODELS_DIR / "classification" / "best_model"
    save_spark_model(best_model, best_path)

    # Sauvegarde des seuils pour la réutilisation en streaming ou interprétation
    thresholds_info = {
        "q_low": q_low,
        "q_high": q_high,
        "quantiles": list(CONGESTION_QUANTILES),
        "labels": CONGESTION_LABELS,
    }
    with open(MODELS_DIR / "classification" / "congestion_thresholds.json", "w", encoding="utf-8") as f:
        json.dump(thresholds_info, f, indent=2, ensure_ascii=False)

    print(
        f"\n[CONGESTION] Meilleur modèle retenu (F1 pondéré maximal) : {best_name} "
        f"(F1={results[best_name]['f1']:.4f}, Accuracy={results[best_name]['accuracy']:.4f})"
    )

    summary = {
        "thresholds": thresholds_info,
        "best_model": best_name,
        "selection_criterion": "F1-score pondéré maximal sur le jeu de test chronologique",
        "metrics_by_model": results,
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "classification_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return best_model, summary
