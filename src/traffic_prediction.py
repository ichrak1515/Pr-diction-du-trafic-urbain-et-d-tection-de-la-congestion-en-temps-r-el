"""Partie 3 : Prédiction du volume de trafic par régression avec Spark ML."""

import json
from typing import Any, Dict, Tuple

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from config.config import MODELS_DIR, OUTPUTS_DIR, SEED, TARGET_REGRESSION_COL
from src.evaluation import evaluate_regression
from src.preprocessing import build_feature_stages


def load_best_regression_model() -> PipelineModel:
    """Recharge le meilleur modèle de régression sauvegardé."""
    best_path = MODELS_DIR / "regression" / "best_model"
    if not best_path.exists():
        raise FileNotFoundError(f"Modèle de régression introuvable : {best_path}")
    return PipelineModel.load(str(best_path))


def predict_traffic_volume(model: PipelineModel, df: DataFrame) -> DataFrame:
    """Applique le modèle de régression et ajoute `predicted_traffic_volume`."""
    return (
        model.transform(df)
        .withColumn("predicted_traffic_volume", F.round(F.col("prediction"), 2))
        .drop("prediction")
    )


def train_and_evaluate_regression_models(
    train_df: DataFrame, test_df: DataFrame
) -> Tuple[PipelineModel, Dict[str, Any]]:
    """
    Entraîne et compare trois modèles de régression Spark ML :
    1. LinearRegression (baseline linéaire régularisée) ;
    2. RandomForestRegressor (ensemble d'arbres par bagging) ;
    3. GBTRegressor (Gradient Boosted Trees séquentiel).

    Retourne le meilleur PipelineModel (selon le RMSE sur test_df) et le bilan.
    """
    print("\n" + "=" * 70)
    print("PARTIE 3 — PRÉDICTION DU VOLUME DE TRAFIC (SPARK ML RÉGRESSION)")
    print("=" * 70)

    models_spec = {
        "LinearRegression": LinearRegression(
            featuresCol="features",
            labelCol=TARGET_REGRESSION_COL,
            maxIter=100,
            regParam=0.1,
            elasticNetParam=0.0,
        ),
        "RandomForestRegressor": RandomForestRegressor(
            featuresCol="features",
            labelCol=TARGET_REGRESSION_COL,
            numTrees=100,
            maxDepth=10,
            seed=SEED,
        ),
        "GBTRegressor": GBTRegressor(
            featuresCol="features",
            labelCol=TARGET_REGRESSION_COL,
            maxIter=80,
            maxDepth=6,
            stepSize=0.1,
            seed=SEED,
        ),
    }

    results: Dict[str, Dict[str, float]] = {}
    trained_pipelines: Dict[str, PipelineModel] = {}

    for name, estimator in models_spec.items():
        print(f"\n[REGRESSION] Entraînement du modèle : {name} ...")
        pipeline = Pipeline(stages=build_feature_stages() + [estimator])
        model = pipeline.fit(train_df)
        predictions = model.transform(test_df)

        metrics = evaluate_regression(predictions, label_col=TARGET_REGRESSION_COL)
        results[name] = metrics
        trained_pipelines[name] = model

        print(
            f"  -> {name} | MAE: {metrics['mae']:.2f} | "
            f"RMSE: {metrics['rmse']:.2f} | R2: {metrics['r2']:.4f}"
        )

        # Sauvegarde individuelle de chaque modèle
        model_path = MODELS_DIR / "regression" / name
        model.write().overwrite().save(str(model_path))

    # Sélection du meilleur modèle basée uniquement sur les métriques mesurées (RMSE minimal)
    best_name = min(results, key=lambda m: results[m]["rmse"])
    best_model = trained_pipelines[best_name]
    best_path = MODELS_DIR / "regression" / "best_model"
    best_model.write().overwrite().save(str(best_path))

    print(
        f"\n[REGRESSION] Meilleur modèle retenu (RMSE minimal) : {best_name} "
        f"(RMSE={results[best_name]['rmse']:.2f}, MAE={results[best_name]['mae']:.2f}, "
        f"R2={results[best_name]['r2']:.4f})"
    )

    summary = {
        "best_model": best_name,
        "selection_criterion": "RMSE minimal sur le jeu de test chronologique",
        "metrics_by_model": results,
    }
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS_DIR / "regression_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return best_model, summary
