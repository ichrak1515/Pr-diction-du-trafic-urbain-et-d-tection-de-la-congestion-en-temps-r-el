"""Module d'évaluation des modèles Spark ML (régression, classification et importance des variables)."""

import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Tuple

from pyspark.ml import PipelineModel
from pyspark.ml.evaluation import MulticlassClassificationEvaluator, RegressionEvaluator
from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def save_spark_model(model: PipelineModel, target_path: Path) -> bool:
    """
    Sauvegarde un PipelineModel Spark ML sur disque.
    Sous Windows sans `HADOOP_HOME`/`winutils.exe`, ignore proprement l'erreur Hadoop
    tout en conservant l'exécution complète du pipeline et le stockage PostgreSQL.
    """
    try:
        model.write().overwrite().save(str(target_path))
        return True
    except Exception as exc:
        if os.name == "nt" and not os.environ.get("HADOOP_HOME"):
            print(
                f"  [AVERTISSEMENT] Sauvegarde Spark sur disque ignorée sous Windows "
                f"(HADOOP_HOME/winutils.exe absent) : {target_path.name}"
            )
            return False
        raise exc


def evaluate_regression(
    predictions: DataFrame, label_col: str = "traffic_volume"
) -> Dict[str, float]:
    """Calcule MAE, RMSE et R² sur un DataFrame de prédictions Spark ML."""
    mae = RegressionEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="mae"
    ).evaluate(predictions)

    rmse = RegressionEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="rmse"
    ).evaluate(predictions)

    r2 = RegressionEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="r2"
    ).evaluate(predictions)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
    }


def evaluate_classification(
    predictions: DataFrame, label_col: str = "congestion_label"
) -> Dict[str, float]:
    """Calcule Accuracy, Precision pondérée, Recall pondéré et F1-score pondéré."""
    metric_specs: List[
        Tuple[
            str,
            Literal["accuracy", "weightedPrecision", "weightedRecall", "f1"],
        ]
    ] = [
        ("accuracy", "accuracy"),
        ("weighted_precision", "weightedPrecision"),
        ("weighted_recall", "weightedRecall"),
        ("f1", "f1"),
    ]
    metrics = {}
    for key, spark_metric in metric_specs:
        evaluator = MulticlassClassificationEvaluator(
            labelCol=label_col, predictionCol="prediction", metricName=spark_metric
        )
        metrics[key] = float(evaluator.evaluate(predictions))
    return metrics


def compute_confusion_matrix(
    predictions: DataFrame, label_col: str = "congestion_label"
) -> List[Dict[str, Any]]:
    """Retourne les effectifs (label réel, prédiction) pour construire la matrice de confusion."""
    rows = (
        predictions.groupBy(
            F.col(label_col).alias("label"), F.col("prediction")
        )
        .count()
        .orderBy("label", "prediction")
        .collect()
    )
    return [
        {
            "label": int(r["label"]),
            "prediction": int(r["prediction"]),
            "count": int(r["count"]),
        }
        for r in rows
    ]


def extract_feature_importances(
    model: PipelineModel, sample_predictions: DataFrame, top_n: int = 10
) -> List[Tuple[str, float]]:
    """
    Extrait les variables les plus importantes lorsque le dernier stage du Pipeline
    expose `featureImportances` (RandomForest, GBT, DecisionTree).
    """
    estimator_model = model.stages[-1]
    if not hasattr(estimator_model, "featureImportances"):
        return []

    importances = estimator_model.featureImportances.toArray()
    feature_names: List[str] = []

    try:
        attrs = sample_predictions.schema["raw_features"].metadata["ml_attr"]["attrs"]
        indexed_names: Dict[int, str] = {}
        for attr_group in attrs.values():
            for attr in attr_group:
                indexed_names[int(attr["idx"])] = str(attr["name"])
        feature_names = [
            indexed_names.get(i, f"feature_{i}") for i in range(len(importances))
        ]
    except (KeyError, TypeError):
        feature_names = [f"feature_{i}" for i in range(len(importances))]

    ranked = sorted(
        zip(feature_names, [float(v) for v in importances]),
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[:top_n]
