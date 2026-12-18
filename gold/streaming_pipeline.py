"""
Partie 5 (OPTIONNELLE) : Traitement en temps réel avec Apache Spark Structured Streaming.

Flux temps réel :
Simulation (CSV) -> Spark Structured Streaming -> Preprocessing ->
Prédiction volume + Détection congestion -> Enregistrement PostgreSQL
"""

import json
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from config.config import (
    CONGESTION_LABELS,
    MODELS_DIR,
    STREAMING_INPUT_DIR,
    STREAMING_MAX_FILES_PER_TRIGGER,
    STREAMING_OUTPUT_DIR,
    ensure_directories,
)
from bronze.data_loader import create_spark_session, get_raw_traffic_schema
from gold.congestion_detection import (
    INTERMEDIATE_ML_COLS,
    detect_congestion_levels,
    load_best_classification_model,
)
from gold.database import initialize_database, insert_traffic_data
from gold.traffic_prediction import load_best_regression_model, predict_traffic_volume
from silver.preprocessing import extract_features


def _load_optional_thresholds() -> Optional[Tuple[float, float]]:
    """Charge les seuils de congestion (q_low, q_high) s'ils ont été générés."""
    thresh_path = MODELS_DIR / "classification" / "congestion_thresholds.json"
    if not thresh_path.exists():
        return None
    with open(thresh_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return float(data["q_low"]), float(data["q_high"])


def _wait_for_models(poll_seconds: int = 5) -> None:
    """Attend que les modèles entraînés soient disponibles (utile dans Docker)."""
    reg_path = MODELS_DIR / "regression" / "best_model"
    cls_path = MODELS_DIR / "classification" / "best_model"
    while not reg_path.exists() or not cls_path.exists():
        print(
            "[STREAMING] En attente des modèles Spark ML entraînés "
            f"({reg_path} / {cls_path})..."
        )
        time.sleep(poll_seconds)


def run_streaming_pipeline(output_mode: str = "postgres") -> None:
    """
    Lance le pipeline Spark Structured Streaming et persiste chaque micro-lot
    prédit dans PostgreSQL (`traffic_observations` avec `data_source='streaming'`).
    """
    ensure_directories()
    initialize_database()
    _wait_for_models()

    spark = create_spark_session("MetroTrafficStructuredStreaming")
    reg_model = load_best_regression_model()
    cls_model = load_best_classification_model()
    thresholds = _load_optional_thresholds()

    print("\n" + "=" * 70)
    print("PARTIE 5 (OPTIONNELLE) — SPARK STRUCTURED STREAMING -> POSTGRESQL")
    print("=" * 70)
    print(f"Surveillance du dossier source : {STREAMING_INPUT_DIR}")
    print(f"Mode de sortie : {output_mode} | En attente de nouveaux fichiers CSV...")

    # 1. Source Streaming : surveillance d'un répertoire de fichiers CSV
    raw_stream = (
        spark.readStream.option("header", "true")
        .option("maxFilesPerTrigger", STREAMING_MAX_FILES_PER_TRIGGER)
        .schema(get_raw_traffic_schema())
        .csv(str(STREAMING_INPUT_DIR))
    )

    # 2. Transformations identiques au pipeline batch (stateless)
    feat_stream = extract_features(raw_stream).filter(F.col("timestamp").isNotNull())

    # 3. Inférence régression (volume prédit)
    reg_pred_stream = predict_traffic_volume(reg_model, feat_stream).drop(
        *INTERMEDIATE_ML_COLS
    )

    # 4. Inférence classification (niveau de congestion prédit + alerte)
    cls_pred_stream = detect_congestion_levels(cls_model, reg_pred_stream).drop(
        *INTERMEDIATE_ML_COLS
    )

    # Niveau réel optionnel si traffic_volume et seuils sont disponibles
    if thresholds is not None:
        q_low, q_high = thresholds
        cls_pred_stream = cls_pred_stream.withColumn(
            "congestion_level",
            F.when(F.col("traffic_volume").isNull(), F.lit(None).cast("string"))
            .when(F.col("traffic_volume") <= q_low, F.lit(CONGESTION_LABELS[0]))
            .when(F.col("traffic_volume") <= q_high, F.lit(CONGESTION_LABELS[1]))
            .otherwise(F.lit(CONGESTION_LABELS[2])),
        )
    else:
        cls_pred_stream = cls_pred_stream.withColumn(
            "congestion_level", F.lit(None).cast("string")
        )

    enriched_stream = cls_pred_stream.select(
        "date_time",
        "holiday",
        "temp",
        F.round("temp_celsius", 2).alias("temp_celsius"),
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
    )

    def write_batch_to_postgres(batch_df: DataFrame, batch_id: int) -> None:
        if batch_df.rdd.isEmpty():
            return
        pdf = batch_df.toPandas()
        inserted = insert_traffic_data(
            pdf.to_dict(orient="records"), default_source="streaming"
        )
        print(
            f"[STREAMING] Micro-lot #{batch_id} : {inserted} observations "
            "prédites et enregistrées dans PostgreSQL."
        )
        preview = pdf[
            [
                "date_time",
                "traffic_volume",
                "predicted_traffic_volume",
                "predicted_congestion_level",
                "congestion_alert",
            ]
        ]
        print(preview.to_string(index=False))

    checkpoint_dir = STREAMING_OUTPUT_DIR / "checkpoints"
    if output_mode == "parquet":
        query = (
            enriched_stream.writeStream.outputMode("append")
            .format("parquet")
            .option("path", str(STREAMING_OUTPUT_DIR / "predictions"))
            .option("checkpointLocation", str(checkpoint_dir))
            .start()
        )
    else:
        query = (
            enriched_stream.writeStream.outputMode("append")
            .foreachBatch(write_batch_to_postgres)
            .option("checkpointLocation", str(checkpoint_dir))
            .start()
        )

    query.awaitTermination()


if __name__ == "__main__":
    run_streaming_pipeline(output_mode="postgres")
