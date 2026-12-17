"""
Partie 5 (OPTIONNELLE) : Traitement en temps réel avec Apache Spark Structured Streaming.

Ce module lit en continu les nouveaux fichiers déposés dans `data/streaming_input/`,
applique les mêmes transformations déterministes que le mode batch, exécute les modèles
Spark ML entraînés (régression + classification) et affiche/sauvegarde les alertes.
"""

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F

from config.config import (
    CONGESTION_LABELS,
    MODELS_DIR,
    STREAMING_INPUT_DIR,
    STREAMING_MAX_FILES_PER_TRIGGER,
    STREAMING_OUTPUT_DIR,
    ensure_directories,
)
from src.data_loader import create_spark_session, get_raw_traffic_schema
from src.preprocessing import extract_features

INTERMEDIATE_ML_COLS = [
    "weather_main_idx",
    "weather_main_ohe",
    "raw_features",
    "features",
]


def run_streaming_pipeline(output_mode: str = "console") -> None:
    """
    Lance le pipeline Spark Structured Streaming.

    Paramètres :
    - output_mode : 'console' pour affichage temps réel en terminal,
                    'parquet' pour persistance continue sur disque.
    """
    ensure_directories()

    reg_model_path = MODELS_DIR / "regression" / "best_model"
    cls_model_path = MODELS_DIR / "classification" / "best_model"
    if not reg_model_path.exists() or not cls_model_path.exists():
        raise FileNotFoundError(
            "Modèles entraînés introuvables. Exécutez d'abord `python main.py` "
            "pour entraîner et sauvegarder les modèles batch."
        )

    spark = create_spark_session("MetroTrafficStructuredStreaming")
    reg_model = PipelineModel.load(str(reg_model_path))
    cls_model = PipelineModel.load(str(cls_model_path))

    print("\n" + "=" * 70)
    print("PARTIE 5 (OPTIONNELLE) — SPARK STRUCTURED STREAMING")
    print("=" * 70)
    print(f"Surveillance du dossier source : {STREAMING_INPUT_DIR}")
    print("En attente de nouveaux fichiers CSV... (Ctrl+C pour arrêter)")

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
    reg_pred_stream = (
        reg_model.transform(feat_stream)
        .withColumn("predicted_traffic_volume", F.round(F.col("prediction"), 0).cast("int"))
        .drop("prediction", *INTERMEDIATE_ML_COLS)
    )

    # 4. Inférence classification (niveau de congestion prédit)
    cls_pred_stream = (
        cls_model.transform(reg_pred_stream)
        .withColumn("predicted_congestion_code", F.col("prediction").cast("int"))
        .drop("prediction", *INTERMEDIATE_ML_COLS)
    )

    # 5. Enrichissement lisible pour la supervision urbaine
    enriched_stream = (
        cls_pred_stream.withColumn(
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
        .select(
            "date_time",
            "weather_main",
            F.round("temp_celsius", 1).alias("temp_c"),
            "traffic_volume",
            "predicted_traffic_volume",
            "predicted_congestion_level",
            "congestion_alert",
        )
    )

    # 6. Sortie (Sink)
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
            .format("console")
            .option("truncate", "false")
            .option("numRows", 20)
            .option("checkpointLocation", str(checkpoint_dir))
            .start()
        )

    query.awaitTermination()


if __name__ == "__main__":
    run_streaming_pipeline(output_mode="console")
