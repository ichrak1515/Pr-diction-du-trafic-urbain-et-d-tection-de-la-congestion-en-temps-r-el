"""Module de création de SparkSession, téléchargement UCI (ID 492) et chargement."""

import gzip
import shutil
import urllib.request
import zipfile
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from config.config import (
    RAW_CSV_PATH,
    RAW_DATA_DIR,
    SPARK_APP_NAME,
    SPARK_MASTER,
    SPARK_SHUFFLE_PARTITIONS,
    UCI_DOWNLOAD_URL,
    ensure_directories,
)


def create_spark_session(app_name: str = SPARK_APP_NAME) -> SparkSession:
    """Initialise et retourne une SparkSession configurée pour le projet."""
    spark = (
        SparkSession.builder.appName(app_name)
        .master(SPARK_MASTER)
        .config("spark.sql.shuffle.partitions", SPARK_SHUFFLE_PARTITIONS)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    return spark


def get_raw_traffic_schema() -> StructType:
    """
    Définit explicitement le schéma du dataset Metro Interstate Traffic Volume (UCI ID 492).
    Spécifier le schéma évite les erreurs d'inférence et garantit la cohérence batch/streaming.
    """
    return StructType(
        [
            StructField("holiday", StringType(), True),
            StructField("temp", DoubleType(), True),
            StructField("rain_1h", DoubleType(), True),
            StructField("snow_1h", DoubleType(), True),
            StructField("clouds_all", IntegerType(), True),
            StructField("weather_main", StringType(), True),
            StructField("weather_description", StringType(), True),
            StructField("date_time", StringType(), True),
            StructField("traffic_volume", IntegerType(), True),
        ]
    )


def download_dataset_if_missing(target_csv: Path = RAW_CSV_PATH) -> Path:
    """
    Télécharge le dataset depuis l'archive officielle UCI (ID 492) si le CSV est absent.
    Gère les archives .zip contenant soit un .csv, soit un .csv.gz.
    """
    ensure_directories()
    if target_csv.exists():
        print(f"[DATA LOADER] Dataset local trouvé : {target_csv}")
        return target_csv

    zip_path = RAW_DATA_DIR / "metro_interstate_traffic_volume.zip"
    print(f"[DATA LOADER] Téléchargement du dataset UCI ID 492 depuis {UCI_DOWNLOAD_URL} ...")
    urllib.request.urlretrieve(UCI_DOWNLOAD_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DATA_DIR)

    # Recherche du fichier extrait (.csv ou .csv.gz)
    if not target_csv.exists():
        gz_candidates = list(RAW_DATA_DIR.glob("*.csv.gz"))
        csv_candidates = list(RAW_DATA_DIR.glob("*.csv"))
        if gz_candidates:
            with gzip.open(gz_candidates[0], "rb") as f_in, open(target_csv, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        elif csv_candidates:
            csv_candidates[0].rename(target_csv)
        else:
            raise FileNotFoundError(
                f"Aucun fichier CSV trouvé après extraction dans {RAW_DATA_DIR}."
            )

    if zip_path.exists():
        zip_path.unlink()

    print(f"[DATA LOADER] Dataset prêt : {target_csv}")
    return target_csv


def load_raw_data(spark: SparkSession, csv_path: Path = RAW_CSV_PATH) -> DataFrame:
    """Charge le dataset brut dans un DataFrame PySpark avec schéma explicite."""
    resolved_path = download_dataset_if_missing(csv_path)
    df = (
        spark.read.option("header", "true")
        .schema(get_raw_traffic_schema())
        .csv(str(resolved_path))
    )
    return df
