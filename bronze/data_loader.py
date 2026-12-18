"""Module de création de SparkSession, chargement CSV (UCI ID 492) et lecture PostgreSQL."""

import gzip
import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from config.config import (
    RAW_DATA_DIR,
    SPARK_APP_NAME,
    SPARK_DRIVER_MEMORY,
    SPARK_MASTER,
    SPARK_SHUFFLE_PARTITIONS,
    UCI_DOWNLOAD_URL,
    ensure_directories,
    resolve_csv_path,
)
from gold.database import get_traffic_data


def create_spark_session(app_name: str = SPARK_APP_NAME) -> SparkSession:
    """Initialise et retourne une SparkSession configurée pour le projet."""
    spark = (
        SparkSession.builder.appName(app_name)
        .master(SPARK_MASTER)
        .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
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


def download_dataset_if_missing(target_csv: Optional[Path] = None) -> Path:
    """
    Retourne le fichier CSV local (racine du projet ou `data/raw/`) s'il existe.
    Télécharge le dataset depuis l'archive officielle UCI (ID 492) uniquement s'il est absent.
    """
    ensure_directories()
    resolved = target_csv if target_csv is not None else resolve_csv_path()
    if resolved.exists():
        print(f"[DATA LOADER] Dataset CSV local trouvé : {resolved}")
        return resolved

    zip_path = RAW_DATA_DIR / "metro_interstate_traffic_volume.zip"
    print(f"[DATA LOADER] Téléchargement du dataset UCI ID 492 depuis {UCI_DOWNLOAD_URL} ...")
    urllib.request.urlretrieve(UCI_DOWNLOAD_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(RAW_DATA_DIR)

    if not resolved.exists():
        gz_candidates = list(RAW_DATA_DIR.glob("*.csv.gz"))
        csv_candidates = list(RAW_DATA_DIR.glob("*.csv"))
        if gz_candidates:
            with gzip.open(gz_candidates[0], "rb") as f_in, open(resolved, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        elif csv_candidates:
            csv_candidates[0].rename(resolved)
        else:
            raise FileNotFoundError(
                f"Aucun fichier CSV trouvé après extraction dans {RAW_DATA_DIR}."
            )

    if zip_path.exists():
        zip_path.unlink()

    print(f"[DATA LOADER] Dataset prêt : {resolved}")
    return resolved


def load_raw_data(spark: SparkSession, csv_path: Optional[Path] = None) -> DataFrame:
    """Charge le dataset brut depuis le fichier CSV dans un DataFrame PySpark."""
    resolved_path = download_dataset_if_missing(csv_path)
    df = (
        spark.read.option("header", "true")
        .schema(get_raw_traffic_schema())
        .csv(str(resolved_path))
    )
    return df


def load_data_from_postgres(
    spark: SparkSession, limit: int = 50000, data_source: Optional[str] = None
) -> DataFrame:
    """
    Charge les données stockées dans PostgreSQL vers un DataFrame PySpark.
    Permet de réutiliser PostgreSQL comme source secondaire sans dépendance JDBC externe.
    """
    pdf = get_traffic_data(limit=limit, data_source=data_source, ascending=True)
    if pdf.empty:
        return spark.createDataFrame([], get_raw_traffic_schema())
    pdf["date_time"] = pdf["date_time"].astype(str)
    cols = [f.name for f in get_raw_traffic_schema().fields]
    return spark.createDataFrame(pdf[cols], schema=get_raw_traffic_schema())
