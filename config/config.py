# Configuration globale du projet :
# « Prédiction du trafic urbain et détection de la congestion en temps réel »

import os
from pathlib import Path

# Chemins de base du projet
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
STREAMING_INPUT_DIR = DATA_DIR / "streaming_input"
STREAMING_OUTPUT_DIR = DATA_DIR / "streaming_output"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
SQL_INIT_PATH = BASE_DIR / "sql" / "init.sql"

# Dataset UCI : Metro Interstate Traffic Volume (ID 492)
UCI_DATASET_ID = 492
UCI_DOWNLOAD_URL = (
    "https://archive.ics.uci.edu/static/public/492/"
    "metro+interstate+traffic+volume.zip"
)
RAW_CSV_FILENAME = "Metro_Interstate_Traffic_Volume.csv"
# Priorité au CSV présent à la racine du projet, sinon data/raw/
ROOT_CSV_PATH = BASE_DIR / RAW_CSV_FILENAME
RAW_CSV_PATH = ROOT_CSV_PATH if ROOT_CSV_PATH.exists() else (RAW_DATA_DIR / RAW_CSV_FILENAME)

# Paramètres Spark
SPARK_APP_NAME = os.getenv("SPARK_APP_NAME", "MetroTrafficPredictionAndCongestion")
SPARK_MASTER = os.getenv("SPARK_MASTER", "local[*]")
SPARK_SHUFFLE_PARTITIONS = os.getenv("SPARK_SHUFFLE_PARTITIONS", "8")
SPARK_DRIVER_MEMORY = os.getenv("SPARK_DRIVER_MEMORY", "4g")

# Configuration PostgreSQL (pilotée par variables d'environnement, sans secrets hardcodés)
POSTGRES_HOST = os.getenv("POSTGRES_HOST", "localhost")
POSTGRES_PORT = int(os.getenv("POSTGRES_PORT", "5432"))
POSTGRES_DB = os.getenv("POSTGRES_DB", "traffic_db")
POSTGRES_USER = os.getenv("POSTGRES_USER", "traffic_user")
POSTGRES_PASSWORD = os.getenv("POSTGRES_PASSWORD", "traffic_pass")

# Paramètres de préparation des données
# Découpage chronologique : 80 % passé (train), 20 % futur (test)
TRAIN_SPLIT_RATIO = 0.80
SEED = 42

# Niveaux de congestion (3 classes calculées sur les quantiles du jeu d'entraînement)
# Classe 0 : Fluide (<= q_low)
# Classe 1 : Modéré (q_low < volume <= q_high)
# Classe 2 : Congestionné (> q_high)
CONGESTION_QUANTILES = (0.33, 0.66)
CONGESTION_LABELS = {
    0: "Fluide",
    1: "Modere",
    2: "Congestionne",
}

# Colonnes de features utilisées par les modèles (sans fuite de données)
NUMERIC_FEATURE_COLS = [
    "temp_celsius",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "hour",
    "day_of_week",
    "month",
    "is_weekend",
    "is_rush_hour",
    "is_holiday",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
]

CATEGORICAL_FEATURE_COLS = ["weather_main"]
TARGET_REGRESSION_COL = "traffic_volume"
TARGET_CLASSIFICATION_COL = "congestion_label"

# Paramètres Structured Streaming (Partie optionnelle)
STREAMING_BATCH_INTERVAL_SECONDS = int(os.getenv("STREAMING_BATCH_INTERVAL_SECONDS", "3"))
STREAMING_ROWS_PER_FILE = int(os.getenv("STREAMING_ROWS_PER_FILE", "10"))
STREAMING_MAX_FILES_PER_TRIGGER = int(os.getenv("STREAMING_MAX_FILES_PER_TRIGGER", "1"))


def get_database_url() -> str:
    """Construit l'URL SQLAlchemy PostgreSQL à partir des variables d'environnement."""
    return (
        f"postgresql+psycopg2://{POSTGRES_USER}:{POSTGRES_PASSWORD}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )


def resolve_csv_path() -> Path:
    """Retourne le chemin existant du dataset CSV (racine du projet en priorité)."""
    if ROOT_CSV_PATH.exists():
        return ROOT_CSV_PATH
    return RAW_DATA_DIR / RAW_CSV_FILENAME


def ensure_directories() -> None:
    """Crée l'ensemble des répertoires nécessaires au projet."""
    for directory in (
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        STREAMING_INPUT_DIR,
        STREAMING_OUTPUT_DIR,
        MODELS_DIR / "regression",
        MODELS_DIR / "classification",
        OUTPUTS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)
