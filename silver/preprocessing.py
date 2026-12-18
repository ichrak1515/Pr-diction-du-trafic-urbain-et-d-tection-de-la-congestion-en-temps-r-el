"""Partie 2 : Préparation des données et construction du pipeline de features Spark ML."""

import math
import os
import shutil
from typing import List, Tuple

from pyspark.ml.feature import Imputer, OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType

from config.config import (
    CATEGORICAL_FEATURE_COLS,
    NUMERIC_FEATURE_COLS,
    PROCESSED_DATA_DIR,
    TARGET_REGRESSION_COL,
    TRAIN_SPLIT_RATIO,
)


def extract_features(df: DataFrame) -> DataFrame:
    """
    Transforme les données brutes en features exploitables par Spark ML.
    Cette fonction est purement déterministe et sans état (stateless), ce qui permet
    de l'appliquer à l'identique en mode Batch et en mode Structured Streaming.
    """
    df_feat = df.withColumn(
        "timestamp", F.to_timestamp(F.col("date_time"), "yyyy-MM-dd HH:mm:ss")
    )

    # Température : 0 K est une anomalie capteur physique -> mis à NULL pour imputation sur train
    # Conversion Kelvin -> Celsius pour l'interprétabilité
    df_feat = df_feat.withColumn(
        "temp_celsius",
        F.when(F.col("temp").isNull() | (F.col("temp") <= 0.0), F.lit(None).cast(DoubleType()))
        .otherwise(F.col("temp").cast(DoubleType()) - F.lit(273.15)),
    )

    df_feat = (
        df_feat.withColumn("rain_1h", F.col("rain_1h").cast(DoubleType()))
        .withColumn("snow_1h", F.col("snow_1h").cast(DoubleType()))
        .withColumn("clouds_all", F.col("clouds_all").cast(DoubleType()))
    )

    # Variables temporelles extraites du timestamp
    df_feat = (
        df_feat.withColumn("hour", F.hour("timestamp").cast(DoubleType()))
        .withColumn("day_of_week", F.dayofweek("timestamp").cast(DoubleType()))
        .withColumn("month", F.month("timestamp").cast(DoubleType()))
    )

    # Indicateur week-end (Spark dayofweek : 1 = Dimanche, 7 = Samedi)
    df_feat = df_feat.withColumn(
        "is_weekend",
        F.when(F.col("day_of_week").isin(1.0, 7.0), 1.0).otherwise(0.0),
    )

    # Heures de pointe en semaine : 7h-9h et 16h-18h
    df_feat = df_feat.withColumn(
        "is_rush_hour",
        F.when(
            (F.col("is_weekend") == 0.0) & (F.col("hour").isin(7.0, 8.0, 9.0, 16.0, 17.0, 18.0)),
            1.0,
        ).otherwise(0.0),
    )

    # Variable binaire jour férié ('None' signifie jour normal dans UCI ID 492)
    df_feat = df_feat.withColumn(
        "is_holiday",
        F.when(
            F.col("holiday").isNull()
            | (F.trim(F.col("holiday")) == "")
            | (F.col("holiday") == "None"),
            0.0,
        ).otherwise(1.0),
    )

    # Encodage cyclique pour préserver la continuité 23h -> 0h et Décembre -> Janvier
    two_pi = 2.0 * math.pi
    df_feat = (
        df_feat.withColumn("hour_sin", F.sin(F.col("hour") * F.lit(two_pi / 24.0)))
        .withColumn("hour_cos", F.cos(F.col("hour") * F.lit(two_pi / 24.0)))
        .withColumn("month_sin", F.sin((F.col("month") - F.lit(1.0)) * F.lit(two_pi / 12.0)))
        .withColumn("month_cos", F.cos((F.col("month") - F.lit(1.0)) * F.lit(two_pi / 12.0)))
    )

    # Nettoyage de la variable catégorielle météo
    df_feat = df_feat.withColumn(
        "weather_main",
        F.when(
            F.col("weather_main").isNull() | (F.trim(F.col("weather_main")) == ""),
            F.lit("Unknown"),
        ).otherwise(F.col("weather_main")),
    )

    return df_feat


def clean_and_deduplicate_batch(df: DataFrame) -> DataFrame:
    """
    Nettoyage spécifique à l'historique batch :
    - suppression des timestamps invalides ou cibles nulles/négatives ;
    - déduplication sur date_time (le dataset UCI contient parfois plusieurs
      sous-descriptions météo pour une même heure).
    """
    df_clean = extract_features(df)
    df_clean = df_clean.filter(
        F.col("timestamp").isNotNull()
        & F.col(TARGET_REGRESSION_COL).isNotNull()
        & (F.col(TARGET_REGRESSION_COL) >= 0)
    )
    before_dedup = df_clean.count()
    df_clean = df_clean.dropDuplicates(["date_time"]).orderBy("timestamp")
    after_dedup = df_clean.count()
    print(
        f"[PREPROCESSING] Lignes valides avant déduplication : {before_dedup} | "
        f"après déduplication sur date_time : {after_dedup}"
    )
    return df_clean


def temporal_train_test_split(
    df: DataFrame, train_ratio: float = TRAIN_SPLIT_RATIO
) -> Tuple[DataFrame, DataFrame]:
    """
    Découpage chronologique strict (passé -> entraînement, futur -> test).
    Évite toute fuite temporelle (data leakage) entre observations adjacentes.
    """
    df_with_unix = df.withColumn("unix_ts", F.unix_timestamp(F.col("timestamp")))
    cutoff_ts = df_with_unix.stat.approxQuantile("unix_ts", [train_ratio], 0.0001)[0]

    train_df = df_with_unix.filter(F.col("unix_ts") <= cutoff_ts).drop("unix_ts")
    test_df = df_with_unix.filter(F.col("unix_ts") > cutoff_ts).drop("unix_ts")

    train_bounds = train_df.agg(F.min("timestamp"), F.max("timestamp")).collect()[0]
    test_bounds = test_df.agg(F.min("timestamp"), F.max("timestamp")).collect()[0]

    print(
        f"[PREPROCESSING] Split chronologique ({int(train_ratio * 100)}% / "
        f"{int((1 - train_ratio) * 100)}%) :"
    )
    print(
        f"  Train : {train_df.count()} lignes | {train_bounds[0]} -> {train_bounds[1]}"
    )
    print(
        f"  Test  : {test_df.count()} lignes | {test_bounds[0]} -> {test_bounds[1]}"
    )
    return train_df, test_df


def build_feature_stages() -> List:
    """
    Construit les étapes Spark ML de préparation des features :
    1. Imputer (médiane apprise uniquement sur train_df) ;
    2. StringIndexer + OneHotEncoder pour weather_main (handleInvalid='keep') ;
    3. VectorAssembler pour regrouper toutes les features ;
    4. StandardScaler (withMean=False pour préserver la compatibilité sparse).
    """
    imputed_cols = ["temp_celsius", "rain_1h", "snow_1h", "clouds_all"]
    imputer = Imputer(
        strategy="median",
        inputCols=imputed_cols,
        outputCols=imputed_cols,
    )

    indexer = StringIndexer(
        inputCol=CATEGORICAL_FEATURE_COLS[0],
        outputCol="weather_main_idx",
        handleInvalid="keep",
    )

    encoder = OneHotEncoder(
        inputCols=["weather_main_idx"],
        outputCols=["weather_main_ohe"],
        handleInvalid="keep",
    )

    assembler_inputs = NUMERIC_FEATURE_COLS + ["weather_main_ohe"]
    assembler = VectorAssembler(
        inputCols=assembler_inputs,
        outputCol="raw_features",
        handleInvalid="skip",
    )

    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="features",
        withMean=False,
        withStd=True,
    )

    return [imputer, indexer, encoder, assembler, scaler]


def save_prepared_splits(
    train_df: DataFrame, test_df: DataFrame, raw_df: DataFrame
) -> None:
    """
    Sauvegarde les jeux train/test préparés en Parquet ainsi qu'un échantillon brut
    du jeu de test en CSV pour alimenter le simulateur de streaming (partie optionnelle).
    """
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    test_timestamps = test_df.select("date_time").distinct()
    raw_test_stream = (
        raw_df.join(test_timestamps, on="date_time", how="inner")
        .dropDuplicates(["date_time"])
        .orderBy("date_time")
    )

    use_pandas_fallback = os.name == "nt" and not os.environ.get("HADOOP_HOME")
    if not use_pandas_fallback:
        try:
            train_df.write.mode("overwrite").parquet(str(PROCESSED_DATA_DIR / "train.parquet"))
            test_df.write.mode("overwrite").parquet(str(PROCESSED_DATA_DIR / "test.parquet"))
            (
                raw_test_stream.coalesce(1)
                .write.mode("overwrite")
                .option("header", "true")
                .csv(str(PROCESSED_DATA_DIR / "test_stream_source_csv"))
            )
            print(f"[PREPROCESSING] Jeux train/test sauvegardés dans : {PROCESSED_DATA_DIR}")
            return
        except Exception as exc:
            if os.name != "nt":
                raise
            print(f"[PREPROCESSING] Repli pandas pour la sauvegarde locale Windows ({exc})")

    # Repli sans winutils.exe sous Windows (supprimer d'éventuels dossiers Spark partiels)
    for target_name, df_part in (("train.parquet", train_df), ("test.parquet", test_df)):
        target_path = PROCESSED_DATA_DIR / target_name
        if target_path.is_dir():
            shutil.rmtree(target_path, ignore_errors=True)
        df_part.toPandas().to_parquet(target_path, index=False)
    stream_csv_dir = PROCESSED_DATA_DIR / "test_stream_source_csv"
    stream_csv_dir.mkdir(parents=True, exist_ok=True)
    raw_test_stream.toPandas().to_csv(stream_csv_dir / "part-00000.csv", index=False)
    print(f"[PREPROCESSING] Jeux train/test sauvegardés (mode Windows) dans : {PROCESSED_DATA_DIR}")
