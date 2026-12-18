"""Partie 1 : Analyse Exploratoire des Données (EDA) avec PySpark."""

import json
from typing import Any, Dict

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, FloatType, IntegerType

from config.config import OUTPUTS_DIR


def _count_missing_values(df: DataFrame) -> Dict[str, int]:
    """Compte les valeurs nulles, NaN (numériques) et chaînes vides par colonne."""
    exprs = []
    for field in df.schema.fields:
        col_name = field.name
        if isinstance(field.dataType, (DoubleType, FloatType)):
            cond = F.col(col_name).isNull() | F.isnan(F.col(col_name))
        elif isinstance(field.dataType, IntegerType):
            cond = F.col(col_name).isNull()
        else:
            cond = F.col(col_name).isNull() | (F.trim(F.col(col_name)) == "")
        exprs.append(F.sum(F.when(cond, 1).otherwise(0)).alias(col_name))

    row = df.agg(*exprs).collect()[0]
    return {col_name: int(row[col_name] or 0) for col_name in df.columns}


def run_exploratory_analysis(df: DataFrame, save_summary: bool = True) -> Dict[str, Any]:
    """
    Réalise l'analyse exploratoire complète exigée par le cahier des charges :
    - dimensions (lignes, colonnes) et schéma ;
    - aperçu des lignes ;
    - valeurs manquantes et anomalies connues ('None' dans holiday, temp <= 0 K) ;
    - statistiques descriptives ;
    - caractéristiques temporelles ;
    - distribution de la variable cible traffic_volume.
    """
    print("\n" + "=" * 70)
    print("PARTIE 1 — EXPLORATION DES DONNÉES (EDA)")
    print("=" * 70)

    row_count = df.count()
    col_count = len(df.columns)
    print(f"Nombre de lignes   : {row_count}")
    print(f"Nombre de colonnes : {col_count}")

    print("\n--- Schéma et types des variables ---")
    df.printSchema()

    print("--- Aperçu des 10 premières lignes ---")
    df.show(10, truncate=False)

    # Valeurs manquantes
    missing_counts = _count_missing_values(df)
    print("--- Valeurs manquantes (NULL / NaN / vide) ---")
    for col_name, cnt in missing_counts.items():
        print(f"  {col_name:<22} : {cnt}")

    # Vérification spécifique des modalités particulières et anomalies physiques
    holiday_none_count = df.filter(F.col("holiday") == "None").count()
    zero_temp_count = df.filter(F.col("temp") <= 0.0).count()
    distinct_timestamps = df.select("date_time").distinct().count()
    print("\n--- Contrôles qualité spécifiques ---")
    print(f"  Lignes avec holiday == 'None' (jour normal) : {holiday_none_count}")
    print(f"  Lignes avec temp <= 0 K (anomalie capteur)  : {zero_temp_count}")
    print(f"  Timestamps distincts                        : {distinct_timestamps} / {row_count}")

    # Statistiques descriptives
    print("\n--- Statistiques descriptives ---")
    df.select("temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume").describe().show()

    # Répartition des catégories météo et jours fériés
    print("--- Top catégories weather_main ---")
    df.groupBy("weather_main").count().orderBy(F.desc("count")).show(15, truncate=False)

    print("--- Répartition holiday (hors 'None') ---")
    df.filter(F.col("holiday") != "None").groupBy("holiday").count().orderBy(
        F.desc("count")
    ).show(15, truncate=False)

    # Caractéristiques temporelles
    df_time = df.withColumn("ts", F.to_timestamp("date_time", "yyyy-MM-dd HH:mm:ss"))
    time_bounds = df_time.agg(
        F.min("ts").alias("min_ts"),
        F.max("ts").alias("max_ts"),
    ).collect()[0]
    print("--- Période couverte ---")
    print(f"  Début : {time_bounds['min_ts']}")
    print(f"  Fin   : {time_bounds['max_ts']}")

    df_time = (
        df_time.withColumn("hour", F.hour("ts"))
        .withColumn("day_of_week", F.dayofweek("ts"))
        .withColumn("month", F.month("ts"))
    )

    print("\n--- Trafic moyen par heure de la journée ---")
    hourly_rows = (
        df_time.groupBy("hour")
        .agg(
            F.count("*").alias("nb_obs"),
            F.round(F.avg("traffic_volume"), 2).alias("avg_traffic"),
            F.round(F.stddev("traffic_volume"), 2).alias("std_traffic"),
        )
        .orderBy("hour")
    )
    hourly_rows.show(24, truncate=False)

    print("--- Trafic moyen par jour de la semaine (1=Dimanche .. 7=Samedi) ---")
    dow_rows = (
        df_time.groupBy("day_of_week")
        .agg(
            F.count("*").alias("nb_obs"),
            F.round(F.avg("traffic_volume"), 2).alias("avg_traffic"),
        )
        .orderBy("day_of_week")
    )
    dow_rows.show(7, truncate=False)

    print("--- Trafic moyen par mois ---")
    df_time.groupBy("month").agg(
        F.round(F.avg("traffic_volume"), 2).alias("avg_traffic")
    ).orderBy("month").show(12, truncate=False)

    # Distribution de traffic_volume
    quantiles = df.stat.approxQuantile(
        "traffic_volume", [0.0, 0.25, 0.33, 0.50, 0.66, 0.75, 0.90, 1.0], 0.001
    )
    quantile_labels = ["min", "q25", "q33", "median", "q66", "q75", "q90", "max"]
    quantile_dict = dict(zip(quantile_labels, quantiles))

    print("--- Distribution du volume de trafic (quantiles) ---")
    for label, val in quantile_dict.items():
        print(f"  {label:<8} : {val:.2f}")

    # Histogramme par tranches de 1000 véhicules/heure
    print("\n--- Distribution par tranches de 1000 véhicules/heure ---")
    volume_bins_df = (
        df.withColumn(
            "volume_bin",
            (F.floor(F.col("traffic_volume") / 1000) * 1000).cast("int"),
        )
        .groupBy("volume_bin")
        .count()
        .orderBy("volume_bin")
    )
    volume_bins_df.show(10, truncate=False)

    # Données structurées pour le dashboard (sans valeurs inventées)
    hourly_profile = [
        {
            "hour": int(r["hour"]),
            "nb_obs": int(r["nb_obs"]),
            "avg_traffic": float(r["avg_traffic"]),
            "std_traffic": float(r["std_traffic"] or 0.0),
        }
        for r in hourly_rows.collect()
        if r["hour"] is not None
    ]
    dow_profile = [
        {
            "day_of_week": int(r["day_of_week"]),
            "nb_obs": int(r["nb_obs"]),
            "avg_traffic": float(r["avg_traffic"]),
        }
        for r in dow_rows.collect()
        if r["day_of_week"] is not None
    ]
    monthly_profile = [
        {
            "month": int(r["month"]),
            "avg_traffic": float(r["avg_traffic"]),
        }
        for r in (
            df_time.groupBy("month")
            .agg(F.round(F.avg("traffic_volume"), 2).alias("avg_traffic"))
            .orderBy("month")
            .collect()
        )
        if r["month"] is not None
    ]
    weather_distribution = [
        {
            "weather_main": str(r["weather_main"]),
            "count": int(r["count"]),
        }
        for r in (
            df.groupBy("weather_main")
            .count()
            .orderBy(F.desc("count"))
            .collect()
        )
    ]
    volume_histogram = [
        {
            "volume_bin": int(r["volume_bin"]),
            "count": int(r["count"]),
        }
        for r in volume_bins_df.collect()
        if r["volume_bin"] is not None
    ]
    descriptive_stats = [
        row.asDict()
        for row in df.select(
            "temp", "rain_1h", "snow_1h", "clouds_all", "traffic_volume"
        )
        .describe()
        .collect()
    ]
    sample_rows = [row.asDict() for row in df.limit(20).collect()]

    summary = {
        "row_count": row_count,
        "column_count": col_count,
        "columns": [{"name": f.name, "type": f.dataType.simpleString()} for f in df.schema.fields],
        "missing_values": missing_counts,
        "holiday_none_count": holiday_none_count,
        "zero_temp_count": zero_temp_count,
        "distinct_timestamps": distinct_timestamps,
        "min_date_time": str(time_bounds["min_ts"]),
        "max_date_time": str(time_bounds["max_ts"]),
        "traffic_volume_quantiles": quantile_dict,
        "descriptive_stats": descriptive_stats,
        "hourly_profile": hourly_profile,
        "day_of_week_profile": dow_profile,
        "monthly_profile": monthly_profile,
        "weather_distribution": weather_distribution,
        "volume_histogram": volume_histogram,
        "sample_rows": sample_rows,
    }

    if save_summary:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUTPUTS_DIR / "eda_summary.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"\n[EDA] Résumé sauvegardé dans : {out_path}")

    return summary
