"""Couche d'accès à la base de données PostgreSQL pour PySpark, Streaming et Streamlit."""

from contextlib import closing
import datetime as dt
import json
import time
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from config.config import (
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
    SQL_INIT_PATH,
    get_database_url,
)

_ENGINE: Optional[Engine] = None


def get_connection():
    """Retourne une connexion psycopg2 configurée via les variables d'environnement."""
    return psycopg2.connect(
        host=POSTGRES_HOST,
        port=POSTGRES_PORT,
        dbname=POSTGRES_DB,
        user=POSTGRES_USER,
        password=POSTGRES_PASSWORD,
    )


def get_engine() -> Engine:
    """Retourne un moteur SQLAlchemy réutilisable pour pandas / Streamlit."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = create_engine(get_database_url(), pool_pre_ping=True)
    return _ENGINE


def wait_for_postgres(max_retries: int = 15, delay_seconds: int = 2) -> None:
    """Attend que PostgreSQL accepte les connexions (sécurité supplémentaire au démarrage)."""
    last_error: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            with closing(get_connection()) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1;")
            return
        except Exception as exc:
            last_error = exc
            print(
                f"[DATABASE] En attente de PostgreSQL ({POSTGRES_HOST}:{POSTGRES_PORT}) "
                f"- tentative {attempt}/{max_retries}..."
            )
            time.sleep(delay_seconds)
    raise RuntimeError(
        f"Impossible de joindre PostgreSQL après {max_retries} tentatives : {last_error}"
    )


def initialize_database(max_retries: int = 15) -> None:
    """
    Exécute le script `gold/sql/init.sql` pour garantir l'existence des tables et index,
    que PostgreSQL soit lancé via Docker ou en local.
    """
    wait_for_postgres(max_retries=max_retries)
    if not SQL_INIT_PATH.exists():
        raise FileNotFoundError(f"Script SQL d'initialisation introuvable : {SQL_INIT_PATH}")

    ddl_sql = SQL_INIT_PATH.read_text(encoding="utf-8")
    with closing(get_connection()) as conn:
        with conn.cursor() as cur:
            cur.execute(ddl_sql)
        conn.commit()
    print("[DATABASE] Schéma PostgreSQL initialisé/vérifié avec succès.")


def _read_sql(query: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Exécute une requête SQL SELECT via psycopg2 et retourne un DataFrame pandas."""
    with closing(get_connection()) as conn:
        with conn.cursor() as cur:
            cur.execute(query, params)
            rows = cur.fetchall()
            columns = [desc[0] for desc in (cur.description or [])]
    return pd.DataFrame(rows, columns=columns)


def _to_python_scalar(val: Any) -> Any:
    """Convertit les NaN/NaT pandas ou types numpy en valeurs Python natives compatibles SQL."""
    if val is None:
        return None
    if isinstance(val, (list, tuple, dict, set)):
        return val
    try:
        if bool(pd.isna(val)):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(val, "item"):
        return val.item()
    return val


def _to_int_scalar(val: Any) -> Optional[int]:
    """Convertit une valeur scalaire en entier Python ou None (pour colonnes INTEGER SQL)."""
    scalar = _to_python_scalar(val)
    if scalar is None:
        return None
    return round(float(scalar))


def _parse_json_value(val: Any) -> Any:
    """Garantit qu'une colonne JSONB lue via pandas/SQLAlchemy est bien un objet Python."""
    if isinstance(val, str):
        return json.loads(val)
    return val


def insert_traffic_data(
    rows: Iterable[Mapping[Any, Any]],
    default_source: str = "batch",
    page_size: int = 1000,
) -> int:
    """
    Insère ou met à jour (UPSERT) des observations de trafic et prédictions associées
    dans `traffic_observations`.
    """
    records: List[Tuple[Any, ...]] = []
    for row in rows:
        records.append(
            (
                _to_python_scalar(row.get("date_time")),
                _to_python_scalar(row.get("holiday")),
                _to_python_scalar(row.get("temp")),
                _to_python_scalar(row.get("temp_celsius")),
                _to_python_scalar(row.get("rain_1h")),
                _to_python_scalar(row.get("snow_1h")),
                _to_int_scalar(row.get("clouds_all")),
                _to_python_scalar(row.get("weather_main")),
                _to_python_scalar(row.get("weather_description")),
                _to_int_scalar(row.get("traffic_volume")),
                _to_python_scalar(row.get("predicted_traffic_volume")),
                _to_python_scalar(row.get("congestion_level")),
                _to_python_scalar(row.get("predicted_congestion_level")),
                _to_python_scalar(row.get("congestion_alert")),
                _to_python_scalar(row.get("data_source") or default_source),
            )
        )

    if not records:
        return 0

    upsert_sql = """
        INSERT INTO traffic_observations (
            date_time, holiday, temp, temp_celsius, rain_1h, snow_1h, clouds_all,
            weather_main, weather_description, traffic_volume,
            predicted_traffic_volume, congestion_level,
            predicted_congestion_level, congestion_alert, data_source, prediction_timestamp
        )
        VALUES %s
        ON CONFLICT (date_time, data_source) DO UPDATE SET
            holiday = EXCLUDED.holiday,
            temp = EXCLUDED.temp,
            temp_celsius = EXCLUDED.temp_celsius,
            rain_1h = EXCLUDED.rain_1h,
            snow_1h = EXCLUDED.snow_1h,
            clouds_all = EXCLUDED.clouds_all,
            weather_main = EXCLUDED.weather_main,
            weather_description = EXCLUDED.weather_description,
            traffic_volume = EXCLUDED.traffic_volume,
            predicted_traffic_volume = COALESCE(
                EXCLUDED.predicted_traffic_volume, traffic_observations.predicted_traffic_volume
            ),
            congestion_level = COALESCE(
                EXCLUDED.congestion_level, traffic_observations.congestion_level
            ),
            predicted_congestion_level = COALESCE(
                EXCLUDED.predicted_congestion_level,
                traffic_observations.predicted_congestion_level
            ),
            congestion_alert = COALESCE(
                EXCLUDED.congestion_alert, traffic_observations.congestion_alert
            ),
            prediction_timestamp = CURRENT_TIMESTAMP;
    """
    template = (
        "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)"
    )

    with closing(get_connection()) as conn:
        with conn.cursor() as cur:
            execute_values(cur, upsert_sql, records, template=template, page_size=page_size)
        conn.commit()
    return len(records)


def insert_prediction(prediction_row: Dict[str, Any]) -> int:
    """Insère une prédiction unitaire (utile pour le streaming ou tests unitaires)."""
    return insert_traffic_data([prediction_row], default_source="streaming")


def save_model_evaluations(
    task_type: str, best_model: str, metrics_by_model: Dict[str, Any], extra: Optional[Dict[str, Any]] = None
) -> None:
    """Enregistre les métriques d'évaluation des modèles Spark ML dans PostgreSQL."""
    sql = """
        INSERT INTO model_evaluations (task_type, model_name, is_best, metrics_json, extra_json, evaluated_at)
        VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, CURRENT_TIMESTAMP)
        ON CONFLICT (task_type, model_name) DO UPDATE SET
            is_best = EXCLUDED.is_best,
            metrics_json = EXCLUDED.metrics_json,
            extra_json = EXCLUDED.extra_json,
            evaluated_at = CURRENT_TIMESTAMP;
    """
    with closing(get_connection()) as conn:
        with conn.cursor() as cur:
            for model_name, metrics in metrics_by_model.items():
                cur.execute(
                    sql,
                    (
                        task_type,
                        model_name,
                        model_name == best_model,
                        json.dumps(metrics, ensure_ascii=False),
                        json.dumps(extra or {}, ensure_ascii=False),
                    ),
                )
        conn.commit()


def save_analytics_artifact(artifact_key: str, payload: Any) -> None:
    """Sauvegarde un artefact JSON structuré (EDA, split, importances) dans PostgreSQL."""
    sql = """
        INSERT INTO analytics_artifacts (artifact_key, payload, updated_at)
        VALUES (%s, %s::jsonb, CURRENT_TIMESTAMP)
        ON CONFLICT (artifact_key) DO UPDATE SET
            payload = EXCLUDED.payload,
            updated_at = CURRENT_TIMESTAMP;
    """
    with closing(get_connection()) as conn:
        with conn.cursor() as cur:
            cur.execute(sql, (artifact_key, json.dumps(payload, ensure_ascii=False)))
        conn.commit()


def get_traffic_data(
    limit: int = 500, data_source: Optional[str] = None, ascending: bool = False
) -> pd.DataFrame:
    """Récupère les observations de trafic depuis PostgreSQL."""
    order_dir = "ASC" if ascending else "DESC"
    params: Dict[str, Any] = {"limit": limit}
    where_clause = ""
    if data_source:
        where_clause = "WHERE data_source = %(data_source)s"
        params["data_source"] = data_source

    query = f"""
        SELECT
            id, date_time, holiday, temp, temp_celsius, rain_1h, snow_1h,
            clouds_all, weather_main, weather_description, traffic_volume,
            predicted_traffic_volume, congestion_level,
            predicted_congestion_level, congestion_alert, data_source, prediction_timestamp
        FROM traffic_observations
        {where_clause}
        ORDER BY date_time {order_dir}
        LIMIT %(limit)s
    """
    return _read_sql(query, params=params)


def get_latest_predictions(
    limit: int = 200, data_source: Optional[str] = None
) -> pd.DataFrame:
    """Récupère les dernières observations disposant d'une prédiction de trafic."""
    params: Dict[str, Any] = {"limit": limit}
    where_parts = ["predicted_traffic_volume IS NOT NULL"]
    if data_source:
        where_parts.append("data_source = %(data_source)s")
        params["data_source"] = data_source

    query = f"""
        SELECT
            date_time, weather_main, temp_celsius, traffic_volume,
            predicted_traffic_volume, congestion_level,
            predicted_congestion_level, congestion_alert, data_source, prediction_timestamp
        FROM traffic_observations
        WHERE {' AND '.join(where_parts)}
        ORDER BY date_time DESC
        LIMIT %(limit)s
    """
    return _read_sql(query, params=params)


def get_congestion_data(data_source: Optional[str] = None) -> pd.DataFrame:
    """Agrège les niveaux de congestion réels et prédits directement depuis PostgreSQL."""
    params: Dict[str, Any] = {}
    where_clause = ""
    if data_source:
        where_clause = "WHERE data_source = %(data_source)s"
        params["data_source"] = data_source

    query = f"""
        SELECT
            COALESCE(predicted_congestion_level, congestion_level, 'Inconnu') AS niveau,
            COUNT(*)::bigint AS total_observations,
            ROUND(AVG(traffic_volume)::numeric, 2)::double precision AS avg_real_volume,
            ROUND(AVG(predicted_traffic_volume)::numeric, 2)::double precision AS avg_predicted_volume
        FROM traffic_observations
        {where_clause}
        GROUP BY 1
        ORDER BY total_observations DESC
    """
    return _read_sql(query, params=params)


def get_traffic_overview_stats() -> Dict[str, Any]:
    """Calcule les statistiques globales directement sur la table PostgreSQL."""
    query = """
        SELECT
            COUNT(*)::bigint AS total_rows,
            COUNT(*) FILTER (WHERE data_source = 'batch')::bigint AS batch_rows,
            COUNT(*) FILTER (WHERE data_source = 'streaming')::bigint AS streaming_rows,
            COUNT(*) FILTER (WHERE predicted_traffic_volume IS NOT NULL)::bigint AS predicted_rows,
            COUNT(*) FILTER (WHERE congestion_alert = 'ALERTE_CONGESTION')::bigint AS alert_rows,
            ROUND(AVG(traffic_volume)::numeric, 2)::double precision AS avg_traffic_volume,
            MIN(date_time) AS min_date_time,
            MAX(date_time) AS max_date_time
        FROM traffic_observations
    """
    df = _read_sql(query)
    if df.empty:
        return {}
    row = df.iloc[0].to_dict()
    return {str(k): (None if pd.isna(v) else v) for k, v in row.items()}


def get_hourly_profile_from_db() -> pd.DataFrame:
    """Calcule le profil horaire moyen directement via une requête SQL PostgreSQL."""
    query = """
        SELECT
            EXTRACT(HOUR FROM date_time)::int AS hour,
            COUNT(*)::bigint AS nb_obs,
            ROUND(AVG(traffic_volume)::numeric, 2)::double precision AS avg_traffic,
            ROUND(AVG(predicted_traffic_volume)::numeric, 2)::double precision AS avg_predicted_traffic
        FROM traffic_observations
        GROUP BY 1
        ORDER BY 1
    """
    return _read_sql(query)


def get_model_evaluations(task_type: str) -> Optional[Dict[str, Any]]:
    """Récupère les métriques enregistrées pour une tâche ('regression' ou 'classification')."""
    query = """
        SELECT model_name, is_best, metrics_json, extra_json, evaluated_at
        FROM model_evaluations
        WHERE task_type = %(task_type)s
        ORDER BY id ASC
    """
    df = _read_sql(query, params={"task_type": task_type})
    if df.empty:
        return None

    metrics_by_model: Dict[str, Any] = {}
    best_model = None
    extra_json: Dict[str, Any] = {}
    for _, row in df.iterrows():
        m_name = str(row["model_name"])
        metrics_by_model[m_name] = _parse_json_value(row["metrics_json"])
        if bool(row["is_best"]):
            best_model = m_name
        if row["extra_json"]:
            extra_json = _parse_json_value(row["extra_json"])

    return {
        "best_model": best_model,
        "metrics_by_model": metrics_by_model,
        **extra_json,
    }


def get_analytics_artifact(artifact_key: str) -> Optional[Any]:
    """Récupère un artefact analytique stocké dans `analytics_artifacts`."""
    query = """
        SELECT payload
        FROM analytics_artifacts
        WHERE artifact_key = %(artifact_key)s
    """
    df = _read_sql(query, params={"artifact_key": artifact_key})
    if df.empty:
        return None
    return _parse_json_value(df.iloc[0]["payload"])


def get_predictions_for_date(target_date: dt.date) -> pd.DataFrame:
    """
    Récupère toutes les observations horaires et prédictions Spark ML
    d'une journée précise (`target_date`) depuis PostgreSQL.
    """
    query = """
        SELECT
            EXTRACT(HOUR FROM date_time)::int AS hour,
            date_time,
            holiday,
            ROUND(temp_celsius::numeric, 1)::double precision AS temp_celsius,
            ROUND(rain_1h::numeric, 2)::double precision AS rain_1h,
            ROUND(snow_1h::numeric, 2)::double precision AS snow_1h,
            clouds_all,
            weather_main,
            weather_description,
            traffic_volume,
            ROUND(predicted_traffic_volume::numeric, 0)::double precision AS predicted_traffic_volume,
            congestion_level,
            predicted_congestion_level,
            congestion_alert,
            data_source
        FROM traffic_observations
        WHERE DATE(date_time) = %(target_date)s
        ORDER BY date_time ASC
    """
    return _read_sql(query, params={"target_date": target_date})


def get_available_weather_conditions() -> List[str]:
    """Retourne la liste des conditions météo (`weather_main`) présentes dans PostgreSQL."""
    query = """
        SELECT DISTINCT weather_main
        FROM traffic_observations
        WHERE weather_main IS NOT NULL
        ORDER BY weather_main ASC
    """
    df = _read_sql(query)
    return [str(val) for val in df["weather_main"].tolist()]


def get_day_of_week_forecast(
    dow_iso: int,
    month: Optional[int] = None,
    weather_main: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Calcule à partir des données et prédictions Spark ML stockées dans PostgreSQL :
    - la météo typique (condition dominante, température min/moy/max, pluie, neige, nuages) ;
    - les prévisions horaires (0h–23h) de volume de trafic et de niveau de congestion.
    `dow_iso` suit la convention PostgreSQL ISODOW : 1=Lundi .. 7=Dimanche.
    """
    params: Dict[str, Any] = {"dow_iso": dow_iso}
    where_parts = ["EXTRACT(ISODOW FROM date_time)::int = %(dow_iso)s"]
    if month is not None:
        where_parts.append("EXTRACT(MONTH FROM date_time)::int = %(month)s")
        params["month"] = month
    if weather_main is not None:
        where_parts.append("weather_main = %(weather_main)s")
        params["weather_main"] = weather_main

    where_sql = " AND ".join(where_parts)

    hourly_query = f"""
        SELECT
            EXTRACT(HOUR FROM date_time)::int AS hour,
            COUNT(*)::bigint AS nb_obs,
            ROUND(AVG(traffic_volume)::numeric, 0)::double precision AS avg_real_volume,
            ROUND(AVG(predicted_traffic_volume)::numeric, 0)::double precision AS avg_predicted_volume,
            ROUND(AVG(temp_celsius)::numeric, 1)::double precision AS avg_temp_c,
            ROUND(AVG(clouds_all)::numeric, 0)::double precision AS avg_clouds,
            MODE() WITHIN GROUP (ORDER BY weather_main) AS dominant_weather,
            MODE() WITHIN GROUP (ORDER BY predicted_congestion_level) AS dominant_congestion,
            ROUND(
                (100.0 * COUNT(*) FILTER (WHERE predicted_congestion_level = 'Congestionne'))
                / NULLIF(COUNT(*), 0),
                1
            )::double precision AS congestion_rate_pct
        FROM traffic_observations
        WHERE {where_sql}
        GROUP BY 1
        ORDER BY 1
    """
    hourly_df = _read_sql(hourly_query, params=params)

    summary_query = f"""
        SELECT
            COUNT(*)::bigint AS total_hours,
            MODE() WITHIN GROUP (ORDER BY weather_main) AS dominant_weather,
            MODE() WITHIN GROUP (ORDER BY weather_description) AS dominant_weather_desc,
            ROUND(AVG(temp_celsius)::numeric, 1)::double precision AS avg_temp_c,
            ROUND(MIN(temp_celsius)::numeric, 1)::double precision AS min_temp_c,
            ROUND(MAX(temp_celsius)::numeric, 1)::double precision AS max_temp_c,
            ROUND(AVG(rain_1h)::numeric, 2)::double precision AS avg_rain_1h,
            ROUND(AVG(snow_1h)::numeric, 2)::double precision AS avg_snow_1h,
            ROUND(AVG(clouds_all)::numeric, 0)::double precision AS avg_clouds,
            ROUND(AVG(traffic_volume)::numeric, 0)::double precision AS avg_real_volume,
            ROUND(AVG(predicted_traffic_volume)::numeric, 0)::double precision AS avg_predicted_volume
        FROM traffic_observations
        WHERE {where_sql}
    """
    summary_df = _read_sql(summary_query, params=params)
    summary: Dict[str, Any] = {}
    if not summary_df.empty:
        summary = {
            str(k): (None if pd.isna(v) else v)
            for k, v in summary_df.iloc[0].to_dict().items()
        }
    return hourly_df, summary


def get_medallion_db_stats() -> List[Dict[str, Any]]:
    """Retourne les effectifs en temps réel des tables Gold dans PostgreSQL."""
    query = """
        SELECT 'traffic_observations' AS table_name,
               'Observations enrichies, prédictions volume & alertes congestion' AS role,
               COUNT(*)::bigint AS row_count,
               MAX(prediction_timestamp) AS last_updated
        FROM traffic_observations
        UNION ALL
        SELECT 'model_evaluations' AS table_name,
               'Métriques des modèles Spark ML (Régression & Classification)' AS role,
               COUNT(*)::bigint AS row_count,
               MAX(evaluated_at) AS last_updated
        FROM model_evaluations
        UNION ALL
        SELECT 'analytics_artifacts' AS table_name,
               'Résumés EDA, split chronologique et importances des variables' AS role,
               COUNT(*)::bigint AS row_count,
               MAX(updated_at) AS last_updated
        FROM analytics_artifacts
    """
    df = _read_sql(query)
    return [
        {str(k): v for k, v in row.items()}
        for row in df.to_dict(orient="records")
    ]