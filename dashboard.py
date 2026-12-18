"""
Interface Dashboard Streamlit pour le projet :
« Prédiction du trafic urbain et détection de la congestion en temps réel »

Toutes les données, statistiques, prédictions et évaluations sont interrogées
directement depuis PostgreSQL (aucune lecture directe du CSV par Streamlit).
"""

import datetime as dt
import subprocess
import sys
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from config.config import (
    BASE_DIR,
    CONGESTION_LABELS,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PORT,
)
from src.database import (
    get_analytics_artifact,
    get_available_weather_conditions,
    get_congestion_data,
    get_day_of_week_forecast,
    get_hourly_profile_from_db,
    get_latest_predictions,
    get_model_evaluations,
    get_predictions_for_date,
    get_traffic_data,
    get_traffic_overview_stats,
    initialize_database,
)

st.set_page_config(
    page_title="Trafic Urbain & Congestion — PySpark + PostgreSQL",
    page_icon="🚦",
    layout="wide",
)


def render_missing_notice(target_name: str) -> None:
    """Affiche un message clair lorsque les données PostgreSQL ne sont pas encore peuplées."""
    st.info(
        f"Aucune donnée disponible pour `{target_name}` dans PostgreSQL. "
        "Exécutez le pipeline PySpark (`python main.py` ou bouton dans la barre latérale) "
        "pour charger le dataset, entraîner les modèles et peupler la base."
    )


def build_confusion_df(conf_list: list) -> pd.DataFrame:
    """Transforme la liste de comptages de la matrice de confusion en tableau 3x3."""
    label_names = [CONGESTION_LABELS[0], CONGESTION_LABELS[1], CONGESTION_LABELS[2]]
    matrix = pd.DataFrame(0, index=label_names, columns=label_names)
    for item in conf_list:
        real_lbl = CONGESTION_LABELS.get(int(item["label"]), str(item["label"]))
        pred_lbl = CONGESTION_LABELS.get(
            int(item["prediction"]), str(item["prediction"])
        )
        matrix.loc[real_lbl, pred_lbl] = int(item["count"])
    matrix.index.name = "Réel \\ Prédit"
    return matrix


# ---------------------------------------------------------------------------
# Connexion et chargement depuis PostgreSQL
# ---------------------------------------------------------------------------
db_connected = True
db_error_msg = ""
try:
    initialize_database(max_retries=1)
    db_stats: Dict[str, Any] = get_traffic_overview_stats()
    eda_data: Optional[Dict[str, Any]] = get_analytics_artifact("eda_summary")
    split_data: Optional[Dict[str, Any]] = get_analytics_artifact("split_metadata")
    imp_data: Optional[Dict[str, Any]] = get_analytics_artifact("feature_importances")
    reg_data: Optional[Dict[str, Any]] = get_model_evaluations("regression")
    cls_data: Optional[Dict[str, Any]] = get_model_evaluations("classification")
    latest_preds_df: pd.DataFrame = get_latest_predictions(limit=250)
    congestion_agg_df: pd.DataFrame = get_congestion_data()
    hourly_db_df: pd.DataFrame = get_hourly_profile_from_db()
    streaming_df: pd.DataFrame = get_latest_predictions(
        limit=100, data_source="streaming"
    )
except Exception as exc:
    db_connected = False
    db_error_msg = str(exc)
    db_stats = {}
    eda_data = None
    split_data = None
    imp_data = None
    reg_data = None
    cls_data = None
    latest_preds_df = pd.DataFrame()
    congestion_agg_df = pd.DataFrame()
    hourly_db_df = pd.DataFrame()
    streaming_df = pd.DataFrame()

# ---------------------------------------------------------------------------
# Barre latérale : Contrôles & État PostgreSQL
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🚦 Trafic Urbain PySpark")
    st.caption("Architecture : CSV → PySpark → PostgreSQL → Streamlit")
    st.divider()

    st.subheader("Connexion PostgreSQL")
    st.write(f"**Hôte** : `{POSTGRES_HOST}:{POSTGRES_PORT}`")
    st.write(f"**Base** : `{POSTGRES_DB}`")
    if db_connected:
        st.success("Connecté à PostgreSQL")
        st.write(f"• Observations en base : **{int(db_stats.get('total_rows') or 0):,}**".replace(",", " "))
        st.write(f"• Batch : **{int(db_stats.get('batch_rows') or 0):,}**".replace(",", " "))
        st.write(f"• Streaming : **{int(db_stats.get('streaming_rows') or 0):,}**".replace(",", " "))
    else:
        st.error("Connexion PostgreSQL indisponible")
        st.caption(db_error_msg)

    st.divider()
    st.subheader("État des résultats en base")
    artifacts_status = {
        "Observations trafic": bool(db_stats.get("total_rows")),
        "Analyse exploratoire (EDA)": eda_data is not None,
        "Métadonnées split": split_data is not None,
        "Évaluation Régression": reg_data is not None,
        "Évaluation Congestion": cls_data is not None,
        "Importances variables": imp_data is not None,
    }
    for label, ready in artifacts_status.items():
        st.write(f"{'✅' if ready else '⏳'} {label}")

    st.divider()
    if st.button("🔄 Rafraîchir depuis PostgreSQL", use_container_width=True):
        st.rerun()

    if st.button("▶️ Exécuter le pipeline (`python main.py`)", use_container_width=True):
        with st.spinner("Exécution du pipeline PySpark → PostgreSQL en cours..."):
            proc = subprocess.run(
                [sys.executable, str(BASE_DIR / "main.py")],
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
            )
        if proc.returncode == 0:
            st.success("Pipeline exécuté et base PostgreSQL mise à jour !")
            st.rerun()
        else:
            st.error("Erreur lors de l'exécution de main.py :")
            st.code(proc.stderr[-2500:] if proc.stderr else proc.stdout[-2500:])

# ---------------------------------------------------------------------------
# En-tête principal
# ---------------------------------------------------------------------------
st.title("Prédiction du trafic urbain et détection de la congestion")
st.markdown(
    "Tableau de bord connecté à **PostgreSQL**, alimenté par **Apache Spark / PySpark**, "
    "**Spark ML** et **Spark Structured Streaming** — Dataset *Metro Interstate Traffic Volume (I-94, UCI 492)*."
)

if not db_connected:
    st.error(
        f"Impossible de se connecter à PostgreSQL (`{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}`). "
        f"Vérifiez que le service PostgreSQL est démarré.\n\nDétail : `{db_error_msg}`"
    )
    st.stop()

tab_overview, tab_day, tab_eda, tab_reg, tab_cls, tab_stream = st.tabs(
    [
        "📊 Vue d'ensemble",
        "📅 Prédiction par Jour",
        "🔍 Dataset & EDA",
        "📈 Prédiction du trafic (Régression)",
        "🚧 Détection de la congestion (Classification)",
        "⚡ Streaming Temps Réel",
    ]
)

# ===========================================================================
# TAB 1 : VUE D'ENSEMBLE (PostgreSQL)
# ===========================================================================
with tab_overview:
    st.subheader("Indicateurs clés issus de PostgreSQL")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        total_rows = int(db_stats.get("total_rows") or 0)
        if total_rows > 0:
            avg_vol = db_stats.get("avg_traffic_volume")
            st.metric(
                "Observations en base",
                f"{total_rows:,}".replace(",", " "),
                f"Volume moyen : {avg_vol} véh/h" if avg_vol is not None else None,
            )
        else:
            st.metric("Observations en base", "0")

    with col2:
        if split_data:
            st.metric(
                "Split chronologique (Train / Test)",
                f"{split_data['train_count']:,} / {split_data['test_count']:,}".replace(",", " "),
                f"{split_data['train_ratio']*100:.1f}% / {split_data['test_ratio']*100:.1f}%",
            )
        else:
            st.metric("Split chronologique", "En attente")

    with col3:
        if reg_data and reg_data.get("best_model"):
            best_reg = reg_data["best_model"]
            best_reg_m = reg_data["metrics_by_model"][best_reg]
            st.metric(
                "Meilleur modèle Régression",
                best_reg,
                f"RMSE = {best_reg_m['rmse']:.2f} | R² = {best_reg_m['r2']:.4f}",
            )
        else:
            st.metric("Meilleur modèle Régression", "En attente")

    with col4:
        if cls_data and cls_data.get("best_model"):
            best_cls = cls_data["best_model"]
            best_cls_m = cls_data["metrics_by_model"][best_cls]
            st.metric(
                "Meilleur modèle Congestion",
                best_cls,
                f"F1 = {best_cls_m['f1']:.4f} | Acc = {best_cls_m['accuracy']:.4f}",
            )
        else:
            st.metric("Meilleur modèle Congestion", "En attente")

    st.divider()
    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown("### Évolution horaire (requête SQL PostgreSQL)")
        if not hourly_db_df.empty:
            chart_h = hourly_db_df.set_index("hour")[
                ["avg_traffic", "avg_predicted_traffic"]
            ].rename(
                columns={
                    "avg_traffic": "Volume réel moyen",
                    "avg_predicted_traffic": "Volume prédit moyen",
                }
            )
            st.line_chart(chart_h)
        else:
            render_missing_notice("traffic_observations")

    with c_right:
        st.markdown("### Répartition des niveaux de congestion (PostgreSQL)")
        if not congestion_agg_df.empty:
            st.dataframe(congestion_agg_df, use_container_width=True, hide_index=True)
            st.bar_chart(
                congestion_agg_df.set_index("niveau")[["total_observations"]]
            )
        else:
            render_missing_notice("traffic_observations")

    st.markdown("### Dernières observations enregistrées dans PostgreSQL")
    recent_df = get_traffic_data(limit=25, ascending=False)
    if not recent_df.empty:
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        render_missing_notice("traffic_observations")

# ===========================================================================
# TAB 2 : DATASET & EDA
# ===========================================================================
with tab_eda:
    st.subheader("Exploration du dataset Metro Interstate Traffic Volume")
    if not eda_data:
        render_missing_notice("eda_summary")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Période début", eda_data["min_date_time"][:10])
        k2.metric("Période fin", eda_data["max_date_time"][:10])
        k3.metric("Timestamps distincts", f"{eda_data['distinct_timestamps']:,}".replace(",", " "))
        k4.metric("Anomalies temp <= 0 K", eda_data["zero_temp_count"])

        col_schema, col_miss = st.columns(2)
        with col_schema:
            st.markdown("#### Schéma & Types des variables")
            st.dataframe(pd.DataFrame(eda_data["columns"]), use_container_width=True, hide_index=True)
        with col_miss:
            st.markdown("#### Valeurs manquantes (NULL / NaN / vide)")
            miss_df = pd.DataFrame(
                [
                    {"Colonne": k, "Valeurs manquantes": v}
                    for k, v in eda_data["missing_values"].items()
                ]
            )
            st.dataframe(miss_df, use_container_width=True, hide_index=True)
            st.caption(
                f"Note : `holiday == 'None'` (jour normal) représente {eda_data['holiday_none_count']:,} lignes.".replace(",", " ")
            )

        if eda_data.get("descriptive_stats"):
            st.markdown("#### Statistiques descriptives")
            st.dataframe(
                pd.DataFrame(eda_data["descriptive_stats"]),
                use_container_width=True,
                hide_index=True,
            )

        st.markdown("#### Distribution de `traffic_volume` (Quantiles)")
        q_df = pd.DataFrame(
            [
                {"Quantile": k, "Volume (véh/h)": round(v, 2)}
                for k, v in eda_data["traffic_volume_quantiles"].items()
            ]
        )
        st.dataframe(q_df, use_container_width=True, hide_index=True)

        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            if eda_data.get("hourly_profile"):
                st.markdown("#### Trafic moyen par heure (0h–23h)")
                h_df = pd.DataFrame(eda_data["hourly_profile"]).set_index("hour")
                st.line_chart(h_df[["avg_traffic"]])

        with c_chart2:
            if eda_data.get("volume_histogram"):
                st.markdown("#### Distribution par tranches de 1000 véh/h")
                v_df = pd.DataFrame(eda_data["volume_histogram"]).set_index("volume_bin")
                st.bar_chart(v_df[["count"]])

        c_chart3, c_chart4 = st.columns(2)
        with c_chart3:
            if eda_data.get("day_of_week_profile"):
                st.markdown("#### Trafic moyen par jour de la semaine")
                day_map = {
                    1: "1-Dim",
                    2: "2-Lun",
                    3: "3-Mar",
                    4: "4-Mer",
                    5: "5-Jeu",
                    6: "6-Ven",
                    7: "7-Sam",
                }
                d_df = pd.DataFrame(eda_data["day_of_week_profile"])
                d_df["jour"] = d_df["day_of_week"].map(day_map)
                st.bar_chart(d_df.set_index("jour")[["avg_traffic"]])

        with c_chart4:
            if eda_data.get("weather_distribution"):
                st.markdown("#### Répartition des conditions météo (`weather_main`)")
                w_df = pd.DataFrame(eda_data["weather_distribution"]).set_index("weather_main")
                st.bar_chart(w_df[["count"]])

        st.markdown("#### Échantillon d'observations stockées dans PostgreSQL")
        sample_pg = get_traffic_data(limit=20, ascending=True)
        if not sample_pg.empty:
            st.dataframe(sample_pg, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 3 : PRÉDICTION DU TRAFIC (RÉGRESSION)
# ===========================================================================
with tab_reg:
    st.subheader("Résultats des modèles de régression Spark ML")
    if not reg_data:
        render_missing_notice("model_evaluations (regression)")
    else:
        st.success(
            f"Meilleur modèle retenu : **{reg_data['best_model']}** "
            f"({reg_data.get('selection_criterion', '')})"
        )

        reg_df = pd.DataFrame(
            [
                {
                    "Modèle": name,
                    "MAE": round(m["mae"], 2),
                    "RMSE": round(m["rmse"], 2),
                    "R²": round(m["r2"], 4),
                }
                for name, m in reg_data["metrics_by_model"].items()
            ]
        )
        st.dataframe(reg_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Comparaison des erreurs (MAE & RMSE)")
            st.bar_chart(reg_df.set_index("Modèle")[["MAE", "RMSE"]])
        with c2:
            st.markdown("#### Comparaison du coefficient R²")
            st.bar_chart(reg_df.set_index("Modèle")[["R²"]])

        if not latest_preds_df.empty:
            st.markdown("#### Valeurs réelles vs Valeurs prédites (depuis PostgreSQL)")
            ordered_preds = latest_preds_df.sort_values("date_time").reset_index(drop=True)
            max_pts = len(ordered_preds)
            if max_pts > 1:
                min_pts = 1 if max_pts < 24 else 24
                default_pts = min(120, max_pts)
                if min_pts >= max_pts:
                    min_pts = 1
                n_pts = st.slider(
                    "Nombre d'observations affichées :",
                    min_value=min_pts,
                    max_value=max_pts,
                    value=default_pts,
                )
            else:
                n_pts = max_pts
            subset = ordered_preds.iloc[-n_pts:].copy()
            subset["date_label"] = subset["date_time"].astype(str)
            plot_df = subset.set_index("date_label")[
                ["traffic_volume", "predicted_traffic_volume"]
            ].rename(
                columns={
                    "traffic_volume": "Volume réel",
                    "predicted_traffic_volume": "Volume prédit",
                }
            )
            st.line_chart(plot_df)
            st.dataframe(
                subset[
                    [
                        "date_time",
                        "weather_main",
                        "traffic_volume",
                        "predicted_traffic_volume",
                        "predicted_congestion_level",
                        "data_source",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

        if imp_data and imp_data.get("regression_top_features"):
            st.markdown(
                f"#### Variables les plus influentes ({imp_data.get('best_regression_model', 'Régression')})"
            )
            imp_reg_df = pd.DataFrame(
                imp_data["regression_top_features"], columns=["Variable", "Importance"]
            ).set_index("Variable")
            st.bar_chart(imp_reg_df)

# ===========================================================================
# TAB 4 : DÉTECTION DE LA CONGESTION (CLASSIFICATION)
# ===========================================================================
with tab_cls:
    st.subheader("Résultats des modèles de classification Spark ML")
    if not cls_data:
        render_missing_notice("model_evaluations (classification)")
    else:
        thresh = cls_data.get("thresholds", {})
        if thresh:
            st.info(
                f"**Règle calculée sur `train_df`** : "
                f"Fluide ≤ **{thresh['q_low']:.2f}** véh/h | "
                f"Modéré : **{thresh['q_low']:.2f}** – **{thresh['q_high']:.2f}** véh/h | "
                f"Congestionné > **{thresh['q_high']:.2f}** véh/h"
            )
        st.success(
            f"Meilleur modèle retenu : **{cls_data['best_model']}** "
            f"({cls_data.get('selection_criterion', '')})"
        )

        cls_df = pd.DataFrame(
            [
                {
                    "Modèle": name,
                    "Accuracy": round(m["accuracy"], 4),
                    "Precision pondérée": round(m["weighted_precision"], 4),
                    "Recall pondéré": round(m["weighted_recall"], 4),
                    "F1-score pondéré": round(m["f1"], 4),
                }
                for name, m in cls_data["metrics_by_model"].items()
            ]
        )
        st.dataframe(cls_df, use_container_width=True, hide_index=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Comparaison des performances")
            st.bar_chart(
                cls_df.set_index("Modèle")[
                    ["Accuracy", "Precision pondérée", "Recall pondéré", "F1-score pondéré"]
                ]
            )
        with c2:
            st.markdown("#### Matrice de confusion")
            model_names = list(cls_data["metrics_by_model"].keys())
            default_idx = (
                model_names.index(cls_data["best_model"])
                if cls_data["best_model"] in model_names
                else 0
            )
            selected_cls = st.selectbox(
                "Choisir le modèle à inspecter :",
                options=model_names,
                index=default_idx,
            )
            cm_list = cls_data["metrics_by_model"][selected_cls]["confusion_matrix"]
            st.dataframe(build_confusion_df(cm_list), use_container_width=True)

        if imp_data and imp_data.get("classification_top_features"):
            st.markdown(
                f"#### Variables les plus influentes ({imp_data.get('best_classification_model', 'Classification')})"
            )
            imp_cls_df = pd.DataFrame(
                imp_data["classification_top_features"], columns=["Variable", "Importance"]
            ).set_index("Variable")
            st.bar_chart(imp_cls_df)

# ===========================================================================
# TAB 5 : STREAMING TEMPS RÉEL (PostgreSQL)
# ===========================================================================
with tab_stream:
    st.subheader("Suivi du flux temps réel (Spark Structured Streaming → PostgreSQL)")
    st.markdown(
        "Les nouvelles observations simulées par `simulate_stream.py` sont traitées en continu "
        "par `src/streaming_pipeline.py`, prédites par Spark ML puis stockées dans PostgreSQL "
        "(`data_source = 'streaming'`)."
    )

    s1, s2, s3 = st.columns(3)
    s1.metric(
        "Observations streaming en base",
        int(db_stats.get("streaming_rows") or 0),
    )
    s2.metric(
        "Total prédictions en base",
        int(db_stats.get("predicted_rows") or 0),
    )
    s3.metric(
        "Alertes congestion détectées",
        int(db_stats.get("alert_rows") or 0),
    )

    if not streaming_df.empty:
        st.markdown("#### Dernières prédictions temps réel enregistrées dans PostgreSQL")
        st.dataframe(streaming_df, use_container_width=True, hide_index=True)

        ordered_s = streaming_df.sort_values("date_time").copy()
        ordered_s["date_label"] = ordered_s["date_time"].astype(str)
        st.markdown("#### Courbe temps réel : volume réel vs prédit")
        st.line_chart(
            ordered_s.set_index("date_label")[
                ["traffic_volume", "predicted_traffic_volume"]
            ]
        )
    else:
        st.info(
            "Aucune observation `streaming` enregistrée dans PostgreSQL pour le moment.\n\n"
            "Avec Docker Compose, lancez les services streaming (profil `streaming`) ou en local :\n"
            "- `python -m src.streaming_pipeline`\n"
            "- `python simulate_stream.py`"
        )

# ===========================================================================
# TAB 6 : PRÉDICTION & MÉTÉO PAR JOUR (PostgreSQL)
# ===========================================================================
with tab_day:
    st.subheader("Météo, volume de trafic et congestion selon le jour (PostgreSQL)")

    total_rows_day = int(db_stats.get("total_rows") or 0)
    if total_rows_day == 0:
        render_missing_notice("traffic_observations")
    else:
        day_mode = st.radio(
            "Choisissez le mode d'analyse :",
            options=[
                "📆 Jour précis du calendrier (données & prédictions Spark ML)",
                "🗓️ Profil par jour de la semaine (Lundi à Dimanche)",
            ],
            horizontal=True,
        )

        # -------------------------------------------------------------------
        # MODE 1 : JOUR PRÉCIS DU CALENDRIER
        # -------------------------------------------------------------------
        if day_mode.startswith("📆"):
            min_raw = db_stats.get("min_date_time")
            max_raw = db_stats.get("max_date_time")
            min_ts = (
                pd.Timestamp(str(min_raw)).date()
                if min_raw is not None
                else dt.date(2012, 10, 2)
            )
            max_ts = (
                pd.Timestamp(str(max_raw)).date()
                if max_raw is not None
                else dt.date(2018, 9, 30)
            )
            default_day = max_ts

            selected_date = st.date_input(
                "Sélectionnez une date :",
                value=default_day,
                min_value=min_ts,
                max_value=max_ts,
            )

            day_df = get_predictions_for_date(selected_date)
            if day_df.empty:
                st.warning(
                    f"Aucune observation enregistrée dans PostgreSQL pour le {selected_date}."
                )
            else:
                st.markdown(f"### Bilan du **{selected_date.strftime('%d/%m/%Y')}**")

                # Météo du jour
                dom_weather = str(day_df["weather_main"].mode().iloc[0])
                dom_desc = str(day_df["weather_description"].mode().iloc[0])
                avg_temp = float(day_df["temp_celsius"].mean())
                min_temp = float(day_df["temp_celsius"].min())
                max_temp = float(day_df["temp_celsius"].max())
                total_rain = float(day_df["rain_1h"].fillna(0).sum())
                total_snow = float(day_df["snow_1h"].fillna(0).sum())
                avg_clouds = float(day_df["clouds_all"].mean())
                holidays = [
                    str(h)
                    for h in day_df["holiday"].dropna().unique()
                    if str(h) != "None"
                ]
                holiday_label = ", ".join(holidays) if holidays else "Jour normal"

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Météo dominante", dom_weather, dom_desc)
                m2.metric(
                    "Température moyenne",
                    f"{avg_temp:.1f} °C",
                    f"Min {min_temp:.1f} °C / Max {max_temp:.1f} °C",
                )
                m3.metric(
                    "Précipitations / Neige",
                    f"{total_rain:.1f} mm pluie",
                    f"{total_snow:.1f} mm neige | Nuages {avg_clouds:.0f}%",
                )
                m4.metric("Calendrier", holiday_label, f"{len(day_df)} heures observées")

                # Trafic & Congestion du jour
                avg_real = float(day_df["traffic_volume"].mean())
                avg_pred = float(day_df["predicted_traffic_volume"].mean())
                peak_day_row = (
                    day_df.sort_values("predicted_traffic_volume", ascending=False)
                    .iloc[0]
                    .to_dict()
                )
                peak_hour = int(peak_day_row["hour"])
                peak_pred = float(peak_day_row["predicted_traffic_volume"])
                dom_cong = str(day_df["predicted_congestion_level"].mode().iloc[0])
                alert_hours = (day_df["congestion_alert"] == "ALERTE_CONGESTION").sum()

                t1, t2, t3, t4 = st.columns(4)
                t1.metric("Volume réel moyen", f"{avg_real:,.0f} véh/h".replace(",", " "))
                t2.metric("Volume prédit moyen", f"{avg_pred:,.0f} véh/h".replace(",", " "))
                t3.metric("Pic prédit", f"{peak_pred:,.0f} véh/h".replace(",", " "), f"à {peak_hour:02d}h00")
                t4.metric(
                    "Congestion dominante",
                    dom_cong,
                    f"{alert_hours} h en alerte congestion",
                )

                st.markdown("#### Évolution heure par heure : Volume réel vs Volume prédit")
                chart_day = day_df.set_index("hour")[
                    ["traffic_volume", "predicted_traffic_volume"]
                ].rename(
                    columns={
                        "traffic_volume": "Volume réel",
                        "predicted_traffic_volume": "Volume prédit (Spark ML)",
                    }
                )
                st.line_chart(chart_day)

                st.markdown("#### Détail horaire complet (Météo, Trafic, Congestion)")
                st.dataframe(
                    day_df[
                        [
                            "hour",
                            "weather_main",
                            "weather_description",
                            "temp_celsius",
                            "rain_1h",
                            "snow_1h",
                            "clouds_all",
                            "traffic_volume",
                            "predicted_traffic_volume",
                            "congestion_level",
                            "predicted_congestion_level",
                            "congestion_alert",
                        ]
                    ],
                    use_container_width=True,
                    hide_index=True,
                )

        # -------------------------------------------------------------------
        # MODE 2 : PRÉVISION PAR JOUR DE LA SEMAINE & SAISON / MÉTÉO
        # -------------------------------------------------------------------
        else:
            dow_options = {
                "Lundi": 1,
                "Mardi": 2,
                "Mercredi": 3,
                "Jeudi": 4,
                "Vendredi": 5,
                "Samedi": 6,
                "Dimanche": 7,
            }
            month_options: Dict[str, Optional[int]] = {
                "Tous les mois": None,
                "Janvier": 1,
                "Février": 2,
                "Mars": 3,
                "Avril": 4,
                "Mai": 5,
                "Juin": 6,
                "Juillet": 7,
                "Août": 8,
                "Septembre": 9,
                "Octobre": 10,
                "Novembre": 11,
                "Décembre": 12,
            }
            weather_list = get_available_weather_conditions()
            weather_choices = ["Toutes (météo typique observée)"] + weather_list

            f1, f2, f3 = st.columns(3)
            with f1:
                selected_day_name = st.selectbox("Jour de la semaine :", list(dow_options.keys()))
            with f2:
                selected_month_name = st.selectbox("Mois :", list(month_options.keys()))
            with f3:
                selected_weather = st.selectbox("Condition météo :", weather_choices)

            dow_val = dow_options[selected_day_name]
            month_val = month_options[selected_month_name]
            weather_val = (
                None
                if selected_weather == "Toutes (météo typique observée)"
                else selected_weather
            )

            hourly_forecast_df, day_summary = get_day_of_week_forecast(
                dow_iso=dow_val, month=month_val, weather_main=weather_val
            )

            if hourly_forecast_df.empty or not day_summary:
                st.warning(
                    "Aucune observation ne correspond à cette combinaison jour / mois / météo."
                )
            else:
                st.markdown(
                    f"### Profil attendu — **{selected_day_name}** "
                    f"({selected_month_name})"
                )

                w1, w2, w3, w4 = st.columns(4)
                w1.metric(
                    "Météo la plus fréquente",
                    str(day_summary.get("dominant_weather") or "-"),
                    str(day_summary.get("dominant_weather_desc") or ""),
                )
                w2.metric(
                    "Température moyenne",
                    f"{day_summary.get('avg_temp_c')} °C",
                    f"Min {day_summary.get('min_temp_c')} °C / Max {day_summary.get('max_temp_c')} °C",
                )
                w3.metric(
                    "Nuages & Précipitations moy.",
                    f"{day_summary.get('avg_clouds')} % nuages",
                    f"Pluie {day_summary.get('avg_rain_1h')} mm | Neige {day_summary.get('avg_snow_1h')} mm",
                )
                w4.metric(
                    "Volume prédit moyen",
                    f"{float(day_summary.get('avg_predicted_volume') or 0):,.0f} véh/h".replace(",", " "),
                    f"Base : {int(day_summary.get('total_hours') or 0):,} heures".replace(",", " "),
                )

                peak_dow_row = (
                    hourly_forecast_df.sort_values(
                        "avg_predicted_volume", ascending=False
                    )
                    .iloc[0]
                    .to_dict()
                )
                peak_h = int(peak_dow_row["hour"])
                peak_v = float(peak_dow_row["avg_predicted_volume"])
                peak_c = str(peak_dow_row["dominant_congestion"])
                st.info(
                    f"Créneau le plus chargé pour **{selected_day_name}** : **{peak_h:02d}h00** "
                    f"(volume moyen prédit : **{peak_v:,.0f} véh/h**, niveau dominant : **{peak_c}**).".replace(",", " ")
                )

                st.markdown("#### Courbe horaire attendue (0h–23h)")
                st.line_chart(
                    hourly_forecast_df.set_index("hour")[
                        ["avg_real_volume", "avg_predicted_volume"]
                    ].rename(
                        columns={
                            "avg_real_volume": "Volume réel moyen",
                            "avg_predicted_volume": "Volume prédit moyen (Spark ML)",
                        }
                    )
                )

                st.markdown("#### Prévisions heure par heure (Météo, Trafic et Risque de congestion)")
                st.dataframe(
                    hourly_forecast_df.rename(
                        columns={
                            "hour": "Heure",
                            "nb_obs": "Nb obs.",
                            "dominant_weather": "Météo dominante",
                            "avg_temp_c": "Temp moy (°C)",
                            "avg_clouds": "Nuages (%)",
                            "avg_real_volume": "Trafic réel moy.",
                            "avg_predicted_volume": "Trafic prédit moy.",
                            "dominant_congestion": "Congestion dominante",
                            "congestion_rate_pct": "% heures congestionnées",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
