"""
Interface Dashboard Streamlit Pro pour le projet :
« Prédiction du trafic urbain et détection de la congestion en temps réel »

Toutes les données, statistiques, prédictions et évaluations sont interrogées
directement depuis PostgreSQL (aucune lecture directe du CSV par Streamlit).
"""

import datetime as dt
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import altair as alt
import pandas as pd
import pyarrow.parquet as pq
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
    get_medallion_db_stats,
    get_model_evaluations,
    get_predictions_for_date,
    get_traffic_data,
    get_traffic_overview_stats,
    initialize_database,
)

st.set_page_config(
    page_title="Urban Traffic Intelligence — PySpark & PostgreSQL",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Style CSS Professionnel (Dark Slate & Cyan/Emerald Accents)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 55%, #0F3443 100%);
        border: 1px solid rgba(56, 189, 248, 0.25);
        border-radius: 14px;
        padding: 1.4rem 1.8rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(0, 0, 0, 0.25);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        color: #F8FAFC;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .hero-subtitle {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.85rem;
    }
    .tech-badge {
        background: rgba(56, 189, 248, 0.14);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .winner-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(56, 189, 248, 0.10));
        border: 1px solid rgba(16, 185, 129, 0.4);
        border-radius: 12px;
        padding: 1rem 1.2rem;
        margin-bottom: 1rem;
    }
    .winner-label {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #34D399;
        font-weight: 700;
        margin-bottom: 0.2rem;
    }
    .winner-name {
        font-size: 1.3rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.2rem;
    }
    .winner-meta {
        font-size: 0.88rem;
        color: #CBD5E1;
    }
    .medallion-card {
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 0.8rem;
        min-height: 165px;
    }
    .bronze-card {
        background: linear-gradient(135deg, rgba(180, 83, 9, 0.22), rgba(120, 53, 15, 0.12));
        border: 1px solid rgba(217, 119, 6, 0.55);
    }
    .silver-card {
        background: linear-gradient(135deg, rgba(148, 163, 184, 0.20), rgba(71, 85, 105, 0.14));
        border: 1px solid rgba(148, 163, 184, 0.55);
    }
    .gold-card {
        background: linear-gradient(135deg, rgba(245, 158, 11, 0.22), rgba(217, 119, 6, 0.12));
        border: 1px solid rgba(251, 191, 36, 0.60);
    }
    .medallion-badge {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.25rem;
    }
    .medallion-title {
        font-size: 1.25rem;
        font-weight: 700;
        color: #F8FAFC;
        margin-bottom: 0.35rem;
    }
    .medallion-desc {
        font-size: 0.86rem;
        color: #CBD5E1;
        margin: 0;
    }
    [data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid #1E293B;
        border-radius: 12px;
        padding: 0.9rem 1rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.15);
    }
    [data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.82rem;
    }
    [data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-weight: 700;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background-color: #0F172A;
        padding: 0.35rem;
        border-radius: 10px;
        border: 1px solid #1E293B;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.45rem 0.9rem;
        font-weight: 600;
        color: #94A3B8;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E293B !important;
        color: #38BDF8 !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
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


def render_confusion_heatmap(conf_list: list, title: str) -> None:
    """Affiche une matrice de confusion interactive sous forme de heatmap Altair."""
    label_names = [CONGESTION_LABELS[0], CONGESTION_LABELS[1], CONGESTION_LABELS[2]]
    cm_df = build_confusion_df(conf_list)
    melted = cm_df.reset_index().melt(
        id_vars="Réel \\ Prédit",
        var_name="Prédit",
        value_name="Effectif",
    ).rename(columns={"Réel \\ Prédit": "Réel"})

    base = alt.Chart(melted).encode(
        x=alt.X("Prédit:N", sort=label_names, title="Classe prédite"),
        y=alt.Y("Réel:N", sort=label_names, title="Classe réelle"),
    )
    heatmap = base.mark_rect(cornerRadius=4).encode(
        color=alt.Color(
            "Effectif:Q",
            scale=alt.Scale(scheme="blues"),
            legend=None,
        ),
        tooltip=["Réel:N", "Prédit:N", "Effectif:Q"],
    )
    text = base.mark_text(fontSize=13, fontWeight="bold").encode(
        text="Effectif:Q",
        color=alt.condition(
            alt.datum.Effectif > melted["Effectif"].max() * 0.45,
            alt.value("#0B1120"),
            alt.value("#F8FAFC"),
        ),
    )
    chart = (heatmap + text).properties(title=title, height=270)
    st.altair_chart(chart, use_container_width=True)


def render_feature_importance_chart(
    features: List[Any], title: str, color_hex: str = "#38BDF8"
) -> None:
    """Affiche les variables les plus influentes en barres horizontales Altair."""
    df_imp = pd.DataFrame(features, columns=["Variable", "Importance"])
    chart = (
        alt.Chart(df_imp)
        .mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color=color_hex)
        .encode(
            x=alt.X("Importance:Q", title="Importance relative"),
            y=alt.Y("Variable:N", sort="-x", title=None),
            tooltip=["Variable:N", alt.Tooltip("Importance:Q", format=".4f")],
        )
        .properties(title=title, height=320)
    )
    st.altair_chart(chart, use_container_width=True)


def _format_size(num_bytes: int) -> str:
    """Formate une taille en octets de façon lisible."""
    if num_bytes < 1024:
        return f"{num_bytes} o"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} Ko"
    return f"{num_bytes / (1024 * 1024):.2f} Mo"


def inspect_layer_files(entries: List[Dict[str, str]]) -> Tuple[pd.DataFrame, int, int]:
    """
    Inspecte sur le disque les fichiers ou dossiers liés à une couche (Bronze / Silver / Gold).
    Retourne le DataFrame détaillé, le nombre d'éléments présents et la taille totale en octets.
    """
    rows: List[Dict[str, Any]] = []
    present_count = 0
    total_bytes = 0

    for item in entries:
        rel_path = item["path"]
        full_path = BASE_DIR / rel_path
        exists = full_path.exists()
        size_bytes = 0
        mtime_str = "-"

        if exists:
            present_count += 1
            if full_path.is_file():
                stat = full_path.stat()
                size_bytes = stat.st_size
                mtime_str = dt.datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M"
                )
            else:
                sub_files = [p for p in full_path.rglob("*") if p.is_file()]
                size_bytes = sum(p.stat().st_size for p in sub_files)
                if sub_files:
                    latest_mtime = max(p.stat().st_mtime for p in sub_files)
                    mtime_str = dt.datetime.fromtimestamp(latest_mtime).strftime(
                        "%Y-%m-%d %H:%M"
                    )
                else:
                    mtime_str = dt.datetime.fromtimestamp(
                        full_path.stat().st_mtime
                    ).strftime("%Y-%m-%d %H:%M")

        total_bytes += size_bytes
        rows.append(
            {
                "Fichier / Dossier": rel_path,
                "Catégorie": item["category"],
                "Rôle dans la couche": item["role"],
                "Statut": "✅ Présent" if exists else "⏳ Absent",
                "Taille": _format_size(size_bytes) if exists else "-",
                "Dernière maj": mtime_str,
            }
        )

    return pd.DataFrame(rows), present_count, total_bytes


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
    st.markdown("### 🚦 Urban Traffic ML")
    st.caption("Pipeline : CSV → PySpark → PostgreSQL → Streamlit")
    st.divider()

    st.subheader("Base de données PostgreSQL")
    st.write(f"**Hôte** : `{POSTGRES_HOST}:{POSTGRES_PORT}`")
    st.write(f"**Base** : `{POSTGRES_DB}`")
    if db_connected:
        st.success("Connecté à PostgreSQL")
        st.write(
            f"• Observations totales : **{int(db_stats.get('total_rows') or 0):,}**".replace(
                ",", " "
            )
        )
        st.write(
            f"• Historique Batch : **{int(db_stats.get('batch_rows') or 0):,}**".replace(
                ",", " "
            )
        )
        st.write(
            f"• Temps réel Streaming : **{int(db_stats.get('streaming_rows') or 0):,}**".replace(
                ",", " "
            )
        )
    else:
        st.error("Connexion PostgreSQL indisponible")
        st.caption(db_error_msg)

    st.divider()
    st.subheader("État des artefacts en base")
    artifacts_status = {
        "Observations trafic": bool(db_stats.get("total_rows")),
        "Analyse exploratoire (EDA)": eda_data is not None,
        "Découpage chronologique": split_data is not None,
        "Modèles Régression": reg_data is not None,
        "Modèles Congestion": cls_data is not None,
        "Importances variables": imp_data is not None,
    }
    for label, ready in artifacts_status.items():
        st.write(f"{'✅' if ready else '⏳'} {label}")

    st.divider()
    if st.button("🔄 Rafraîchir depuis PostgreSQL", use_container_width=True):
        st.rerun()

    if st.button("▶️ Relancer le pipeline (`main.py`)", use_container_width=True):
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
# En-tête Hero
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🚦 Prédiction du Trafic Urbain & Détection de la Congestion</div>
        <p class="hero-subtitle">
            Plateforme analytique Big Data & Machine Learning sur l'autoroute I-94 (Minneapolis–Saint Paul, UCI ID 492)
        </p>
        <div class="badge-row">
            <span class="tech-badge">Apache Spark / PySpark</span>
            <span class="tech-badge">Spark MLlib</span>
            <span class="tech-badge">Structured Streaming</span>
            <span class="tech-badge">PostgreSQL</span>
            <span class="tech-badge">Docker Compose</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not db_connected:
    st.error(
        f"Impossible de se connecter à PostgreSQL (`{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}`). "
        f"Vérifiez que le service PostgreSQL est démarré.\n\nDétail : `{db_error_msg}`"
    )
    st.stop()

(
    tab_overview,
    tab_medallion,
    tab_compare,
    tab_day,
    tab_eda,
    tab_reg,
    tab_cls,
    tab_stream,
) = st.tabs(
    [
        "📊 Vue d'ensemble",
        "🏛️ Bronze / Silver / Gold",
        "⚖️ Comparaison des Modèles",
        "📅 Prédiction par Jour",
        "🔍 Dataset & EDA",
        "📈 Détails Régression",
        "🚧 Détails Congestion",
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
                f"{split_data['train_count']:,} / {split_data['test_count']:,}".replace(
                    ",", " "
                ),
                f"{split_data['train_ratio'] * 100:.1f}% / {split_data['test_ratio'] * 100:.1f}%",
            )
        else:
            st.metric("Split chronologique", "En attente")

    with col3:
        if reg_data and reg_data.get("best_model"):
            best_reg = reg_data["best_model"]
            best_reg_m = reg_data["metrics_by_model"][best_reg]
            st.metric(
                "Champion Régression",
                best_reg,
                f"RMSE = {best_reg_m['rmse']:.2f} | R² = {best_reg_m['r2']:.4f}",
            )
        else:
            st.metric("Champion Régression", "En attente")

    with col4:
        if cls_data and cls_data.get("best_model"):
            best_cls = cls_data["best_model"]
            best_cls_m = cls_data["metrics_by_model"][best_cls]
            st.metric(
                "Champion Congestion",
                best_cls,
                f"F1 = {best_cls_m['f1']:.4f} | Acc = {best_cls_m['accuracy']:.4f}",
            )
        else:
            st.metric("Champion Congestion", "En attente")

    st.divider()
    c_left, c_right = st.columns([1.3, 1.0])
    with c_left:
        st.markdown("#### Profil horaire moyen : Volume réel vs Volume prédit (SQL)")
        if not hourly_db_df.empty:
            h_melt = hourly_db_df.melt(
                id_vars=["hour"],
                value_vars=["avg_traffic", "avg_predicted_traffic"],
                var_name="Série",
                value_name="Volume (véh/h)",
            )
            h_melt["Série"] = h_melt["Série"].map(
                {
                    "avg_traffic": "Volume réel moyen",
                    "avg_predicted_traffic": "Volume prédit moyen",
                }
            )
            chart_h = (
                alt.Chart(h_melt)
                .mark_line(point=True, strokeWidth=3)
                .encode(
                    x=alt.X("hour:O", title="Heure de la journée (0h–23h)"),
                    y=alt.Y("Volume (véh/h):Q", title="Volume moyen (véh/h)"),
                    color=alt.Color(
                        "Série:N",
                        scale=alt.Scale(range=["#38BDF8", "#34D399"]),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=["hour:O", "Série:N", alt.Tooltip("Volume (véh/h):Q", format=",.0f")],
                )
                .properties(height=320)
            )
            st.altair_chart(chart_h, use_container_width=True)
        else:
            render_missing_notice("traffic_observations")

    with c_right:
        st.markdown("#### Répartition des niveaux de congestion (SQL)")
        if not congestion_agg_df.empty:
            color_map = alt.Scale(
                domain=["Fluide", "Modere", "Congestionne"],
                range=["#10B981", "#F59E0B", "#EF4444"],
            )
            bar_c = (
                alt.Chart(congestion_agg_df)
                .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6)
                .encode(
                    x=alt.X("niveau:N", sort=["Fluide", "Modere", "Congestionne"], title="Niveau"),
                    y=alt.Y("total_observations:Q", title="Nombre d'heures"),
                    color=alt.Color("niveau:N", scale=color_map, legend=None),
                    tooltip=[
                        "niveau:N",
                        "total_observations:Q",
                        "avg_real_volume:Q",
                        "avg_predicted_volume:Q",
                    ],
                )
                .properties(height=210)
            )
            st.altair_chart(bar_c, use_container_width=True)
            st.dataframe(congestion_agg_df, use_container_width=True, hide_index=True)
        else:
            render_missing_notice("traffic_observations")

    st.markdown("#### Dernières observations enregistrées dans PostgreSQL")
    recent_df = get_traffic_data(limit=25, ascending=False)
    if not recent_df.empty:
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
    else:
        render_missing_notice("traffic_observations")

# ===========================================================================
# TAB 2 : COMPARAISON DES MODÈLES (DÉDIÉE)
# ===========================================================================
with tab_compare:
    st.subheader("Benchmark comparatif des modèles Spark ML")
    st.markdown(
        "Comparaison objective sur le **jeu de test chronologique futur (20 %)** "
        "afin d'identifier les meilleurs algorithmes pour la régression du trafic "
        "et la classification de la congestion."
    )

    if not reg_data or not cls_data:
        render_missing_notice("model_evaluations")
    else:
        # -------------------------------------------------------------------
        # Cartes Champions côte à côte
        # -------------------------------------------------------------------
        best_reg_name = str(reg_data["best_model"])
        best_reg_metrics = reg_data["metrics_by_model"][best_reg_name]
        best_cls_name = str(cls_data["best_model"])
        best_cls_metrics = cls_data["metrics_by_model"][best_cls_name]

        # Gains relatifs par rapport aux baselines linéaires
        lr_metrics = reg_data["metrics_by_model"].get("LinearRegression")
        rmse_gain_txt = ""
        if lr_metrics and lr_metrics.get("rmse"):
            rmse_gain = 100.0 * (lr_metrics["rmse"] - best_reg_metrics["rmse"]) / lr_metrics["rmse"]
            rmse_gain_txt = f" | -{rmse_gain:.1f}% d'erreur RMSE vs LinearRegression"

        logreg_metrics = cls_data["metrics_by_model"].get("LogisticRegression")
        f1_gain_txt = ""
        if logreg_metrics and logreg_metrics.get("f1"):
            f1_gain = 100.0 * (best_cls_metrics["f1"] - logreg_metrics["f1"])
            f1_gain_txt = f" | +{f1_gain:.2f} pts F1 vs LogisticRegression"

        w_left, w_right = st.columns(2)
        with w_left:
            st.markdown(
                f"""
                <div class="winner-card">
                    <div class="winner-label">🏆 Meilleur Modèle Régression (Volume)</div>
                    <div class="winner-name">{best_reg_name}</div>
                    <div class="winner-meta">
                        RMSE = <b>{best_reg_metrics['rmse']:.2f}</b> véh/h ·
                        MAE = <b>{best_reg_metrics['mae']:.2f}</b> ·
                        R² = <b>{best_reg_metrics['r2']:.4f}</b>{rmse_gain_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with w_right:
            st.markdown(
                f"""
                <div class="winner-card">
                    <div class="winner-label">🏆 Meilleur Modèle Classification (Congestion)</div>
                    <div class="winner-name">{best_cls_name}</div>
                    <div class="winner-meta">
                        F1-score = <b>{best_cls_metrics['f1']:.4f}</b> ·
                        Accuracy = <b>{best_cls_metrics['accuracy']:.4f}</b> ·
                        Precision = <b>{best_cls_metrics['weighted_precision']:.4f}</b>{f1_gain_txt}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.divider()

        # -------------------------------------------------------------------
        # SECTION 1 : COMPARAISON RÉGRESSION
        # -------------------------------------------------------------------
        st.markdown("### 1. Comparaison des modèles de Régression (Prédiction du volume)")
        reg_rows = []
        for name, m in reg_data["metrics_by_model"].items():
            gain_vs_lr = (
                round(100.0 * (lr_metrics["rmse"] - m["rmse"]) / lr_metrics["rmse"], 1)
                if lr_metrics and lr_metrics.get("rmse")
                else 0.0
            )
            reg_rows.append(
                {
                    "Modèle": name,
                    "Retenu": "🏆 Oui" if name == best_reg_name else "Non",
                    "MAE (véh/h)": round(m["mae"], 2),
                    "RMSE (véh/h)": round(m["rmse"], 2),
                    "R²": round(m["r2"], 4),
                    "Réduction RMSE vs Baseline (%)": gain_vs_lr,
                }
            )
        reg_comp_df = pd.DataFrame(reg_rows).sort_values("RMSE (véh/h)", ascending=True)
        st.dataframe(reg_comp_df, use_container_width=True, hide_index=True)

        rc1, rc2 = st.columns(2)
        with rc1:
            reg_err_melt = reg_comp_df.melt(
                id_vars=["Modèle"],
                value_vars=["MAE (véh/h)", "RMSE (véh/h)"],
                var_name="Métrique",
                value_name="Erreur",
            )
            err_chart = (
                alt.Chart(reg_err_melt)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Modèle:N", sort=reg_comp_df["Modèle"].tolist(), title=None),
                    xOffset="Métrique:N",
                    y=alt.Y("Erreur:Q", title="Erreur (véh/h — plus bas = meilleur)"),
                    color=alt.Color(
                        "Métrique:N",
                        scale=alt.Scale(range=["#38BDF8", "#F97316"]),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=["Modèle:N", "Métrique:N", alt.Tooltip("Erreur:Q", format=".2f")],
                )
                .properties(title="MAE & RMSE par modèle", height=300)
            )
            st.altair_chart(err_chart, use_container_width=True)

        with rc2:
            r2_chart = (
                alt.Chart(reg_comp_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Modèle:N", sort="-y", title=None),
                    y=alt.Y("R²:Q", scale=alt.Scale(domain=[0, 1]), title="Score R² (plus haut = meilleur)"),
                    color=alt.condition(
                        alt.datum.Modèle == best_reg_name,
                        alt.value("#10B981"),
                        alt.value("#475569"),
                    ),
                    tooltip=["Modèle:N", alt.Tooltip("R²:Q", format=".4f")],
                )
                .properties(title="Coefficient de détermination R²", height=300)
            )
            st.altair_chart(r2_chart, use_container_width=True)

        st.divider()

        # -------------------------------------------------------------------
        # SECTION 2 : COMPARAISON CLASSIFICATION
        # -------------------------------------------------------------------
        st.markdown("### 2. Comparaison des modèles de Classification (Détection de congestion)")
        cls_rows = []
        for name, m in cls_data["metrics_by_model"].items():
            gain_f1 = (
                round(100.0 * (m["f1"] - logreg_metrics["f1"]), 2)
                if logreg_metrics and logreg_metrics.get("f1") is not None
                else 0.0
            )
            cls_rows.append(
                {
                    "Modèle": name,
                    "Retenu": "🏆 Oui" if name == best_cls_name else "Non",
                    "Accuracy": round(m["accuracy"], 4),
                    "Precision": round(m["weighted_precision"], 4),
                    "Recall": round(m["weighted_recall"], 4),
                    "F1-score": round(m["f1"], 4),
                    "Gain F1 vs Baseline (pts)": gain_f1,
                }
            )
        cls_comp_df = pd.DataFrame(cls_rows).sort_values("F1-score", ascending=False)
        st.dataframe(cls_comp_df, use_container_width=True, hide_index=True)

        cc1, cc2 = st.columns([1.15, 1.0])
        with cc1:
            cls_melt = cls_comp_df.melt(
                id_vars=["Modèle"],
                value_vars=["Accuracy", "Precision", "Recall", "F1-score"],
                var_name="Métrique",
                value_name="Score",
            )
            cls_chart = (
                alt.Chart(cls_melt)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Modèle:N", sort=cls_comp_df["Modèle"].tolist(), title=None),
                    xOffset="Métrique:N",
                    y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score (0 à 1)"),
                    color=alt.Color(
                        "Métrique:N",
                        scale=alt.Scale(range=["#38BDF8", "#818CF8", "#F59E0B", "#10B981"]),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=["Modèle:N", "Métrique:N", alt.Tooltip("Score:Q", format=".4f")],
                )
                .properties(title="Scores multiclasses comparés", height=310)
            )
            st.altair_chart(cls_chart, use_container_width=True)

        with cc2:
            st.markdown("#### Matrices de confusion comparées")
            model_keys = list(cls_data["metrics_by_model"].keys())
            selected_models_cm = st.multiselect(
                "Sélectionnez jusqu'à 2 modèles à comparer :",
                options=model_keys,
                default=[m for m in [best_cls_name, "LogisticRegression"] if m in model_keys][:2],
                max_selections=2,
            )
            if selected_models_cm:
                cm_cols = st.columns(len(selected_models_cm))
                for idx, m_name in enumerate(selected_models_cm):
                    with cm_cols[idx]:
                        render_confusion_heatmap(
                            cls_data["metrics_by_model"][m_name]["confusion_matrix"],
                            title=m_name,
                        )

        st.divider()

        # -------------------------------------------------------------------
        # SECTION 3 : VARIABLES CLÉS & JUSTIFICATION TECHNIQUE
        # -------------------------------------------------------------------
        if imp_data:
            st.markdown("### 3. Facteurs explicatifs des deux modèles champions")
            i1, i2 = st.columns(2)
            with i1:
                if imp_data.get("regression_top_features"):
                    render_feature_importance_chart(
                        imp_data["regression_top_features"],
                        title=f"Top variables — {best_reg_name}",
                        color_hex="#38BDF8",
                    )
            with i2:
                if imp_data.get("classification_top_features"):
                    render_feature_importance_chart(
                        imp_data["classification_top_features"],
                        title=f"Top variables — {best_cls_name}",
                        color_hex="#34D399",
                    )

        st.info(
            "**Synthèse méthodologique :** Les modèles linéaires (`LinearRegression`, `LogisticRegression`) "
            "servent de références interprétables, mais peinent à capturer la courbe bimodale des heures de pointe "
            "(matin/soir en semaine vs week-end). Les modèles d'ensemble à base d'arbres (`GBTRegressor` et `RandomForestClassifier`) "
            "modélisent naturellement ces interactions non linéaires entre heure cyclique, jour de la semaine et météo."
        )

# ===========================================================================
# TAB 3 : PRÉDICTION & MÉTÉO PAR JOUR (PostgreSQL)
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

            selected_date = st.date_input(
                "Sélectionnez une date :",
                value=max_ts,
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

                day_melt = day_df.melt(
                    id_vars=["hour"],
                    value_vars=["traffic_volume", "predicted_traffic_volume"],
                    var_name="Série",
                    value_name="Volume (véh/h)",
                )
                day_melt["Série"] = day_melt["Série"].map(
                    {
                        "traffic_volume": "Volume réel",
                        "predicted_traffic_volume": "Volume prédit (Spark ML)",
                    }
                )
                day_chart = (
                    alt.Chart(day_melt)
                    .mark_line(point=True, strokeWidth=3)
                    .encode(
                        x=alt.X("hour:O", title="Heure"),
                        y=alt.Y("Volume (véh/h):Q", title="Volume (véh/h)"),
                        color=alt.Color(
                            "Série:N",
                            scale=alt.Scale(range=["#38BDF8", "#34D399"]),
                            legend=alt.Legend(orient="top"),
                        ),
                        tooltip=["hour:O", "Série:N", alt.Tooltip("Volume (véh/h):Q", format=",.0f")],
                    )
                    .properties(title="Évolution heure par heure : Réel vs Prédit", height=320)
                )
                st.altair_chart(day_chart, use_container_width=True)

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
                st.markdown(f"### Profil attendu — **{selected_day_name}** ({selected_month_name})")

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
                    hourly_forecast_df.sort_values("avg_predicted_volume", ascending=False)
                    .iloc[0]
                    .to_dict()
                )
                peak_h = int(peak_dow_row["hour"])
                peak_v = float(peak_dow_row["avg_predicted_volume"])
                peak_c = str(peak_dow_row["dominant_congestion"])
                st.info(
                    f"Créneau le plus chargé pour **{selected_day_name}** : **{peak_h:02d}h00** "
                    f"(volume moyen prédit : **{peak_v:,.0f} véh/h**, niveau dominant : **{peak_c}**).".replace(
                        ",", " "
                    )
                )

                dow_melt = hourly_forecast_df.melt(
                    id_vars=["hour"],
                    value_vars=["avg_real_volume", "avg_predicted_volume"],
                    var_name="Série",
                    value_name="Volume (véh/h)",
                )
                dow_melt["Série"] = dow_melt["Série"].map(
                    {
                        "avg_real_volume": "Volume réel moyen",
                        "avg_predicted_volume": "Volume prédit moyen (Spark ML)",
                    }
                )
                dow_chart = (
                    alt.Chart(dow_melt)
                    .mark_line(point=True, strokeWidth=3)
                    .encode(
                        x=alt.X("hour:O", title="Heure (0h–23h)"),
                        y=alt.Y("Volume (véh/h):Q", title="Volume moyen (véh/h)"),
                        color=alt.Color(
                            "Série:N",
                            scale=alt.Scale(range=["#38BDF8", "#34D399"]),
                            legend=alt.Legend(orient="top"),
                        ),
                        tooltip=["hour:O", "Série:N", alt.Tooltip("Volume (véh/h):Q", format=",.0f")],
                    )
                    .properties(title="Courbe horaire attendue (0h–23h)", height=320)
                )
                st.altair_chart(dow_chart, use_container_width=True)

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

# ===========================================================================
# TAB 4 : DATASET & EDA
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
                h_df = pd.DataFrame(eda_data["hourly_profile"])
                c_h = (
                    alt.Chart(h_df)
                    .mark_area(
                        line={"color": "#38BDF8"},
                        color=alt.Gradient(
                            gradient="linear",
                            stops=[
                                alt.GradientStop(color="rgba(56, 189, 248, 0.45)", offset=0),
                                alt.GradientStop(color="rgba(56, 189, 248, 0.02)", offset=1),
                            ],
                            x1=1,
                            x2=1,
                            y1=0,
                            y2=1,
                        ),
                    )
                    .encode(
                        x=alt.X("hour:O", title="Heure (0h–23h)"),
                        y=alt.Y("avg_traffic:Q", title="Volume moyen"),
                        tooltip=["hour:O", "avg_traffic:Q", "std_traffic:Q"],
                    )
                    .properties(title="Trafic moyen par heure", height=280)
                )
                st.altair_chart(c_h, use_container_width=True)

        with c_chart2:
            if eda_data.get("volume_histogram"):
                v_df = pd.DataFrame(eda_data["volume_histogram"])
                c_v = (
                    alt.Chart(v_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#818CF8")
                    .encode(
                        x=alt.X("volume_bin:O", title="Tranche (véh/h)"),
                        y=alt.Y("count:Q", title="Nombre d'observations"),
                        tooltip=["volume_bin:O", "count:Q"],
                    )
                    .properties(title="Distribution par tranches de 1000 véh/h", height=280)
                )
                st.altair_chart(c_v, use_container_width=True)

        c_chart3, c_chart4 = st.columns(2)
        with c_chart3:
            if eda_data.get("day_of_week_profile"):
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
                c_d = (
                    alt.Chart(d_df)
                    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#34D399")
                    .encode(
                        x=alt.X("jour:N", sort=list(day_map.values()), title="Jour"),
                        y=alt.Y("avg_traffic:Q", title="Volume moyen"),
                        tooltip=["jour:N", "avg_traffic:Q", "nb_obs:Q"],
                    )
                    .properties(title="Trafic moyen par jour de la semaine", height=280)
                )
                st.altair_chart(c_d, use_container_width=True)

        with c_chart4:
            if eda_data.get("weather_distribution"):
                w_df = pd.DataFrame(eda_data["weather_distribution"])
                c_w = (
                    alt.Chart(w_df)
                    .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color="#F59E0B")
                    .encode(
                        x=alt.X("count:Q", title="Observations"),
                        y=alt.Y("weather_main:N", sort="-x", title=None),
                        tooltip=["weather_main:N", "count:Q"],
                    )
                    .properties(title="Répartition des conditions météo", height=280)
                )
                st.altair_chart(c_w, use_container_width=True)

        st.markdown("#### Échantillon d'observations stockées dans PostgreSQL")
        sample_pg = get_traffic_data(limit=20, ascending=True)
        if not sample_pg.empty:
            st.dataframe(sample_pg, use_container_width=True, hide_index=True)

# ===========================================================================
# TAB 5 : DÉTAILS RÉGRESSION
# ===========================================================================
with tab_reg:
    st.subheader("Prédiction du volume de trafic (Régression Spark ML)")
    if not reg_data:
        render_missing_notice("model_evaluations (regression)")
    else:
        st.success(
            f"Meilleur modèle retenu : **{reg_data['best_model']}** "
            f"({reg_data.get('selection_criterion', '')})"
        )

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

            pred_melt = subset.melt(
                id_vars=["date_label"],
                value_vars=["traffic_volume", "predicted_traffic_volume"],
                var_name="Série",
                value_name="Volume",
            )
            pred_melt["Série"] = pred_melt["Série"].map(
                {"traffic_volume": "Volume réel", "predicted_traffic_volume": "Volume prédit"}
            )
            pred_chart = (
                alt.Chart(pred_melt)
                .mark_line(strokeWidth=2.5)
                .encode(
                    x=alt.X("date_label:N", title="Horodatage", axis=alt.Axis(labels=False)),
                    y=alt.Y("Volume:Q", title="Volume (véh/h)"),
                    color=alt.Color(
                        "Série:N",
                        scale=alt.Scale(range=["#38BDF8", "#34D399"]),
                        legend=alt.Legend(orient="top"),
                    ),
                    tooltip=["date_label:N", "Série:N", "Volume:Q"],
                )
                .properties(height=320)
            )
            st.altair_chart(pred_chart, use_container_width=True)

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
            render_feature_importance_chart(
                imp_data["regression_top_features"],
                title=f"Variables les plus influentes ({imp_data.get('best_regression_model', 'Régression')})",
                color_hex="#38BDF8",
            )

# ===========================================================================
# TAB 6 : DÉTAILS CONGESTION
# ===========================================================================
with tab_cls:
    st.subheader("Détection et catégorisation de la congestion (Classification Spark ML)")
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

        model_names = list(cls_data["metrics_by_model"].keys())
        default_idx = (
            model_names.index(cls_data["best_model"])
            if cls_data["best_model"] in model_names
            else 0
        )
        selected_cls = st.selectbox(
            "Inspecter la matrice de confusion du modèle :",
            options=model_names,
            index=default_idx,
        )
        cm_list = cls_data["metrics_by_model"][selected_cls]["confusion_matrix"]
        c_hm, c_tbl = st.columns([1.1, 1.0])
        with c_hm:
            render_confusion_heatmap(cm_list, title=f"Matrice de confusion — {selected_cls}")
        with c_tbl:
            st.markdown("#### Comptages exacts")
            st.dataframe(build_confusion_df(cm_list), use_container_width=True)

        if imp_data and imp_data.get("classification_top_features"):
            render_feature_importance_chart(
                imp_data["classification_top_features"],
                title=f"Variables les plus influentes ({imp_data.get('best_classification_model', 'Classification')})",
                color_hex="#34D399",
            )

# ===========================================================================
# TAB 7 : STREAMING TEMPS RÉEL (PostgreSQL)
# ===========================================================================
with tab_stream:
    st.subheader("Suivi du flux temps réel (Spark Structured Streaming → PostgreSQL)")
    st.markdown(
        "Les nouvelles observations simulées par `simulate_stream.py` sont traitées en continu "
        "par `src/streaming_pipeline.py`, prédites par Spark ML puis stockées dans PostgreSQL "
        "(`data_source = 'streaming'`)."
    )

    s1, s2, s3 = st.columns(3)
    s1.metric("Observations streaming en base", int(db_stats.get("streaming_rows") or 0))
    s2.metric("Total prédictions en base", int(db_stats.get("predicted_rows") or 0))
    s3.metric("Alertes congestion détectées", int(db_stats.get("alert_rows") or 0))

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
            "Avec Docker Compose, lancez les services streaming (`docker compose --profile streaming up`) ou en local :\n"
            "- `python -m src.streaming_pipeline`\n"
            "- `python simulate_stream.py`"
        )

# ===========================================================================
# TAB 8 : ARCHITECTURE MÉDAILLON (BRONZE / SILVER / GOLD)
# ===========================================================================
with tab_medallion:
    st.subheader("Architecture Médaillon : Couches Bronze, Silver et Gold")
    st.markdown(
        "Vue structurée des trois couches Big Data du projet et de **tous les fichiers, "
        "artefacts Parquet/JSON et tables PostgreSQL** rattachés à chaque niveau."
    )

    bronze_entries = [
        {
            "path": "Metro_Interstate_Traffic_Volume.csv",
            "category": "Donnée brute",
            "role": "Dataset source UCI ID 492 (48 204 observations horaires brutes)",
        },
        {
            "path": "src/data_loader.py",
            "category": "Script Ingestion",
            "role": "Création SparkSession, schéma StructType strict et lecture CSV brute",
        },
        {
            "path": "simulate_stream.py",
            "category": "Script Streaming",
            "role": "Générateur de micro-lots CSV bruts pour simuler l'arrivée en continu",
        },
        {
            "path": "data/streaming_input",
            "category": "Dossier brut flux",
            "role": "Zone d'atterrissage des fichiers CSV bruts entrants (Structured Streaming)",
        },
        {
            "path": "data/raw",
            "category": "Dossier brut repli",
            "role": "Stockage local de repli si téléchargement UCI automatique",
        },
    ]

    silver_entries = [
        {
            "path": "src/preprocessing.py",
            "category": "Script Transformation",
            "role": "Nettoyage (temp <= 0 K), déduplication date_time, variables cycliques sin/cos, split 80/20",
        },
        {
            "path": "src/exploration.py",
            "category": "Script Qualité & EDA",
            "role": "Contrôles de complétude, anomalies capteurs, statistiques et distributions",
        },
        {
            "path": "data/processed/train.parquet",
            "category": "Dataset Silver (Parquet)",
            "role": "Jeu d'entraînement nettoyé & enrichi (80 % passé, sans fuite temporelle)",
        },
        {
            "path": "data/processed/test.parquet",
            "category": "Dataset Silver (Parquet)",
            "role": "Jeu de test nettoyé & enrichi (20 % futur, évaluation chronologique)",
        },
        {
            "path": "data/processed/test_stream_source_csv/part-00000.csv",
            "category": "Source future préparée",
            "role": "Observations futures chronologiques dédiées à la simulation streaming",
        },
    ]

    gold_entries = [
        {
            "path": "src/traffic_prediction.py",
            "category": "Script ML Régression",
            "role": "Entraînement et prédiction du volume (LinearRegression, RandomForest, GBTRegressor)",
        },
        {
            "path": "src/congestion_detection.py",
            "category": "Script ML Classification",
            "role": "Seuils q33/q66 et détection de congestion (Logistic, DecisionTree, RandomForest)",
        },
        {
            "path": "src/evaluation.py",
            "category": "Script Évaluation",
            "role": "Calcul MAE, RMSE, R², Accuracy, Precision, Recall, F1 et matrices de confusion",
        },
        {
            "path": "src/streaming_pipeline.py",
            "category": "Script Temps Réel",
            "role": "Inférence Spark Structured Streaming + écriture directe vers PostgreSQL",
        },
        {
            "path": "src/database.py",
            "category": "Couche Persistance",
            "role": "Connecteur PostgreSQL (UPSERT, métriques ML, requêtes SQL BI)",
        },
        {
            "path": "sql/init.sql",
            "category": "Schéma SQL",
            "role": "DDL automatique des tables Gold (traffic_observations, model_evaluations, analytics_artifacts)",
        },
        {
            "path": "outputs/eda_summary.json",
            "category": "Artefact Gold (JSON)",
            "role": "Résumé EDA, quantiles et profils horaires agrégés",
        },
        {
            "path": "outputs/regression_evaluation.json",
            "category": "Artefact Gold (JSON)",
            "role": "Scores comparatifs des modèles de régression",
        },
        {
            "path": "outputs/classification_evaluation.json",
            "category": "Artefact Gold (JSON)",
            "role": "Scores comparatifs, seuils de congestion et matrices de confusion",
        },
        {
            "path": "outputs/feature_importances.json",
            "category": "Artefact Gold (JSON)",
            "role": "Variables les plus influentes (Régression & Classification)",
        },
        {
            "path": "outputs/split_metadata.json",
            "category": "Artefact Gold (JSON)",
            "role": "Volumétrie exacte du découpage chronologique Train / Test",
        },
        {
            "path": "models/classification/congestion_thresholds.json",
            "category": "Paramètre Gold (JSON)",
            "role": "Seuils empiriques q33 / q66 appris sur train_df",
        },
        {
            "path": "dashboard.py",
            "category": "Restitution BI",
            "role": "Interface Streamlit connectée aux tables Gold PostgreSQL",
        },
    ]

    bronze_df, bronze_ok, bronze_bytes = inspect_layer_files(bronze_entries)
    silver_df, silver_ok, silver_bytes = inspect_layer_files(silver_entries)
    gold_df, gold_ok, gold_bytes = inspect_layer_files(gold_entries)

    # Cartes visuelles des 3 couches
    c_b, c_s, c_g = st.columns(3)
    with c_b:
        st.markdown(
            f"""
            <div class="medallion-card bronze-card">
                <div class="medallion-badge" style="color:#FBBF24;">🥉 Couche 1 — BRONZE</div>
                <div class="medallion-title">Données Brutes (Raw)</div>
                <p class="medallion-desc">
                    Ingestion fidèle du dataset CSV UCI 492 et des flux entrants sans altération.<br><br>
                    <b>{bronze_ok}/{len(bronze_entries)}</b> éléments présents · <b>{_format_size(bronze_bytes)}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_s:
        st.markdown(
            f"""
            <div class="medallion-card silver-card">
                <div class="medallion-badge" style="color:#CBD5E1;">🥈 Couche 2 — SILVER</div>
                <div class="medallion-title">Nettoyée & Enrichie</div>
                <p class="medallion-desc">
                    Déduplication horaire, correction capteurs, features calendaires/cycliques et split 80/20.<br><br>
                    <b>{silver_ok}/{len(silver_entries)}</b> éléments présents · <b>{_format_size(silver_bytes)}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_g:
        st.markdown(
            f"""
            <div class="medallion-card gold-card">
                <div class="medallion-badge" style="color:#FDE047;">🥇 Couche 3 — GOLD</div>
                <div class="medallion-title">Prédictions, KPI & PostgreSQL</div>
                <p class="medallion-desc">
                    Volumes prédits, alertes congestion, évaluations Spark ML et tables prêtes pour la BI.<br><br>
                    <b>{gold_ok}/{len(gold_entries)}</b> éléments présents · <b>{_format_size(gold_bytes)}</b>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # Affichage détaillé des fichiers liés à chaque couche
    st.markdown("### 📂 Fichiers et composants liés par couche")
    selected_layer = st.radio(
        "Inspecter en détail la couche :",
        options=[
            "🥉 Couche Bronze (Données brutes)",
            "🥈 Couche Silver (Données préparées & Parquet)",
            "🥇 Couche Gold (Modèles, PostgreSQL & Analytics)",
            "📋 Tout afficher (Bronze + Silver + Gold)",
        ],
        horizontal=True,
    )

    if selected_layer.startswith("🥉") or selected_layer.startswith("📋"):
        st.markdown("#### 🥉 Couche Bronze — Fichiers liés")
        st.dataframe(bronze_df, use_container_width=True, hide_index=True)
        if eda_data and eda_data.get("sample_rows"):
            with st.expander("Aperçu des données brutes Bronze (schéma & 10 premières lignes via EDA)"):
                st.dataframe(
                    pd.DataFrame(eda_data["sample_rows"]).head(10),
                    use_container_width=True,
                    hide_index=True,
                )

    if selected_layer.startswith("🥈") or selected_layer.startswith("📋"):
        st.markdown("#### 🥈 Couche Silver — Fichiers liés")
        st.dataframe(silver_df, use_container_width=True, hide_index=True)
        train_pq = BASE_DIR / "data" / "processed" / "train.parquet"
        test_pq = BASE_DIR / "data" / "processed" / "test.parquet"
        if train_pq.is_file() and test_pq.is_file():
            with st.expander("Métadonnées des fichiers Parquet Silver (colonnes & volumétrie)"):
                train_meta = pq.read_metadata(train_pq)
                test_meta = pq.read_metadata(test_pq)
                silver_schema = pq.read_schema(train_pq)
                s1_col, s2_col = st.columns(2)
                s1_col.metric("Lignes train.parquet", f"{train_meta.num_rows:,}".replace(",", " "))
                s2_col.metric("Lignes test.parquet", f"{test_meta.num_rows:,}".replace(",", " "))
                st.dataframe(
                    pd.DataFrame(
                        [
                            {"Colonne Silver": field.name, "Type Arrow": str(field.type)}
                            for field in silver_schema
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    if selected_layer.startswith("🥇") or selected_layer.startswith("📋"):
        st.markdown("#### 🥇 Couche Gold — Fichiers liés & Tables PostgreSQL")
        st.dataframe(gold_df, use_container_width=True, hide_index=True)

        st.markdown("##### 🗄️ Tables Gold actives dans PostgreSQL")
        pg_tables_df = pd.DataFrame(get_medallion_db_stats())
        st.dataframe(pg_tables_df, use_container_width=True, hide_index=True)

        with st.expander("Aperçu des enregistrements Gold dans PostgreSQL (`traffic_observations`)"):
            st.dataframe(get_traffic_data(limit=15, ascending=False), use_container_width=True, hide_index=True)
