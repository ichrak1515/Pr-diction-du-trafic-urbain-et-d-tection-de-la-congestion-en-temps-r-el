# Prédiction du trafic urbain et détection de la congestion en temps réel (PySpark)

Projet Data Engineering, Big Data et Machine Learning réalisé avec **Python**, **PySpark**, **Spark ML** et **Spark Structured Streaming** (partie optionnelle) sur le dataset **Metro Interstate Traffic Volume** (UCI Machine Learning Repository, ID `492`).

## Arborescence du projet

```text
.
├── config/
│   ├── __init__.py
│   └── config.py                  # Chemins, paramètres Spark, seuils et features
├── data/
│   ├── raw/                       # Dataset brut téléchargé automatiquement
│   ├── processed/                 # Splits chronologiques train/test en Parquet
│   ├── streaming_input/           # Dossier source surveillé par Structured Streaming
│   └── streaming_output/          # Sorties et checkpoints du streaming
├── models/
│   ├── regression/                # Modèles Spark ML de régression entraînés
│   └── classification/            # Modèles Spark ML de classification + seuils JSON
├── outputs/                       # Résumés EDA, métriques et importances (JSON)
├── src/
│   ├── __init__.py
│   ├── data_loader.py             # SparkSession, téléchargement UCI 492, chargement CSV
│   ├── exploration.py             # Partie 1 : Analyse Exploratoire des Données (EDA)
│   ├── preprocessing.py           # Partie 2 : Nettoyage, features, split temporel sans fuite
│   ├── traffic_prediction.py      # Partie 3 : Régression Spark ML (LR, RF, GBT)
│   ├── congestion_detection.py    # Partie 4 : Seuils de congestion & Classification Spark ML
│   ├── evaluation.py              # Métriques MAE/RMSE/R², Accuracy/Precision/Recall/F1, matrice
│   └── streaming_pipeline.py      # Partie 5 (optionnelle) : Spark Structured Streaming
├── main.py                        # Pipeline batch complet (Parties 1 à 4)
├── simulate_stream.py             # Simulateur de flux CSV temps réel (Partie 5)
├── requirements.txt
└── README.md
```

## Prérequis

- Python 3.9+
- Java JDK 11 ou 17 (`JAVA_HOME` configuré)
- Sur Windows : `winutils.exe` / `HADOOP_HOME` peut être nécessaire pour l'écriture Parquet/checkpoints Hadoop selon la version de Spark.
- Installation des dépendances Python :

```bash
pip install -r requirements.txt
```

## Exécution

### 1. Pipeline Batch complet (Parties 1 à 4)

```bash
python main.py
```

Le script télécharge automatiquement le dataset UCI ID `492` dans `data/raw/` si absent, exécute l'EDA, prépare les données avec découpage chronologique 80 % / 20 %, entraîne et compare les modèles Spark ML de régression et de classification, puis sauvegarde les résultats dans `outputs/` et les modèles dans `models/`.

### 2. Traitement temps réel (Partie 5 — OPTIONNELLE)

Ouvrir **deux terminaux** après avoir exécuté `python main.py` :

- **Terminal 1 (consommateur Structured Streaming)** :
```bash
python -m src.streaming_pipeline
```

- **Terminal 2 (simulateur de nouvelles observations)** :
```bash
python simulate_stream.py
```
