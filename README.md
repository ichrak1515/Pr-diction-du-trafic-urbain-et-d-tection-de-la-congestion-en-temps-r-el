# Prédiction du trafic urbain et détection de la congestion en temps réel

Projet Data Engineering, Big Data et Machine Learning réalisé avec **Python**, **Apache Spark (PySpark / Spark ML / Structured Streaming)**, **PostgreSQL**, **Streamlit** et **Docker**.

---

## 1. Présentation du projet

La gestion du trafic urbain nécessite d’analyser l’historique de circulation tout en restant capable d’anticiper les situations critiques lors de l’arrivée continue de nouvelles observations.  
Ce projet implémente une chaîne complète sur le dataset **Metro Interstate Traffic Volume** (UCI ID `492`) :
- analyse exploratoire des données (EDA) ;
- préparation sans fuite temporelle (variables calendaires, cycliques, météo, split chronologique) ;
- prédiction du volume de trafic (régression Spark ML) ;
- détection et catégorisation des niveaux de congestion (classification Spark ML) ;
- stockage centralisé des observations, prédictions et évaluations dans **PostgreSQL** ;
- tableau de bord interactif **Streamlit** connecté à PostgreSQL ;
- traitement continu optionnel avec **Apache Spark Structured Streaming**.

---

## 2. Architecture

### Pipeline Batch (Historique & Modélisation)

```text
                    ┌───────────────────────────────────┐
                    │  Metro_Interstate_Traffic_Volume  │
                    │               (.csv)              │
                    └─────────────────┬─────────────────┘
                                      ↓
                    ┌───────────────────────────────────┐
                    │        PySpark + Spark ML         │
                    │  EDA, preprocessing, régression,  │
                    │      détection de congestion      │
                    └─────────────────┬─────────────────┘
                                      ↓
                    ┌───────────────────────────────────┐
                    │            PostgreSQL             │
                    │    traffic_observations,          │
                    │    model_evaluations,             │
                    │    analytics_artifacts            │
                    └─────────────────┬─────────────────┘
                                      ↓
                    ┌───────────────────────────────────┐
                    │        Streamlit Dashboard        │
                    │   (requêtes SQL vers PostgreSQL)  │
                    └───────────────────────────────────┘
```

### Pipeline Temps Réel (Optionnel — Structured Streaming)

```text
                    ┌───────────────────────────────────┐
                    │         simulate_stream.py        │
                    │     (micro-lots CSV simulés)      │
                    └─────────────────┬─────────────────┘
                                      ↓
                    ┌───────────────────────────────────┐
                    │   Spark Structured Streaming      │
                    │  (preprocessing + modèles ML)     │
                    └─────────────────┬─────────────────┘
                                      ↓
                    ┌───────────────────────────────────┐
                    │            PostgreSQL             │
                    │  (data_source = 'streaming')      │
                    └─────────────────┬─────────────────┘
                                      ↓
                    ┌───────────────────────────────────┐
                    │        Streamlit Dashboard        │
                    └───────────────────────────────────┘
```

### Choix de PostgreSQL
PostgreSQL est retenu comme base relationnelle centrale car il est robuste, standard en Data Engineering, parfaitement adapté aux séries temporelles horodatées avec indexation sur `date_time`, supporte nativement le type `JSONB` pour les métriques/artefacts ML et s’intègre facilement avec Docker Compose (`postgres:16-alpine` + volume persistant `postgres_data`).

---

## 3. Technologies

- **Langage** : Python 3.11
- **Traitement Big Data & ML** : Apache Spark (`pyspark`, `Spark ML`, `Structured Streaming`)
- **Base de données** : PostgreSQL 16 (`psycopg2-binary`, `SQLAlchemy`)
- **Visualisation** : Streamlit, pandas
- **Conteneurisation** : Docker & Docker Compose

---

## 4. Dataset

- **Nom** : *Metro Interstate Traffic Volume* (UCI Machine Learning Repository — ID `492`)
- **Fichier local** : `bronze/Metro_Interstate_Traffic_Volume.csv` (48 204 observations horaires entre octobre 2012 et septembre 2018 sur l’autoroute I-94, Minneapolis–Saint Paul)
- **Colonnes** : `holiday`, `temp`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `weather_description`, `date_time`, `traffic_volume`

---

## 5. Structure des fichiers (Architecture Médaillon Bronze / Silver / Gold)

```text
big data/
├── bronze/                                  # 🥉 Couche Bronze : données brutes & ingestion
│   ├── __init__.py
│   ├── data_loader.py                       # SparkSession, schéma StructType, lecture CSV / PostgreSQL
│   ├── simulate_stream.py                   # Simulateur d'arrivée continue de micro-lots CSV
│   ├── Metro_Interstate_Traffic_Volume.csv  # Dataset source brut (UCI ID 492)
│   └── streaming_input/                     # Zone d'atterrissage du flux brut
├── silver/                                  # 🥈 Couche Silver : EDA, nettoyage & features
│   ├── __init__.py
│   ├── exploration.py                       # Partie 1 : Analyse Exploratoire des Données (EDA)
│   ├── preprocessing.py                     # Partie 2 : Nettoyage, features cycliques, split 80/20
│   └── processed/                           # Fichiers Parquet préparés (train.parquet, test.parquet)
├── gold/                                    # 🥇 Couche Gold : ML, PostgreSQL, Streaming & BI
│   ├── __init__.py
│   ├── traffic_prediction.py                # Partie 3 : Régression Spark ML (LR, RF, GBT)
│   ├── congestion_detection.py              # Partie 4 : Seuils de congestion & Classification Spark ML
│   ├── evaluation.py                        # Métriques MAE, RMSE, R², Accuracy, Precision, Recall, F1
│   ├── streaming_pipeline.py                # Partie 5 (optionnelle) : Structured Streaming -> PostgreSQL
│   ├── database.py                          # Couche d'accès PostgreSQL (UPSERT, requêtes BI)
│   ├── sql/
│   │   └── init.sql                         # Script SQL de création automatique des tables et index
│   ├── models/                              # Modèles entraînés & seuils de congestion
│   ├── outputs/                             # Résumés JSON (EDA, évaluations, importances)
│   └── streaming_output/                    # Checkpoints & sorties streaming
├── config/
│   ├── __init__.py
│   └── config.py                            # Chemins Médaillon, paramètres Spark, ML et env PostgreSQL
├── .streamlit/
│   └── config.toml                          # Thème sombre professionnel Streamlit
├── main.py                                  # Orchestrateur batch (Bronze -> Silver -> Gold)
├── dashboard.py                             # Dashboard Streamlit connecté à PostgreSQL (Gold)
├── Dockerfile                               # Image Python + Java (JRE) + PySpark + Streamlit
├── docker-compose.yml                       # Services postgres, spark-pipeline, streamlit (+ streaming)
├── .dockerignore
├── .env.example                             # Exemple de variables d'environnement
├── requirements.txt
└── README.md
```

---

## 6. Base de données

Le script [gold/sql/init.sql](gold/sql/init.sql) est exécuté automatiquement au démarrage du container PostgreSQL (`/docker-entrypoint-initdb.d/01_init.sql`) et vérifié au démarrage Python via `initialize_database()` :
- **`traffic_observations`** : stocke les observations horaires (`date_time`, `holiday`, `temp`, `temp_celsius`, `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `weather_description`, `traffic_volume`), les sorties ML (`predicted_traffic_volume`, `congestion_level`, `predicted_congestion_level`, `congestion_alert`), la provenance (`data_source` : `'batch'` ou `'streaming'`) et `prediction_timestamp`. Contrainte d’unicité `(date_time, data_source)` pour éviter les doublons lors des ré-exécutions.
- **`model_evaluations`** : stocke les métriques comparatives des modèles (`LinearRegression`, `RandomForestRegressor`, `GBTRegressor`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`) et les seuils de congestion `q33`/`q66`.
- **`analytics_artifacts`** : stocke les résumés structurés (`eda_summary`, `split_metadata`, `feature_importances`).

---

## 7. Docker

Les services définis dans `docker-compose.yml` communiquent sur le réseau Docker interne via leurs noms de service (`POSTGRES_HOST=postgres`, jamais `localhost` à l’intérieur des containers) :
- `postgres` : PostgreSQL 16 avec volume persistant `postgres_data` et `healthcheck` (`pg_isready`).
- `spark-pipeline` : exécute `python main.py` dès que `postgres` est sain (`service_healthy`).
- `streamlit` : lance l’interface web sur le port `8501` dès que `postgres` est sain.
- `spark-streaming` et `stream-simulator` *(profil optionnel `streaming`)* : exécutent la chaîne temps réel vers PostgreSQL.

---

## 8. Installation (exécution locale sans Docker)

Prérequis : Python 3.9+, Java JDK 11/17 (`JAVA_HOME`), PostgreSQL en cours d’exécution.

```bash
pip install -r requirements.txt
```

---

## 9. Configuration

Copiez `.env.example` vers `.env` si vous souhaitez personnaliser les paramètres (ne commitez jamais `.env`) :

```bash
cp .env.example .env
```

Variables utilisées (avec valeurs par défaut de développement dans `docker-compose.yml`) :
- `POSTGRES_HOST` (`postgres` dans Docker, `localhost` en local)
- `POSTGRES_PORT` (`5432` à l'intérieur du réseau Docker)
- `POSTGRES_HOST_PORT` (`5433` exposé sur la machine hôte pour éviter un conflit si un PostgreSQL local tourne sur `5432`)
- `POSTGRES_DB` (`traffic_db`)
- `POSTGRES_USER` (`traffic_user`)
- `POSTGRES_PASSWORD` (`traffic_pass`)

---

## 10. Lancement du projet (Docker — recommandé)

1. Construire les images Docker :
```bash
docker compose build
```

2. Lancer PostgreSQL, le pipeline PySpark batch et Streamlit :
```bash
docker compose up
```
*(Ou en arrière-plan avec `docker compose up -d`, puis suivre les logs avec `docker compose logs -f spark-pipeline`).*

Le service `spark-pipeline` va automatiquement :
- attendre le `healthcheck` de PostgreSQL ;
- vérifier/initialiser les tables SQL ;
- charger `bronze/Metro_Interstate_Traffic_Volume.csv` avec PySpark ;
- exécuter l’EDA, le preprocessing, l’entraînement et l’évaluation des modèles Spark ML ;
- enregistrer toutes les observations, prédictions, niveaux de congestion et métriques dans PostgreSQL.

---

## 11. Lancement et accès au dashboard

Une fois les containers démarrés, ouvrez dans votre navigateur :

- **URL Streamlit** : `http://localhost:8501`

*(Exécution locale hors Docker : `streamlit run dashboard.py`)*

---

## 12. Lancement du streaming (Partie 5 optionnelle)

Assurez-vous que le pipeline batch (`spark-pipeline`) a terminé l’entraînement et sauvegardé les modèles dans `gold/models/`.  
Puis lancez les deux services streaming avec le profil dédié :

```bash
docker compose --profile streaming up
```

*(En exécution locale hors Docker : `python -m gold.streaming_pipeline` dans un terminal et `python -m bronze.simulate_stream` dans un second terminal.)*

Les lots CSV simulés par `stream-simulator` sont consommés en continu par `spark-streaming`, prédits avec les modèles Spark ML sauvegardés et insérés dans PostgreSQL (`data_source = 'streaming'`). Rafraîchissez le dashboard Streamlit (onglet **Streaming Temps Réel**) pour voir les nouvelles prédictions et alertes apparaître.

---

## 13. Arrêt des containers

Arrêter les services **tout en conservant les données PostgreSQL** (volume `postgres_data`) :
```bash
docker compose --profile streaming down
```

Pour supprimer aussi les volumes (réinitialisation complète de la base) :
```bash
docker compose --profile streaming down -v
```

---

## 14. Accès à PostgreSQL

Inspecter les tables et les données directement dans le container PostgreSQL :

```bash
docker exec -it traffic_postgres psql -U traffic_user -d traffic_db
```

Exemples de requêtes utiles dans `psql` :
```sql
\dt
SELECT data_source, COUNT(*) FROM traffic_observations GROUP BY data_source;
SELECT date_time, traffic_volume, predicted_traffic_volume, predicted_congestion_level, congestion_alert
FROM traffic_observations
ORDER BY date_time DESC
LIMIT 10;
SELECT task_type, model_name, is_best, metrics_json FROM model_evaluations;
```

---

## 15. Dépannage des problèmes courants

- **`connection refused` au démarrage** : vérifiez que `postgres` est `healthy` (`docker compose ps`). Les services utilisent `depends_on: condition: service_healthy` et `wait_for_postgres()` pour éviter ce cas.
- **Aucune donnée dans Streamlit** : vérifiez que `spark-pipeline` a terminé sans erreur (`docker compose logs spark-pipeline`). Vous pouvez aussi relancer `python main.py` depuis la barre latérale du dashboard.
- **Streaming ne traite rien** : vérifiez que `models/regression/best_model` et `models/classification/best_model` existent avant de lancer le profil `streaming`.
- **Conflit de port `5433` ou `8501`** : modifiez `POSTGRES_HOST_PORT` dans `.env` ou arrêtez le service occupant le port.
