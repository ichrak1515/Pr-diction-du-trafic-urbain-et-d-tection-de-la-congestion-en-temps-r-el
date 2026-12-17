-- Initialisation automatique de la base PostgreSQL
-- Projet : Prédiction du trafic urbain et détection de la congestion en temps réel

CREATE TABLE IF NOT EXISTS traffic_observations (
    id SERIAL PRIMARY KEY,
    date_time TIMESTAMP NOT NULL,
    holiday VARCHAR(100),
    temp DOUBLE PRECISION,
    temp_celsius DOUBLE PRECISION,
    rain_1h DOUBLE PRECISION,
    snow_1h DOUBLE PRECISION,
    clouds_all INTEGER,
    weather_main VARCHAR(100),
    weather_description VARCHAR(255),
    traffic_volume INTEGER,
    predicted_traffic_volume DOUBLE PRECISION,
    congestion_level VARCHAR(30),
    predicted_congestion_level VARCHAR(30),
    congestion_alert VARCHAR(30),
    data_source VARCHAR(20) NOT NULL DEFAULT 'batch',
    prediction_timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_traffic_date_source UNIQUE (date_time, data_source)
);

CREATE INDEX IF NOT EXISTS idx_traffic_date_time
    ON traffic_observations (date_time DESC);

CREATE INDEX IF NOT EXISTS idx_traffic_source
    ON traffic_observations (data_source);

CREATE INDEX IF NOT EXISTS idx_traffic_congestion
    ON traffic_observations (predicted_congestion_level);

-- Table dédiée aux métriques d'évaluation des modèles Spark ML et aux seuils calculés
CREATE TABLE IF NOT EXISTS model_evaluations (
    id SERIAL PRIMARY KEY,
    task_type VARCHAR(30) NOT NULL,
    model_name VARCHAR(100) NOT NULL,
    is_best BOOLEAN NOT NULL DEFAULT FALSE,
    metrics_json JSONB NOT NULL,
    extra_json JSONB,
    evaluated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_task_model UNIQUE (task_type, model_name)
);

-- Table dédiée aux résumés analytiques (EDA, split chronologique, importances)
CREATE TABLE IF NOT EXISTS analytics_artifacts (
    artifact_key VARCHAR(100) PRIMARY KEY,
    payload JSONB NOT NULL,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
