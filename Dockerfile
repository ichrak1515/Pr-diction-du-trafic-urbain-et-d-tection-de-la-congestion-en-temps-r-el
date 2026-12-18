FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    JAVA_HOME=/usr/lib/jvm/default-java

# Java (requis par Apache Spark / PySpark) et outils système de base
RUN apt-get update && apt-get install -y --no-install-recommends \
    default-jre-headless \
    procps \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Installation des dépendances Python
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copie du code source, du thème Streamlit et du dataset CSV local
COPY config/ ./config/
COPY src/ ./src/
COPY sql/ ./sql/
COPY .streamlit/ ./.streamlit/
COPY main.py dashboard.py simulate_stream.py Metro_Interstate_Traffic_Volume.csv ./

# Création des répertoires de travail persistants
RUN mkdir -p data/raw data/processed data/streaming_input data/streaming_output models outputs

EXPOSE 8501
