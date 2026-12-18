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

# Copie de l'architecture Médaillon (Bronze / Silver / Gold), config et dashboard
COPY config/ ./config/
COPY bronze/ ./bronze/
COPY silver/ ./silver/
COPY gold/ ./gold/
COPY .streamlit/ ./.streamlit/
COPY main.py dashboard.py ./

# Création des répertoires de travail persistants
RUN mkdir -p bronze/streaming_input silver/processed gold/models/regression gold/models/classification gold/outputs gold/streaming_output

EXPOSE 8501
