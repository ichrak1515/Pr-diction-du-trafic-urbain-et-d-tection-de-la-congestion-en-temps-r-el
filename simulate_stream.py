"""
Simulateur de flux temps réel pour la Partie 5 (OPTIONNELLE).

Lit les observations futures (issue du jeu de test chronologique) et dépose
périodiquement des micro-fichiers CSV dans `data/streaming_input/`.
"""

import csv
import time
from pathlib import Path

from config.config import (
    PROCESSED_DATA_DIR,
    STREAMING_BATCH_INTERVAL_SECONDS,
    STREAMING_INPUT_DIR,
    STREAMING_ROWS_PER_FILE,
    ensure_directories,
)


def _find_source_csv() -> Path:
    source_dir = PROCESSED_DATA_DIR / "test_stream_source_csv"
    csv_files = list(source_dir.glob("part-*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Aucun fichier source trouvé dans {source_dir}. "
            "Exécutez d'abord `python main.py`."
        )
    return csv_files[0]


def simulate_stream(
    rows_per_file: int = STREAMING_ROWS_PER_FILE,
    interval_seconds: int = STREAMING_BATCH_INTERVAL_SECONDS,
    max_batches: int = 20,
) -> None:
    """Écrit progressivement des lots CSV dans `data/streaming_input/`."""
    ensure_directories()
    source_csv = _find_source_csv()

    print(f"[SIMULATEUR] Lecture de la source future : {source_csv}")
    print(f"[SIMULATEUR] Dépôt dans : {STREAMING_INPUT_DIR}")

    with open(source_csv, "r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))

    header, data_rows = reader[0], reader[1:]
    batch_idx = 0

    for start in range(0, len(data_rows), rows_per_file):
        if batch_idx >= max_batches:
            break

        batch_rows = data_rows[start : start + rows_per_file]
        batch_idx += 1
        tmp_path = STREAMING_INPUT_DIR / f".tmp_batch_{batch_idx:04d}.csv"
        final_path = STREAMING_INPUT_DIR / f"batch_{batch_idx:04d}.csv"

        with open(tmp_path, "w", encoding="utf-8", newline="") as out_f:
            writer = csv.writer(out_f)
            writer.writerow(header)
            writer.writerows(batch_rows)

        # Renommage atomique pour éviter que Spark ne lise un fichier incomplet
        tmp_path.replace(final_path)
        print(
            f"[SIMULATEUR] Lot {batch_idx:04d} envoyé ({len(batch_rows)} observations) -> {final_path.name}"
        )
        time.sleep(interval_seconds)

    print("[SIMULATEUR] Fin de la simulation.")


if __name__ == "__main__":
    simulate_stream()
