"""
Simulateur de flux temps réel pour la Partie 5 (OPTIONNELLE).

Lit les observations futures (issue du jeu de test chronologique, ou à défaut les
20 % dernières lignes du fichier CSV principal) et dépose périodiquement des
micro-fichiers CSV dans `bronze/streaming_input/`.
"""

import csv
import sys
import time
from pathlib import Path
from typing import List, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.config import (
    PROCESSED_DATA_DIR,
    STREAMING_BATCH_INTERVAL_SECONDS,
    STREAMING_INPUT_DIR,
    STREAMING_ROWS_PER_FILE,
    ensure_directories,
    resolve_csv_path,
)


def _find_source_csv() -> Tuple[Path, bool]:
    """
    Cherche d'abord le jeu de test exporté par `main.py` (`test_stream_source_csv`).
    En repli, utilise le fichier CSV principal (en ne retenant que les 20 % dernières lignes).
    """
    source_dir = PROCESSED_DATA_DIR / "test_stream_source_csv"
    csv_files = list(source_dir.glob("part-*.csv"))
    if csv_files:
        return csv_files[0], False

    main_csv = resolve_csv_path()
    if main_csv.exists():
        return main_csv, True

    raise FileNotFoundError(
        f"Aucune source CSV trouvée ({source_dir} ni {main_csv}). "
        "Exécutez d'abord `python main.py`."
    )


def simulate_stream(
    rows_per_file: int = STREAMING_ROWS_PER_FILE,
    interval_seconds: int = STREAMING_BATCH_INTERVAL_SECONDS,
    max_batches: int = 30,
) -> None:
    """Écrit progressivement des lots CSV dans `bronze/streaming_input/`."""
    ensure_directories()
    source_csv, tail_only = _find_source_csv()

    print(f"[SIMULATEUR] Lecture de la source future : {source_csv}")
    print(f"[SIMULATEUR] Dépôt dans : {STREAMING_INPUT_DIR}")

    with open(source_csv, "r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))

    header, data_rows = reader[0], reader[1:]
    if tail_only:
        cutoff = int(len(data_rows) * 0.80)
        data_rows = data_rows[cutoff:]

    batch_idx = 0
    for start in range(0, len(data_rows), rows_per_file):
        if batch_idx >= max_batches:
            break

        batch_rows: List[List[str]] = data_rows[start : start + rows_per_file]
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
