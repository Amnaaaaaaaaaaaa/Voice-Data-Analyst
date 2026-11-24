"""
Load the REAL Olist dataset (Kaggle CSV files) into a SQLite file.

    python scripts/load_olist.py path/to/folder_with_csvs data/olist.sqlite

Download: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce (unzip, point to the folder).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from olist_common import load_csv_dir  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    counts = load_csv_dir(Path(sys.argv[1]), Path(sys.argv[2]))
    print("done:", sum(counts.values()), "rows in", len(counts), "tables ->", sys.argv[2])
