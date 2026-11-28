"""Downloads the Kaggle dataset and copies the main CSV into data/.

Run:  pip install kagglehub
      python scripts/fetch_data.py            (skips the download if the file is already there)
      python scripts/fetch_data.py --force    (download and overwrite)

kagglehub caches the download in your user folder. If Kaggle asks for credentials, sign in at
kaggle.com, create an API token (Settings > API) and follow the kagglehub instructions, or
download the zip by hand from the dataset page and unzip the large CSV into data/.
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR, RAW_COLUMNS, RAW_CSV  # noqa: E402

KAGGLE_SLUG = "shriyashjagtap/fraudulent-e-commerce-transactions"
SOURCE_URL = "https://www.kaggle.com/datasets/" + KAGGLE_SLUG


def pick_csv(folder: Path) -> Path:
    """The dataset ships two CSVs; the large one is the file without '_2' in its name."""
    files = sorted(folder.rglob("*.csv"))
    preferred = [f for f in files if "_2" not in f.stem]
    if not (preferred or files):
        raise FileNotFoundError(f"no CSV found in {folder}")
    return (preferred or files)[0]


def check_header(path: Path):
    with open(path, encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    missing = set(RAW_COLUMNS) - set(header)
    if missing:
        raise ValueError(f"{path.name} is missing expected columns: {sorted(missing)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="download again and overwrite data/ copy")
    args = ap.parse_args()

    if RAW_CSV.exists() and not args.force:
        check_header(RAW_CSV)
        print(f"{RAW_CSV} already exists ({RAW_CSV.stat().st_size / 1e6:.0f} MB), nothing to do.")
        return

    try:
        import kagglehub
    except ImportError:
        sys.exit("kagglehub is not installed. Run:  pip install kagglehub\n"
                 f"or download the CSV by hand from {SOURCE_URL} into {DATA_DIR}")

    print(f"downloading {KAGGLE_SLUG} ...")
    folder = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    source = pick_csv(folder)
    check_header(source)
    DATA_DIR.mkdir(exist_ok=True)
    shutil.copy(source, RAW_CSV)
    print(f"copied {source.name} ({RAW_CSV.stat().st_size / 1e6:.0f} MB) to {RAW_CSV}")
    print("next: python -m src.data_pipeline")


if __name__ == "__main__":
    main()
