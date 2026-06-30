# Downloads and extracts the MovieLens 1M dataset into data/ml-1m/.
#
# MovieLens 1M is the real-data anchor for the Sprint 3 scaling study
# (6,040 users x 3,706 movies x 1,000,209 ratings). MovieLens 100K is
# assumed already present in data/ml-100k/.
#
# Run:  python prepare_datasets.py
import os
import sys
import urllib.request
import zipfile

DATA_DIR = "data"
ML1M_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
ML1M_DIR = os.path.join(DATA_DIR, "ml-1m")
ML1M_ZIP = os.path.join(DATA_DIR, "ml-1m.zip")


def download_ml1m() -> None:
    if os.path.exists(os.path.join(ML1M_DIR, "ratings.dat")):
        print(f"ml-1m already present in {ML1M_DIR}/ — nothing to do.")
        return

    os.makedirs(DATA_DIR, exist_ok=True)

    print(f"Downloading MovieLens 1M from {ML1M_URL} …")
    try:
        urllib.request.urlretrieve(ML1M_URL, ML1M_ZIP)
    except Exception as exc:  # noqa: BLE001
        print(f"\nDownload failed: {exc}", file=sys.stderr)
        print(
            "If your network blocks the download, fetch ml-1m.zip manually from\n"
            "https://grouplens.org/datasets/movielens/1m/ and unzip it so that\n"
            f"{ML1M_DIR}/ratings.dat exists.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Extracting into {DATA_DIR}/ …")
    with zipfile.ZipFile(ML1M_ZIP) as zf:
        zf.extractall(DATA_DIR)  # the archive already contains an ml-1m/ folder

    os.remove(ML1M_ZIP)

    ratings = os.path.join(ML1M_DIR, "ratings.dat")
    if not os.path.exists(ratings):
        print(f"Extraction finished but {ratings} is missing — check the archive.",
              file=sys.stderr)
        sys.exit(1)

    size_mb = os.path.getsize(ratings) / (1024 * 1024)
    print(f"Done. {ratings} ready ({size_mb:.1f} MB of ratings).")
    print("\nNext: python train.py --dataset ml-1m")


if __name__ == "__main__":
    download_ml1m()
