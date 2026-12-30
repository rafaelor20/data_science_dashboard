"""Download S&P 500 CSV datasets from Kaggle when missing locally."""

import argparse
import os
from pathlib import Path
import shutil

DATASET_HANDLE = "andrewmvd/sp-500-stocks"
DATA_DIR = Path(__file__).resolve().parent / "data"
REQUIRED_FILES = ("sp500_stocks.csv", "sp500_companies.csv")


def ensure_data(data_dir: Path = DATA_DIR, force: bool = False) -> Path:
    """Ensure required S&P 500 CSV files exist in data_dir, downloading from Kaggle if missing."""
    data_dir = Path(data_dir)
    missing = [
        name
        for name in REQUIRED_FILES
        if force or not (data_dir / name).is_file() or (data_dir / name).stat().st_size == 0
    ]
    if not missing:
        return data_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Missing dataset files ({', '.join(missing)}). "
        f"Downloading '{DATASET_HANDLE}' from Kaggle..."
    )

    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "The 'kagglehub' package is required to auto-download the dataset. "
            "Install it with `pip install kagglehub` or place the CSV files in `data/` manually."
        ) from exc

    download_path = Path(kagglehub.dataset_download(DATASET_HANDLE, force_download=force))

    for filename in missing:
        src = download_path / filename
        if not src.is_file():
            raise FileNotFoundError(
                f"Expected '{filename}' in downloaded dataset at '{download_path}', "
                "but it was not found."
            )
        dst = data_dir / filename
        tmp_dst = data_dir / f".{filename}.tmp"
        try:
            shutil.copy2(src, tmp_dst)
            os.replace(tmp_dst, dst)
        except Exception:
            tmp_dst.unlink(missing_ok=True)
            raise

    print(f"Dataset ready in {data_dir}")
    return data_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download S&P 500 CSV datasets from Kaggle.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing CSV files.",
    )
    args = parser.parse_args()
    ensure_data(force=args.force)
