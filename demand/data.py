"""Load and validate the Store Item Demand data: 5 years of daily unit sales, 10 stores x 50 items."""
import hashlib
import urllib.request
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "train.csv"
# Kaggle "Store Item Demand Forecasting Challenge" train.csv, mirrored on GitHub.
SOURCE = "https://raw.githubusercontent.com/ugursaricam/store-item-demand-forecasting/HEAD/datasets/train.csv"
SHA256_PREFIX = "038f25690a65149c"
KEYS = ["store", "item"]


def download(path: Path = DATA) -> Path:
    def verify(candidate: Path) -> None:
        digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
        if not digest.startswith(SHA256_PREFIX):
            raise ValueError(f"{path} has checksum {digest[:16]}, expected {SHA256_PREFIX}: wrong or corrupted file")

    if path.exists():
        verify(path)
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {SOURCE}")
    with TemporaryDirectory(dir=path.parent) as staging:
        candidate = Path(staging) / path.name
        urllib.request.urlretrieve(SOURCE, candidate)
        verify(candidate)
        candidate.replace(path)
    return path


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Every store-item must have one row per day with a non-negative whole-number sale."""
    missing = {"date", "store", "item", "sales"} - set(df.columns)
    if missing:
        raise ValueError(f"missing columns: {sorted(missing)}")
    if df[["date", "store", "item", "sales"]].isna().any().any():
        raise ValueError("nulls in the data")
    if pd.api.types.is_bool_dtype(df.sales) or not pd.api.types.is_numeric_dtype(df.sales):
        raise ValueError("sales must be numeric")
    sales = df.sales.to_numpy()
    if not np.isfinite(sales).all():
        raise ValueError("non-finite sales")
    if (sales < 0).any():
        raise ValueError("negative sales")
    if (sales % 1 != 0).any():
        raise ValueError("fractional sales")
    if (sales > np.iinfo(np.int32).max).any():
        raise ValueError("sales exceed int32 range")
    if df.duplicated(["date", *KEYS]).any():
        raise ValueError("duplicate store-item-date rows")
    days = df.date.nunique()
    per_series = df.groupby(KEYS).size()
    if (per_series != days).any():
        raise ValueError(f"gaps: {int((per_series != days).sum())} store-item series are missing days")
    return df


def load(path: Path = DATA) -> pd.DataFrame:
    df = validate(pd.read_csv(download(path), parse_dates=["date"])).copy()
    df[["store", "item", "sales"]] = df[["store", "item", "sales"]].astype("int32")
    return df.sort_values([*KEYS, "date"]).reset_index(drop=True)
