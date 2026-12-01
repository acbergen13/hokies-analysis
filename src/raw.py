"""Read-only loaders for cached files in data/raw/."""
import pandas as pd

from src import config


def load_games(year: int) -> pd.DataFrame:
    """Final season file if it exists, otherwise the in-progress snapshot."""
    final = config.DATA_RAW / "games" / f"games_{year}.parquet"
    partial = config.DATA_RAW / "games" / f"games_{year}_partial.parquet"
    return pd.read_parquet(final if final.exists() else partial)


def load_weekly(name: str, year: int) -> pd.DataFrame:
    """All cached weekly files (plays or drives) for one season, concatenated."""
    files = sorted((config.DATA_RAW / name).glob(f"{name}_{year}_*.parquet"))
    frames = [pd.read_parquet(f) for f in files]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
