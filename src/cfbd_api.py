"""The only module that talks to the CFBD API or touches the API key.

Design: small functions so each piece (auth, retry, flatten, cache) is testable
without the network.
"""
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE_URL = "https://api.collegefootballdata.com"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class CFBDError(RuntimeError):
    """Raised for API failures. Messages never contain the API key."""


def load_api_key() -> str:
    load_dotenv()
    key = os.environ.get("CFBD_API_KEY")
    if not key:
        raise CFBDError("CFBD_API_KEY is not set (expected in .env)")
    return key


def make_session(key: str | None = None) -> requests.Session:
    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {key or load_api_key()}"
    session.headers["Accept"] = "application/json"
    return session


def _scrub(text: str, session) -> str:
    """Remove the bearer token from any text before it can reach a log or error."""
    auth = getattr(session, "headers", {}).get("Authorization", "")
    token = auth.removeprefix("Bearer ").strip()
    return text.replace(token, "***") if token else text


def get_json(session, path: str, params: dict | None = None,
             retries: int = 3, pause: float = 0.3):
    """GET a CFBD endpoint, retrying on rate-limit and server errors."""
    for attempt in range(retries + 1):
        resp = session.get(BASE_URL + path, params=params, timeout=90)
        if resp.status_code == 200:
            time.sleep(pause)  # be polite between calls
            return resp.json()
        if resp.status_code in RETRY_STATUSES and attempt < retries:
            time.sleep(2 * 2 ** attempt)  # 2s, 4s, 8s backoff
            continue
        msg = f"GET {path} {params} -> HTTP {resp.status_code}: {resp.text[:300]}"
        raise CFBDError(_scrub(msg, session))


def to_frame(records) -> pd.DataFrame:
    """Flatten JSON records; nested objects become e.g. clock_minutes."""
    return pd.json_normalize(records, sep="_") if records else pd.DataFrame()


def write_parquet(df: pd.DataFrame, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(out_file)  # atomic: a crash never leaves a half-written cache file


def cached_pull(session, path: str, params: dict | None, out_file: Path) -> pd.DataFrame:
    """Return the cached file if it exists; otherwise fetch, save, and return."""
    if out_file.exists():
        return pd.read_parquet(out_file)
    df = to_frame(get_json(session, path, params))
    write_parquet(df, out_file)
    return df
