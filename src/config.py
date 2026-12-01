"""Project-wide constants: paths, seasons, team of interest."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"

SEASONS = range(2022, 2027)  # 2022-2026 inclusive
TEAM = "Virginia Tech"
CONFERENCE = "ACC"

# A game scheduled this many days ago is treated as final even if the API never
# marked it completed (cancelled/postponed games would otherwise block caching).
FINAL_GRACE_DAYS = 7
