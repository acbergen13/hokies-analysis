"""Tests for caching, completeness, and key-safety rules (no network)."""
import pandas as pd
import pytest

from src import cfbd_api
from src.completeness import final_weeks, game_is_final, season_is_final

NOW = pd.Timestamp("2026-12-01T12:00:00Z")
KEY = "super-secret-test-key"


class FakeResponse:
    def __init__(self, status, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload, text

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.headers = {"Authorization": f"Bearer {KEY}"}

    def get(self, url, params=None, timeout=None):
        self.calls += 1
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(cfbd_api.time, "sleep", lambda s: None)


def games(rows):
    return pd.DataFrame(rows, columns=["seasonType", "week", "startDate", "completed"])


# --- caching -------------------------------------------------------------

def test_existing_cache_file_is_not_refetched(tmp_path):
    out = tmp_path / "x.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(out)
    session = FakeSession([])  # any API call would fail (empty response list)
    df = cfbd_api.cached_pull(session, "/plays", {}, out)
    assert session.calls == 0
    assert df["a"].tolist() == [1]


def test_missing_cache_file_is_fetched_and_written(tmp_path):
    out = tmp_path / "sub" / "x.parquet"
    session = FakeSession([FakeResponse(200, [{"id": 1, "clock": {"minutes": 3}}])])
    df = cfbd_api.cached_pull(session, "/plays", {}, out)
    assert out.exists() and session.calls == 1
    assert "clock_minutes" in df.columns  # nested fields flattened with "_"


def test_retries_on_rate_limit_then_succeeds():
    session = FakeSession([FakeResponse(429), FakeResponse(200, [])])
    assert cfbd_api.get_json(session, "/games") == []
    assert session.calls == 2


# --- key safety ----------------------------------------------------------

def test_error_message_never_contains_key():
    session = FakeSession([FakeResponse(401, text=f"bad token {KEY}")])
    with pytest.raises(cfbd_api.CFBDError) as err:
        cfbd_api.get_json(session, "/games")
    assert KEY not in str(err.value)


# --- completeness rules ---------------------------------------------------

def test_incomplete_week_is_not_final():
    g = games([
        ("regular", 14, "2026-11-28T17:00:00Z", True),
        ("regular", 15, "2026-12-05T17:00:00Z", False),  # upcoming
        ("regular", 15, "2026-12-05T20:00:00Z", True),
    ])
    assert final_weeks(g, NOW) == [("regular", 14)]


def test_old_uncompleted_game_counts_as_final():
    # A cancelled game from weeks ago must not block caching forever.
    g = games([("regular", 3, "2026-09-13T17:00:00Z", False)])
    assert game_is_final(g, NOW).all()


def test_recent_uncompleted_game_is_not_final():
    g = games([("regular", 14, "2026-11-29T17:00:00Z", False)])
    assert not game_is_final(g, NOW).any()


def test_season_not_final_before_february_even_if_all_games_done():
    g = games([("regular", 14, "2026-11-28T17:00:00Z", True)])
    assert not season_is_final(g, 2026, NOW)
    assert season_is_final(g, 2026, pd.Timestamp("2027-02-02T00:00:00Z"))
