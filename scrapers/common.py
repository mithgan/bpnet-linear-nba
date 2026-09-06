"""Shared scraping primitives: header patch, retry, cooldown, checkpoints."""
from __future__ import annotations

import gc
import importlib
import json
import os
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "game_data_output"
INJURY_DIR = PROJECT_ROOT / "injury_data"

RATE_LIMIT_DELAY = float(os.getenv("NBA_API_RATE_LIMIT_DELAY", "0.6"))
DEFAULT_TIMEOUT = int(os.getenv("NBA_API_TIMEOUT", "120"))
COOLDOWN_AFTER = int(os.getenv("NBA_API_COOLDOWN_AFTER", "100"))
COOLDOWN_MINUTES = int(os.getenv("NBA_API_COOLDOWN_MINUTES", "12"))
MAX_RETRIES = int(os.getenv("NBA_API_MAX_RETRIES", "5"))
FLUSH_EVERY = int(os.getenv("NBA_API_FLUSH_EVERY", "50"))

SEASONS = ["2015-16", "2016-17", "2017-18", "2018-19", "2019-20",
           "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]

_ENDPOINT_MODULES = (
    "nba_api.stats.endpoints.leaguegamelog",
    "nba_api.stats.endpoints.boxscoretraditionalv3",
    "nba_api.stats.endpoints.boxscoreadvancedv3",
    "nba_api.stats.endpoints.boxscoreusagev3",
    "nba_api.stats.endpoints.boxscoreplayertrackv3",
    "nba_api.stats.endpoints.boxscorefourfactorsv3",
    "nba_api.stats.endpoints.boxscorehustlev2",
    "nba_api.stats.endpoints.boxscoredefensivev2",
    "nba_api.stats.endpoints.commonplayerinfo",
)

# nba_api ships a 2019-era Firefox UA that stats.nba.com now silently blocks
# (read timeouts, empty body). Overwriting the class attribute is what makes
# every call, including nba_api's own lazily-built session, send these.
_HEADERS = {
    "Host": "stats.nba.com",
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "Connection": "keep-alive",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "Pragma": "no-cache",
    "Cache-Control": "no-cache",
}


def patch_headers() -> None:
    try:
        from nba_api.stats.library.http import NBAStatsHTTP
        NBAStatsHTTP.headers = dict(_HEADERS)
    except Exception:
        pass


def reset_connection() -> None:
    patch_headers()
    retry = Retry(total=5, backoff_factor=1,
                  status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["HEAD", "GET", "OPTIONS", "POST"],
                  raise_on_redirect=False, raise_on_status=False)
    session = requests.Session()
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update(_HEADERS)
    try:
        from nba_api.library import http as nba_http
        if hasattr(nba_http, "_session"):
            nba_http._session = session
        if hasattr(nba_http, "_get_nba_response"):
            nba_http._get_nba_response = None
    except Exception:
        pass
    for name in _ENDPOINT_MODULES:
        try:
            importlib.reload(importlib.import_module(name))
        except Exception:
            pass
    gc.collect()


patch_headers()


def cooldown(seconds: int) -> None:
    reset_connection()
    start = time.time()
    mid = False
    while time.time() - start < seconds:
        elapsed = time.time() - start
        if not mid and elapsed > seconds / 2:
            reset_connection()
            mid = True
        time.sleep(min(5, seconds - elapsed))
    reset_connection()


def rate_limit_sleep() -> None:
    time.sleep(RATE_LIMIT_DELAY + random.uniform(0, 0.15))


def call_endpoint(factory, *, df_index: int = 0,
                  max_retries: int = MAX_RETRIES) -> pd.DataFrame | None:
    """Call an nba_api endpoint factory with exponential backoff (1,2,4,8,16s).

    HTTP 429 forces a 60s sleep plus a full connection reset. Two error
    strings mean the endpoint has no data for this game rather than a
    transient failure, so they short-circuit instead of burning retries.
    """
    delay = 1.0
    for attempt in range(1, max_retries + 1):
        try:
            return factory().get_data_frames()[df_index]
        except Exception as exc:
            msg = str(exc)
            no_data = ("'NoneType' object has no attribute 'keys'" in msg
                       or "Expecting value: line 1 column 1 (char 0)" in msg)
            if no_data or attempt >= max_retries:
                return None
            if "429" in msg or "Too Many Requests" in msg:
                time.sleep(60)
                reset_connection()
            else:
                time.sleep(delay)
                delay *= 2
    return None


def season_dir(year: int) -> Path:
    p = OUTPUT_ROOT / f"season_{year}"
    p.mkdir(parents=True, exist_ok=True)
    return p


def season_to_year(season: str) -> int:
    return int(season.split("-")[0])


def load_checkpoint(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"processed_game_ids": [], "failed_game_ids": []}


def save_checkpoint(path: Path, processed: Iterable[str],
                    failed: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"processed_game_ids": sorted(set(processed)),
            "failed_game_ids": sorted(set(failed)),
            "last_updated": datetime.now().isoformat()}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def append_csv(df: pd.DataFrame, path: Path) -> None:
    if df is None or df.empty:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, mode="a" if path.exists() else "w",
              header=not path.exists(), index=False)


def parse_minutes(value) -> float:
    """'MM:SS', 'PT12M34.5S', a number, or blank -> float minutes."""
    if value is None:
        return float("nan")
    if isinstance(value, float) and np.isnan(value):
        return float("nan")
    if isinstance(value, (int, float)):
        return float(value)
    s = str(value).strip()
    if not s or s.lower() == "nan":
        return float("nan")
    if s.startswith("PT"):
        try:
            inner, mins, secs = s[2:], 0.0, 0.0
            if "M" in inner:
                m_part, _, inner = inner.partition("M")
                mins = float(m_part)
            if inner.endswith("S"):
                secs = float(inner[:-1])
            return mins + secs / 60.0
        except ValueError:
            return float("nan")
    if ":" in s:
        try:
            parts = [float(x) for x in s.split(":")]
        except ValueError:
            return float("nan")
        if len(parts) == 2:
            return parts[0] + parts[1] / 60.0
        if len(parts) == 3:
            return parts[0] * 60 + parts[1] + parts[2] / 60.0
        return float("nan")
    try:
        return float(s)
    except ValueError:
        return float("nan")


def parse_matchup(matchup: str) -> tuple[str, str]:
    """'LAL @ BOS' -> ('away', 'BOS'); 'LAL vs. BOS' -> ('home', 'BOS')."""
    if not isinstance(matchup, str) or not matchup.strip():
        return ("", "")
    s = matchup.strip()
    if "@" in s:
        return ("away", s.split("@")[-1].strip().split()[0])
    for token in ("vs.", "vs"):
        if token in s:
            return ("home", s.split(token)[-1].strip().split()[0])
    return ("", "")
