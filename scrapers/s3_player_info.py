"""Stage 3. CommonPlayerInfo once per player, joined later on PLAYER_ID.

The only endpoint queried outside game granularity. Every field is constant
within a season and independent of any game outcome.

Output: game_data_output/player_info.csv
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from common import (DEFAULT_TIMEOUT, OUTPUT_ROOT, SEASONS, call_endpoint,
                    rate_limit_sleep, season_dir, season_to_year)

OUT_CSV = OUTPUT_ROOT / "player_info.csv"
CACHE = OUTPUT_ROOT / "player_info_cache.json"

FIELDS = ["POSITION", "COUNTRY", "PLAYER_HEIGHT_INCHES", "PLAYER_WEIGHT",
          "DRAFT_YEAR", "DRAFT_NUMBER", "BIRTHDATE"]


def player_ids(seasons: list[str]) -> list[int]:
    ids: set[int] = set()
    for s in seasons:
        year = season_to_year(s)
        gl = season_dir(year) / f"game_log_{year}.csv"
        if gl.exists():
            ids.update(pd.read_csv(gl, usecols=["PLAYER_ID"])["PLAYER_ID"]
                       .dropna().astype(int).tolist())
    return sorted(ids)


def height_to_inches(raw) -> int | None:
    if isinstance(raw, str) and "-" in raw:
        try:
            feet, inches = raw.split("-")
            return int(feet) * 12 + int(inches)
        except ValueError:
            return None
    return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", default=",".join(SEASONS))
    args = p.parse_args()
    seasons = [x.strip() for x in args.seasons.split(",") if x.strip()]

    from nba_api.stats.endpoints import commonplayerinfo

    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    ids = player_ids(seasons)
    todo = [i for i in ids if str(i) not in cache]
    print(f"{len(ids)} players, {len(todo)} to fetch")

    for n, pid in enumerate(todo, 1):
        df = call_endpoint(lambda p=pid: commonplayerinfo.CommonPlayerInfo(
            player_id=int(p), timeout=DEFAULT_TIMEOUT))
        if df is None or df.empty:
            cache[str(pid)] = None
        else:
            row = df.iloc[0].to_dict()

            def get(key):
                v = row.get(key)
                return None if v in (None, "") else v

            cache[str(pid)] = {
                "POSITION": get("POSITION"),
                "COUNTRY": get("COUNTRY"),
                "PLAYER_HEIGHT_INCHES": height_to_inches(get("HEIGHT")),
                "PLAYER_WEIGHT": get("WEIGHT"),
                "DRAFT_YEAR": get("DRAFT_YEAR"),
                "DRAFT_NUMBER": get("DRAFT_NUMBER"),
                "BIRTHDATE": get("BIRTHDATE"),
            }
        CACHE.write_text(json.dumps(cache, indent=2), encoding="utf-8")
        rate_limit_sleep()
        if n % 25 == 0 or n == len(todo):
            print(f"  {n}/{len(todo)}", flush=True)

    rows = [{"PLAYER_ID": int(pid), **info}
            for pid, info in cache.items() if info]
    out = pd.DataFrame(rows, columns=["PLAYER_ID"] + FIELDS)
    out.to_csv(OUT_CSV, index=False)
    print(f"wrote {len(out):,} rows -> {OUT_CSV}")


if __name__ == "__main__":
    main()
