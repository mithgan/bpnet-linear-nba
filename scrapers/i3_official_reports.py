"""Injury source C. NBA official injury report PDFs, 2021-22 onward.

League-mandated reports filed by team medical staff, one per game date, with a
granular Reason string ("Injury/Illness - Left Knee; Soreness", "G League -
Two-Way", "Injury/Illness - Illness; Medical"). Parsed with pdfplumber using
word-position bands, which is what handles the multi-line Reason wrapping.

For each date the latest available report that day is used (the most final
pre-game version).

Output: injury_data/official_injury_reports_2021_2025.csv
"""
from __future__ import annotations

import argparse
import io
import json
import time
from datetime import datetime

import pandas as pd
import pdfplumber
import requests

from common import INJURY_DIR, OUTPUT_ROOT

OUT_CSV = INJURY_DIR / "official_injury_reports_2021_2025.csv"
CHECKPOINT = INJURY_DIR / "official_reports_checkpoint.json"
URL_TMPL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{date}_{hour}.pdf"
HEADERS = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) "
                          "Chrome/124.0.0.0 Safari/537.36")}

OFFICIAL_SEASONS = [2021, 2022, 2023, 2024]
HOUR_PRIORITY = ["08PM", "07PM", "06PM", "05PM", "09PM", "04PM", "03PM",
                 "01PM", "02PM", "12PM", "11AM", "10PM"]
RATE_LIMIT = 0.4


def game_dates(seasons: list[int]) -> list[str]:
    dates: set[str] = set()
    for sy in seasons:
        gl = OUTPUT_ROOT / f"season_{sy}" / f"game_log_{sy}.csv"
        if gl.exists():
            for ds in pd.read_csv(gl, usecols=["GAME_DATE"])["GAME_DATE"].unique():
                dates.add(pd.Timestamp(ds).strftime("%Y-%m-%d"))
    return sorted(dates)


def parse_report(pdf_bytes: bytes) -> list[dict]:
    """Reconstruct rows from word x-positions rather than table extraction."""
    records: list[dict] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        col_x = None
        for page in pdf.pages:
            words = page.extract_words(use_text_flow=False, keep_blank_chars=False)
            if not words:
                continue

            # Header tokenization differs by era: 2023-24+ emits 'PlayerName'
            # and 'CurrentStatus' concatenated, 2021-23 splits them. Anchor off
            # the 'Reason' word that shares a row with 'Matchup' and 'Team'.
            page_hdr, header_bottom = None, -1.0
            for rw in [w for w in words if w["text"] == "Reason"]:
                row = [w for w in words if abs(w["top"] - rw["top"]) < 3]
                texts = {w["text"] for w in row}
                if "Matchup" in texts and "Team" in texts:
                    page_hdr = {w["text"]: w["x0"] for w in row}
                    header_bottom = max(w["bottom"] for w in row)
                    break

            if page_hdr is not None:
                def anchor(*names):
                    for n in names:
                        if n in page_hdr:
                            return page_hdr[n]
                    return None

                xm, xt = anchor("Matchup"), anchor("Team")
                xp = anchor("PlayerName", "Player")
                xs = anchor("CurrentStatus", "Current", "Status")
                xr = anchor("Reason")
                if None not in (xm, xt, xp, xs, xr):
                    col_x = (xr, xs, xp, xt, xm)
            if col_x is None:
                continue
            xr, xs, xp, xt, xm = col_x

            if header_bottom > 0:
                words = [w for w in words if w["top"] > header_bottom - 1]

            def col_of(x):
                if x >= xr - 5:
                    return "reason"
                if x >= xs - 5:
                    return "status"
                if x >= xp - 5:
                    return "player"
                if x >= xt - 5:
                    return "team"
                return "matchup"

            bands: dict[float, dict[str, list[str]]] = {}
            for w in words:
                key = round(w["top"] / 3.0) * 3.0
                bands.setdefault(key, {}).setdefault(col_of(w["x0"]), []).append(w["text"])

            current = None
            for key in sorted(bands):
                band = bands[key]
                player = " ".join(band.get("player", [])).strip()
                status = " ".join(band.get("status", [])).strip()
                reason = " ".join(band.get("reason", [])).strip()
                team = " ".join(band.get("team", [])).strip()
                if player and status:
                    if current:
                        records.append(current)
                    current = {"player": player, "status": status,
                               "reason": reason, "team": team}
                elif current and reason:
                    current["reason"] = (current["reason"] + " " + reason).strip()
            if current:
                records.append(current)
    return records


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seasons", default=",".join(str(s) for s in OFFICIAL_SEASONS))
    args = p.parse_args()
    seasons = [int(s) for s in args.seasons.split(",") if s.strip()]

    INJURY_DIR.mkdir(parents=True, exist_ok=True)
    cp = json.loads(CHECKPOINT.read_text()) if CHECKPOINT.exists() else {"done": [], "missing": []}
    done = set(cp["done"]) | set(cp["missing"])
    todo = [d for d in game_dates(seasons) if d not in done]
    print(f"{len(todo):,} report dates to fetch")

    session = requests.Session()
    buf: list[dict] = []
    for i, date in enumerate(todo, 1):
        got = False
        for hour in HOUR_PRIORITY:
            try:
                r = session.get(URL_TMPL.format(date=date, hour=hour),
                                headers=HEADERS, timeout=30)
            except requests.RequestException:
                continue
            if r.status_code != 200 or not r.content[:4] == b"%PDF":
                continue
            try:
                rows = parse_report(r.content)
            except Exception:
                continue
            for row in rows:
                row["report_date"] = date
                row["report_hour"] = hour
            buf.extend(rows)
            cp["done"].append(date)
            got = True
            break
        if not got:
            cp["missing"].append(date)
        time.sleep(RATE_LIMIT)

        if len(buf) >= 2000 or i == len(todo):
            if buf:
                pd.DataFrame(buf).to_csv(
                    OUT_CSV, mode="a" if OUT_CSV.exists() else "w",
                    header=not OUT_CSV.exists(), index=False)
                buf = []
            cp["last_updated"] = datetime.now().isoformat()
            CHECKPOINT.write_text(json.dumps(cp, indent=2))
        if i % 25 == 0:
            print(f"  {i}/{len(todo)} dates, {len(cp['missing'])} with no report",
                  flush=True)

    print(f"done -> {OUT_CSV}")


if __name__ == "__main__":
    main()
