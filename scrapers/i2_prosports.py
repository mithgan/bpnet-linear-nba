"""Injury source B. ProSportsTransactions, used for 2015-16 through 2019-20.

Selenium is needed only to clear the Cloudflare challenge; solve it once in
the visible Chrome window when prompted, then pagination proceeds unattended.

Each "Placed on IL" is paired with the IMMEDIATELY-NEXT "Activated" for that
player, then the return date is capped at the first game the player actually
played after the onset. Records for the same (player, body part) within 7 days
of each other collapse to one, since ProSports emits several transaction rows
per injury cycle.

Output: injury_data/injuries_prosports.csv
"""
from __future__ import annotations

import argparse
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from common import INJURY_DIR, OUTPUT_ROOT

RAW_DIR = INJURY_DIR / "prosports_raw"
BASE = "https://www.prosportstransactions.com/basketball/Search/SearchResults.php"
PER_PAGE = 25
PAGE_WAIT = 2.0
CLOUDFLARE_WAIT = 60

BODY_PARTS = ["knee", "ankle", "foot", "hip", "back", "shoulder", "wrist",
              "hand", "finger", "elbow", "groin", "calf", "hamstring", "quad",
              "achilles", "neck", "head", "face", "ribs", "abdomen", "toe", "thumb"]


def create_driver():
    from selenium import webdriver
    from selenium.webdriver.chrome.options import Options

    opts = Options()
    opts.add_argument("--start-maximized")
    opts.add_argument("--disable-blink-features=AutomationControlled")
    opts.add_experimental_option("excludeSwitches", ["enable-automation"])
    opts.add_experimental_option("useAutomationExtension", False)
    drv = webdriver.Chrome(options=opts)
    drv.execute_script(
        "Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
    return drv


def wait_for_cloudflare(driver, timeout: int = CLOUDFLARE_WAIT) -> bool:
    from selenium.common.exceptions import NoSuchElementException
    from selenium.webdriver.common.by import By

    print(f"\n>>> Solve the Cloudflare challenge in the Chrome window "
          f"(waiting up to {timeout}s)")
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            driver.find_element(By.CLASS_NAME, "datatable")
            return True
        except NoSuchElementException:
            time.sleep(1)
    return False


def build_url(kind: str, start_date: str, end_date: str, start: int = 0) -> str:
    params = {"Player": "", "Team": "", "BeginDate": start_date,
              "EndDate": end_date, "Submit": "Search"}
    if kind == "inactive_list":
        params["ILChkBx"] = "yes"
    elif kind == "missed_games":
        params["InjuriesChkBx"] = "yes"
        params["PersonalChkBx"] = "yes"
    if start > 0:
        params["start"] = start
    return f"{BASE}?{urlencode(params)}"


def parse_table(driver) -> list[dict]:
    from bs4 import BeautifulSoup

    table = BeautifulSoup(driver.page_source, "html.parser").find("table", class_="datatable")
    if table is None:
        return []
    rows = []
    for tr in table.find_all("tr", align="left"):
        cells = tr.find_all("td")
        if len(cells) >= 5:
            rows.append({"Date": cells[0].get_text(strip=True),
                         "Team": cells[1].get_text(strip=True),
                         "Acquired": cells[2].get_text(strip=True),
                         "Relinquished": cells[3].get_text(strip=True),
                         "Notes": cells[4].get_text(strip=True)})
    return rows


def scrape_paginated(kind: str, start_date: str, end_date: str) -> pd.DataFrame:
    driver = create_driver()
    try:
        driver.get(build_url(kind, start_date, end_date, 0))
        if not wait_for_cloudflare(driver):
            print("Cloudflare not solved in time")
            return pd.DataFrame()
        all_rows, start = [], 0
        while True:
            rows = parse_table(driver)
            all_rows.extend(rows)
            print(f"  [{kind}] start={start} +{len(rows)} (total {len(all_rows)})")
            if len(rows) < PER_PAGE:
                break
            start += PER_PAGE
            driver.get(build_url(kind, start_date, end_date, start))
            time.sleep(PAGE_WAIT)
            if (start // PER_PAGE) % 5 == 0:
                RAW_DIR.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(all_rows).to_csv(
                    RAW_DIR / f"prosports_incremental_{kind}.csv", index=False)
        return pd.DataFrame(all_rows)
    finally:
        driver.quit()


def categorize(notes: str) -> str:
    n = (notes or "").lower()
    if "placed on il" in n:
        return "IL_PLACEMENT"
    if "activated from il" in n:
        return "IL_ACTIVATION"
    if "returned to lineup" in n:
        return "RETURNED_TO_LINEUP"
    if "missed" in n and "game" in n:
        return "MISSED_GAME"
    if "dnp" in n:
        return "DNP"
    if "health and safety" in n:
        return "HEALTH_SAFETY"
    if "personal" in n:
        return "PERSONAL"
    if "rest" in n:
        return "REST"
    return "OTHER"


def parse_body_part(notes: str) -> str:
    n = (notes or "").lower()
    for part in BODY_PARTS:
        if part in n:
            return part.title()
    return ""


def _game_log_frames(cols: list[str]) -> pd.DataFrame:
    parts = []
    for sd in OUTPUT_ROOT.glob("season_*"):
        gl = sd / f"game_log_{sd.name.replace('season_', '')}.csv"
        if gl.exists():
            parts.append(pd.read_csv(gl, dtype={"GAME_ID": str}, usecols=cols))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def name_lookup() -> dict[str, int]:
    n = _game_log_frames(["PLAYER_ID", "PLAYER_NAME"]).drop_duplicates("PLAYER_ID")
    if n.empty:
        return {}
    return dict(zip(n["PLAYER_NAME"].str.strip(), n["PLAYER_ID"].astype(int)))


def player_appearances() -> dict:
    bs = _game_log_frames(["PLAYER_ID", "GAME_DATE", "MIN"])
    if bs.empty:
        return {}
    bs["GAME_DATE"] = pd.to_datetime(bs["GAME_DATE"])
    bs["MIN"] = pd.to_numeric(bs["MIN"], errors="coerce").fillna(0)
    bs = bs[bs["MIN"] > 0].sort_values(["PLAYER_ID", "GAME_DATE"])
    bs["PLAYER_ID"] = bs["PLAYER_ID"].astype(np.int64)
    return {pid: g["GAME_DATE"].values for pid, g in bs.groupby("PLAYER_ID")}


def pair_injuries(combined: pd.DataFrame, plays: dict) -> pd.DataFrame:
    combined["Date"] = pd.to_datetime(combined["Date"], errors="coerce")
    combined = combined.dropna(subset=["Date"]).reset_index(drop=True)

    starts = combined[combined["Relinquished"].astype(str).str.strip().ne("")].copy()
    ends = combined[combined["Acquired"].astype(str).str.strip().ne("")].copy()
    starts["player_name"] = starts["Relinquished"].str.replace("• ", "", regex=False).str.strip()
    ends["player_name"] = ends["Acquired"].str.replace("• ", "", regex=False).str.strip()

    end_by_player: dict[str, list] = defaultdict(list)
    for _, r in ends.sort_values("Date").iterrows():
        end_by_player[r["player_name"]].append(r["Date"])

    rows = []
    for _, r in starts.sort_values(["player_name", "Date"]).iterrows():
        pname, d0 = r["player_name"], r["Date"]
        true_return = next((e for e in end_by_player.get(pname, []) if e > d0), None)
        if true_return is not None:
            end_by_player[pname].remove(true_return)
        rows.append({"player_name": pname, "team": r["Team"], "injured_date": d0,
                     "return_date": true_return, "notes": r["Notes"],
                     "category": categorize(r["Notes"]),
                     "body_part": parse_body_part(r["Notes"])})

    df = pd.DataFrame(rows).sort_values(
        ["player_name", "body_part", "injured_date"]).reset_index(drop=True)

    keep = np.ones(len(df), dtype=bool)
    last_p = last_bp = last_d = None
    for i, r in enumerate(df.itertuples(index=False)):
        if (r.player_name == last_p and r.body_part == last_bp
                and last_d is not None and (r.injured_date - last_d).days <= 7):
            keep[i] = False
        else:
            last_p, last_bp, last_d = r.player_name, r.body_part, r.injured_date
    df = df[keep].reset_index(drop=True)

    if plays:
        to_id = name_lookup()
        ids, returns = [], []
        for r in df.itertuples(index=False):
            pid = to_id.get(r.player_name)
            ids.append(pid if pid else pd.NA)
            arr = plays.get(pid) if pid else None
            if arr is None or pd.isna(r.injured_date):
                returns.append(r.return_date)
                continue
            after = arr[arr > pd.Timestamp(r.injured_date)]
            true_return = pd.Timestamp(after[0]) if len(after) else pd.NaT
            if pd.notna(r.return_date) and pd.notna(true_return):
                returns.append(min(r.return_date, true_return))
            else:
                returns.append(true_return if pd.notna(true_return) else r.return_date)
        df["player_id"] = ids
        df["return_date"] = returns

    df["days_missed"] = (df["return_date"] - df["injured_date"]).dt.days
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2015-07-01")
    p.add_argument("--end", default="2020-06-30")
    p.add_argument("--raw-only", action="store_true")
    p.add_argument("--out", default=str(INJURY_DIR / "injuries_prosports.csv"))
    args = p.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"ProSports {args.start} -> {args.end}")

    inactive = scrape_paginated("inactive_list", args.start, args.end)
    inactive.to_csv(RAW_DIR / f"prosports_inactive_{ts}.csv", index=False)
    missed = scrape_paginated("missed_games", args.start, args.end)
    missed.to_csv(RAW_DIR / f"prosports_missed_{ts}.csv", index=False)

    combined = pd.concat([inactive, missed], ignore_index=True)
    combined.to_csv(RAW_DIR / f"prosports_combined_{ts}.csv", index=False)
    print(f"raw rows: {len(combined):,}")
    if args.raw_only:
        return

    df = pair_injuries(combined, player_appearances())
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df):,} paired records -> {args.out}")


if __name__ == "__main__":
    main()
