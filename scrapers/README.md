# Data collection pipeline

Scripts behind §2.1–2.3. Run in order; every stage is resumable and writes to
`../game_data_output/` or `../injury_data/`.

```bash
pip install nba_api pandas numpy requests structlog pdfplumber selenium beautifulsoup4
```

## Game-level statistics (§2.1)

| | script | output |
|---|---|---|
| 1 | `s1_game_log.py` | `season_{yr}/game_log_{yr}.csv` — LeagueGameLog, one call per season |
| 2 | `s2_boxscores.py` | `season_{yr}/boxscore_{endpoint}_{yr}.csv` — the seven endpoint families, one call per game |
| 3 | `s3_player_info.py` | `player_info.csv` — CommonPlayerInfo, once per player |
| 4 | `s4_combine_season.py` | `game_level_stats_combined_{yr}.csv` |
| 5 | `s5_rolling_features.py` | `game_level_stats_2015_2025.csv` |

`s2` is the long one: ~1,230 games × 7 endpoints × 10 seasons at a 0.6 s rate
limit and a 12-minute cooldown every 100 games. Restart it freely — it resumes
from the per-endpoint checkpoint. Hustle begins 2016–17 and defensive matchups
2017–18; both are optional, so a missing season leaves NaN rather than failing.

## Injury attribution (§2.2)

| | script | output |
|---|---|---|
| 1 | `i1_live_injuries.py` | `live_boxscore_injuries_*.csv` — live feed, 2019-20 onward |
| 2 | `i2_prosports.py` | `injuries_prosports.csv` — ProSports Transactions |
| 3 | `i3_official_reports.py` | `official_injury_reports_2021_2025.csv` — league PDFs |
| 4 | `i4_normalise_sources.py` | `injuries_live.csv`, `injuries_prosports_normalised.csv` |
| 5 | `i5_derive_absences.py` | `injuries_derived.csv` — runs of ≥2 missed team games |
| 6 | `i6_season_ending.py` | adds end-of-season absences in place |
| 7 | `i7_confidence_tiers.py` | adds `body_part_confidence` in place |
| 8 | `i8_apply_official_reports.py` | adds the `official` tier and `absence_cause` in place |
| 9 | `i9_corrected_spans.py` | `injuries_derived_corrected.csv` |

`i2` needs a visible Chrome window: solve the Cloudflare challenge once when
prompted, then pagination runs unattended.

## Labels and features (§2.3)

`l1_labels_and_features.py` → `model_cache.npz` with `y_next`, `y_pre`,
`cnt_log`, `days_log`, `tab_X` (145 features) and the split keys.

```bash
python l1_labels_and_features.py                     # 7-day horizon
python l1_labels_and_features.py --horizon-games 3   # next 3 team games
```

---

## Implementation notes

The scripts carry no inline comments. What is not self-evident in them is here.

**The header patch in `common.py` is load-bearing.** `nba_api` ships a 2019-era
Firefox user agent that `stats.nba.com` now silently blocks — requests time out
with an empty body rather than returning an error. `patch_headers()` overwrites
`NBAStatsHTTP.headers` at import time, which is what makes every call, including
the session `nba_api` builds lazily on first request, send a modern Chrome UA
plus `Origin`/`Referer`/`Sec-Fetch-*`. Remove it and nothing scrapes.

**The live CDN throttles with HTTP 403, not 429.** So in `i1_live_injuries.py` a
single 403 cannot be read as "this game predates coverage" — it is ambiguous
between absence and throttling. Only a game that 403s on every attempt is
recorded unavailable, and eight consecutive 403s trigger a cooldown and a fresh
session. An earlier version without this marked 608 games unavailable; 606 of
them returned data on retry.

**Two error strings mean no data, not a transient failure.**
`'NoneType' object has no attribute 'keys'` and
`Expecting value: line 1 column 1 (char 0)` are what `nba_api` raises when an
endpoint has no payload for a game. `call_endpoint` short-circuits on both
instead of burning five retries and three cooldowns per game.

**No-leakage in `s5` is enforced by the shift, not by convention.** Every rolling
and calendar feature groups by `PLAYER_ID`, applies `shift(1)`, and only then
rolls, so game *G* sees strictly earlier games. ACWR returns NaN when the chronic
window is zero, never 0 or inf.

**`y_pre` marks one game, deliberately.** Labelling every game before an eventual
same-season injury would give a single ankle sprain in game 60 roughly 40
positives, and would teach the model "this player has been healthy a while, he
is due". Only the immediately preceding game is positive.

## Reproduction status

**Exact.** `l1_labels_and_features.py` reproduces `y_next`, `y_pre`, `cnt_log`,
`days_log` and `tab_X` bit-for-bit against the arrays behind every result in the
paper: 175,349 player-games, 7,032 label events, 12,835 `y_next` positives,
`tab_X` shape (175349, 145). `i9_corrected_spans.py` reproduces
`injuries_derived_corrected.csv` exactly.

**Ported, not re-run.** `s1`–`s5`, `i1`–`i3` and `i5`–`i8` are the original
scripts with comments trimmed and the seven near-identical box-score scrapers
consolidated into one file. Logic, rename maps and column drops are unchanged.
Verifying them end to end would mean re-scraping ~86,000 games.

**Reconstructed, and not bit-exact.** `i4_normalise_sources.py` did not exist: the
three files the attribution step consumed arrived already normalised from a
preprocessing pass that is not in this repository, so the pipeline stopped one step
short of `injuries_derived.csv`. `i4` closes that gap, but it is the one script here
that does not reproduce what actually produced the paper's data. Checked against
`injuries_main.csv` on the one season of raw live data still on disk (2023-24), it
recovers **932 of 1,092** original records on an exact (player, date) match and
reproduces the body-part distribution closely. It emits **more** records, **1,398
against 1,092**, because it does not merge a run separated by a single played game;
`i5` then enforces the ≥2-game rule and matches attributions by date proximity.

Rebuilding the pipeline from scratch therefore yields an `injuries_derived.csv` that
differs from the committed one. That is expected, not a fault. Use the committed file
to reproduce the paper; treat `i4` as a faithful rebuild of a step whose original code
is gone.
