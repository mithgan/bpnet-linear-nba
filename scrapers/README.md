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
from the per-endpoint checkpoint and retries failed games three times with
escalating cooldowns before leaving them missing.

Hustle begins 2016–17 and defensive matchups 2017–18; both are marked optional
so a missing season leaves NaN rather than failing.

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

The scripts carry no inline comments. Four things in them are not self-evident
and are recorded here instead.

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
endpoint has no payload for a game — hustle before 2016-17, defensive matchups
before 2017-18. `call_endpoint` short-circuits on both instead of burning five
retries and three cooldowns per game.

**No-leakage in `s5` is enforced by the shift, not by convention.** Every rolling
and calendar feature groups by `PLAYER_ID`, applies `shift(1)`, and only then
rolls, so game *G* sees strictly earlier games. Calendar windows shift before the
time-offset roll for the same reason. ACWR returns NaN when the chronic window is
zero, never 0 or inf.

**`y_pre` marks one game, deliberately.** Labelling every game before an eventual
same-season injury would give a single ankle sprain in game 60 roughly 40
positives, and would teach the model "this player has been healthy a while, he
is due". Only the immediately preceding game is positive, which yields one
positive per event and matches `y_next`'s granularity.

## Reproduction status

Three of these steps were checked against the files that produced the published
numbers, rather than only being ported.

**Exact.** `l1_labels_and_features.py` reproduces `y_next`, `y_pre`, `cnt_log`,
`days_log` and `tab_X` bit-for-bit against the cached arrays behind every result
in the paper — 175,349 player-games, 7,032 label events, 12,835 `y_next`
positives, `tab_X` shape (175349, 145). `i9_corrected_spans.py` reproduces
`injuries_derived_corrected.csv` exactly: 15,789 rows, 11,789 episodes,
`games_missed_corrected` identical on 100% of rows, and the 71 impossible
player-seasons still going to 0.

**Ported, not re-run.** `s1`–`s5`, `i1`–`i3` and `i5`–`i8` are the original
scripts with comments trimmed and the seven near-identical box-score scrapers
consolidated into one file. Logic, rename maps and column drops are unchanged.
Verifying them end to end would mean re-scraping ~86,000 games.

**Reconstructed.** `i4_normalise_sources.py` did not exist. The three files the
attribution step consumed (`injuries_2015_2016.csv`, `injuries_2017_2019.csv`,
`injuries_main.csv`) arrived already normalised from a preprocessing pass that
is not in this repository, so nothing here could rebuild them and the pipeline
stopped one step short of `injuries_derived.csv`.

`i4` closes that gap: it turns `i1`'s per-player-per-game rows and `i2`'s paired
records into the shared attribution schema. Checked against `injuries_main.csv`
on the one season of raw live data still on disk (2023-24, 99.8% game coverage),
it recovers **932 of 1,092 original records on an exact (player, date) match**
and reproduces the body-part distribution closely — Knee 0.219 vs 0.220, Ankle
0.211 vs 0.220, Back 0.092 vs 0.088. It emits more records (1,398 vs 1,092)
because it does not merge a run separated by a single played game; that is
harmless, since `i5` enforces the ≥2-game rule and matches attributions by date
proximity.

So `i4` is a faithful rebuild, not a bit-exact one. If the original
preprocessing notebook still exists, prefer it and treat `i4` as documentation
of what it did.

## Two notes for the methodology text

**Table 1 omits a third source.** 191 records carry the `official` tier, which
comes from the NBA official injury report PDFs (`i3` and `i8`), not from the
live feed. §2.2 already says the training set retains the "official, high or
medium" tiers, so the tier is described but its source is not. Worth a row in
Table 1 or a sentence in §2.2.

**`injuries_live_PARTIAL_2023_only.csv`** in `injury_data/` is the `i4`
validation output and covers 2023-24 only. It is deliberately named so `i5`/`i7`
cannot pick it up. Delete it once the full live scrape has been re-run.
