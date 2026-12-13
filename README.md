# BPNet-Linear — code and data

Code and data for *Interpretable Per-Body-Part Injury Prediction in the NBA: How Close a Linear
Model Comes*.

**The paper's numbers are in `revision/`.** `revision/README.md` lists the file behind each table
and figure. The notebook, the reference run and the label counts described below are the original
submission, which used all 145 inputs and uncorrected labels, so their scores are higher than the
paper's.

## Quick start (original submission)

Open `notebooks/bpnet-linear.ipynb`. It downloads the released dataset and walks
the originally submitted analysis: labels, all sixteen architectures, the rolling-origin
protocol, calibration, and the tables.

```bash
pip install -r requirements.txt
jupyter lab notebooks/bpnet-linear.ipynb
```

To re-render the architecture figures (Figure 1 and the per-model diagrams):

```bash
python figures/render_paper_figures.py
```

The renderer executes the architecture cells straight out of the notebook rather
than redefining them, so the figures cannot drift from the code that produced
the numbers. It needs Graphviz on the system path in addition to the Python
packages.

## Data

Both tables the notebook reads are committed here, gzipped. `pd.read_csv` decompresses
`.csv.gz` by extension inference, so no code change and no extra dependency.

| path | gzipped | contents |
|---|---|---|
| `data/game_level_stats_2015_2025.csv.gz` | 64.3 MB | 10 seasons of player-games, 161 columns. The 7 modelling seasons are 175,349 rows over 1,187 players. |
| `data/injuries_derived.csv.gz` | 0.4 MB | 15,789 absence spans with `body_part`, `body_part_confidence`, `absence_cause`. |

Of the 15,789 absences, 7,032 carry a body part in the taxonomy at the `official`,
`high`, or `medium` confidence tiers, and those are the ones the models see. 8,010 carry
a body part at any tier; 978 fall to a lower tier and 7,779 are unattributed.

`data/provenance/` (7.9 MB) holds the inputs to the injury derivation, so the three-source
attribution can be audited without re-scraping 86,000 games: ten season game logs, the two
ProSports attribution files, the live-feed attribution file, and the parsed official injury
reports. `official_report_reasons.csv.gz` is the fuller set of parsed reports that the corrected
labels are checked against.

Running `scrapers/l1_labels_and_features.py` against these reproduces the published label
arrays bit for bit:

```
y_next positives 12,835     y_pre positives 5,123     tab_X (175349, 145)
```

The raw scraped box-score archive (157 MB) is not redistributed. It is regenerable by
`scrapers/s2_boxscores.py` and is already merged into the feature table.

## Revision (October 2026)

`revision/` holds the analyses the paper reports. They use pre-game inputs, corrected body-part
labels and an episode-aware outcome. It also holds the corrected label files, the results, and the
21 exploratory graph variants (`revision/graph_variants.md`).

## Provenance and terms

The feature table is derived from `stats.nba.com` and `cdn.nba.com` via `nba_api`; the
injury records come from ProSports Transactions and from the NBA's published official
injury reports. Those sources set their own terms of use, which this repository does not
relicense. The code is MIT licensed; see `LICENSE`.
