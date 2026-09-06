# A Linear Model Suffices — code and data

## Quick start

Open `notebooks/bpnet-linear.ipynb`. It downloads the released dataset and walks
the whole paper: labels, all sixteen architectures, the rolling-origin protocol,
calibration, and the tables.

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

The two files the notebook consumes are published as a release asset,
`bpnet-dataset.zip`, rather than tracked here. The game-level table is 221 MB,
over GitHub's per-file limit, and both files are derived from third-party
sources whose terms govern redistribution.

| file | rows | contents |
|---|---|---|
| `game_level_stats_2015_2025.csv` | 175,349 in the modelling window | player-games, 2017-18 through 2023-24, 1,187 players, 145 modelling features |
| `injuries_derived.csv` | 15,789 | box-score-derived absence spans with `body_part`, `body_part_confidence`, `absence_cause` |

Of the 15,789 absences, 7,032 carry a body part in the taxonomy at the
`official`, `high`, or `medium` confidence tiers, and those are the ones the
models see. 8,010 carry a body part at any tier; 978 fall to a lower tier and
7,779 are unattributed.

Labelling `l1_labels_and_features.py` against those two files reproduces the
published arrays bit for bit:

```
y_next positives 12,835     y_pre positives 5,123     tab_X (175349, 145)
```

A second release asset, `bpnet-provenance.zip`, carries the intermediate injury
sources (the live feed, the transaction log, the parsed official report PDFs,
and the per-season game logs) so the derivation can be re-run without
re-scraping 86,000 games.
