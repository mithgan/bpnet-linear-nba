# Graph variants explored during the project

Section 2.5 of the paper says 21 graph variants were explored, and that each variant and its printed
result is in this repository. This is that list.

**Read these results as history, not as evidence for the paper's conclusions.** They come from
exploratory notebooks (versions v55 to v60) that predate the paper's protocol:

- They use the original body-part labels, before the correction in `d6/`, and all 145 inputs,
  including the target game's statistics.
- They are not comparable with any number in `results/`.
- In v60 the CatBoost and EBBS models were stopped early on the validation season itself, which
  flatters both.

The graph models the paper does compare under its own protocol are BPNet-GAT and EBBS-anat in Table 5.

## How the 21 were counted

A variant counts if it passes information over a graph of body parts and was trained with a printed
result. Each distinct structure, depth or penalty counts once, at its first appearance. Graphs used
as controls (random and fully connected) are included. Other reasonable rules give between 16 and 26:
16 without the depth and penalty ablations, 26 if every rerun is a separate row.

## The rule for a win

Every notebook used the same one: at least 0.005 macro AUC better on at least 3 of 4 validation
seasons, on at least one of the two labels.

## Scores without a graph

Macro AUC, seven-day / pre-injury, by validation season.

| Control | Notebook | 2020-21 | 2021-22 | 2022-23 | 2023-24 |
|---|---|---|---|---|---|
| Baseline A | v55 | 0.7688 / 0.8247 | 0.7673 / 0.8196 | 0.7487 / 0.8030 | 0.7335 / 0.8102 |
| L-None (for the load-on-nodes models) | v56 | 0.7644 / 0.8200 | 0.7659 / 0.8134 | 0.7413 / 0.7926 | 0.7389 / 0.8076 |
| G-None (for the gated residual model) | v58 | 0.7721 / 0.8155 | 0.7689 / 0.8174 | 0.7450 / 0.7917 | 0.7462 / 0.8070 |
| CatBoost (for EBBS), mean of the four | v60 | 0.7701 / 0.8025 | | | |

## The 21 variants

The last column gives the notebook's printed verdict against a model with no graph, as seasons won on
the seven-day label and on the pre-injury label. "None printed" means the notebook reported no such
count.

| # | Notebook | Variant | What differs | 2020-21 | 2021-22 | 2022-23 | 2023-24 | Against no graph |
|---|---|---|---|---|---|---|---|---|
| 1 | v55 | D | 2-layer graph attention over the 26-edge anatomical graph | 0.7636 / 0.8153 | 0.7631 / 0.8139 | 0.7378 / 0.8042 | 0.7318 / 0.8091 | no season count; a test of whether it helps more in the smallest season was not confirmed |
| 2 | v55 | E | D with a learned weight per edge | 0.7635 / 0.8146 | 0.7642 / 0.8119 | 0.7366 / 0.8035 | 0.7280 / 0.8121 | pre-injury 0 of 4 (seven-day not printed) |
| 3 | v55 | D, 3 layers | deeper | 0.6688 / 0.7241 | | | 0.6558 / 0.7490 | none printed |
| 4 | v55 | D, 4 layers | deeper | 0.7395 / 0.7844 | | | 0.7051 / 0.7833 | none printed |
| 5 | v55 | Hybrid V1 | 5 fixed edges, the rest learned, L1 penalty 0.005 | 0.6984 / 0.7508 | 0.7474 / 0.7915 | 0.7276 / 0.7930 | 0.7172 / 0.8005 | 0 of 4, 0 of 4 |
| 6 | v55 | Hybrid V2 | 26 anatomical edges, 21 weights learned | 0.7634 / 0.8132 | 0.7631 / 0.8134 | 0.7355 / 0.8025 | 0.7279 / 0.8115 | 0 of 4, 0 of 4 |
| 7 | v55 | G | anatomical graph without its 3 weakest edges | 0.7508 / 0.8036 | | | 0.7142 / 0.8039 | none printed |
| 8 | v55 | I | 19 lower-body edges only | 0.7057 / 0.7710 | | | 0.6898 / 0.7814 | none printed |
| 9 | v55 | J | 26 random edges, same degrees (control) | 0.7530 / 0.8144 | | | 0.7206 / 0.8082 | none printed |
| 10 | v56 | V1, penalty 0.001 | Hybrid V1 with a lighter penalty | 0.6966 / 0.7478 | 0.7476 / 0.7930 | 0.7219 / 0.7906 | 0.7211 / 0.7999 | 0 of 4, 0 of 4 |
| 11 | v56 | V1, penalty 0.05 | Hybrid V1 with a heavier penalty | 0.6981 / 0.7516 | 0.7313 / 0.7802 | 0.7205 / 0.7842 | 0.6949 / 0.7826 | 0 of 4, 0 of 4 |
| 12 | v56 | V1, restricted | learned weights on anatomical edges only | 0.7658 / 0.8160 | 0.7622 / 0.8093 | 0.7365 / 0.8027 | 0.7213 / 0.8036 | 0 of 4, 0 of 4 |
| 13 | v56 | L-Anat | game context placed on each body part, then the anatomical graph | 0.7597 / 0.8150 | 0.7632 / 0.8103 | 0.7314 / 0.8033 | 0.7282 / 0.8141 | 0 of 4, 2 of 4 |
| 14 | v56 | L-Rand | as L-Anat, random graph (control) | 0.7532 / 0.8136 | 0.7561 / 0.8086 | 0.7254 / 0.7952 | 0.7275 / 0.8091 | none printed |
| 15 | v56 | L-Full | as L-Anat, fully connected graph (control) | 0.7073 / 0.7691 | 0.6665 / 0.7105 | 0.6961 / 0.7710 | 0.6560 / 0.7514 | none printed |
| 16 | v56 | L-Anat, 3 layers | deeper | 0.6796 / 0.7367 | | | 0.6542 / 0.7462 | none printed |
| 17 | v57 | AnatoGNN-Full | fully connected 2-layer graph attention | 0.6858 / 0.7380 | 0.7368 / 0.7800 | 0.6971 / 0.7646 | 0.6595 / 0.7468 | none printed |
| 18 | v58 | L-AnatSelf | L-Anat with self-loops | 0.7625 / 0.8133 | | | 0.7412 / 0.8104 | none printed |
| 19 | v58 | G-Anat | gated residual blocks, gate starting at zero | 0.7709 / 0.8153 | 0.7641 / 0.8193 | 0.7464 / 0.7946 | 0.7392 / 0.8076 | 0 of 4, 0 of 4 |
| 20 | v60 | EBBS-anat | CatBoost predictions smoothed over the anatomical graph | 0.7743 / 0.7892 | 0.7888 / 0.8124 | 0.7627 / 0.7981 | 0.7624 / 0.8122 | 0 of 4, 1 of 4 |
| 21 | v60 | EBBS-rand | as EBBS-anat, random graph (control) | 0.7725 / 0.7936 | 0.7793 / 0.8196 | 0.7700 / 0.7932 | 0.7668 / 0.8071 | none printed |

Variants 3, 4, 7, 8, 9, 16 and 18 were run on two seasons only.

## What the list supports

- None of the nine variants with a printed no-graph count met the rule for a win.
- Two were slightly ahead of their control on average. EBBS-anat averaged 0.7721 / 0.8030 against
  CatBoost's 0.7701 / 0.8025. L-Anat averaged 0.002 above L-None on the pre-injury label and was
  behind it on the seven-day label.
- EBBS-rand, on a random graph, averaged 0.7721 / 0.8034, so EBBS-anat's small gain is not evidence
  that the anatomy matters.
- The other twelve have no printed count of seasons won against a no-graph model. Where all four seasons are shown, their scores
  can be read against the controls above.
