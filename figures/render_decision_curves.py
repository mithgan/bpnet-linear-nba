"""
Render Figure 3, the decision curves, from the stored calibration results.

Net benefit at a risk threshold t is

    (TP - w * FP) / n,   w = t / (1 - t),

so a model is worth using at that threshold only if its net benefit exceeds both
defaults: acting on every unit, and acting on none (which is zero by construction).
The curves are drawn against the better of those two.

Two units are shown because they answer different questions. Per cell is a
(player-game, body part) pair, which is what the model scores. Per player-game is what a
medical staff acts on, so a player counts once and is flagged when the risk at any body
part crosses the threshold; that probability is combined as 1 - prod(1 - p_s).

Everything comes from revision/results/calibration_d6keep.json (original label) and
calibration_ep_d6keep.json (episode-aware label), both written by revision/calibration.py.
No numbers are hard-coded here.

    python figures/render_decision_curves.py

writes figures/fig3_decision_curves.{pdf,png} and figures/figS_decision_curves_episode.{pdf,png}.
"""
import json
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, ticker  # noqa: E402

ROOT = os.environ.get(
    "BPNET_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "revision", "results")
FIGURE_DIR = os.path.join(ROOT, "figures")
FONT_DIR = os.path.join(FIGURE_DIR, "fonts")

SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24"]
INPUTS = "pre-game 35"
HEAD = "y_next"

# Label in the result file -> label in the figure. Order sets the legend and the z-order.
ARMS = [
    ("BPNet-Linear, recalibrated on hold", "BPNet-Linear",
     dict(color="#1f3b73", lw=1.7, zorder=5)),
    ("CB-long, recalibrated on hold", "CB-long (multi-task tree)",
     dict(color="#b5452b", lw=1.3, ls=(0, (5, 2)), zorder=4)),
    ("GLM unweighted, as fitted", "Pooled logistic regression",
     dict(color="#3b7a5a", lw=1.2, ls=(0, (4, 1.5, 1, 1.5)), zorder=3)),
    ("site base rate (no inputs)", "Body-part base rate (no inputs)",
     dict(color="#777777", lw=1.1, ls=(0, (1, 2)), zorder=2)),
]
UNITS = [
    ("cell", "Per cell (player-game and body part)"),
    ("player_game_any_site", "Per player-game (any body part)"),
]


def use_paper_font():
    """Set the paper's typeface if its file is beside this script, else a serif fallback."""
    for name in ("Lora-Regular.ttf", "Lora-regular.ttf"):
        path = os.path.join(FONT_DIR, name)
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            family = font_manager.FontProperties(fname=path).get_name()
            plt.rcParams["font.family"] = family
            return family
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Georgia", "Cambria", "DejaVu Serif"]
    return plt.rcParams["font.serif"][0]


def load(label):
    name = "calibration_d6keep.json" if label == "original" else "calibration_ep_d6keep.json"
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        sys.exit("missing result file: %s" % path)
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def series(res, arm, unit):
    """Mean over seasons of the model's net benefit and of acting on every unit."""
    thresholds = None
    model, act_all = [], []
    for season in SEASONS:
        rows = res["results"][INPUTS][season][HEAD][arm]["net_benefit"][unit]
        if thresholds is None:
            thresholds = [r["threshold"] for r in rows]
        model.append([r["model"] for r in rows])
        act_all.append([r["act_on_all"] for r in rows])
    return (np.array(thresholds),
            np.asarray(model).mean(0) * 1000.0,
            np.asarray(act_all).mean(0) * 1000.0)


def draw(label, outstem, title):
    res = load(label)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.1))

    for ax, (unit, panel_title) in zip(axes, UNITS):
        thresholds = None
        act_all = None
        curves = []
        for arm, name, style in ARMS:
            thresholds, model, act_all = series(res, arm, unit)
            curves.append((name, model, style))

        if unit == "cell":
            # Absolute net benefit: both defaults are visible, so plot them.
            for name, model, style in curves:
                ax.plot(thresholds * 100, model, label=name, **style)
            ax.plot(thresholds * 100, act_all, label="Act on every unit",
                    color="#222222", lw=0.9, alpha=0.65, zorder=1)
            ax.set_ylabel("Net benefit per 1,000 cells")
            ax.set_ylim(-0.4, 4.4)
        else:
            # Acting on every player dominates here, so plot the gain over the better
            # default; a curve at zero adds nothing to that default.
            floor = np.maximum(act_all, 0.0)
            for name, model, style in curves:
                ax.plot(thresholds * 100, model - floor, label=name, **style)
            ax.set_ylabel("Net benefit per 1,000 player-games,\nminus the better default")
            lo = min((m - floor).min() for _, m, _ in curves)
            hi = max((m - floor).max() for _, m, _ in curves)
            pad = max(0.35, 0.12 * (hi - lo))
            ax.set_ylim(lo - pad, hi + pad)
            ax.text(0.115, (hi + pad) * 0.30,
                    "every model sits on the default\nuntil the threshold reaches 3%",
                    fontsize=6.8, color="#666666", va="center", ha="left", linespacing=1.4)

        ax.axhline(0.0, color="black", lw=0.7, zorder=0)
        # A log scale adds its own decade labels, which collide with the thresholds we
        # actually evaluated, so both tick layers are set explicitly.
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(ticker.FixedLocator([0.1, 0.2, 0.5, 1, 2, 3, 5]))
        ax.xaxis.set_major_formatter(ticker.FixedFormatter(
            ["0.1", "0.2", "0.5", "1", "2", "3", "5"]))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())
        ax.set_xlim(0.1, 5)
        ax.set_xlabel("Risk threshold (%)")
        ax.set_title(panel_title, fontsize=8.5, pad=6)
        ax.grid(True, which="major", lw=0.3, alpha=0.45)
        ax.tick_params(labelsize=7.5)
        ax.yaxis.label.set_size(8)
        ax.xaxis.label.set_size(8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    axes[0].legend(loc="upper right", fontsize=6.8, frameon=False, handlelength=2.6,
                   borderaxespad=0.3)
    fig.suptitle(title, fontsize=8.5, y=1.015)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        path = os.path.join(FIGURE_DIR, "%s.%s" % (outstem, ext))
        fig.savefig(path, dpi=400, bbox_inches="tight")
        print("wrote", path)
    plt.close(fig)


def main():
    family = use_paper_font()
    plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.7,
                         "xtick.major.width": 0.7, "ytick.major.width": 0.7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    print("typeface:", family)
    draw("original", "fig3_decision_curves",
         "Decision curves, pre-game inputs, seven-day horizon, mean of four validation seasons")
    draw("episode", "figS_decision_curves_episode",
         "Decision curves, pre-game inputs, seven-day horizon, episode-aware label")


if __name__ == "__main__":
    main()
