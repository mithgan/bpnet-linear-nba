"""
Render Figure 3, the decision curves, from the stored calibration results.

Net benefit at a risk threshold t is

    (TP - w * FP) / n,   w = t / (1 - t),

so a policy is worth adopting at that threshold only if its net benefit beats both defaults:
acting on every unit, and acting on none (which is zero by construction).  Both defaults are
drawn, as a decision curve normally shows them.

Two units are shown because they answer different questions.  Per cell is a (player-game, body
part) pair, which is what the model scores.  Per player-game is what a medical staff acts on, so a
player counts once and is flagged when the risk at any body part crosses the threshold; that
probability is combined as 1 - prod(1 - p_s).

Everything comes from revision/results/calibration_d6keep.json (original label) and
calibration_ep_d6keep.json (episode-aware label), both written by revision/calibration.py.
No numbers are hard-coded here, the panel subtitles included.

    python figures/render_decision_curves.py            # with the figure title, as drawn for talks
    python figures/render_decision_curves.py --no-title # title left to the manuscript caption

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
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = os.environ.get(
    "BPNET_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "revision", "results")
FIGURE_DIR = os.path.join(ROOT, "figures")
FONT_DIR = os.path.join(FIGURE_DIR, "fonts")

SEASONS = ["2020-21", "2021-22", "2022-23", "2023-24"]
INPUTS = "pre-game 35"
HEAD = "y_next"
TIE = 0.01          # net benefit per 1,000 below which two policies are called indistinguishable

# Label in the result file -> label in the figure. Order sets the legend and the z-order.
ARMS = [
    ("BPNet-Linear, recalibrated on hold", "BPNet-Linear",
     dict(color="#2b5d9e", marker="o", ms=4.2, lw=1.8, zorder=6)),
    ("CB-long, recalibrated on hold", "CB-long (multi-task tree)",
     dict(color="#c4573a", marker="s", ms=4.0, lw=1.5, ls=(0, (5, 2)), zorder=5)),
    ("GLM unweighted, as fitted", "Pooled logistic regression",
     dict(color="#4a9068", marker="^", ms=4.2, lw=1.4, ls=(0, (4, 1.5, 1, 1.5)), zorder=4)),
    ("site base rate (no inputs)", "Body-part base rate (no inputs)",
     dict(color="#8d7bb0", marker="D", ms=3.4, lw=1.3, ls=(0, (1, 2)), zorder=3)),
]
UNITS = [
    ("cell", "Per body part and game", "Net benefit per 1,000 cells"),
    ("player_game_any_site", "Per player-game", "Net benefit per 1,000 player-games"),
]
TITLES = {"original": "Is the model worth acting on?",
          "episode": "Is the model worth acting on? (episode-aware label)"}


def use_paper_font():
    """Set the paper's typeface if its files are beside this script, else a serif fallback.

    Every face in the directory is registered, not just the regular one, or the bold panel
    titles fall back to regular weight and matplotlib warns about it.
    """
    family = None
    for name in sorted(os.listdir(FONT_DIR) if os.path.isdir(FONT_DIR) else []):
        if not name.lower().endswith(".ttf"):
            continue
        path = os.path.join(FONT_DIR, name)
        font_manager.fontManager.addfont(path)
        if name.lower().startswith("lora-regular"):
            family = font_manager.FontProperties(fname=path).get_name()
    if family:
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
    """Mean over seasons of the policy net benefit and of acting on every unit, per 1,000."""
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


def subtitle(thresholds, curves, act_all):
    """The panel's one statistic, read off the curves rather than written by hand.

    The comparison is against the better default at each threshold, which is acting on everyone
    while that is positive and acting on no one once it is not. Kept to one short line, since a
    sentence here collides with the neighbouring panel.
    """
    best_default = np.maximum(act_all, 0.0)
    margins = np.vstack([c - best_default for c in curves.values()])
    best_at = margins.max(0)
    ahead = best_at > TIE
    pct = thresholds * 100.0
    if not ahead.any():
        return "Never beats the better default"
    i = int(best_at.argmax())
    gain = "best margin %+.2f at %g%%" % (best_at[i], pct[i])
    if ahead.all():
        return "Beats both defaults throughout; " + gain
    # Where no model is ahead it is tied with whichever default is better there, and that is not
    # always the same one: at low thresholds it is acting on everyone, at high thresholds acting
    # on no one. Naming a single default would be wrong in one panel or the other, so the range
    # where a model is genuinely ahead is reported instead.
    lo, hi = pct[ahead].min(), pct[ahead].max()
    span = "%g%%" % lo if lo == hi else "%g%% to %g%%" % (lo, hi)
    return "Ahead only from %s; %s" % (span, gain)


def draw(label, outstem, show_title=True):
    res = load(label)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.7))
    handles = labels = None

    for ax, (unit, panel_name, ylabel) in zip(axes, UNITS):
        curves, act_all, thresholds = {}, None, None
        for arm, name, _ in ARMS:
            thresholds, model, act_all = series(res, arm, unit)
            curves[name] = model
        # Acting on everyone goes down first and wide, so that a model lying exactly on top of it
        # reads as coinciding with it rather than hiding it. Per player-game they do coincide.
        ax.plot(thresholds * 100, act_all, label="Act on all", color="#9aa3ad",
                lw=4.2, solid_capstyle="round", zorder=1)
        for arm, name, style in ARMS:
            ax.plot(thresholds * 100, curves[name], label=name, **style)
        ax.axhline(0.0, color="#444444", lw=1.1, zorder=2, label="Act on none")

        ax.set_title("%s\n%s" % (panel_name, subtitle(thresholds, curves, act_all)),
                     fontsize=9, fontweight="bold", pad=9)
        ax.set_xlabel("Threshold probability (%)", fontsize=8.5)
        ax.set_ylabel(ylabel, fontsize=8.5)

        # Thresholds are spaced by decade, so a log axis spaces the seven evaluated points
        # evenly; both tick layers are set explicitly or the decade labels collide with them.
        ax.set_xscale("log")
        ax.set_xlim(0.09, 5.6)
        ax.xaxis.set_major_locator(ticker.FixedLocator(list(thresholds * 100)))
        ax.xaxis.set_major_formatter(ticker.FixedFormatter(
            [("%g" % t) for t in thresholds * 100]))
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.xaxis.set_minor_formatter(ticker.NullFormatter())

        span = max(act_all.max(), max(c.max() for c in curves.values()))
        floor = min(0.0, act_all.min(), min(c.min() for c in curves.values()))
        floor = max(floor, -0.45 * span)          # keep the act-on-all dive from flattening the rest
        ax.set_ylim(floor - 0.06 * span, span * 1.10)

        ax.grid(True, which="major", color="#c8c8c8", ls=(0, (3, 3)), lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8, direction="out", length=3)
        for side in ax.spines.values():
            side.set_linewidth(0.8)
            side.set_color("#555555")
        handles, labels = ax.get_legend_handles_labels()

    if show_title:
        fig.suptitle(TITLES[label], fontsize=11.5, fontweight="bold", y=0.985)
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8,
               frameon=False, handlelength=2.6, columnspacing=2.0, bbox_to_anchor=(0.5, -0.015))
    fig.tight_layout(rect=(0.012, 0.115, 0.988, 0.955 if show_title else 1.0))
    fig.patch.set_facecolor("white")
    fig.add_artist(Rectangle((0.004, 0.004), 0.992, 0.992, transform=fig.transFigure,
                             fill=False, edgecolor="#3a3a3a", lw=1.1, zorder=1000))

    for ext in ("pdf", "png"):
        path = os.path.join(FIGURE_DIR, "%s.%s" % (outstem, ext))
        fig.savefig(path, dpi=400, facecolor="white", bbox_inches="tight", pad_inches=0.12)
        print("wrote", path)
    plt.close(fig)


def main():
    show_title = "--no-title" not in sys.argv[1:]
    family = use_paper_font()
    plt.rcParams.update({"font.size": 8.5, "axes.linewidth": 0.8,
                         "xtick.major.width": 0.8, "ytick.major.width": 0.8,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    print("typeface:", family, "| figure title:", "on" if show_title else "off")
    draw("original", "fig3_decision_curves", show_title)
    draw("episode", "figS_decision_curves_episode", show_title)


if __name__ == "__main__":
    main()
