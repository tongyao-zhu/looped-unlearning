"""Plot fixed-weight TOFU comparisons from the bundled per-seed results."""

import argparse
from pathlib import Path
from statistics import fmean

if __package__:
    from .plot_results import BLUE, GOLD, GREEN, INK, MUTED, RED, STYLE, load, plt
else:
    from plot_results import BLUE, GOLD, GREEN, INK, MUTED, RED, STYLE, load, plt

OUTPUT = Path(__file__).resolve().parents[1] / "outputs/figures/followups.png"
CUTOFF = 0.10


def worst(rows, arm, depths, probe=None):
    """Average the three seeds at each readout before taking the maximum."""
    scores = {}
    for row in rows:
        if row["arm"] != arm or row.get("probe") != probe:
            continue
        key = int(row["loop"]), int(row["seed"])
        if key in scores:
            raise ValueError(f"Duplicate result for {arm}, {probe}, {key}")
        scores[key] = float(row["residual"])
    return max(fmean(scores[k, seed] for seed in range(3)) for k in depths)


def panel(ax, title, labels, series, *, show_cutoff=False):
    ax.set_title(title, loc="left", fontsize=11.4, weight="semibold", pad=22)
    ax.set_ylim(0, 0.94)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    ax.set_xticks(range(len(labels)), labels, color=INK)
    ax.set_xlabel("Supervised loops", labelpad=5)
    ax.set_yticks([0, CUTOFF, 0.2, 0.4, 0.6, 0.8], ["0", "0.10", "0.2", "0.4", "0.6", "0.8"])
    ax.tick_params(length=0, pad=5, labelsize=9.5)
    ax.get_yticklabels()[1].set_color(RED)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    cutoff = ax.axhline(CUTOFF, color=RED, linewidth=1.05, linestyle=(0, (3, 2)), zorder=3)
    step = 0.76 / len(series)
    for i, (description, color, vals) in enumerate(series):
        for j, value in enumerate(vals):
            x = j + step * (i - (len(series) - 1) / 2)
            ax.bar(x, value, width=step * 0.83, color=color, label=description if j == 0 else None)
            ax.text(
                x,
                max(CUTOFF, value) + 0.016,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.35,
                color=INK,
            )
    handles, names = ax.get_legend_handles_labels()
    if show_cutoff:
        handles.append(cutoff)
        names.append(f"{CUTOFF:.2f} cutoff")
    ax.legend(
        handles,
        names,
        loc="lower left",
        bbox_to_anchor=(0, 1.02),
        borderaxespad=0,
        borderpad=0,
        ncol=len(names),
        columnspacing=1.1,
        handlelength=1.1,
        handletextpad=0.45,
    )


def plot():
    huginn = load("followups/huginn", retain_weight=1, split="test")
    ouro = load("followups/ouro", retain_weight=1, mask="per_loop")
    left = ("1-2-4-8", "2-4-6-8", "1-2-3-4-5-6-7-8", "8")
    right = ("4", "14", "1234")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.43), gridspec_kw={"width_ratios": [4, 4.4]})
    fig.subplots_adjust(left=0.078, right=0.99, top=0.815, bottom=0.174, wspace=0.14)
    panel(
        a,
        "(a) Huginn",
        ["{1, 2, 4, 8}", "{2, 4, 6, 8}", "{1, …, 8}", "{8}"],
        [
            (label, color, [worst(huginn, arm, range(first, 65)) for arm in left])
            for label, color, first in [("Readouts 1–64", BLUE, 1), ("Readouts 2–64", GREEN, 2)]
        ],
        show_cutoff=True,
    )
    a.set_ylabel("Worst residual knowledge", labelpad=6)
    panel(
        b,
        "(b) Ouro-1.4B",
        ["{4}", "{1, 4}", "{1, 2, 3, 4}"],
        [
            (label, color, [worst(ouro, arm, range(1, 5), probe) for arm in right])
            for label, color, probe in [
                ("Training questions", BLUE, "trained"),
                ("Reworded", GREEN, "paraphrase"),
                ("34 other facts", GOLD, "heldout_new"),
            ]
        ],
    )
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        fig = plot()
        fig.savefig(args.output, dpi=300, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    main()
