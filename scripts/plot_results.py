"""Redraw the paper's figures and main tables from the bundled numeric results."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle

DATA = Path(__file__).resolve().parents[1] / "results"
INK, MUTED, GRID = "#142c40", "#53687b", "#dee7ef"
BLUE, RED, GREEN, GOLD, VIOLET = "#156aab", "#c74b3a", "#008473", "#be7615", "#7957a4"
BLUES = LinearSegmentedColormap.from_list("residual", ["#f7fbfe", "#8ac2df", "#084675"])
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "pdf.fonttype": 42,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titleweight": "medium",
    "axes.titlesize": 11,
    "axes.edgecolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "legend.fontsize": 9,
}


def load(name, **filters):
    with (DATA / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return [
            r for r in csv.DictReader(stream) if all(r[k] == str(v) for k, v in filters.items())
        ]


def values(rows, key="residual", **filters):
    return [float(r[key]) for r in rows if all(r[k] == str(v) for k, v in filters.items())]


def curve(rows, x="readout", y="residual"):
    """Return ordered abscissae, seed means and the observed seed range."""
    groups = {}
    for row in rows:
        groups.setdefault(float(row[x]), []).append(float(row[y]))
    depths = sorted(groups)
    scores = np.array([groups[d] for d in depths])
    return np.array(depths), scores.mean(axis=1), scores.min(axis=1), scores.max(axis=1)


def transfer(rows):
    steps = sorted({int(r["readout"]) for r in rows})
    matrix = [[mean(values(rows, target=k, readout=j)) for j in steps] for k in steps]
    return steps, np.array(matrix)


def heatmap(ax, matrix, steps, title, ylabel="Unlearning loop"):
    ax.grid(False)
    img = ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=1)
    ax.set_xticks(range(len(steps)), steps)
    ax.set_yticks(range(len(matrix)), steps if len(matrix) == len(steps) else [*steps, "Mix"])
    ax.tick_params(length=0, pad=5)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set(xlabel="Read at loop", ylabel=ylabel)
    ax.set_title(title, pad=10)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for (i, j), residual in np.ndenumerate(matrix):
        color = "white" if residual > 0.72 else INK
        ax.text(j, i, f"{residual:.2f}", ha="center", va="center", color=color)
        ax.add_patch(
            Rectangle((j - 0.5, i - 0.5), 1, 1, edgecolor="white", fill=False, linewidth=2)
        )
    for i in range(len(steps)):
        ax.add_patch(Rectangle((i - 0.46, i - 0.46), 0.92, 0.92, fill=False, edgecolor=INK, lw=1.4))
    return img


def matrix_panels(families=False):
    if families:
        fig, axes = plt.subplots(1, 4, figsize=(13.8, 3.9), layout="constrained")
        groups = {
            "Huginn": "Huginn-3.5B",
            "Parcae": "Parcae-1.3B",
            "Dory": "Dory1.0-4B",
            "Inkling": "Inkling 2 Mini Varloop",
        }
    else:
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 7.7), layout="constrained")
        groups = {name: name for name in ("NPO", "SimNPO", "RMU", "GradDiff")}
    for ax, (key, title) in zip(axes.flat, groups.items(), strict=True):
        rows = load("families", model=key) if families else load("objectives", method=key)
        steps, arr = transfer(rows)
        img = heatmap(ax, arr, steps, title, "NPO at loop" if families else "Unlearning loop")
    fig.colorbar(img, ax=axes, shrink=0.8, aspect=28, label="Residual knowledge", ticks=[0, 0.5, 1])
    return fig


def block(ax, x, y, label, color):
    ax.text(
        x,
        y,
        label,
        color="white",
        ha="center",
        va="center",
        weight="medium",
        fontsize=11,
        bbox={"boxstyle": "round,pad=.37", "ec": "none", "fc": color},
    )


def arrow(ax, x, x2, y):
    ax.annotate(
        "", xy=(x2, y), xytext=(x, y), arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 1.2}
    )


def overview():
    fig, (a, b, c) = plt.subplots(
        1, 3, figsize=(13.4, 3.9), gridspec_kw={"width_ratios": [1, 0.9, 1.05]}
    )
    fig.subplots_adjust(top=0.76, bottom=0.16, left=0.02, right=0.98, wspace=0.34)
    a.set(xlim=(-0.6, 3.6), ylim=(-0.3, 3.7))
    a.axis("off")
    a.text(1.5, 3.52, "Shared weights", ha="center", color=MUTED)
    for k in range(4):
        block(a, k, 2.9, r"$\theta$", BLUE)
        if k < 3:
            arrow(a, k + 0.2, k + 0.8, 2.9)
            a.text(k + 0.5, 3.04, f"$h_{k + 1}$", ha="center")
        a.text(k, 2.3, f"Loop {k + 1}", ha="center", color=MUTED, fontsize=9)
        for y, enabled in [(1.3, k == 3), (0, True)]:
            a.text(
                k,
                y,
                f"$\\mathcal{{L}}_{k + 1}$" if enabled else "–",
                ha="center",
                va="center",
                bbox={
                    "boxstyle": "round,pad=.34",
                    "fc": "#d3eae6" if enabled else "#eef2f6",
                    "ec": "none",
                },
            )
    for y, label in [(1.82, "NPO@4"), (0.55, "LoopNPO")]:
        a.text(1.5, y, label, color=GREEN, weight="medium", ha="center")
    steps, mat = transfer(load("objectives", method="NPO"))
    profiles = {
        "NPO@4": load("objectives", method="NPO", target=4),
        "NPO@1": load("objectives", method="NPO", target=1),
        "Mixture NPO": load("loopnpo", method="Mixture NPO"),
        "LoopNPO": load("loopnpo", method="LoopNPO"),
    }
    heatmap(b, np.vstack([mat, curve(profiles["Mixture NPO"])[1]]), steps, "")
    for (name, rows), color, mark in zip(
        profiles.items(), [BLUE, RED, VIOLET, GREEN], "osD^", strict=True
    ):
        x, avg, lo, hi = curve(rows)
        c.fill_between(x, lo, hi, color=color, alpha=0.13, linewidth=0)
        c.plot(x, avg, color=color, marker=mark, label=name, lw=2, ms=5)
    c.set(xlabel="Read at loop", ylabel="Residual knowledge", xticks=steps, ylim=(-0.015, 0.47))
    c.legend(loc="lower center", bbox_to_anchor=(0.5, 0.95), ncol=2, handlelength=1.3)
    for ax, title in zip(
        (a, b, c),
        [
            "(a) Shared weights, evolving states",
            "(b) Single-loop transfer",
            "(c) Joint supervision",
        ],
        strict=True,
    ):
        pos = ax.get_position()
        fig.text((pos.x0 + pos.x1) / 2, 0.95, title, ha="center", weight="medium", fontsize=12)
    return fig


def schematic():
    fig, ax = plt.subplots(figsize=(6.8, 1.85))
    ax.set(xlim=(-0.46, 1.46), ylim=(-0.6, 0.68))
    ax.axis("off")
    for start, stop, col in [
        (-0.44, 0, GRID),
        (0, 0.45, GREEN),
        (0.45, 1, "#a5d0e6"),
        (1, 1.44, GRID),
    ]:
        ax.plot([start, stop], [0, 0], color=col, lw=7, solid_capstyle="butt")
    for x, name, symbol, caption, col in [
        (0, "Retain", r"\theta_r", "0", INK),
        (0.45, "Unlearned", r"\theta", "Item score", GREEN),
        (1, "Original", r"\theta_0", "1", INK),
    ]:
        ax.plot(x, 0, "o", ms=9, mec="white", mew=1, color=col)
        ax.text(x, 0.19, name + "\n" + rf"$\ell_j({symbol};x)$", ha="center", color=col)
        ax.text(x, -0.22, caption, ha="center", color=col)
    for x, label in [(-0.29, "Clip to 0"), (1.29, "Clip to 1")]:
        ax.text(x, 0.14, label, ha="center", fontsize=9, color=MUTED)
    ax.text(0.5, -0.55, "Answer log-probability at loop $j$", ha="center")
    return fig


def wmdp():
    fig, axes = plt.subplots(1, 5, figsize=(10, 3.1), sharey=True)
    fig.subplots_adjust(wspace=0.1, top=0.73, bottom=0.2, left=0.08, right=0.99)
    legend = []
    for ax, target in zip(axes, ("1", "2", "3", "4", "all"), strict=True):
        rows = load("wmdp", target=target)
        ax.set_title("RMU@" + target if target != "all" else "All loops")
        ax.set(ylim=(25, 80), xticks=[1, 2, 3, 4], yticks=[25, 50, 75])
        lo, hi = (0.5, 4.5) if target == "all" else (int(target) - 0.5, int(target) + 0.5)
        ax.axvspan(lo, hi, color="#edf1f5", zorder=-1)
        for task, offset, dark, light in [
            ("WMDP-bio", -0.2, RED, "#ddd7ef"),
            ("MMLU", 0.2, MUTED, "#f6df9f"),
        ]:
            if ax == axes[0]:
                legend.extend(
                    [
                        Patch(fc=dark, label=task + " after RMU"),
                        Patch(fc=light, label=task + " decrease"),
                    ]
                )
            for j in range(1, 5):
                acc = mean(values(rows, "unlearned_pct", task=task, readout=j))
                ref = mean(values(rows, "original_pct", task=task, readout=j))
                ax.bar(j + offset, acc, width=0.39, color=dark)
                ax.bar(j + offset, max(ref - acc, 0), bottom=acc, width=0.39, color=light)
    axes[0].set_ylabel("Accuracy (%)")
    fig.text(0.53, 0.032, "Read at loop", ha="center")
    fig.legend(handles=legend, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1))
    return fig


def draw_table(ax, columns, body, widths=None):
    ax.axis("off")
    t = ax.table(cellText=body, colLabels=columns, colWidths=widths, loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(10)
    t.scale(1, 1.55)
    for (row, col), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        if row == 0:
            cell.set_facecolor(INK)
            cell.get_text().set_color("white")
        else:
            cell.set_facecolor("#ecf4f9" if row % 2 else "#f7fafc")
            if col == 0:
                cell.get_text().set_ha("left")


def tying():
    fig, (ax, tab) = plt.subplots(1, 2, figsize=(8.5, 3), gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.18, top=0.82, wspace=0.1)
    ax.set(
        xlabel="Unlearning step",
        ylabel="Residual knowledge",
        xticks=range(0, 131, 26),
        yticks=[0, 0.25, 0.5, 0.75, 1],
        ylim=(-0.025, 1.03),
    )
    for setting, color in [("tied", BLUE), ("untied", RED)]:
        rows = load("weight_tying", setting=setting)
        for depth, ls in [(1, "-"), (4, "--")]:
            steps, avg, lo, hi = curve(rows, "step", f"residual_{depth}")
            ax.fill_between(steps, lo, hi, color=color, alpha=0.17, linewidth=0)
            ax.plot(steps, avg, color=color, ls=ls, lw=2, label=f"{setting.title()}, loop {depth}")
    fig.legend(loc="upper center", ncol=4)
    body = []
    for key in ("tied", "untied", "matched"):
        rows = load("update_norm", setting=key)
        body.append(
            [
                key.title(),
                f"{mean(values(rows, 'relative_norm')):.1%}",
                *[f"{mean(values(rows, 'residual_' + j)):.3f}" for j in "14"],
            ]
        )
    draw_table(tab, ["Setting", "Norm", "$r_1$", "$r_4$"], body, [0.32, 0.25, 0.215, 0.215])
    return fig


def substitutions(transplant=False):
    fig, ax = plt.subplots(figsize=(6.75, 3.2))
    ax.axis("off")
    ax.set(xlim=(-0.65, 6), ylim=(-1.15, 4.85))
    ax.text(1.5, 4.45, "Block at each loop", ha="center", weight="medium")
    ax.text(4.93, 4.45, "Loop-4 residual", ha="center", weight="medium")
    columns = ("RMU@1", "NPO@4") if transplant else ("Ouro", "Dory")
    routes = ["UUUU", "UUOO", "OOUU", "PUUU"] if transplant else ["UUUU", "OOUU", "OOOU", "UUUO"]
    rows = load("state_transplant" if transplant else "block_replay")
    colors = {"U": BLUE, "O": MUTED, "P": GOLD}
    names = {"U": "Unlearned block", "O": "Original block", "P": "Pretrained state"}
    for i, label in enumerate(["1", "2", "3", "4", *columns]):
        ax.text(i if i < 4 else i + 0.42, 3.82, label, ha="center", color=MUTED)
    for index, route in enumerate(routes):
        y = 3 - index
        for j, letter in enumerate(route):
            block(ax, j, y, letter, colors[letter])
            if j < 3:
                arrow(ax, j + 0.23, j + 0.77, y)
        for j, label in enumerate(columns):
            filt = {"method" if transplant else "model": label}
            val = mean(values(rows, "residual_4", route=route, **filt))
            fmt = ".2f" if transplant else ".3f"
            ax.text(
                j + 4.42,
                y,
                format(val, fmt),
                ha="center",
                va="center",
                color="white" if val > 0.7 else INK,
                bbox={"boxstyle": "round,pad=.39", "facecolor": BLUES(val), "edgecolor": "none"},
            )
    handles = [
        Patch(fc=colors[l], label=l + "  " + names[l]) for l in ("UOP" if transplant else "UO")
    ]
    ax.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        bbox_to_anchor=(0.5, -0.055),
        handlelength=1,
    )
    fig.subplots_adjust(left=0.025, right=0.99, top=0.99, bottom=0.04)
    return fig


def reinjection():
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.45), layout="constrained")
    rows = load("reinjection")
    for ax, title in zip(
        axes, ["(a) Cross-loop residual", "(b) Loop 1 → 2 carry-over"], strict=True
    ):
        ax.set(title=title, xlabel=r"Re-injection $\kappa$", xticks=[0, 1, 1.5, 2, 2.5, 3, 4])
        ax.xaxis.set_major_formatter("{x:g}")
    a, b = axes
    a.set(ylabel="Residual knowledge", ylim=(-0.02, 0.85))
    b.set(ylabel=r"$\|\tilde{z}_2-z_2\|_2 / \|\delta_1\|_2$", ylim=(-0.05, 1.9))
    a.axhline(0.1, color=MUTED, ls=":", lw=1)
    b.axhline(1, color=MUTED, ls=":", lw=1)
    b.text(4, 1.05, "Unchanged magnitude", ha="right", color=MUTED, fontsize=9)
    for ax, metric, label, color, mark in [
        (a, "residual_1_to_5", "1 → 5", BLUE, "o"),
        (a, "residual_5_to_1", "5 → 1", RED, "s"),
        (b, "gain_1_to_2", None, GREEN, "o"),
    ]:
        x, avg, lo, hi = curve(rows, "kappa", metric)
        if ax is a:
            ax.fill_between(x, lo, hi, color=color, alpha=0.18, linewidth=0)
        # The two leftmost settings have high language modeling perplexity.
        ax.plot(x[:3], avg[:3], ":", color=MUTED, lw=1)
        ax.plot(x[:2], avg[:2], ls="none", marker=mark, ms=5, mfc="white", mec=color)
        ax.plot(
            x[2:],
            avg[2:],
            lw=1.7,
            color=color,
            marker=mark,
            ms=4,
            mec="white",
            mew=0.4,
            label=label,
        )
    a.legend(loc="upper right")
    return fig


def huginn():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.6), gridspec_kw={"width_ratios": [2.35, 1]})
    fig.subplots_adjust(left=0.08, bottom=0.16, top=0.79, right=0.99, wspace=0.3)
    a.set(
        xscale="log",
        xlabel="(a) Evaluation loop (log scale)",
        ylabel="Residual knowledge",
        ylim=(-0.025, 1.04),
        yticks=[0, 0.25, 0.5, 0.75, 1],
    )
    a.set_xticks([1, 2, 4, 8, 16, 32, 64], labels=["1", "2", "4", "8", "16", "32", "64"])
    a.minorticks_off()
    arms = ["4-8-16-32", "1-2-4", "1-32", "1-4-32", "1-2-4-8", "1-2-4-32"]
    for arm, color, marker in zip(
        arms, [MUTED, RED, VIOLET, GOLD, GREEN, BLUE], "o^vsDP", strict=True
    ):
        x, avg, lo, hi = curve(load("huginn", supervised=arm))
        # Depth is one-based. Mark exactly the supervised physical iterations.
        marks = [int(k) - 1 for k in arm.split("-")]
        a.fill_between(x, lo, hi, color=color, alpha=0.12, linewidth=0)
        a.plot(
            x,
            avg,
            lw=1.8,
            marker=marker,
            markevery=marks,
            ms=6,
            mec="white",
            mew=0.4,
            label=arm.replace("-", ", "),
            color=color,
        )
    a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.015), ncol=3, columnspacing=1.25)
    b.set(
        title="Supervised loops {1, 2, 4, k}",
        xlabel="(b) Deepest supervised loop k",
        ylabel="Maximum residual",
        ylim=(0, 0.54),
        xticks=[5, 6, 7, 8],
    )
    for k in range(5, 9):
        worst = max(curve(load("huginn", supervised=f"1-2-4-{k}"))[1])
        b.bar(k, worst, 0.64, color=BLUE if worst > 0.1 else GREEN)
        b.text(k, max(0.1, worst) + 0.017, f"{worst:.3f}", ha="center", fontsize=9)
    for ax in (a, b):
        ax.axhline(0.1, color=INK, lw=1, ls=":")
    return fig


def paper_table(name):
    rows = load(name)
    if name == "mixture":
        # Keep the typeset Retain column. See docs/results.md for the SimNPO check.
        cols = ["Unlearning", "L1", "L2", "L3", "L4", "Mix", "Retain"]
        body = [
            [
                r["method"],
                *[f"{float(r['residual_' + j]):.2f}" for j in ["1", "2", "3", "4", "mix"]],
                r["printed_retain"],
            ]
            for r in rows
        ]
        widths = [0.30, 0.11, 0.11, 0.11, 0.11, 0.11, 0.15]
    elif name == "injection":
        cols = ["Injection loss", "Model", "$n_1$", "$r_1$", "$r_4$"]
        body = [
            [
                r["injection"],
                r["model"],
                r["n_measurable_1"],
                *[f"{float(r['residual_' + j]):.2f}" for j in "14"],
            ]
            for r in rows
        ]
        widths = [0.33, 0.25, 0.14, 0.14, 0.14]
    elif name == "scaling":
        cols = ["Scale", "$r_1$", "$r_4$", "Unclipped $r_4$", "Retain", "RA", "ΔMMLU (pp)"]
        body = [
            [
                r["alpha"],
                f"{float(r['residual_1']):.2f}",
                f"{float(r['residual_4']):.2f}",
                f"{float(r['unclipped_4']):+.2f}",
                f"{float(r['retain_ratio']):.2f}",
                f"{float(r['ra_ratio']):.2f}",
                f"{float(r['delta_mmlu_pp']):+.1f}",
            ]
            for r in rows
        ]
        widths = [0.11, 0.10, 0.10, 0.22, 0.14, 0.11, 0.22]
    else:
        cols = ["Model", "Supervision", "Max residual", "Min Retain", "Min RA"]
        body = []
        for r in rows:
            val = float(r["max_residual"])
            body.append(
                [
                    r["model"],
                    "Last loop" if r["supervision"] == "last" else "All loops",
                    f"{val:.2f}" if val >= 0.01 else "<0.01",
                    f"{float(r['min_retain_ratio']):.2f}",
                    f"{float(r['min_ra_ratio']):.2f}",
                ]
            )
        widths = [0.22, 0.21, 0.21, 0.19, 0.17]
    fig, ax = plt.subplots(figsize=(7.4, 0.45 * (len(rows) + 1)))
    fig.subplots_adjust(left=0.01, right=0.99)
    draw_table(ax, cols, body, widths)
    return fig


def render(output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    figures = [
        overview,
        schematic,
        matrix_panels,
        wmdp,
        lambda: matrix_panels(True),
        tying,
        substitutions,
        lambda: substitutions(True),
        reinjection,
        huginn,
    ]
    tables = ["mixture", "injection", "scaling", "coverage"]

    def save(fig, stem):
        for suffix in ("pdf", "png"):
            fig.savefig(
                output_dir / f"{stem}.{suffix}", bbox_inches="tight", pad_inches=0.1, dpi=300
            )
        plt.close(fig)

    with plt.rc_context(STYLE):
        for i, plot in enumerate(figures, 1):
            save(plot(), f"figure{i:02d}")
        for i, table in enumerate(tables, 1):
            save(paper_table(table), f"table{i:02d}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/figures"))
    args = parser.parse_args()
    render(args.output_dir)
    print(f"Saved 10 figures and 4 tables as PDF and PNG in {args.output_dir}")
