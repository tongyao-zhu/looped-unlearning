"""Keep the optional CSV plots aligned with the paper's figure numbers."""

import pytest

pytest.importorskip("matplotlib")
from scripts import plot_results as plots


def test_paper_figures_are_protected(tmp_path, monkeypatch):
    monkeypatch.setattr(plots, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="original paper figures"):
        plots.render(plots.ROOT / "assets" / "figures")


def test_analysis_figures_and_huginn_trajectories(tmp_path, monkeypatch):
    # Inspect the artists before rasterization. Avoid writing a second set of figures.
    figures = {}

    def capture(fig, path, **kwargs):
        if path.suffix == ".pdf" and path.stem.startswith("figure"):
            figures[path.stem] = fig

    monkeypatch.setattr(plots.plt.Figure, "savefig", capture)
    plots.render(tmp_path)
    assert len(figures) == 10
    assert "Re-injection" in figures["figure08"].axes[0].get_xlabel()
    assert "RMU@1" in {t.get_text() for t in figures["figure10"].axes[0].texts}

    early, deepest = figures["figure09"].axes
    for ax, targets, peaks in [
        (early, [[4, 8, 16, 32], [1, 32], [1, 4, 32], [1, 2, 4, 32]], [0.96, 0.43, 0.26, 0.04]),
        (deepest, [[1, 2, 4, k] for k in range(5, 9)], [0.46, 0.26, 0.14, 0.08]),
    ]:
        lines, _ = ax.get_legend_handles_labels()
        assert len(ax.collections) == 4  # One seed range per curve.
        for line, supervised, peak in zip(lines, targets, peaks, strict=True):
            assert list(line.get_xdata()) == list(range(1, 65))
            assert list(line.get_xdata()[line.get_markevery()]) == supervised
            assert round(max(line.get_ydata()), 2) == peak
