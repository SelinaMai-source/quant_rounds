"""Rebuild the permutation figure from aggregate S0 receipts only.

Run from the project root with python -m core.round46.plot.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from core.round44.stats import holm

OUT = Path(__file__).resolve().parents[2] / "result/round46"
GROUPS = (
    ("R46_PURE2_HF_W03", "HF blend · 3%", "Two features"),
    ("R46_PURE2_HF_W05", "HF blend · 5%", "Two features"),
    ("R46_RESID_OPEN_HHI", "Reopens + HHI", "Linear residual"),
    ("R46_RESID_RIDGE3", "Ridge", "Three features"),
)
N = 50
STAGES = (("stage1", "2018–2025", 0.170), ("stage2", "1 Jan – 24 Jul 2026", 0.580))
POLICIES = (("native", "", "#08776D"), ("fixed", "_FIX", "#436CAA"))
INK, DIM, RULE = "#152C43", "#526578", "#CCD9E1"
SIGNAL = "#CD441D"
WIDTH, HEIGHT, DPI = 21.0, 12.8, 144
AX_WIDTH, BOTTOM, TOP = 0.214, 0.201, 0.690
LANE = (TOP - BOTTOM) / 8
LEFT, RIGHT = 0.026, 0.974


def _read(out):
    def s0(name):
        data = pd.read_csv(out / name, float_precision="round_trip")
        return data[(data.fee == "S0") & data.period.isin(["stage1", "stage2"])]

    metrics = s0("metrics.csv").set_index(["period", "code"], verify_integrity=True)
    stats = s0("permutation.csv").set_index(["period", "code", "risk"], verify_integrity=True)
    for risk, _, _ in POLICIES:
        rows = stats.xs(risk, level="risk")
        if len(rows) != 8 or not rows.perm_holm_size.eq(8).all():
            raise ValueError("Expected eight tests in each sizing family")
        np.testing.assert_allclose(rows.p_perm_holm, holm(rows.p_perm, 8), atol=1e-12, rtol=0)
    return metrics.sharpe, stats


def _scale(values):
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite annualized Sharpe")
    lo, hi = min(values), max(values)
    pad = 0.070 * max(0.1, hi - lo)
    limits = lo - pad, hi + pad
    ticks = MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]).tick_values(*limits)
    ticks = ticks[(ticks > lo - pad) & (ticks < hi + pad)]
    decimals = 1 if np.allclose(ticks, np.round(ticks, 1)) else 2
    labels = [f"{v:.{decimals}f}".replace("-", "−") for v in ticks]
    return limits, ticks, labels


def _receipt(values, stats, stage, code, n, risk, suffix):
    point = values.at[stage, code + suffix]
    draws = np.array([values.at[stage, f"{code}_N{i:02d}{suffix}"] for i in range(1, n + 1)])
    row = stats.loc[stage, code, risk]
    rank = 1 + np.count_nonzero(draws >= point)
    if not (
        row.status == "OK"
        and np.isfinite(draws).all()
        and np.isfinite(point)
        and row.n_null == row.n_valid == n
        and row["rank"] == rank
        and np.isclose(row.p_perm, rank / (1 + n))
        and np.isclose(row.sharpe, point)
        and np.isclose(row["median"], np.median(draws))
    ):
        raise ValueError(f"Inconsistent shuffle receipt for {stage} {code} {risk}")
    return point, draws, rank, row.p_perm, row.p_perm_holm


def _swarm(draws, point, limits, radius):
    """Place markers in physical points, moving only vertically to avoid collisions."""
    scale = WIDTH * 72 * AX_WIDTH / (limits[1] - limits[0])
    x = draws * scale
    y = np.zeros(len(x))
    occupied = [(point * scale, 0.0, 7.0)]
    neighbors = (np.abs(x[:, None] - x) < 2 * radius).sum(axis=1)
    for i in np.argsort(-neighbors, kind="stable"):
        choices = [0.0]
        for xx, yy, r in occupied:
            distance = radius + r
            if abs(xx - x[i]) < distance:
                height = np.sqrt(distance**2 - (xx - x[i]) ** 2)
                choices.extend((yy + height, yy - height))
        y[i] = next(
            pos
            for pos in sorted(choices, key=abs)
            if all(
                (xx - x[i]) ** 2 + (yy - pos) ** 2 >= (r + radius) ** 2 - 1.0e-8
                for xx, yy, r in occupied
            )
        )
        occupied.append((x[i], y[i], radius))
    return y


def _layout(values):
    # A single marker diameter across both stages preserves visual comparability.
    lanes, scales = {}, {}
    for stage, _, _ in STAGES:
        scales[stage] = _scale(values.loc[stage].to_numpy())
        for code, *_ in GROUPS:
            for risk, suffix, _ in POLICIES:
                observed = values.at[stage, code + suffix]
                draws = np.array(
                    [values.at[stage, f"{code}_N{i:02d}{suffix}"] for i in range(1, N + 1)]
                )
                lanes[stage, code, risk] = (draws, observed, scales[stage][0])
    for radius in np.arange(3.15, 0.25, -0.15):
        offsets = {key: _swarm(*values, radius) for key, values in lanes.items()}
        if max(np.max(np.abs(v)) for v in offsets.values()) + radius < LANE * HEIGHT * 36 - 1:
            return scales, {k: v / (HEIGHT * 72) for k, v in offsets.items()}, (1.8 * radius) ** 2
    raise ValueError("Overcrowded shuffle lane")


def _number(x):
    return f"{x:.3f}".replace("-", "−")


def _figure(values, stats):
    fig = Figure(figsize=(WIDTH, HEIGHT), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, text, size=12, color=INK, *, bold=False, align="left"):
        fig.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    def line(x0, y0, x1, y1, color=RULE, weight=0.85, style="solid"):
        fig.add_artist(
            Line2D(
                [x0, x1],
                [y0, y1],
                color=color,
                lw=weight,
                linestyle=style,
                transform=fig.transFigure,
                zorder=-2,
            )
        )

    def symbol(x, shape, color, text, size):
        fig.add_artist(
            Line2D(
                [x],
                [0.813],
                marker=shape,
                markersize=size,
                color=color,
                linestyle="none",
                transform=fig.transFigure,
            )
        )
        label(x + 0.012, 0.813, text, 12)

    label(LEFT, 0.953, "ROUND 46     /     PERMUTATION AUDIT", 11.5, POLICIES[0][2], bold=True)
    label(RIGHT, 0.953, "S0 FEES    ·    ANNUALIZED SHARPE", 11.5, DIM, bold=True, align="right")
    scales, offsets, dot_area = _layout(values)
    label(LEFT, 0.908, "Annualized Sharpe against 50 within-day shuffles", 27, bold=True)
    wins = sum(
        all(values.at[stage, code] > values.at[stage, "R7_REF"] for stage, *_ in STAGES)
        for code, *_ in GROUPS
    )
    label(
        LEFT,
        0.861,
        f"With native sizing, {wins} of 4 signals beat R7 in both stages. "
        "Even a first-place finish has a Holm-adjusted p-value of at least 0.157.",
        15,
        DIM,
    )

    symbol(LEFT + 0.005, "D", SIGNAL, "Observed signal", 9)
    symbol(0.185, "o", POLICIES[0][2], "Native-risk shuffle", 7)
    symbol(0.351, "o", POLICIES[1][2], "Fixed-risk shuffle", 7)
    line(0.535, 0.800, 0.535, 0.826, DIM, 1.7, (0, (3, 2)))
    label(0.547, 0.813, "R7 reference", 12)
    label(0.691, 0.813, "50 dots per row", 12, DIM)
    label(RIGHT, 0.813, "Scales differ by stage", 11.5, DIM, align="right")
    line(LEFT, 0.784, RIGHT, 0.784, INK, 1.15)

    for row in (4, 8):
        fig.add_artist(
            Rectangle(
                (LEFT, TOP - row * LANE),
                RIGHT - LEFT,
                2 * LANE,
                color="#F2F6F8",
                transform=fig.transFigure,
                zorder=-4,
            )
        )
    for i in (0, 2, 4, 6, 8):
        line(LEFT, TOP - i * LANE, RIGHT, TOP - i * LANE)
    line(0.565, 0.763, 0.565, 0.165)
    label(LEFT + 0.005, 0.714, "SIGNAL", 10.5, DIM, bold=True)
    label(0.119, 0.714, "SIZING", 10.5, DIM, bold=True)
    for i, (_, name, detail) in enumerate(GROUPS):
        center = TOP - (2 * i + 1) * LANE
        label(LEFT + 0.005, center + 0.014, name, 12.8, bold=True)
        label(LEFT + 0.005, center - 0.014, detail, 11.7, DIM)
        for j, (risk, _, color) in enumerate(POLICIES):
            label(0.119, center + (0.5 - j) * LANE, risk.title(), 12, color, bold=True)

    for k, (stage, dates, left) in enumerate(STAGES, 1):
        limits, ticks, ticklabels = scales[stage]
        ref = values.at[stage, "R7_REF"]
        ax = fig.add_axes([left, BOTTOM, AX_WIDTH, TOP - BOTTOM], facecolor="none")
        ax.set(xlim=limits, ylim=(BOTTOM, TOP), yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_xticks(ticks, labels=ticklabels)
        ax.tick_params(axis="x", labelsize=11, pad=8, colors=DIM, length=0)
        ax.grid(axis="x", color="#D7E1E8", linewidth=0.8)
        ax.axvline(ref, color=DIM, linestyle=(0, (3, 2.5)), lw=1.55)
        label(left, 0.751, f"Stage {k}    /    {dates}", 16, bold=True)
        label(left, 0.714, "ANNUALIZED SHARPE", 10.5, DIM, bold=True)
        label(left + AX_WIDTH, 0.714, "R7  " + _number(ref), 11, DIM, bold=True, align="right")
        cols = (left + 0.241, left + 0.285, left + 0.328, left + 0.371)
        for col, name in zip(cols, ["OBS.", "RANK", "Raw p", "Holm p"], strict=True):
            label(col, 0.714, name, 11, DIM, bold=True, align="center")
        for i, (code, *_) in enumerate(GROUPS):
            for j, (risk, suffix, color) in enumerate(POLICIES):
                point, draws, rank, p, adj = _receipt(values, stats, stage, code, N, risk, suffix)
                if min(point, draws.min()) < limits[0] or max(point, draws.max()) > limits[1]:
                    raise ValueError("A plotted value is outside the registered axis range")
                y = TOP - (i * 2 + j + 0.5) * LANE
                ax.axhline(y, color="#DEE7ED", lw=0.8, zorder=0)
                ax.scatter(
                    draws,
                    y + offsets[stage, code, risk],
                    s=dot_area,
                    color=color,
                    edgecolor="white",
                    linewidth=0.35,
                    zorder=4,
                )
                ax.scatter(
                    point,
                    y,
                    s=98,
                    color=SIGNAL,
                    marker="D",
                    edgecolor="white",
                    linewidth=1.1,
                    zorder=6,
                )
                label(cols[0], y, _number(point), 12.6, SIGNAL, bold=True, align="center")
                label(cols[1], y, f"{rank}/{N + 1}", 12.4, align="center")
                label(cols[2], y, _number(p), 12.4, align="center")

                label(cols[3], y, _number(adj), 12.4, align="center")

    label(LEFT, 0.126, "Sizing", 12.3, bold=True)
    label(
        0.137,
        0.126,
        "Native sizing recalculates the risk multiplier daily. Fixed sizing reuses R7’s daily multiplier. Both stages start in cash.",
        12.3,
    )
    label(LEFT, 0.087, "Raw p", 12.3, bold=True)
    label(
        0.137,
        0.087,
        "Each dot represents one shuffle. The one-sided p-value is (1 + shuffles at least as high as the observed signal) / 51.",
        12.3,
    )
    label(LEFT, 0.048, "Holm p", 12.3, bold=True)
    label(
        0.137,
        0.048,
        "Holm correction covers four signals across both stages, separately for each sizing policy. The minimum adjusted p-value is 8 / 51.",
        12.3,
    )
    return fig


def run(out: Path = OUT):
    out = Path(out)
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.usetex": False}):
        figure = _figure(*_read(out))
        figure.savefig(out / "permutation.png", dpi=DPI, facecolor="white")
        figure.clear()


if __name__ == "__main__":
    run()
