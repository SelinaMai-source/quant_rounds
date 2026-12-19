"""Rebuild the permutation figure from aggregate S0 receipts only.

Run from the project root with python -m core.round45.plot.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

OUT = Path(__file__).resolve().parents[2] / "result/round45"
GROUPS = (
    ("RESID_LINEAR", "Linear residual", 50),
    ("R45_HF_W05", "HF blend · 5%", 10),
    ("R45_HF_W10", "HF blend · 10%", 10),
)
STAGES = (
    ("stage1", "2018–2025", .183, (1.24, 1.89), np.arange(1.3, 1.86, .1)),
    ("stage2", "1 Jan – 24 Jul 2026", .587, (-1.25, 1.88), np.arange(-1, 1.6, .5)),
)
POLICIES = (("native", "", "#08776D"), ("fixed", "_FIX", "#436CAA"))
INK, DIM, RULE = "#152C43", "#526578", "#CCD9E1"
SIGNAL, SEED = "#CD441D", "#793077"
WIDTH, HEIGHT, DPI = 19.4, 11.2, 144
AX_WIDTH, BOTTOM, TOP = .246, .223, .655
LANE = (TOP - BOTTOM) / 6
LEFT, RIGHT = .026, .974


def _read(out):
    def s0(name):
        data = pd.read_csv(out / name, float_precision="round_trip")
        return data[(data.fee == "S0") & data.period.isin(["stage1", "stage2"])]

    metrics = s0("metrics.csv").set_index(["period", "code"], verify_integrity=True)
    stats = s0("permutation.csv").set_index(["period", "code", "risk"], verify_integrity=True)
    registry = pd.read_csv(out / "multiple_testing_registry.csv").set_index("code")
    for suffix in ("", "_FIX"):
        if registry.at["RESID_LINEAR_N01" + suffix, "seed"] != 44191:
            raise ValueError("Unexpected prior shuffle")
    return metrics.sharpe, stats


def _receipt(values, stats, stage, code, n, risk, suffix):
    point = values.at[stage, code + suffix]
    draws = np.array([values.at[stage, f"{code}_N{i:02d}{suffix}"] for i in range(1, n + 1)])
    row = stats.loc[stage, code, risk]
    rank = 1 + np.count_nonzero(draws >= point)
    if not (row.status == "OK" and np.isfinite(draws).all() and np.isfinite(point)
            and row.n_null == row.n_valid == n and row["rank"] == rank
            and np.isclose(row.p_perm, rank / (1 + n)) and np.isclose(row.sharpe, point)
            and np.isclose(row["median"], np.median(draws))):
        raise ValueError(f"Inconsistent shuffle receipt for {stage} {code} {risk}")
    return point, draws, rank, row.p_perm


def _swarm(draws, point, limits, mark_seed):
    """Place markers in physical points, moving only vertically to avoid collisions."""
    scale = WIDTH * 72 * AX_WIDTH / (limits[1] - limits[0])
    x = draws * scale
    y = np.zeros(len(x))
    occupied = [(point * scale, 0., 7.0)]
    if mark_seed:
        occupied.append((x[0], 0., 7.2))
    neighbors = (np.abs(x[:, None] - x) < 6.8).sum(axis=1)
    for i in np.argsort(-neighbors, kind="stable"):
        if mark_seed and i == 0:
            continue
        choices = [0.]
        for xx, yy, radius in occupied:
            distance = 3.25 + radius
            if abs(xx - x[i]) < distance:
                height = np.sqrt(distance**2 - (xx - x[i])**2)
                choices.extend((yy + height, yy - height))
        y[i] = next(
            pos for pos in sorted(choices, key=abs)
            if all((xx - x[i])**2 + (yy - pos)**2 >= (radius + 3.25)**2 - 1.e-8
                   for xx, yy, radius in occupied)
        )
        occupied.append((x[i], y[i], 3.25))
    if np.max(np.abs(y)) + 3.25 > LANE * HEIGHT * 36:
        raise ValueError("Overcrowded shuffle lane")
    return y / (HEIGHT * 72)


def _number(x):
    return f"{x:.3f}".replace("-", "−")


def _figure(values, stats):
    fig = Figure(figsize=(WIDTH, HEIGHT), dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)

    def label(x, y, text, size=12, color=INK, *, bold=False, align="left"):
        fig.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                 fontweight="bold" if bold else "normal")

    def line(x0, y0, x1, y1, color=RULE, weight=.85, style="solid"):
        fig.add_artist(Line2D([x0, x1], [y0, y1], color=color, lw=weight,
                              linestyle=style, transform=fig.transFigure, zorder=-2))

    def symbol(x, shape, color, text, size):
        fig.add_artist(Line2D([x], [.798], marker=shape, markersize=size, color=color,
                              linestyle="none", transform=fig.transFigure))
        label(x + .012, .798, text, 12)

    label(LEFT, .953, "ROUND 45     /     PERMUTATION AUDIT", 11.5, POLICIES[0][2], bold=True)
    label(RIGHT, .953, "S0 FEES    ·    ANNUALIZED SHARPE", 11.5, DIM, bold=True, align="right")
    first = stats.loc["stage2", "RESID_LINEAR", "native"]
    title = ("Residual Sharpe beats all 50 shuffles in the 2026 sample"
             if first["rank"] == 1 else "Annualized Sharpe against within-day shuffles")
    label(LEFT, .903, title, 27, bold=True)
    blend_ranks = [stats.at[(stage, code, risk), "rank"]
                   for risk, _, _ in POLICIES for stage, *_ in STAGES
                   for code, _, _ in GROUPS[1:]]
    subtitle = (
        "The two high-frequency blends lead their shuffles in 2018–2025. "
        "In the shorter 2026 sample they rank 5th and 10th out of 11."
        if blend_ranks == [1, 1, 5, 10] * 2 else
        "Each dot represents a within-day shuffle. Sharpe ranks include the observed signal."
    )
    label(LEFT, .852, subtitle, 15, DIM)

    symbol(LEFT + .005, "D", SIGNAL, "Observed signal", 9)
    symbol(.185, "o", POLICIES[0][2], "Native-risk shuffle", 7)
    symbol(.351, "o", POLICIES[1][2], "Fixed-risk shuffle", 7)
    symbol(.517, "*", SEED, "Prior shuffle (seed 44191)", 14)
    line(.730, .785, .730, .811, DIM, 1.7, (0, (3, 2)))
    label(.742, .798, "R7 reference", 12)
    label(RIGHT, .798, "Scales differ by stage", 11.5, DIM, align="right")
    line(LEFT, .762, RIGHT, .762, INK, 1.15)

    fig.add_artist(Rectangle((LEFT, TOP - 4*LANE), RIGHT - LEFT, 2*LANE,
                             color="#F2F6F8", transform=fig.transFigure, zorder=-4))
    for i in (0, 2, 4, 6):
        line(LEFT, TOP - i*LANE, RIGHT, TOP - i*LANE)
    line(.573, .742, .573, .185)
    label(LEFT + .005, .682, "SIGNAL", 10.5, DIM, bold=True)
    label(.125, .682, "SIZING", 10.5, DIM, bold=True)
    for i, (_, name, n) in enumerate(GROUPS):
        center = TOP - (2*i + 1)*LANE
        label(LEFT + .005, center + .014, name, 12.8, bold=True)
        label(LEFT + .005, center - .014, f"{n} shuffles", 11.7, DIM)
        for j, (risk, _, color) in enumerate(POLICIES):
            label(.125, center + (.5-j)*LANE, risk.title(), 12, color, bold=True)

    for k, (stage, dates, left, limits, ticks) in enumerate(STAGES, 1):
        ref = values.at[stage, "R7_REF"]
        ax = fig.add_axes([left, BOTTOM, AX_WIDTH, TOP - BOTTOM], facecolor="none")
        ax.set(xlim=limits, ylim=(BOTTOM, TOP), yticks=[])
        ax.spines[:].set_visible(False)
        ax.set_xticks(ticks, labels=[f"{x:.1f}".replace("-", "−") for x in ticks])
        ax.tick_params(axis="x", labelsize=11, pad=8, colors=DIM, length=0)
        ax.grid(axis="x", color="#D7E1E8", linewidth=.8)
        ax.axvline(ref, color=DIM, linestyle=(0, (3, 2.5)), lw=1.55)
        ref_pos = left + AX_WIDTH * (ref - limits[0]) / (limits[1] - limits[0])
        label(left, .724, f"Stage {k}    /    {dates}", 16, bold=True)
        label(left, .682, "ANNUALIZED SHARPE", 10.5, DIM, bold=True)
        label(ref_pos, .682, "R7  " + _number(ref), 11, DIM, bold=True, align="center")
        cols = (left + .278, left + .326, left + .368)
        for col, name in zip(cols, ["OBS.", "RANK", "p"], strict=True):
            label(col, .682, name, 11, DIM, bold=True, align="center")
        for i, (code, _, n) in enumerate(GROUPS):
            for j, (risk, suffix, color) in enumerate(POLICIES):
                point, draws, rank, p = _receipt(values, stats, stage, code, n, risk, suffix)
                if min(point, draws.min()) < limits[0] or max(point, draws.max()) > limits[1]:
                    raise ValueError("A plotted value is outside the registered axis range")
                y = TOP - (i*2 + j + .5)*LANE
                ax.axhline(y, color="#DEE7ED", lw=.8, zorder=0)
                seed = code == "RESID_LINEAR"
                offset = _swarm(draws, point, limits, seed)
                start = int(seed)
                ax.scatter(draws[start:], y + offset[start:], s=34, color=color,
                           edgecolor="white", linewidth=.4, zorder=4)
                if seed:
                    ax.scatter(draws[0], y, s=215, color=SEED, marker="*",
                               edgecolor="white", linewidth=.7, zorder=5)
                ax.scatter(point, y, s=98, color=SIGNAL, marker="D",
                           edgecolor="white", linewidth=1.1, zorder=6)
                label(cols[0], y, _number(point), 12.6, SIGNAL, bold=True, align="center")
                label(cols[1], y, f"{rank}/{n+1}", 12.4, align="center")
                label(cols[2], y, _number(p), 12.4, align="center")

    seed_sharpe = values.at["stage2", "RESID_LINEAR_N01"]
    label(LEFT, .144, "Prior shuffle", 12.3, SEED, bold=True)
    seed_note = ", the highest of 50" if seed_sharpe == first.maximum else ""
    label(.144, .144,
          f"Within-day shuffle 44191 reached {_number(seed_sharpe)} in 2026{seed_note} "
          f"under native sizing. The observed residual reached {_number(first.sharpe)}.", 12.3)
    label(LEFT, .101, "Sizing", 12.3, bold=True)
    label(.144, .101, "Native sizing recalculates each daily risk multiplier. Fixed sizing "
          "uses R7’s multiplier path. Both stages start in cash.", 12.3)
    label(LEFT, .058, "Permutation p", 12.3, bold=True)
    label(.144, .058, "One-sided p = (1 + shuffles at least as high) / (1 + shuffles). "
          "With ten shuffles the minimum is 0.091. Values are unadjusted.", 12.3)
    return fig


def run(out: Path = OUT):
    out = Path(out)
    with mpl.rc_context({"font.family": "DejaVu Sans", "text.usetex": False}):
        figure = _figure(*_read(out))
        figure.savefig(out / "permutation.png", dpi=DPI, facecolor="white")
        figure.clear()


if __name__ == "__main__":
    run()
