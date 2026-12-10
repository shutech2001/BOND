import csv
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from scipy.special import ndtr, ndtri

from bond import BondPlan, plan_bond
from bond_study.designs import Design, designs

ALPHA = 0.025
ALLOCATIONS = ((120, "1:1", "#0072B2"), (160, "2:1", "#D55E00"), (180, "3:1", "#009E73"))
EXTERNAL_SIZES = ((480, "-"), (120, "--"))
TABLE_COLUMNS = (
    "panel",
    "design",
    "allocation",
    "n_current_control",
    "n_current_treatment",
    "n_external_control",
    "target_effect",
    "alpha",
    "method",
    "kappa",
    "rho",
    "delta_over_target",
    "delta",
    "metric",
    "value",
)


def plan(design: Design, kappa: float, fixed_discount: float | None = None) -> BondPlan:
    return plan_bond(
        sizes=design.sizes,
        arms=(0, 1, 0),
        contrast=(-1, 1),
        radii=kappa * design.target,
        target=design.target,
        planning_variances=design.planning_variances,
        alpha=ALPHA,
        discounts=fixed_discount,
    )


def plot_design(ax_discount, ax_power, catalogue, writer):
    radius = np.arange(301) / 600  # Includes 1/4, 1/3 and 3/8 exactly.
    for n_treatment, allocation, color in ALLOCATIONS:
        for n_external, linestyle in EXTERNAL_SIZES:
            design = catalogue[f"alloc_normal_{n_treatment}_{n_external}"]
            plans = [plan(design, k) for k in radius]
            discounts = [p.discounts[2] for p in plans]
            powers = [p.planning_power for p in plans]
            for panel, metric, values in (
                ("a", "likelihood_discount", discounts),
                ("b", "power_lower_bound", powers),
            ):
                for k, value in zip(radius, values, strict=True):
                    writer.writerow(
                        (
                            panel,
                            design.id,
                            allocation,
                            *design.sizes,
                            design.target,
                            ALPHA,
                            "BOND",
                            k,
                            k * design.target,
                            "",
                            "",
                            metric,
                            value,
                        )
                    )
            line = dict(
                color=color, linestyle=linestyle, linewidth=1.35 if n_external == 480 else 0.95
            )
            ax_discount.plot(radius, discounts, **line)
            ax_power.plot(radius, powers, **line)
            if n_external == 480:
                current_control, current_treatment, _ = design.sizes
                stop = current_treatment / (2 * (current_control + current_treatment))
                ax_discount.plot(
                    stop,
                    0.0,
                    marker="o",
                    ms=4,
                    color=color,
                    markeredgewidth=0.65,
                    markeredgecolor="white",
                    zorder=4,
                )
                ax_power.annotate(
                    allocation,
                    (0.5, powers[-1]),
                    xytext=(1, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=6.2,
                )

    handles = [
        Line2D([], [], color=color, lw=1.35, label=allocation)
        for _, allocation, color in ALLOCATIONS
    ]
    handles.extend(
        Line2D([], [], color=".45", lw=1.2, ls=style, label=f"{size} external")
        for size, style in EXTERNAL_SIZES
    )
    ax_discount.legend(handles=handles, loc="upper right")
    for ax in (ax_discount, ax_power):
        ax.set(xlim=(0, 0.5), xticks=(0, 0.2, 0.4), xlabel=r"Radius, $\kappa=\rho/\theta_\star$")
    ax_discount.set(
        title="(a) Borrowing",
        ylabel=r"Likelihood discount $\lambda$",
        ylim=(-0.02, 1.04),
        yticks=np.arange(6) / 5,
    )
    ax_power.set(
        title="(b) Guaranteed power",
        ylabel="Power lower bound",
        ylim=(0.45, 0.95),
        yticks=np.arange(5, 10) / 10,
    )


def plot_null(ax, design, writer):
    # Delta is historical minus current control mean. Under H0 the mean
    # contrast is -w*Delta and the robust test subtracts the allowance w*rho.
    x = np.arange(-360, 181) / 600
    series = (
        ("Full pooling", "Full pooling", 0.0, 1.0, "#4A4A4A", "-", 1.35),
        ("BOND", r"BOND, $\kappa=1/12$", 1 / 12, None, "#D55E00", "-", 1.35),
        ("BOND", r"BOND, $\kappa=1/6$", 1 / 6, None, "#D55E00", ":", 1.35),
        ("Current-only", "Current-only", 0.0, 0.0, "#888888", "-", 0.7),
    )
    for method, label, kappa, fixed, color, style, width in series:
        p = plan(design, kappa, fixed)
        drift = -p.weights[2] * (x * design.target)
        error = ndtr(ndtri(ALPHA) + (drift - p.bias_allowance) / p.planning_se)
        ax.plot(x, error, label=label, color=color, ls=style, lw=width)
        if fixed is None:
            ax.plot(
                -kappa,
                ALPHA,
                marker="o",
                ms=4,
                color=color,
                markeredgewidth=0.65,
                markeredgecolor="white",
                zorder=4,
            )
        for xx, value in zip(x, error, strict=True):
            writer.writerow(
                (
                    "c",
                    design.id,
                    "2:1",
                    *design.sizes,
                    design.target,
                    ALPHA,
                    method,
                    kappa if fixed is None else "",
                    kappa * design.target if fixed is None else "",
                    xx,
                    xx * design.target,
                    "type_i_error",
                    value,
                )
            )
    ax.set(
        title="(c) Type I error, 2:1",
        xlabel=r"Discrepancy, $\Delta/\theta_\star$",
        ylabel="Type I error",
        xlim=(x[0], x[-1]),
        ylim=(0.0, 0.5),
        xticks=[-0.50, -0.25, 0, 0.25],
        yticks=np.arange(6) / 10,
    )
    ax.legend(loc="upper right")


def generate(outdir: str | Path) -> None:
    """Write the 5.6-inch vector figure and plotted values."""
    figures, tables = Path(outdir) / "figures", Path(outdir) / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    catalogue = designs()
    style = {
        "font.family": "DejaVu Sans",
        "font.size": 6.5,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.4,
        "axes.titlelocation": "left",
        "axes.labelpad": 1.6,
        "axes.titlepad": 5,
        "axes.linewidth": 0.55,
        "axes.edgecolor": ".62",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": ".88",
        "grid.linewidth": 0.45,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.fontsize": 6.0,
        "legend.frameon": False,
        "legend.handlelength": 1.8,
        "legend.handletextpad": 0.42,
        "legend.borderaxespad": 0.22,
        "legend.labelspacing": 0.19,
        "pdf.fonttype": 42,
    }
    with rc_context(style), (tables / "figure1_design.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(TABLE_COLUMNS)
        fig = Figure(figsize=(5.6, 2.45))
        axes = fig.subplots(1, 3)
        fig.subplots_adjust(left=0.077, bottom=0.15, right=0.989, top=0.91, wspace=0.41)
        plot_design(axes[0], axes[1], catalogue, writer)
        plot_null(axes[2], catalogue["alloc_normal_160_480"], writer)
        fig.savefig(
            figures / "bond_design.pdf", metadata={"Title": "Design-stage behaviour of BOND"}
        )
