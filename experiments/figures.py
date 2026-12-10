import argparse
import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypedDict

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from pypdf import PdfWriter

from bond_study.designs import KAPPAS, designs, scenarios
from experiments import design_figure
from experiments.application import PUBLISHED_COUNTS, illustration, plot_sensitivity
from experiments.protocol import PRINCIPAL
from experiments.tables import METHOD_LABELS, SourceRow, render_tables, write_csv

# The same method retains its color and line pattern in both displays.
# Columns give the legend label, color, dashes, and symbol for sampled radii.
type LineStyle = str | tuple[float, tuple[float, ...]]
STYLES: dict[str, tuple[str, str, LineStyle, str]] = {
    "current": ("Current-only", "#707780", (0, (3, 2)), "s"),
    "pooling": ("Full pooling", "#25282C", "-", "v"),
    "ttp_difference": ("Test-then-pool (difference)", "#0072B2", (0, (6, 2)), "^"),
    "ttp_equivalence": ("Test-then-pool (equivalence)", "#61863C", (0, (6, 2, 1, 2)), "<"),
    "fixed_power": ("Fixed power prior", "#42768C", (0, (2, 1, 2, 3)), ">"),
    "normalized_power": ("Normalized power prior", "#008266", (0, (4, 1.5, 1, 1.5)), "D"),
    "commensurate": ("Commensurate prior", "#6664A1", (0, (3, 1, 1, 1, 1, 1)), "p"),
    "robust_0.9": ("Robust mixture (0.9)", "#A64369", (0, (5, 2)), "+"),
    "robust_0.5": ("Robust mixture (0.5)", "#80538F", (0, (1.2, 1.5)), "x"),
    "sam": ("SAM prior", "#966916", (0, (3, 1, 1, 1)), "*"),
    "bond": ("BOND", "#D55E00", "-", "o"),
    "bond_12": (r"BOND, $\kappa=1/12$", "#D55E00", "-", "o"),
    "bond_6": (r"BOND, $\kappa=1/6$", "#D55E00", (0, (1.4, 1.8)), "o"),
}
REJECTION_CURVES = (
    "current",
    "pooling",
    "ttp_difference",
    "normalized_power",
    "robust_0.5",
    "sam",
    "bond_12",
    "bond_6",
)
SIZE_MATCHED_CURVES = tuple(key for key in STYLES if key not in ("bond_12", "bond_6"))

# Pages 1–7 precede the three Design B panels cited by physical page number in the TeX source.
# Fixed method groups retain those page numbers when additional procedures have been evaluated.
COMMON_METHODS = ("current", "pooling", "bond", "ttp_difference", "ttp_equivalence")
BAYES_METHODS = (
    "fixed_power",
    "normalized_power",
    "commensurate",
    "robust_0.9",
    "robust_0.5",
    "sam",
)
LOW_RADIUS_GROUPS = ((*COMMON_METHODS, BAYES_METHODS[0]), (*BAYES_METHODS[1:], "elastic"))
HIGH_RADIUS_GROUPS = (
    COMMON_METHODS,
    BAYES_METHODS[:4],
    (*BAYES_METHODS[4:], "bond_plugin", "elastic"),
)
S1_PAGES = [
    (design, radius_index, methods)
    for design in ("A", "B")
    for radius_index, groups in ((1, LOW_RADIUS_GROUPS), (2, HIGH_RADIUS_GROUPS))
    for methods in groups
]
OPERATING_METRICS = (
    ("rejection", "Rejection probability"),
    ("bias", "Bias"),
    ("rmse", "RMSE"),
    ("coverage", "95% interval coverage"),
    ("mean_width", "Mean interval width"),
)
S1_FIELDS = (
    "page",
    "display",
    "profile",
    "engine",
    "design",
    "conditional",
    "radius_index",
    "kappa",
    "radii",
    "regime",
    "method",
    "scenario",
    "theta",
    "delta",
    "scaled_delta",
    "current_control",
    *(name for name, _ in OPERATING_METRICS),
    "mcse",
)
S1_DISPLAY = "Operating characteristics across signed discrepancy"
S1_BASE_NAME = "s1_operating_characteristics"
S1_STYLE = {
    "font.size": 8.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.handlelength": 2.6,
    "pdf.fonttype": 42,
}


class OperatingPoint(TypedDict):
    design: str
    method: str
    regime: str
    conditional: int
    profile: str
    engine: str
    theta: float
    theta_star: float
    kappa: float
    rho: float
    delta: float
    delta_over_theta_star: float
    scenario: str
    threshold: float
    rejection: float
    mcse_at_point: float


class CurvePoint(OperatingPoint):
    panel: str
    curve: str


class LineProperties(TypedDict, total=False):
    color: str
    linestyle: LineStyle
    linewidth: float
    zorder: int
    marker: str
    markersize: float
    markeredgewidth: float
    markerfacecolor: str


def _rejection_rows(path: Path) -> tuple[list[CurvePoint], list[CurvePoint]]:
    catalogue = designs()
    # Each plotted probability corresponds to a single observed grid cell.
    # The source radius for nominal non-BOND curves is shared with the shaded band.
    nominal_cells = {
        (key if not key.startswith("bond_") else "bond", 2 if key == "bond_6" else 1): key
        for key in REJECTION_CURVES
    }
    probabilities: dict[tuple[str, str, str, int, float, str], OperatingPoint] = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            name = row["design"]
            method = row["method"]
            regime = row["regime"]
            if (
                name not in PRINCIPAL
                or method not in SIZE_MATCHED_CURVES
                or row["profile"] != "protocol"
                or row["conditional"].lower() not in {"0", "false"}
            ):
                continue
            idx = int(row["radius_index"])
            theta = float(row["theta"])
            eligible = (regime == "nominal" and (method, idx) in nominal_cells) or (
                regime == "restriction"
                and theta == catalogue[name].alternative
                and row["grid_inside"].lower() in {"true", "1"}
            )
            if not eligible:
                continue
            key = (name, regime, method, idx, theta, row["scenario"])
            if key in probabilities:
                raise ValueError(f"Duplicate probability for {key} in {path}")
            target = catalogue[name].target
            kappa = float(row["kappa"])
            delta = float(row["delta"])
            rejection = float(row["rejection"])
            if not 0 <= rejection <= 1 or not np.isclose(kappa, KAPPAS[idx]):
                raise ValueError(f"Invalid probability or radius for {key} in {path}")
            probabilities[key] = OperatingPoint(
                design=name,
                method=method,
                regime=regime,
                conditional=0,
                profile="protocol",
                engine=row["engine"],
                theta=theta,
                theta_star=target,
                kappa=kappa,
                rho=kappa * target,
                delta=delta,
                delta_over_theta_star=delta / target,
                scenario=row["scenario"],
                threshold=float(row["threshold"]),
                rejection=rejection,
                mcse_at_point=float(row["mcse"]),
            )
    fig2: list[CurvePoint] = []
    fig3: list[CurvePoint] = []
    try:
        for name in PRINCIPAL:
            design = catalogue[name]
            grid = sorted(scenarios(design), key=lambda s: s.delta)
            for (method, idx), curve in nominal_cells.items():
                for theta, panel in ((0.0, "type_I_error"), (design.alternative, "power")):
                    for s in grid:
                        point = probabilities[name, "nominal", method, idx, theta, s.id]
                        fig2.append({"panel": panel, "curve": curve, **point})
            for method in SIZE_MATCHED_CURVES:
                for idx, kappa in enumerate(KAPPAS):
                    radius = kappa * design.target
                    # Keep both grid boundaries despite floating-point roundoff.
                    subset = [
                        probabilities[name, "restriction", method, idx, design.alternative, s.id]
                        for s in grid
                        if abs(s.delta) <= radius + 1e-11
                    ]
                    if len({p["threshold"] for p in subset}) != 1:
                        raise ValueError(
                            f"Threshold varies across discrepancy for {name}, {method}, {kappa}"
                        )
                    zero = next(p for p in subset if p["delta"] == 0)
                    fig3.append(
                        {
                            "panel": "minimum_within_radius",
                            "curve": method,
                            **min(subset, key=lambda p: p["rejection"]),
                        }
                    )
                    fig3.append({"panel": "power_at_zero", "curve": method, **zero})
    except KeyError as missing:
        raise ValueError(
            f"Main figures require the complete unconditional A–C protocol grid. "
            f"Missing {missing} in {path}"
        ) from missing
    return fig2, fig3


def _line_properties(curve: str, mark_radii: bool) -> LineProperties:
    _, color, dashes, marker = STYLES[curve]
    is_bond = curve.startswith("bond")
    properties = LineProperties(
        color=color,
        linestyle=dashes,
        linewidth=1.35 if is_bond else 0.9,
        zorder=4 if is_bond else 2,
    )
    if mark_radii:
        properties["marker"] = marker
        properties["markersize"] = 3.3
        properties["markeredgewidth"] = 0.7
        properties["markerfacecolor"] = color if is_bond else "none"
    return properties


def _plot_rejection(fig_path: Path, rows: list[CurvePoint], *, matched: bool) -> None:
    curves = SIZE_MATCHED_CURVES if matched else REJECTION_CURVES
    panels = ("minimum_within_radius", "power_at_zero") if matched else ("type_I_error", "power")
    labels = (
        ("Minimum power\nwithin radius", "Power at $\\Delta=0$")
        if matched
        else ("Type I error", "Power")
    )
    fig = Figure(figsize=(5.6, 4.35 if matched else 3.95))
    axes = fig.subplots(2, 3, sharex=True, sharey="row", squeeze=False)
    fig.subplots_adjust(
        left=0.135,
        right=0.975,
        top=0.925,
        bottom=0.285 if matched else 0.258,
        wspace=0.16,
        hspace=0.20,
    )
    for col, design in enumerate(PRINCIPAL):
        axes[0, col].set_title(f"Design {design}", pad=5, fontsize=8.6, fontweight="semibold")
        for i, panel in enumerate(panels):
            ax = axes[i, col]
            if col == 0:
                ax.set_ylabel(labels[i], labelpad=5)
            if matched:
                ax.set(
                    xlim=(-0.018, 0.52),
                    xticks=KAPPAS,
                    xticklabels=["0", "1/12", "1/6", "1/4", "1/2"],
                    ylim=(0.09, 0.92),
                    yticks=[0.2, 0.4, 0.6, 0.8],
                )
            else:
                ax.set(
                    xlim=(-1.85, 1.85),
                    xticks=[-1.5, 0, 1.5],
                    ylim=(-0.012, 1.015),
                    yticks=[0, 0.25, 0.5, 0.75, 1],
                )
                ax.axvspan(-1 / 12, 1 / 12, color="#D9E4EA", linewidth=0, zorder=0)
                if i == 0:
                    ax.axhline(
                        0.025, color="#4C4C4C", linewidth=0.7, linestyle=(0, (1, 2)), zorder=1
                    )
            xkey: Literal["kappa", "delta_over_theta_star"] = (
                "kappa" if matched else "delta_over_theta_star"
            )
            for curve in curves:
                selected = sorted(
                    (
                        r
                        for r in rows
                        if r["panel"] == panel and r["design"] == design and r["curve"] == curve
                    ),
                    key=lambda r: r[xkey],
                )
                ax.plot(
                    [r[xkey] for r in selected],
                    [r["rejection"] for r in selected],
                    **_line_properties(curve, matched),
                )
            ax.grid(axis="y", linewidth=0.45, color="#E4E5E5")
            ax.set_axisbelow(True)
    xlabel = (
        r"Radius relative to the target effect, $\kappa=\rho/\theta_\star$"
        if matched
        else r"External minus current discrepancy, $\Delta/\theta_\star$"
    )
    fig.text(0.55, 0.198 if matched else 0.170, xlabel, ha="center", va="center", fontsize=8)
    handles = [Line2D([], [], label=STYLES[m][0], **_line_properties(m, matched)) for m in curves]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.006),
        ncols=3,
        handlelength=2.15,
        columnspacing=1.2,
        handletextpad=0.47,
        labelspacing=0.48,
        borderpad=0.25,
        frameon=False,
        fontsize=7.0,
    )
    fig.savefig(fig_path)


def generate_rejection_figures(outdir: Path) -> None:
    """Create the two single-page vector PDFs and the exact data tables plotted."""
    fig2, fig3 = _rejection_rows(outdir / "operating.csv")
    figures, tables = outdir / "figures", outdir / "tables"
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    with rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.3,
            "axes.labelsize": 7.8,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#666",
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.major.pad": 2.5,
            "ytick.major.pad": 2.5,
            "pdf.fonttype": 42,
        }
    ):
        _plot_rejection(figures / "simulation_rejection.pdf", fig2, matched=False)
        _plot_rejection(figures / "simulation_size_matched.pdf", fig3, matched=True)
    write_csv(tables / "figure2_rejection.csv", tuple(fig2[0]), fig2)
    write_csv(tables / "figure3_size_matched.csv", tuple(fig3[0]), fig3)


def _operating_cells() -> set[tuple[str, str, int]]:
    """The summary cells needed for S1 with its fixed manuscript pagination."""
    return {(design, method, index) for design, index, methods in S1_PAGES for method in methods}


def _operating_points(path: Path) -> dict[tuple[str, int, str], list[SourceRow]]:
    cells = _operating_cells()
    groups: dict[tuple[str, int, str], list[SourceRow]] = defaultdict(list)
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if (
                row["profile"] != "protocol"
                or row["regime"] != "nominal"
                or row["conditional"].lower() not in {"0", "false"}
            ):
                continue
            design, method, index = row["design"], row["method"], int(row["radius_index"])
            if (design, method, index) in cells:
                groups[design, index, method].append(row)
    catalogue = designs()
    for design, method, index in sorted(cells):
        trial = catalogue[design]
        expected = {(theta, s.id) for theta in (0.0, trial.alternative) for s in scenarios(trial)}
        rows = groups[design, index, method]
        actual = {(float(row["theta"]), row["scenario"]) for row in rows}
        if actual != expected or len(rows) != len(actual):
            raise ValueError(
                f"Incomplete or duplicate S1 points: {design}, {method}, radius {index}"
            )
    return groups


def _plot_operating_curve(
    ax: Axes, rows: Iterable[SourceRow], metric: str, theta: float, method: str
) -> None:
    ordered = sorted(
        (r for r in rows if float(r["theta"]) == theta), key=lambda r: float(r["delta"])
    )
    style: LineStyle
    if method == "elastic":
        # The final method group on each radius has a different number of curves.
        color, style, marker = (
            ("#896400", (0, (2, 2)), "x")
            if int(ordered[0]["radius_index"]) == 1
            else ("#A34B80", ":", "D")
        )
    elif method == "bond_plugin":
        color, style, marker = "#007D61", "-.", "^"
    else:
        _, color, style, marker = STYLES[method]
    ax.plot(
        [float(row["delta"]) for row in ordered],
        [float(row[metric]) for row in ordered],
        color=color,
        linestyle=style,
        marker=marker,
        linewidth=1.45,
        ms=3.4,
        markevery=max(1, len(ordered) // 8),
        label=METHOD_LABELS[method],
    )


def _operating_page(
    design: str,
    index: int,
    methods: tuple[str, ...],
    groups: dict[tuple[str, int, str], list[SourceRow]],
) -> Figure:
    trial = designs()[design]
    radius = trial.radius_options[index][0]
    fig = Figure(figsize=(8.1, 11.65), layout="constrained")
    axes = fig.subplots(5, 2, sharex=True)
    for i, (metric, label) in enumerate(OPERATING_METRICS):
        for j, theta in enumerate((0.0, trial.alternative)):
            ax = axes[i, j]
            ax.axvspan(-radius, radius, color="#e5efed", linewidth=0)
            if metric == "rejection" and j == 0:
                ax.axhline(0.025, color="#828282", linewidth=0.7, linestyle=":")
            elif metric == "bias":
                ax.axhline(0, color="#828282", linewidth=0.7, linestyle=":")
            elif metric == "coverage":
                ax.axhline(0.95, color="#828282", linewidth=0.7, linestyle=":")
            for method in methods:
                _plot_operating_curve(ax, groups[design, index, method], metric, theta, method)
            ax.set_ylabel(label)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            if i == len(OPERATING_METRICS) - 1:
                ax.set_xlabel("External minus current control, Δ")
            if i == 0:
                ax.set_title(
                    "Null hypothesis" if j == 0 else f"Design alternative, θ = {theta:g}",
                    fontsize=9,
                )
            if metric in {"rejection", "rmse", "mean_width"}:
                ax.set_ylim(bottom=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside lower center",
        frameon=False,
        ncols=min(3, len(methods)),
        fontsize=8.2,
        columnspacing=1.5,
    )
    return fig


def generate_operating_characteristics(outdir: Path) -> None:
    """Write S1 and its source CSV, then extract its three Design B pages (8–10)."""
    groups = _operating_points(outdir / "operating.csv")
    figures, tables = outdir / "figures", outdir / "tables"
    for folder in (figures, tables):
        folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=outdir) as temp, rc_context(S1_STYLE):
        stage = Path(temp)
        pdf_name, csv_name = S1_BASE_NAME + ".pdf", S1_BASE_NAME + ".csv"
        with PdfPages(stage / pdf_name) as book, (stage / csv_name).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, S1_FIELDS, extrasaction="ignore")
            writer.writeheader()
            for page, (design, index, methods) in enumerate(S1_PAGES, start=1):
                trial = designs()[design]
                controls = {s.id: s.control_mean for s in scenarios(trial)}
                book.savefig(_operating_page(design, index, methods, groups))
                for method in methods:
                    for row in groups[design, index, method]:
                        writer.writerow(
                            {
                                **row,
                                "page": page,
                                "display": S1_DISPLAY,
                                "scaled_delta": float(row["delta"]) / trial.target,
                                "current_control": controls[row["scenario"]],
                            }
                        )
        excerpt_name = "operating_characteristics.pdf"
        with PdfWriter() as excerpt:
            # pypdf uses zero-based indices and an exclusive end.
            excerpt.append(stage / pdf_name, pages=(7, 10), import_outline=False)
            excerpt.write(stage / excerpt_name)
        for file in (pdf_name, excerpt_name):
            (stage / file).replace(figures / file)
        (stage / csv_name).replace(tables / csv_name)


def generate(outdir: Path, *, require_complete: bool = False) -> list[str]:
    """Render available displays or, for a full publication run, require every cited figure."""
    tables, figures = outdir / "tables", outdir / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    with (outdir / "summary.csv").open(newline="") as stream:
        cells = {
            (r["design"], r["method"], int(r["radius_index"]))
            for r in csv.DictReader(stream)
            if r["profile"] == "protocol" and r["conditional"].lower() in {"0", "false"}
        }
    main_cells = {
        (design, method, index)
        for design in PRINCIPAL
        for method in SIZE_MATCHED_CURVES
        for index in range(len(KAPPAS))
    }
    missing_main = main_cells - cells
    missing_s1 = _operating_cells() - cells
    if require_complete and (missing_main or missing_s1):
        problems = []
        for name, missing in (
            ("Figures 2 and 3", missing_main),
            ("Supplementary Figure S1", missing_s1),
        ):
            if missing:
                examples = ", ".join(f"{d}/{m}/radius {i}" for d, m, i in sorted(missing)[:4])
                problems.append(
                    f"{name}: missing {len(missing)} unconditional protocol cells ({examples})"
                )
        raise ValueError("Cannot render the complete manuscript. " + ". ".join(problems))

    render_tables(outdir, require_complete=require_complete)
    design_figure.generate(outdir)
    # Preserve sensitivity results based on an extract supplied by the user.
    if not (tables / "application_sensitivity.csv").is_file():
        illustration(PUBLISHED_COUNTS, tables)
    plot_sensitivity(tables, figures)
    rendered = ["bond_design.pdf", "application_sensitivity.pdf"]
    if not missing_main:
        generate_rejection_figures(outdir)
        rendered.extend(["simulation_rejection.pdf", "simulation_size_matched.pdf"])
    if not missing_s1:
        generate_operating_characteristics(outdir)
        rendered.extend(["operating_characteristics.pdf", "s1_operating_characteristics.pdf"])
    return rendered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render manuscript tables and figures from the experiment CSVs."
    )
    parser.add_argument("--outdir", type=Path, default=Path("outputs/manuscript"))
    parser.add_argument("--partial", action="store_true", help="Render a filtered or pilot run.")
    args = parser.parse_args()
    for filename in generate(args.outdir, require_complete=not args.partial):
        print(args.outdir / "figures" / filename)
