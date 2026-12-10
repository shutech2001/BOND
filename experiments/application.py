import argparse
import csv
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtri

from bond import bond
from bond_study.comparators import evaluate, is_bayesian, method_names
from bond_study.designs import Batch, designs
from experiments.tables import METHOD_LABELS, read_csv, write_csv

GROUPS = ("Current control", "Current experimental", "External control")
PUBLISHED_COUNTS = ((475, 61), (471, 134), (610, 224))


def read_counts(path: Path) -> NDArray[np.int64]:
    """Aggregate the three trial groups; each participant contributes once."""
    totals = np.zeros((3, 2), dtype=np.int64)
    groups = {(1.0, 0.0): 0, (1.0, 1.0): 1, (0.0, 0.0): 2}
    columns = {"SUBJID", "ARM", "OUR_OUTCOME", "DATA_SOURCE"}
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not columns.issubset(reader.fieldnames or ()):
            raise ValueError(f"Extract must contain {sorted(columns)}.")
        for rowno, row in enumerate(reader, start=2):
            subject = row["SUBJID"].strip()
            if not subject or subject in seen:
                raise ValueError(f"Missing or duplicate subject identifier on line {rowno}.")
            seen.add(subject)
            src, arm, outcome = (float(row[col]) for col in ("DATA_SOURCE", "ARM", "OUR_OUTCOME"))
            if (src, arm) not in groups or outcome not in (0, 1):
                raise ValueError(f"Unexpected source, arm or binary outcome on line {rowno}.")
            totals[groups[(src, arm)]] += (1, int(outcome))
    if np.any(totals[:, 0] < 2):
        raise ValueError("Each trial group must have at least two records.")
    return totals


@dataclass(frozen=True)
class BinaryGroups:
    size: NDArray[np.int64]
    events: NDArray[np.int64]
    mean: NDArray[np.float64]
    variance: NDArray[np.float64]

    @classmethod
    def from_counts(cls, totals: ArrayLike) -> "BinaryGroups":
        data = np.asarray(totals)
        if data.shape != (3, 2) or not np.isfinite(data).all() or (data != np.floor(data)).any():
            raise ValueError(
                "Expected pairs of integer sample sizes and event counts for three groups."
            )
        n, y = data.astype(np.int64).T
        if (n < 2).any() or (y < 0).any() or (y > n).any():
            raise ValueError("Each group needs at least two observations and a valid event count.")
        p = y / n
        return cls(n, y, p, n * p * (1 - p) / (n - 1))


@dataclass(frozen=True)
class Estimate:
    analysis: str
    target: float
    rho: float
    weight: float
    discount: float
    discounted_count: float
    control: float
    estimate: float
    se: float
    bias_allowance: float
    lower: float
    upper: float
    reference_p: float


def estimate(
    groups: BinaryGroups,
    target: float,
    rho: float,
    name: str = "BOND",
    discount: float | None = None,
) -> Estimate:
    result = bond(
        sizes=groups.size,
        means=groups.mean,
        variances=groups.variance,
        arms=(0, 1, 0),
        contrast=(-1, 1),
        radii=rho,
        target=target,
        planning_variances=0.25,
        binary=True,
        discounts=discount,
    )
    return Estimate(
        name,
        target,
        rho,
        float(result.weights[2]),
        float(result.discounts[2]),
        float(result.discounted_counts[2]),
        float(result.arm_means[0]),
        float(result.estimate),
        float(result.se),
        float(result.bias_allowance),
        float(result.lower),
        float(result.upper),
        float(result.pvalue),
    )


def illustration(totals: ArrayLike, out: Path) -> None:
    """Current-only, fixed-discount, and optimal BOND analyses for Figure 4 and tables."""
    g = BinaryGroups.from_counts(totals)
    counts = [
        dict(group=GROUPS[i], records=g.size[i], positive=g.events[i], proportion=g.mean[i])
        for i in (1, 0, 2)
    ]
    write_csv(out / "application_counts.csv", tuple(counts[0]), counts)
    difference = float(g.mean[2] - g.mean[0])
    se = float(np.sqrt(g.variance[2] / g.size[2] + g.variance[0] / g.size[0]))
    margin = ndtri(0.975) * se
    drift = dict(
        observed_control_discrepancy=difference,
        se=se,
        lower=difference - margin,
        upper=difference + margin,
        empirical_wasserstein=abs(difference),
    )
    write_csv(out / "application_control_discrepancy.csv", tuple(drift), [drift])
    references = [
        estimate(g, 0.1, 0, method, discount)
        for method, discount in (
            ("Current-only", 0.0),
            ("Full pooling", 1.0),
            ("Fixed discount", 0.5),
        )
    ]
    current = references[0]

    def write(name: str, fits: list[Estimate]) -> None:
        rows = [
            dict(
                asdict(fit),
                width_relative_to_current=(
                    (fit.upper - fit.lower) / (current.upper - current.lower)
                    if current.upper > current.lower
                    else None
                ),
                zero_weight_radius=fit.target * g.size[1] / (2 * (g.size[0] + g.size[1])),
                observed_control_discrepancy=difference,
            )
            for fit in fits
        ]
        write_csv(out / f"{name}.csv", tuple(rows[0]), rows)

    write(
        "application",
        [*references, *(estimate(g, 0.10, rho) for rho in (0.0, 0.01, 0.02, 0.05, 0.24))],
    )
    write(
        "application_target",
        [estimate(g, t, rho) for t in (0.1, 0.15) for rho in (0.0, 0.01, 0.02, 0.05)],
    )
    write(
        "application_sensitivity",
        [estimate(g, 0.10, float(rho)) for rho in np.linspace(0, 0.06, 601)],
    )


def bayesian_comparison(totals: ArrayLike, out: Path, order: int) -> None:
    """Posterior summaries use exactly the comparator models used in the simulation."""
    g = BinaryGroups.from_counts(totals)
    design = replace(
        designs()["B"],
        id="application",
        sizes=tuple(map(int, g.size)),
        alternative=0.1,
        target=0.1,
        external_location=float(g.mean[2]),
    )
    data = Batch(g.mean[None, :], g.variance[None, :], np.full(1, np.nan), np.full((1, 1), np.nan))
    results: list[dict[str, object]] = []
    for name in method_names(design, sensitivities=False):
        if not is_bayesian(name):
            continue
        posterior = evaluate(name, design, data, intervals=True, order=order)
        fields = {
            key: float(np.asarray(posterior[key]).item())
            for key in (
                "score",
                "estimate",
                "lower",
                "upper",
                "control",
                "borrowed",
                "sam_weight",
                "mixture_probability",
            )
        }
        if not np.isfinite([fields[key] for key in ("score", "estimate", "lower", "upper")]).all():
            raise ArithmeticError(f"Invalid posterior summary for {name}")
        fields["posterior_probability_benefit"] = fields.pop("score")
        results.append({"method": name, **fields})
    write_csv(out / "application_bayesian.csv", tuple(results[0]), results)


def application_table(out: Path, external_size: int) -> None:
    """Main application table, retaining the stated meaning of each interval."""
    rows = read_csv(out / "application.csv")
    result: list[dict[str, object]] = [
        dict(
            analysis=row["analysis"],
            interval_type="confidence",
            rho=row["rho"] if row["analysis"] == "BOND" else None,
            discount=row["discount"],
            discounted_count=row["discounted_count"],
            estimate=row["estimate"],
            lower=row["lower"],
            upper=row["upper"],
        )
        for row in rows
    ]
    for row in read_csv(out / "application_bayesian.csv"):
        n_borrowed = float(row["borrowed"])
        result.append(
            dict(
                analysis=METHOD_LABELS[row["method"]],
                interval_type="credible",
                rho=None,
                discount=n_borrowed / external_size if np.isfinite(n_borrowed) else None,
                discounted_count=n_borrowed if np.isfinite(n_borrowed) else None,
                estimate=row["estimate"],
                lower=row["lower"],
                upper=row["upper"],
            )
        )
    write_csv(out / "application_comparison.csv", tuple(result[0]), result)


def plot_sensitivity(tables: Path, figures: Path) -> None:
    """The PDF can be regenerated solely from the published aggregate CSVs."""

    with (tables / "application_sensitivity.csv").open() as f:
        grid = list(csv.DictReader(f))
    with (tables / "application.csv").open() as f:
        current = next(r for r in csv.DictReader(f) if r["analysis"] == "Current-only")

    def values(key: str) -> NDArray[np.float64]:
        return np.array([float(row[key]) for row in grid])

    rho = values("rho")
    cutoff = float(grid[0]["zero_weight_radius"])
    with rc_context(
        {"font.size": 9, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}
    ):
        fig = Figure(figsize=(8.1, 3.6), layout="constrained")
        left, right = fig.subplots(1, 2)
        left.plot(rho, values("discounted_count"), c="#185668", lw=2)
        left.set(title="(a) External controls borrowed", ylabel="Discounted external count")
        left.set_ylim(bottom=-12)
        right.fill_between(
            rho, values("lower"), values("upper"), color="#b8dcdf", label="Robust 95% interval"
        )
        right.plot(rho, values("estimate"), color="#185668", lw=2, label="BOND estimate")
        for key in ("lower", "upper"):
            right.axhline(float(current[key]), color="#585858", ls=":", lw=1)
        right.axhline(
            float(current["estimate"]),
            color="#585858",
            ls="--",
            lw=1,
            label="Current-only estimate",
        )
        right.set(title="(b) Coded outcome difference", ylabel="Risk difference")
        right.legend(frameon=False, fontsize=7.6, loc="lower right")
        for ax in (left, right):
            ax.axvline(
                cutoff,
                color="#956032",
                ls=(0, (4, 3)),
                lw=1,
                label=rf"Zero borrowing at $\rho={cutoff:.4f}$",
            )
            ax.set(xlabel=r"Prespecified radius $\rho$", xlim=(0, 0.06))
        left.legend(frameon=False, fontsize=7.6, loc="upper right")
        fig.savefig(
            figures / "application_sensitivity.pdf",
            metadata={"Title": "BOND sensitivity for the coded binary outcome"},
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the recorded binary outcome analysis from three binomial counts."
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--data", type=Path, help="Aggregate the supplied four-column participant extract."
    )
    source.add_argument(
        "--published-counts",
        action="store_true",
        help="Use the aggregate counts printed in the manuscript (default).",
    )
    parser.add_argument("--outdir", type=Path, default=Path("outputs/manuscript"))
    parser.add_argument("--order", type=int, default=96, help="Bayesian quadrature order.")
    parser.add_argument(
        "--replot", action="store_true", help="Recreate Figure 4 from existing CSVs."
    )
    args = parser.parse_args()
    tables, figures = args.outdir / "tables", args.outdir / "figures"
    for directory in (tables, figures):
        directory.mkdir(parents=True, exist_ok=True)
    if not args.replot:
        totals = read_counts(args.data) if args.data is not None else np.asarray(PUBLISHED_COUNTS)
        illustration(totals, tables)
        bayesian_comparison(totals, tables, args.order)
        application_table(tables, int(totals[2, 0]))
    plot_sensitivity(tables, figures)


if __name__ == "__main__":
    main()
