import argparse
import csv
import json
from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from math import sqrt
from pathlib import Path
from tempfile import TemporaryDirectory

from bond import plan_bond
from bond_study.comparators import PRIMARY
from bond_study.designs import Design, designs
from experiments.protocol import ADDITIONAL, PRINCIPAL, manuscript_cells

METHOD_LABELS = {
    "current": "Current-only",
    "pooling": "Full pooling",
    "ttp_difference": "Test-then-pool, difference",
    "ttp_equivalence": "Test-then-pool, equivalence",
    "fixed_power": "Fixed power prior",
    "normalized_power": "Normalized power prior",
    "commensurate": "Commensurate prior",
    "robust_0.9": "Robust mixture, 0.9",
    "robust_0.5": "Robust mixture, 0.5",
    "sam": "SAM prior",
    "bond": "BOND",
    "elastic": "Elastic prior",
    "bond_plugin": "BOND, plug-in",
    "bond_planning": "BOND, planning variance",
    "commensurate_halfnormal": "Commensurate, half-normal",
}

# Explicit filenames keep retired tables and earlier manuscript figures out of the export.
DATASETS = {
    "figure1": ("main", "tables/figure1_design.csv"),
    "figure2": ("main", "tables/figure2_rejection.csv"),
    "figure3": ("main", "tables/figure3_size_matched.csv"),
    "figure4": ("main", "tables/application_sensitivity.csv"),
    "s1": ("supplement", "tables/s1_operating_characteristics.csv"),
    "table01": ("main", "tables/simulation_designs.csv"),
    "table02": ("main", "tables/simulation_main.csv"),
    "table03": ("main", "tables/application_comparison.csv"),
    "table04": ("supplement", "tables/bond_design.csv"),
    "table05": ("supplement", "tables/comparators.csv"),
    "table06": ("supplement", "tables/sim_principal.csv"),
    "table07": ("supplement", "tables/sim_zero.csv"),
    "table08": ("supplement", "tables/sim_fixed.csv"),
    "table09": ("supplement", "tables/additional_designs.csv"),
    "table10": ("supplement", "tables/application_target.csv"),
    "application_counts": ("application", "tables/application_counts.csv"),
    "application_estimates": ("application", "tables/application.csv"),
    "application_bayesian": ("application", "tables/application_bayesian.csv"),
    "application_control_discrepancy": (
        "application",
        "tables/application_control_discrepancy.csv",
    ),
    "simulation_operating": ("simulation", "operating.csv"),
    "simulation_summary": ("simulation", "summary.csv"),
}

KEY_COLUMNS = (
    "dataset_id",
    "section",
    "source_record",
    "page",
    "table_number",
    "panel",
    "design",
    "method",
    "regime",
    "conditional",
    "scenario",
    "theta",
    "theta_star",
    "design_alternative",
    "delta",
    "delta_over_theta_star",
    "kappa",
    "kappa_design",
    "kappa_target",
    "rejection",
)

SUMMARY_MEASURES = (
    "size_within",
    "size_full",
    "power_zero",
    "fair_zero_within",
    "min_power_restriction",
    "effective_controls",
)
WITHIN = ("size_within", "min_power_restriction")
ID_COLUMNS = (
    "profile",
    "engine",
    "design",
    "method",
    "conditional",
    "radius_index",
    "kappa",
    "radii",
)
type Cell = tuple[str, str, bool, int]
type SourceRow = dict[str, str]


def write_csv(path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    """Write a named projection and retain a header when a partial run is empty."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[SourceRow]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def design_table(tables: Path) -> None:
    """Table 1 and the supplementary planning table, before observing outcomes."""
    catalogue = designs()
    settings = []
    weights = []
    for name in PRINCIPAL:
        design = catalogue[name]
        nc, nt, nh = design.sizes
        settings.append(
            dict(
                design=name,
                source="Viele et al. (2014)" if name == "A" else "Yang et al. (2023)",
                outcome=design.family,
                n_current_treated=nt,
                n_current_control=nc,
                n_external_control=nh,
                external_parameter=design.external_location,
                delta_min=-design.extent,
                delta_max=design.extent,
                design_alternative=design.alternative,
                normal_outcome_sd=sqrt(design.sampling_variances[0])
                if design.family == "normal"
                else None,
            )
        )
        for (rho,) in design.radius_options:
            plan = plan_bond(
                sizes=design.sizes,
                arms=(0, 1, 0),
                contrast=(-1, 1),
                radii=rho,
                target=design.target,
                planning_variances=design.planning_variances,
                binary=design.family == "binary",
            )
            control_var, treatment_var = design.planning_variances[:2]
            equivalent = control_var / (
                (design.target / float(plan.criterion)) ** 2 - treatment_var / nt
            )
            weights.append(
                dict(
                    design=name,
                    kappa=rho / design.target,
                    rho=rho,
                    weight=float(plan.weights[2]),
                    discounted_count=float(plan.discounted_counts[2]),
                    power_bound=float(plan.planning_power),
                    equivalent_controls=equivalent,
                )
            )
    write_csv(tables / "simulation_designs.csv", tuple(settings[0]), settings)
    write_csv(tables / "bond_design.csv", tuple(weights[0]), weights)


def comparator_table(tables: Path) -> None:
    """Comparator specifications printed in the supplementary material."""
    specs = (
        (
            "Test-then-pool, difference",
            "Two-sided level 0.10; alternatives 0.05 and 0.20",
            "viele2014use;van2018including",
        ),
        (
            "Test-then-pool, equivalence",
            "Two one-sided tests at level 0.05; alternative level 0.10; margin 0.3 SD or 0.10",
            "li2020revisit",
        ),
        (
            "Fixed power prior",
            "Discount 0.5; alternatives 0.2, 0.4, 0.6, 0.8",
            "van2018including;viele2014use",
        ),
        (
            "Normalized power prior",
            "Beta(1,1) prior on discount",
            "duan2006evaluating;van2018including;yang2023sam",
        ),
        (
            "Commensurate prior",
            "Uniform(-30,30) on log precision; half-normal SD alternative",
            "hobbs2011hierarchical;yang2023sam;jiang2023elastic",
        ),
        (
            "Robust mixture prior",
            "Informative weight 0.9 or 0.5; alternative 0.8",
            "schmidli2014robust;van2018including;yang2023sam",
        ),
        ("SAM prior", "Binary delta 0.10; alternative 0.15; Design C delta 1.5", "yang2023sam"),
        ("Elastic prior", "Step elastic function calibrated by simulation", "jiang2023elastic"),
    )
    fields = ("method", "specification", "references")
    write_csv(
        tables / "comparators.csv", fields, (dict(zip(fields, row, strict=True)) for row in specs)
    )


def _cell(row: SourceRow) -> Cell:
    return (
        row["design"],
        row["method"],
        row["conditional"].lower() in ("1", "true"),
        int(row["radius_index"]),
    )


def _selected_table(
    tables: Path,
    name: str,
    source: Mapping[Cell, SourceRow],
    cells: Iterable[Cell],
    measures: Sequence[str],
    require_complete: bool,
) -> None:
    selected = []
    for cell in cells:
        if cell not in source:
            if require_complete:
                raise ValueError(f"{name} lacks a result for {cell}.")
            continue
        row = source[cell]
        if require_complete and row["profile"] != "protocol":
            raise ValueError(f"{name} needs a protocol result for {cell}.")
        selected.append(row)
    write_csv(tables / f"{name}.csv", (*ID_COLUMNS, *measures), selected)


def _decision_extrema(path: Path) -> tuple[dict[Cell, SourceRow], dict[Cell, str]]:
    """Maximal null rejection after zero calibration; minimum power at fixed discount.

    Fixed-discount bias-aware tests use their own normal critical value also
    when competitors are calibrated. Read their nominal power directly so
    stored operating CSVs from earlier versions use the stated decision rule.
    """
    maxima: dict[Cell, SourceRow] = {}
    minima: dict[Cell, str] = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if (
                row["design"] not in PRINCIPAL
                or row["radius_index"] not in ("1", "2")
                or row["grid_inside"].lower() not in ("1", "true")
            ):
                continue
            cell = _cell(row)
            rejection = float(row["rejection"])
            if not cell[2] and row["regime"] == "congruence" and float(row["theta"]) == 0:
                if cell not in maxima or rejection > float(maxima[cell]["rejection"]):
                    maxima[cell] = row
            if (
                cell[2]
                and cell[3] == 2
                and row["method"].startswith("bond_fixed_")
                and row["regime"] == "nominal"
                and float(row["theta"]) > 0
            ):
                if cell not in minima or rejection < float(minima[cell]):
                    minima[cell] = row["rejection"]
    return maxima, minima


def render_tables(outdir: Path, require_complete: bool = False) -> None:
    """Export full-precision cells underlying the manuscript, in printed order.

    Missing cells in a filtered run are omitted. With require_complete, every
    printed numerical cell must have a protocol result. The dash cells of the
    manuscript are excluded from the requested cell sets.
    """
    outdir = Path(outdir)
    tables = outdir / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    design_table(tables)
    comparator_table(tables)
    source = {_cell(row): row for row in read_csv(outdir / "summary.csv")}
    primary = (*PRIMARY, "bond")
    cells = list(manuscript_cells())
    principal_cells = (
        cell for cell in cells if cell.design in PRINCIPAL and not cell.fixed_external
    )
    fixed_cells = (cell for cell in cells if cell.fixed_external)
    _selected_table(
        tables,
        "simulation_main",
        source,
        (("B", m, False, 2) for m in primary),
        SUMMARY_MEASURES,
        require_complete,
    )
    _selected_table(tables, "sim_principal", source, principal_cells, WITHIN, require_complete)
    maxima, native_minima = _decision_extrema(outdir / "operating.csv")
    fixed_source = {
        key: (
            dict(row, min_power_restriction=native_minima[key])
            if key[1].startswith("bond_fixed_")
            else row
        )
        for key, row in source.items()
        if not key[1].startswith("bond_fixed_") or key in native_minima
    }
    _selected_table(tables, "sim_fixed", fixed_source, fixed_cells, WITHIN, require_complete)
    _selected_table(
        tables,
        "sim_zero",
        maxima,
        ((d, m, False, i) for m, d, i in product((*PRIMARY[1:], "elastic"), PRINCIPAL, (1, 2))),
        ("rejection", "regime", "threshold", "scenario", "delta", "mcse"),
        require_complete,
    )
    additional = [cell for cell in cells if cell.design in ADDITIONAL]
    for cell in additional:
        if cell in source:
            source[cell]["design_label"] = ADDITIONAL[cell.design]
    _selected_table(
        tables,
        "additional_designs",
        source,
        additional,
        ("design_label", *(k for k in SUMMARY_MEASURES if k != "fair_zero_within")),
        require_complete,
    )
    if require_complete:
        for name, expected in (("application_comparison", 15), ("application_target", 8)):
            path = tables / f"{name}.csv"
            if not path.exists() or len(read_csv(path)) != expected:
                raise ValueError(f"Reproduce the coded outcome analysis before rendering {name}.")


def _add_operating_scales(row: dict[str, str], catalogue: dict[str, Design]) -> None:
    # In the simulations kappa uses the generating alternative. The analysis
    # target differs in the target-misspecification experiment. For multiple
    # sources the scalar summaries refer to the first, and radii/shifts keep all.
    row["kappa_design"] = row["kappa"]
    design = catalogue.get(row["design"])
    if design is None:
        return
    row["theta_star"] = str(design.target)
    row["design_alternative"] = str(design.alternative)
    row["delta_over_theta_star"] = str(float(row["delta"]) / design.target)
    row["kappa_target"] = str(json.loads(row["radii"])[0] / design.target)


def export(outdir: Path) -> Path:
    """Stream a union of available figure data, tables and simulation rows to all_results.csv."""
    inputs = [
        (dataset, section, outdir / filename)
        for dataset, (section, filename) in DATASETS.items()
        if (outdir / filename).is_file()
    ]
    if not inputs:
        raise FileNotFoundError(f"No manuscript result CSVs found in {outdir}")
    columns = dict.fromkeys(KEY_COLUMNS)
    for _, _, path in inputs:
        with path.open(newline="") as stream:
            fields = csv.DictReader(stream).fieldnames
            if not fields:
                raise ValueError(f"Missing CSV header in {path}")
            columns.update(dict.fromkeys(fields))

    target = outdir / "all_results.csv"
    catalogue = designs()
    with TemporaryDirectory(prefix=".export-", dir=outdir) as tmp:
        stage = Path(tmp) / target.name
        with stage.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=tuple(columns))
            writer.writeheader()
            for dataset, section, path in inputs:
                with path.open(newline="") as stream:
                    for number, row in enumerate(csv.DictReader(stream), 1):
                        row.update(dataset_id=dataset, section=section, source_record=str(number))
                        if dataset.startswith("figure"):
                            row["page"] = "1"
                        elif dataset.startswith("table"):
                            row["table_number"] = str(int(dataset.removeprefix("table")))
                        elif dataset == "simulation_operating":
                            _add_operating_scales(row, catalogue)
                        writer.writerow(row)
        stage.replace(target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Export the current manuscript's numerical results to one CSV. `dataset_id` "
            "selects a figure, numbered table, auxiliary analysis or simulation dataset. "
            "Pages 1–3 of the operating-characteristics excerpt correspond to pages 8–10 "
            "of `s1`. `source_record` starts at one in each contributing CSV. A filtered "
            "or pilot run exports the available files. The two simulation datasets retain "
            "all rows and their original profiles, including additional cells in a "
            "rendered archive."
        )
    )
    parser.add_argument("--outdir", type=Path, default=Path("outputs/manuscript"))
    print(export(parser.parse_args().outdir))


if __name__ == "__main__":
    main()
