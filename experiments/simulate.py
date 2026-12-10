from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

import bond
import bond_study
from bond_study.comparators import PRIMARY
from bond_study.designs import Design, designs
from bond_study.simulation import RadiusOptions, ResultRow, Settings, compute, primary_key
from experiments.protocol import PRINCIPAL, manuscript_cells


def write_csv(path: Path, rows: list[ResultRow]) -> None:
    cols = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)


def job(
    d: Design,
    method: str,
    options: RadiusOptions,
    conditional: bool,
    settings: Settings,
    root: Path,
    scratch: Path | None,
) -> tuple[str, bool]:
    name = f"{d.id}__{'conditional' if conditional else 'unconditional'}__{method}"
    if method.startswith("bond"):
        name += f"__r{options[0][0]}"
    else:
        name += "__r" + "-".join(str(i) for i, _ in options)
    dest = root / "jobs" / name
    if (dest / "complete").exists():
        return name, True
    context: dict[str, Any] = dict(
        design=d.id, conditional=int(conditional), method=method, radii=str(options)
    )
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        try:
            rows, summary = compute(d, method, options, conditional, settings, temp, context)
        except Exception as exc:
            dest.mkdir(parents=True, exist_ok=True)
            write_csv(dest / "failure.csv", [dict(**context, error=repr(exc))])
            return name, False
    dest.mkdir(parents=True, exist_ok=True)
    for filename, data in (("operating", rows), ("summary", summary)):
        tmp = dest / f"{filename}.{os.getpid()}.tmp"
        write_csv(tmp, data)
        tmp.replace(dest / f"{filename}.csv")
    (dest / "failure.csv").unlink(missing_ok=True)
    (dest / "complete").touch()
    return name, True


def compile_results(out: Path) -> None:
    jobs = sorted((out / "jobs").glob("*"))
    # A later selection can overlap a previously completed radius subset.
    # Assign each whole method/radius to one completed shard in both tables.
    owners = {}
    for j in jobs:
        if (j / "complete").exists():
            with (j / "summary.csv").open() as f:
                for r in csv.DictReader(f):
                    owners[primary_key(r)] = j
    for key in ("operating", "summary", "failure"):
        sources = [
            j / (key + ".csv")
            for j in jobs
            if (key == "failure" or (j / "complete").exists()) and (j / (key + ".csv")).exists()
        ]
        columns: dict[str, None] = {}
        for src in sources:
            with src.open() as f:
                columns.update(dict.fromkeys(csv.DictReader(f).fieldnames or ()))
        dest = out / (("failures" if key == "failure" else key) + ".csv")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(columns)
                or ["design", "conditional", "method", "scenario", "stage", "error"],
            )
            writer.writeheader()
            for src in sources:
                with src.open() as f:
                    for r in csv.DictReader(f):
                        if key == "failure" or owners[primary_key(r)] == src.parent:
                            writer.writerow(r)
        tmp.replace(dest)


@dataclass(frozen=True)
class StudyJob:
    design: Design
    method: str
    conditional: bool
    options: RadiusOptions


def manuscript_jobs() -> list[StudyJob]:
    """Tables distinguish absent cells from the methods actually evaluated."""
    catalogue = designs()
    jobs: list[StudyJob] = []
    for (name, method, fixed), group in groupby(
        manuscript_cells(), key=lambda c: (c.design, c.method, c.fixed_external)
    ):
        design = catalogue[name]
        options = [(cell.radius_index, design.radius_options[cell.radius_index]) for cell in group]
        # BOND's weight changes with the radius. Other methods reuse predictions across radii.
        if method.startswith("bond"):
            jobs.extend(StudyJob(design, method, fixed, [option]) for option in options)
        else:
            jobs.append(StudyJob(design, method, fixed, options))
    return jobs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run manuscript simulations and combine completed jobs into CSV tables."
    )
    parser.add_argument("--designs", help="Comma-separated manuscript designs, or 'principal'.")
    parser.add_argument("--methods", help="Comma-separated method IDs, or 'primary'.")
    parser.add_argument(
        "--conditioning", choices=("both", "conditional", "unconditional"), default="both"
    )
    parser.add_argument("--radius-indices", help="Comma-separated zero-based radius indices.")
    parser.add_argument("--outdir", type=Path, default=Path("outputs/manuscript"))
    parser.add_argument(
        "--scratch", type=Path, help="Directory for temporary numerical working files."
    )
    parser.add_argument("--jobs", type=int, default=1, help="Maximum concurrent workers.")
    parser.add_argument(
        "--pilot", action="store_true", help="Use reduced grids and Monte Carlo repetition counts."
    )
    parser.add_argument("--calibration", type=int)
    parser.add_argument("--null", type=int)
    parser.add_argument("--alternative", type=int)
    parser.add_argument("--binary", choices=["exact", "mc"])
    parser.add_argument("--order", type=int, default=32)
    parser.add_argument("--exact-batch", type=int, default=32768)
    parser.add_argument("--mc-batch", type=int, default=2000)
    parser.add_argument("--cache-gib", type=float, default=8)
    parser.add_argument(
        "--list", action="store_true", help="List the design/method/radius combinations."
    )
    parser.add_argument(
        "--aggregate", action="store_true", help="Rebuild CSVs from stored job checkpoints."
    )
    return parser.parse_args()


def select_jobs(args: argparse.Namespace) -> list[StudyJob]:
    jobs = manuscript_jobs()
    fields = [
        (args.designs, "principal", PRINCIPAL, {j.design.id for j in jobs}),
        (args.methods, "primary", (*PRIMARY, "bond"), {j.method for j in jobs}),
    ]
    selections = []
    for value, alias, group, available in fields:
        selected = (
            available
            if value in (None, "all")
            else set(group if value == alias else value.split(","))
        )
        if missing := selected - available:
            raise SystemExit("Unknown manuscript selection: " + ", ".join(sorted(missing)))
        selections.append(selected)
    designs_kept, methods_kept = selections
    indices = (
        None if args.radius_indices is None else {int(i) for i in args.radius_indices.split(",")}
    )
    chosen = []
    for entry in jobs:
        if entry.design.id not in designs_kept or entry.method not in methods_kept:
            continue
        if args.conditioning != "both" and entry.conditional != (
            args.conditioning == "conditional"
        ):
            continue
        options = [(i, r) for i, r in entry.options if indices is None or i in indices]
        if options:
            chosen.append(StudyJob(entry.design, entry.method, entry.conditional, options))
    if not chosen:
        raise SystemExit("No manuscript jobs match this selection.")
    return chosen


def settings_for(args: argparse.Namespace) -> Settings:
    defaults = (128, 128, 64) if args.pilot else (50000, 20000, 10000)
    counts = [
        base if value is None else value
        for value, base in zip(
            (args.calibration, args.null, args.alternative), defaults, strict=True
        )
    ]
    options = Settings(
        counts[0],
        counts[1],
        counts[2],
        args.binary or ("mc" if args.pilot else "exact"),
        args.order,
        args.mc_batch,
        args.exact_batch,
        args.cache_gib,
        "pilot" if args.pilot else "full",
    )
    if (
        min(*counts, args.jobs, args.mc_batch, args.exact_batch) < 1
        or args.order < 4
        or args.cache_gib < 0
    ):
        raise SystemExit(
            "Repetition counts, batch sizes and jobs must be positive; order >= 4 and cache >= 0."
        )
    return options


def prepare_run(out: Path, settings: Settings) -> None:
    digest = hashlib.sha256()
    core = Path(bond_study.__file__).parent
    for p in [Path(bond.__file__), *sorted(core.glob("*.py"))]:
        digest.update(p.name.encode())
        digest.update(p.read_bytes())
    manifest = dict(
        seed=42, profile=settings.profile, settings=asdict(settings), code_sha256=digest.hexdigest()
    )
    meta = out / "protocol.json"
    if meta.exists():
        if json.loads(meta.read_text()) != manifest:
            raise SystemExit(
                f"Settings or analysis code differ from {meta}. Choose another output directory."
            )
    else:
        if (out / "operating.csv").exists() or (out / "jobs").is_dir():
            raise SystemExit(f"Existing simulation results lack a matching manifest in {out}.")
        tmp = meta.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(meta)
    (out / "jobs").mkdir(exist_ok=True)


def run(args: argparse.Namespace, jobs: list[StudyJob]) -> None:
    out = args.outdir
    if args.aggregate:
        if not any((out / "jobs").glob("*/complete")):
            raise SystemExit(f"No completed simulation jobs in {out}.")
        compile_results(out)
        return
    settings = settings_for(args)
    prepare_run(out, settings)
    if args.scratch:
        args.scratch.mkdir(parents=True, exist_ok=True)
    tasks = [
        (item.design, item.method, item.options, item.conditional, settings, out, args.scratch)
        for item in jobs
    ]
    failures = []

    def report(result: tuple[str, bool]) -> None:
        name, ok = result
        print("complete" if ok else "FAILED", name, flush=True)
        if not ok:
            failures.append(name)

    if args.jobs == 1:
        for task in tasks:
            report(job(*task))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(job, *task) for task in tasks]
            for future in as_completed(futures):
                report(future.result())
    compile_results(out)
    if failures:
        raise SystemExit(f"{len(failures)} failed jobs; see {out / 'failures.csv'}")


def main() -> None:
    args = parse_args()
    jobs = select_jobs(args)
    if args.list:
        for item in jobs:
            indices = ",".join(str(i) for i, _ in item.options)
            print(
                item.design.id,
                item.method,
                "fixed" if item.conditional else "random",
                f"radius indices {indices}",
            )
        return
    if args.aggregate and not args.outdir.is_dir():
        raise SystemExit(f"No completed simulation jobs in {args.outdir}.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    # Serialize CLI invocations publishing to one directory; workers within a run stay parallel.
    with (args.outdir / ".simulation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args, jobs)


if __name__ == "__main__":
    main()
