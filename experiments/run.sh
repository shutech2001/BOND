#!/bin/sh
set -eu

usage() {
    cat <<'EOF'
Usage: experiments/run.sh COMMAND [arguments]
  paper [OUTDIR] [--jobs N]            Run the manuscript protocol, then make every table and figure.
  smoke [OUTDIR]                      Run a short seed-42 simulation and generate pilot outputs.
  render CSV_DIR [OUTDIR]             Render the paper from an existing operating.csv and summary.csv.
  simulate [arguments]                Run selected manuscript jobs; use --help or --list for details.
  application [arguments]             Run the coded-outcome analysis; defaults to published counts.
  export OUTDIR                       Combine existing manuscript results into all_results.csv.
  check                               Run Ruff, Flake8, mypy and the regression tests.
Default outputs are outputs/manuscript and outputs/manuscript_smoke.
Relative paths are interpreted from the project root.
EOF
}

project=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$project"
export MPLBACKEND=Agg
export MPLCONFIGDIR="${MPLCONFIGDIR:-$project/.cache/matplotlib}"
mkdir -p "$MPLCONFIGDIR"

python_run() {
    poetry run python "$@"
}

publish() {
    python_run -m experiments.application --published-counts --outdir "$1"
    python_run -m experiments.figures --outdir "$1"
    python_run -m experiments.tables --outdir "$1"
}

command_name=${1:-paper}
if [ "$#" -gt 0 ]; then shift; fi
case "$command_name" in
    paper)
        outdir=outputs/manuscript
        case "${1:-}" in
            ""|-*) ;;
            *) outdir=$1; shift ;;
        esac
        workers=1
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --jobs|--outdir)
                    [ "$#" -ge 2 ] || { usage >&2; exit 2; }
                    if [ "$1" = --jobs ]; then workers=$2; else outdir=$2; fi
                    shift 2 ;;
                --help|-h) usage; exit 0 ;;
                *) usage >&2; exit 2 ;;
            esac
        done
        python_run -m experiments.simulate --outdir "$outdir" --jobs "$workers"
        publish "$outdir"
        ;;
    smoke)
        [ "$#" -le 1 ] || { usage >&2; exit 2; }
        outdir=${1:-outputs/manuscript_smoke}
        python_run -m experiments.simulate --pilot --designs B,C --methods current,bond,pooling \
            --conditioning unconditional --radius-indices 2 --outdir "$outdir"
        python_run -m experiments.application --published-counts --outdir "$outdir"
        python_run -m experiments.figures --partial --outdir "$outdir"
        python_run -m experiments.tables --outdir "$outdir"
        ;;
    render)
        [ "$#" -ge 1 ] && [ "$#" -le 2 ] || { usage >&2; exit 2; }
        source_dir=$1
        outdir=${2:-$source_dir}
        for name in operating.csv summary.csv; do
            test -s "$source_dir/$name" || { echo "Missing $source_dir/$name" >&2; exit 1; }
        done
        mkdir -p "$outdir"
        if [ "$(cd "$source_dir" && pwd -P)" != "$(cd "$outdir" && pwd -P)" ]; then
            for name in operating.csv summary.csv; do
                if [ -e "$outdir/$name" ] && ! cmp -s "$source_dir/$name" "$outdir/$name"; then
                    echo "Different simulation data already exist in $outdir. Choose a new output directory." >&2
                    exit 1
                fi
            done
            for name in operating.csv summary.csv; do
                if [ ! -e "$outdir/$name" ]; then cp "$source_dir/$name" "$outdir/$name"; fi
            done
        fi
        publish "$outdir"
        ;;
    simulate)
        python_run -m experiments.simulate "$@"
        ;;
    application)
        if [ "$#" -eq 0 ]; then
            python_run -m experiments.application --published-counts --outdir outputs/manuscript
        else
            python_run -m experiments.application "$@"
        fi
        ;;
    export)
        [ "$#" -eq 1 ] || { usage >&2; exit 2; }
        python_run -m experiments.tables --outdir "$1"
        ;;
    check)
        [ "$#" -eq 0 ] || { usage >&2; exit 2; }
        poetry run ruff check .
        poetry run ruff format --check .
        poetry run flake8 .
        poetry run mypy
        python_run -W error -m unittest discover -s tests
        ;;
    help|-h|--help) usage ;;
    *) usage >&2; exit 2 ;;
esac
