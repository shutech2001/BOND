from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import ndtri

from .comparators import is_bayesian
from .designs import Design, Scenario, scenario_info, scenarios
from .exact import compute_exact
from .exact import supports as supports_exact
from .metrics import Accumulator
from .sampling import DiscreteQuantile, TrialLaw, current_score

type RadiusOptions = list[tuple[int, tuple[float, ...]]]
type ResultRow = dict[str, Any]

ALPHA = 0.025
Z = float(ndtri(1 - ALPHA))


@dataclass(frozen=True)
class Settings:
    calibration: int = 50000
    null: int = 20000
    alternative: int = 10000
    binary: str = "exact"
    order: int = 32
    mc_batch: int = 2000
    exact_batch: int = 32768
    cache_gib: float = 8
    grid: str = "full"

    @property
    def profile(self) -> str:
        # Cache capacity is a storage choice. Numerical settings identify the reported run.
        return "protocol" if replace(self, cache_gib=Settings.cache_gib) == Settings() else "pilot"


def inside(shifts, radii):
    return bool(np.all(np.abs(shifts) <= np.array(radii) + 1e-11))


def compatible(s: Scenario) -> bool:
    return (
        inside(s.shifts, [0] * len(s.shifts))
        and not s.random_current
        and s.gamma == 0
        and not any(s.offsets)
    )


def study_grid(d: Design, options: RadiusOptions, mode: str) -> tuple[Scenario, ...]:
    grid = scenarios(d)
    if mode == "full":
        return tuple(grid)
    # A pilot checks both signed extremes, compatibility and radius boundaries.
    if d.covariate:
        # Cross extreme and zero covariate shifts with the unexplained offsets
        # so that the within-gamma variation is observable on the pilot plots.
        gammas = sorted({s.gamma for s in grid})
        near = min(abs(g) for g in gammas if g != 0)
        return tuple(
            s
            for s in grid
            if s.gamma in (gammas[0], 0.0, gammas[-1])
            or (abs(s.gamma) == near and not any(s.offsets))
        )
    if d.kind == "two_sources":
        # Include conflicting source effects, the center and all combinations
        # of the two signed design boundaries, including one compatible source.
        radii = d.radius_options[0]
        return tuple(
            s
            for s in grid
            if all(np.isclose(abs(v), d.extent) for v in s.shifts)
            or all(v == 0 or np.isclose(abs(v), r) for v, r in zip(s.shifts, radii, strict=True))
        )
    bound = max(abs(s.delta) for s in grid)
    values = {0.0, bound, *(r[0] for _, r in options)}
    return tuple(s for s in grid if any(abs(abs(s.delta) - x) < 1e-11 for x in values))


def primary_key(row: ResultRow) -> tuple:
    return tuple(row[k] for k in ("design", "conditional", "method", "radius_index"))


def equivalent(power: float, d: Design, scenario: Scenario) -> float:
    info = scenario_info(d, scenario, d.alternative)
    z_sum = Z + ndtri(power)
    if z_sum <= 0:
        return np.nan
    denominator = (d.alternative / z_sum) ** 2 - info["variances"][1] / d.sizes[1]
    return info["variances"][0] / denominator if denominator > 0 else np.inf


def summaries(rows: list[ResultRow], d: Design, by_id: dict[str, Scenario]) -> list[ResultRow]:
    by_radius: dict[tuple, list[ResultRow]] = defaultdict(list)
    for row in rows:
        by_radius[primary_key(row)].append(row)
    output = []
    for records in by_radius.values():
        nominal = [r for r in records if r["regime"] == "nominal"]
        null = [r for r in nominal if r["theta"] == 0]
        restricted_null = [r for r in null if r["grid_inside"]]
        zero = next(r for r in nominal if r["theta"] > 0 and compatible(by_id[r["scenario"]]))
        restrict = [r for r in records if r["regime"] == "restriction" and r["grid_inside"]]
        alts = [r for r in restrict if r["theta"] > 0]
        worst = min(alts, key=lambda r: r["rejection"])
        zero_restr = next(r for r in alts if compatible(by_id[r["scenario"]]))
        maxr = max(restricted_null, key=lambda r: r["rejection"])
        maxg = max(null, key=lambda r: r["rejection"])
        actual = max((r for r in restrict if r["theta"] == 0), key=lambda r: r["rejection"])
        # For a scalar external control, negative discrepancy is adverse.
        # With more than one source, a single ordering of discrepancies is undefined.
        scalar = len(d.external_arms) == 1 and not d.covariate
        crosses = [abs(r["delta"]) for r in null if r["delta"] <= 0 and r["rejection"] > 2 * ALPHA]
        tol = min(crosses, default=np.inf) if scalar else np.nan
        fields = (
            "profile",
            "engine",
            "design",
            "method",
            "conditional",
            "radius_index",
            "kappa",
            "radii",
            "restriction_basis",
        )
        record = {k: zero[k] for k in fields}
        passes = actual["rejection"] <= ALPHA + 1e-12
        gaussian_guarantee = (
            zero["method"] == "bond"
            and not zero["conditional"]
            and d.family == "normal"
            and d.known_variance
            and not d.student
            and not (d.random_effects and d.tau > 0)
        )
        eligible = passes or gaussian_guarantee
        record.update(
            equivalent_controls_basis=(
                "known Gaussian size bound"
                if gaussian_guarantee
                else "evaluated size"
                if passes
                else "ineligible"
            ),
            size_within=maxr["rejection"],
            size_full=maxg["rejection"],
            size_within_scenario=maxr["scenario"],
            size_full_scenario=maxg["scenario"],
            size_within_delta=maxr["delta"],
            size_full_delta=maxg["delta"],
            size_within_mcse=maxr["mcse"],
            size_full_mcse=maxg["mcse"],
            power_zero=zero["rejection"],
            min_power_restriction=worst["rejection"],
            min_power_scenario=worst["scenario"],
            min_power_mcse=worst["mcse"],
            size_restriction=actual["rejection"],
            size_constraint_observed=int(passes),
            fair_zero_within=zero["fair_difference_within"],
            fair_zero_full=zero["fair_difference_full"],
            fair_min_within=min(
                r["fair_difference_within"] for r in nominal if r["theta"] > 0 and r["grid_inside"]
            ),
            fair_min_full=min(
                r["fair_difference_full"] for r in nominal if r["theta"] > 0 and r["grid_inside"]
            ),
            effective_controls=zero["effective_controls"],
            equivalent_controls_zero=equivalent(
                zero_restr["rejection"], d, by_id[zero_restr["scenario"]]
            )
            if eligible
            else np.nan,
            equivalent_controls_min=equivalent(worst["rejection"], d, by_id[worst["scenario"]])
            if eligible
            else np.nan,
            tolerance=tol,
        )
        output.append(record)
    return output


def null_statistics(
    law: TrialLaw, s: Scenario, nominal: float, need_cutoff: bool
) -> tuple[float, float]:
    mass = rejects = 0.0
    discrete = DiscreteQuantile(law.directory) if law.exact and need_cutoff else None
    try:
        for _, result, w in law.batches(s, 0.0, "scores"):
            mass += w.sum()
            rejects += w @ (result["score"] > nominal)
            if discrete is not None:
                discrete.add(result["score"], w)
        if not need_cutoff:
            cutoff = nominal
        elif discrete is not None:
            cutoff = discrete.quantile(1 - ALPHA)
        else:
            scores = np.concatenate(
                [res["score"] for _, res, _ in law.batches(s, 0.0, "calibration")]
            )
            cutoff = float(np.quantile(scores, 1 - ALPHA, method="inverted_cdf"))
        if law.exact and not np.isclose(mass, 1, atol=2e-12, rtol=0):
            raise FloatingPointError(f"Binomial mass sums to {mass}")
        return float(rejects / mass), cutoff
    finally:
        if discrete is not None:
            discrete.close()


def compute(
    d: Design,
    method: str,
    options: RadiusOptions,
    conditional: bool,
    settings: Settings,
    directory: str | Path,
    context: dict[str, Any],
) -> tuple[list[ResultRow], list[ResultRow]]:
    grid = study_grid(d, list(enumerate(d.radius_options)), settings.grid)
    by_id = {s.id: s for s in grid}
    if settings.binary == "exact" and supports_exact(d, method):
        rows = compute_exact(d, method, options, conditional, settings, directory, context, grid)
        return rows, summaries(rows, d, by_id)
    law = TrialLaw(d, method, options[0][1], conditional, settings, directory)
    native = method.startswith("bond")
    nominal = Z if method.startswith("bond") or not is_bayesian(method) else 1 - ALPHA
    nulls = {}
    context["stage"] = "nominal size and calibration"
    for s in grid:
        context["scenario"] = s.id
        needed = not native and (compatible(s) or any(inside(s.shifts, r) for _, r in options))
        nulls[s.id] = null_statistics(law, s, nominal, needed)
    zero = next(s for s in grid if compatible(s))
    thresholds, fair = {}, {}
    for i, radii in options:
        relevant = [nulls[s.id] for s in grid if inside(s.shifts, radii)]
        thresholds[i] = dict(
            nominal=nominal,
            congruence=nulls[zero.id][1],
            restriction=max(val[1] for val in relevant),
        )
        fair[i] = dict(
            within=max(val[0] for val in relevant), full=max(val[0] for val in nulls.values())
        )
    rows = []
    for s in grid:
        context["scenario"] = s.id
        for theta in (0.0, d.alternative):
            context.update(stage="evaluation", theta=theta)
            accum = {
                i: Accumulator(
                    theta,
                    r,
                    thresholds[i],
                    {"nominal": fair[i], "congruence": {}, "restriction": {}},
                    d.sizes[0],
                    histogram=method == "bond_plugin",
                )
                for i, r in options
            }
            for data, result, w in law.batches(s, theta, "evaluation"):
                current = current_score(data, d.sizes)
                for a in accum.values():
                    a.update(data, result, w, current)
            info = scenario_info(d, s, theta)
            for i, r in options:
                for row in accum[i].finish(law.exact):
                    row.update(
                        design=d.id,
                        conditional=int(conditional),
                        method=method,
                        radius_index=i,
                        kappa=r[0] / d.alternative,
                        radii=json.dumps(r),
                        scenario=s.id,
                        delta=s.delta,
                        shifts=json.dumps(s.shifts),
                        theta=theta,
                        threshold=thresholds[i][row["regime"]],
                        fair_level_within=fair[i]["within"]
                        if row["regime"] == "nominal"
                        else np.nan,
                        fair_level_full=fair[i]["full"] if row["regime"] == "nominal" else np.nan,
                        profile=settings.profile,
                        engine="exact" if law.exact else "monte_carlo",
                        grid_inside=inside(s.shifts, r),
                        wasserstein=json.dumps(info["wasserstein"]),
                        restriction_basis="population centers"
                        if d.random_effects and d.tau
                        else "mean drift",
                    )
                    row["wasserstein_inside"] = (
                        row["mean_drift_inside"]
                        if d.random_effects
                        else float(inside(info["wasserstein"], r))
                    )
                    rows.append(row)
    return rows, summaries(rows, d, by_id)
