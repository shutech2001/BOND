import json
from collections.abc import Sequence
from functools import partial
from pathlib import Path

import numpy as np
from scipy.special import ndtri
from scipy.stats import binom

from .comparators import is_bayesian
from .designs import exact_counts, scenario_info
from .sampling import TrialLaw, current_score

Z = ndtri(0.975)


def supports(d, method):
    return (
        d.family == "binary"
        and d.external_arms == (0,)
        and not d.covariate
        and method != "bond_plugin"
    )


def _mass(n, p):
    x = binom.pmf(np.arange(n + 1), n, p)
    if not np.isclose(x.sum(), 1.0, rtol=0.0, atol=3e-12):
        raise ArithmeticError(f"Binomial probabilities sum to {x.sum()}")
    return x / x.sum()


def _quantile_desc(scores, indices, wc, wt, wh):
    """The first descending score for which the upper mass exceeds alpha.

    Zero-mass outcomes cannot define a quantile. Equal scores are adjacent,
    so crossing anywhere in a run of ties yields the same strict cutoff.
    """
    left = 0.025
    nc, nt = len(wc), len(wt)
    for start in range(0, len(indices), 262144):
        stop = start + 262144
        take = indices[start:stop]
        ct, t = np.divmod(take, nt)
        h, c = np.divmod(ct, nc)
        weight = wh[h] * wc[c] * wt[t]
        total = np.sum(weight)
        if total > left:
            k = np.searchsorted(np.cumsum(weight), left, side="right")
            if k < len(weight):
                return float(scores[take[k]])
        left -= total
    raise ArithmeticError("Exact upper-tail calibration failed")


def _ess(n, v, other):
    return n * (v / other - 1.0) if other > 0 else (np.inf if v > 0 else np.nan)


def compute_exact(d, method, options, conditional, settings, directory, context, grid):
    """Compute per-scenario operating rows using the same fields as Accumulator."""
    radii = options[0][1]
    law = TrialLaw(d, method, radii, conditional, settings, directory)
    nc, nt, nh = d.sizes
    cc, tt = np.indices((nc + 1, nt + 1))
    shape = cc.shape
    cmean, tmean = cc / nc, tt / nt
    current_effect = tmean - cmean
    counts = np.column_stack((cc.ravel(), tt.ravel(), np.zeros(cc.size, int)))
    compatible = next(s for s in grid if abs(s.delta) < 1e-12)
    ext = scenario_info(d, compatible, 0.0)["means"][2]
    if not all(abs(scenario_info(d, s, 0.0)["means"][2] - ext) < 1e-12 for s in grid):
        raise ValueError("Historical count law varies across scenarios")
    haxis: Sequence[int]
    if conditional:
        h = round(nh * ext)
        if abs(h - nh * ext) > 1e-9:
            raise ValueError("Nonintegral conditional historical response count")
        haxis, wh = [h], np.ones(1)
    elif method == "current":
        haxis, wh = [0], np.ones(1)
    else:
        haxis, wh = range(nh + 1), _mass(nh, ext)
    native_threshold = method.startswith("bond")
    nominal = Z if method.startswith("bond") or not is_bayesian(method) else 0.975
    arrays = {}

    def add(key, value, w):
        value = np.broadcast_to(value, (cc.size,)).reshape(shape)
        if key not in arrays:
            arrays[key] = np.zeros(shape)
        arrays[key] += w * value

    temp = Path(directory)
    shape3 = (len(wh), nc + 1, nt + 1)
    scores = (
        None
        if native_threshold
        else np.memmap(temp / "scores.bin", dtype=float, mode="w+", shape=shape3)
    )
    context.update(stage="exact count integration", scenario=compatible.id)
    for k, (h, p) in enumerate(zip(haxis, wh, strict=True)):
        counts[:, 2] = h
        dat = exact_counts(d, compatible, 0.0, counts)
        res = law.calculate(dat, compatible, True)
        z = res["score"]
        if k == 0:
            current_z = current_score(dat, d.sizes).reshape(shape)
        if scores is not None:
            scores[k] = z.reshape(shape)
        add("nominal", z > nominal, p)
        for key in ("estimate", "control"):
            add(key, res[key], p)
            add(key + "2", res[key] ** 2, p)
        for key in ("borrowed", "sam_weight", "mixture_probability", "weight"):
            if key in res and np.isfinite(res[key]).all():
                add(key, res[key], p)
        add("mean_width", res["upper"] - res["lower"], p)
        for theta in (0.0, d.alternative):
            add(("coverage", theta), (res["lower"] <= theta) & (theta <= res["upper"]), p)

    # Cross-scenario inputs are only O(G*(nc+nt)), irrespective of the
    # number of historical count values. Current p changes with discrepancy.
    ps = {
        (s.id, e): (_mass(nc, s.control_mean), _mass(nt, s.control_mean + e))
        for s in grid
        for e in (0.0, d.alternative)
    }

    def expect(table, s, e):
        a, b = ps[s.id, e]
        return float(a @ (table @ b))

    nulls = {s.id: expect(arrays["nominal"], s, 0.0) for s in grid}
    needed = [s for s in grid if any(abs(s.delta) <= r[0] + 1e-11 for _, r in options)]
    cut = {s.id: nominal for s in grid}
    if scores is not None:
        context["stage"] = "exact discrete threshold selection"
        flat = scores.reshape(-1)
        order = np.argsort(flat, kind="quicksort")[::-1]
        for s in needed:
            cut[s.id] = _quantile_desc(flat, order, *ps[s.id, 0.0], wh)
        del order
    levels, fairs = {}, {}
    for i, r in options:
        subset = [s for s in grid if abs(s.delta) <= r[0] + 1e-11]
        levels[i] = dict(
            nominal=nominal,
            congruence=cut[compatible.id],
            restriction=max(cut[s.id] for s in subset),
        )
        fairs[i] = (max(nulls[s.id] for s in subset), max(nulls.values()))
    reject = {nominal: arrays["nominal"]}
    additional = {float(v) for by_regime in levels.values() for v in by_regime.values()} - set(
        reject
    )
    for critical in additional:
        assert scores is not None
        # Stream each H slice; a full extra HxCxT boolean cube is unnecessary.
        table = np.zeros(shape)
        for k, w in enumerate(wh):
            table += w * (scores[k] > critical)
        reject[critical] = table
    if scores is not None:
        del scores
    rows = []
    context["stage"] = "exact evaluation"
    current_nom = current_z > Z
    for s in grid:
        for theta in (0.0, d.alternative):
            average = partial(expect, s=s, e=theta)

            p0 = s.control_mean
            observed = {
                k: average(v)
                for k, v in arrays.items()
                if k not in ("nominal", ("coverage", 0.0), ("coverage", d.alternative))
            }
            bias = observed["estimate"] - theta
            mse = max(observed["estimate2"] - 2 * theta * observed["estimate"] + theta**2, 0.0)
            cvar = max(observed["control2"] - observed["control"] ** 2, 0.0)
            cmse = cvar + (observed["control"] - p0) ** 2
            v0 = p0 * (1 - p0) / nc
            current_bias = average(current_effect - theta)
            current_mse = average((current_effect - theta) ** 2)
            common = dict(
                bias=bias,
                mse=mse,
                rmse=np.sqrt(mse),
                control_mse=cmse,
                relative_bias=bias - current_bias,
                relative_mse=mse - current_mse,
                current_bias=current_bias,
                current_mse=current_mse,
                current_control_mse=v0,
                control_mse_ess=_ess(nc, v0, cmse),
                effective_controls=_ess(nc, v0, cvar),
                coverage=average(arrays["coverage", theta]),
                mean_width=observed["mean_width"],
                mean_weight=observed.get("weight", np.nan),
                probability_mass_or_replicates=1.0,
                enumerated_or_simulated_rows=int(np.prod(shape3)),
                design=d.id,
                conditional=int(conditional),
                method=method,
                scenario=s.id,
                delta=s.delta,
                shifts=json.dumps(s.shifts),
                theta=theta,
                profile=settings.profile,
                engine="exact",
                restriction_basis="mean drift",
            )
            for key in ("borrowed", "sam_weight", "mixture_probability"):
                common[key] = observed.get(key, np.nan)
            for key in ("bias", "mse", "relative_bias", "relative_mse", "coverage"):
                common[key + "_mcse"] = 0.0
            info = scenario_info(d, s, theta)
            reference = average(current_nom)
            for i, r in options:
                inside = abs(s.delta) <= r[0] + 1e-11
                wf = info["wasserstein"]
                fair = fairs[i]
                fair_ref = [average(current_z > -ndtri(np.clip(a, 0, 1))) for a in fair]
                for regime, critical in levels[i].items():
                    rate = average(reject[critical])
                    row = dict(
                        common,
                        regime=regime,
                        threshold=critical,
                        rejection=rate,
                        mcse=0.0,
                        current_rejection=reference,
                        current_rejection_mcse=0.0,
                        paired_rejection_difference=rate - reference,
                        paired_rejection_difference_mcse=0.0,
                        grid_inside=inside,
                        mean_drift_inside=float(inside),
                        wasserstein=json.dumps(wf),
                        wasserstein_inside=float(wf[0] <= r[0] + 1e-11),
                        radius_index=i,
                        kappa=r[0] / d.alternative,
                        radii=json.dumps(r),
                    )
                    for idx, scope in enumerate(("within", "full")):
                        nominal_regime = regime == "nominal"
                        row["fair_level_" + scope] = fair[idx] if nominal_regime else np.nan
                        row["fair_current_power_" + scope] = (
                            fair_ref[idx] if nominal_regime else np.nan
                        )
                        row["fair_difference_" + scope] = (
                            rate - fair_ref[idx] if nominal_regime else np.nan
                        )
                        for stem in ("fair_difference_", "fair_current_power_"):
                            row[stem + scope + "_mcse"] = 0.0 if nominal_regime else np.nan
                    rows.append(row)
    return rows
