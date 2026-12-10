from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import ndtr, ndtri


@dataclass(frozen=True)
class BondPlan:
    """Weights, likelihood discounts and planning quantities for the supplied contrast."""

    weights: NDArray[np.float64]
    discounts: NDArray[np.float64]
    discounted_counts: NDArray[np.float64]
    bias_allowance: NDArray[np.float64] | np.float64
    planning_se: NDArray[np.float64] | np.float64
    criterion: NDArray[np.float64] | np.float64
    planning_power: NDArray[np.float64] | np.float64


@dataclass(frozen=True)
class BondResult(BondPlan):
    """Observed contrast and bias-adjusted inference under the chosen plan."""

    arm_means: NDArray[np.float64]
    estimate: NDArray[np.float64]
    se: NDArray[np.float64]
    score: NDArray[np.float64]
    pvalue: NDArray[np.float64] | np.float64
    lower: NDArray[np.float64]
    upper: NDArray[np.float64]
    reject: NDArray[np.bool_] | np.bool_


def _layout(sizes: ArrayLike, arms: ArrayLike, contrast: ArrayLike):
    n = np.asarray(sizes, dtype=float)
    a = np.asarray(arms)
    c = np.asarray(contrast, dtype=float)
    if (
        n.ndim != 1
        or not len(n)
        or a.shape != n.shape
        or c.ndim != 1
        or not np.all(np.isfinite(n))
        or np.any(n != np.floor(n))
        or np.any(n < 2)
    ):
        raise ValueError("Every group needs an arm and an integer sample size of at least 2.")
    if (
        not np.issubdtype(a.dtype, np.integer)
        or np.any(a < 0)
        or np.any(a >= len(c))
        or not np.all(np.isfinite(c))
        or np.any(c == 0)
        or abs(c.sum()) > 1e-8
    ):
        raise ValueError(
            "Arms must index all nonzero contrast coefficients, which must sum to zero."
        )
    a = a.astype(np.intp, copy=False)
    current = np.full(len(c), len(n), dtype=np.intp)
    np.minimum.at(current, a, np.arange(len(n)))
    if np.any(current == len(n)):
        raise ValueError("Each contrast arm must contain a concurrent group.")
    external = np.ones(len(n), dtype=bool)
    external[current] = False
    return n, a, c, current, external


def _external_values(
    value: ArrayLike, external: NDArray[np.bool_], name: str
) -> NDArray[np.float64]:
    """Allow a scalar, one input per external group, or one per column."""
    values = np.asarray(value, dtype=float)
    out = np.zeros(len(external))
    if values.ndim == 0 or values.shape == (int(external.sum()),):
        out[external] = values
    elif values.shape == external.shape:
        out[external] = values[external]
    else:
        raise ValueError(f"{name} must be scalar or contain one value per group or external group.")
    if np.any(out < 0) or not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain finite, nonnegative values.")
    return out


def _bounded_newton(f, lo, hi):
    """Safeguarded Newton for increasing piecewise-linear functions, one per arm."""
    x = lo
    for step in range(96):
        residual, slope = f(x)
        correction = residual / slope
        lo = np.where(residual < 0, x, lo)
        hi = np.where(residual > 0, x, hi)
        done = (abs(correction) <= 8 * np.finfo(float).eps * abs(x)) | (hi <= lo)
        if np.all(done):
            break
        newton = x - correction
        midpoint = np.where(hi * 0.25 > lo, np.sqrt(lo) * np.sqrt(hi), lo + (hi - lo) * 0.5)
        trial = np.where((step < 12) & (newton > lo) & (newton < hi), newton, midpoint)
        x = np.where(done, x, trial)
    return x


def _bracketed_weights(arms, current, q, cost, cap_ratio, target):
    """Recover the optimum from monotone scalar equations if the faces cycle."""
    # All arms have mass s before normalization, and their multipliers sum
    # to target. For a fixed multiplier the concurrent mass solves
    # qc*xc = lambda + sum u_h*(lambda - cost_h - q_h*u_h*xc)_+.
    # Solve all arms in parallel; no grouping or sorting of sources is needed.
    qc = q[current]
    active = cap_ratio > 0
    precision = 1 / q
    cap_q = cap_ratio * q
    # The multi-source solver writes through a row-major view of this buffer.
    weights = np.zeros(q.shape, dtype=float)

    def arm_sum(values):
        return np.bincount(arms, values, len(current))

    inverse_max_precision = 1 / (1 / qc + arm_sum(precision * active))

    def multiplier_residual(mass):
        def arm_residual(multiplier):
            gain = np.maximum(multiplier[arms] - cost, 0) * active

            def current_residual(xc):
                excess = gain - cap_q * xc[arms]
                residual = qc * xc - multiplier - arm_sum(cap_ratio * np.maximum(excess, 0))
                slope = qc + arm_sum((excess > 0) * cap_ratio * cap_q)
                return residual, slope

            xc = _bounded_newton(
                current_residual, multiplier / qc, (multiplier + arm_sum(cap_ratio * gain)) / qc
            )
            upper = cap_ratio * xc[arms]
            unconstrained = gain * precision
            capped = unconstrained > upper
            free = (gain > 0) & ~capped
            weights[:] = np.minimum(unconstrained, upper)
            weights[current] = xc
            d = 1 + arm_sum(capped * cap_ratio)
            bundle_q = qc + arm_sum(capped * cap_ratio * cap_q)
            return arm_sum(weights) - mass, d * (d / bundle_q) + arm_sum(free * precision)

        multiplier = _bounded_newton(arm_residual, mass * inverse_max_precision, mass * qc)
        _, slope = arm_residual(multiplier)
        return multiplier.sum() - target, (1 / slope).sum()

    mass = _bounded_newton(
        multiplier_residual, target / qc.sum(), target / inverse_max_precision.sum()
    )
    multiplier_residual(mass)
    return weights / arm_sum(weights)[arms]


def _many_weights(arms, current, q, cost, cap_ratio, eligible, target, weights):
    """Solve the multi-source KKT equations with linear-space grouped reductions.

    On a face, a capped external group moves with its concurrent group at a
    fixed ratio. Combine those groups into one variable per arm. Every other
    positive group is free. For a common unnormalized arm mass s the multiplier
    in arm a is (s + J_a) / H_a, and the multipliers sum to target. These two
    linear equations give the exact optimum on the face; the marginal gains
    below certify whether it is also the solution with the original bounds.
    """
    cost = np.where(eligible, cost, 0.0)
    cap_ratio = np.where(eligible, cap_ratio, 0.0)
    group_count = len(arms)
    inputs = q.reshape(-1, group_count)
    outputs = weights.reshape(-1, group_count)
    # Bound temporary memory even when each replicate has its own variances.
    block_size = max(1, 65536 // group_count)
    for start in range(0, len(inputs), block_size):
        variances = inputs[start : start + block_size]
        out = outputs[start : start + block_size]
        _weight_block(arms, current, variances, cost, cap_ratio, eligible, target, out)


def _weight_block(arms, current, variances, cost, cap_ratio, eligible, target, out):
    arm_count = len(current)
    rows = len(variances)
    arm_shape: tuple[int, ...]
    if rows == 1:
        variances = variances[0]
        bins = arms
        arm_shape = (arm_count,)
    else:
        bins = (np.arange(rows)[:, None] * arm_count + arms).ravel()
        arm_shape = (rows, arm_count)

    def arm_sum(values):
        return np.bincount(bins, values.ravel(), rows * arm_count).reshape(arm_shape)

    precision = 1 / variances
    current_q = variances[..., current]
    if not cost.any() and np.all((~eligible) | (current_q[..., arms] <= variances * cap_ratio)):
        # With zero discrepancy and nonbinding caps the optimum is inverse-variance pooling.
        enabled = eligible.copy()
        enabled[current] = True
        active_precision = precision * enabled
        out[:] = active_precision / arm_sum(active_precision)[..., arms]
        return
    mass = target / current_q.sum(axis=-1, keepdims=True)
    marginal = (current_q * mass)[..., arms] - cost
    limit = variances * cap_ratio
    free = eligible & (marginal > 0) & (marginal < limit * mass)
    capped = eligible & (marginal > 0) & ~free
    cap_squared_q = limit * cap_ratio
    cap_cost = cost * cap_ratio
    for _ in range(16):
        capped_ratio = capped * cap_ratio
        bundle_size = 1 + arm_sum(capped_ratio)
        bundle_q = current_q + arm_sum(capped * cap_squared_q)
        bundle_cost = arm_sum(capped * cap_cost)
        size_over_q = bundle_size / bundle_q
        free_precision = free * precision
        h = size_over_q * bundle_size + arm_sum(free_precision)
        j = size_over_q * bundle_cost + arm_sum(free_precision * cost)
        inverse_h = 1 / h
        mass = (target - (j * inverse_h).sum(axis=-1, keepdims=True)) / inverse_h.sum(
            axis=-1, keepdims=True
        )
        multiplier = (mass + j) * inverse_h
        current_ray = (bundle_size * multiplier - bundle_cost) / bundle_q
        by_source = multiplier[..., arms]
        marginal = by_source - cost
        upper = limit * current_ray[..., arms]
        # A few ulps at a cap can belong to either incident face.
        tolerance = 8 * np.finfo(float).eps * np.maximum(abs(by_source), cost)
        positive = eligible & (marginal > tolerance)
        next_free = positive & (marginal < upper - tolerance)
        next_capped = positive & ~next_free
        settled = ((free == next_free) & (capped == next_capped)).all(axis=-1)
        settled &= (mass[..., 0] > 0) & (current_ray > 0).all(axis=-1)
        if settled.all():
            break
        free, capped = next_free, next_capped
    # Solve by bracketing only the rows whose proposed face was not certified.
    mass = np.where(settled[..., None], mass, 1.0)
    out[:] = (free * marginal * precision + capped * cap_ratio * current_ray[..., arms]) / mass
    out[..., current] = current_ray / mass
    if not settled.all():
        inputs = variances.reshape(rows, len(arms))
        for row in np.flatnonzero(~settled):
            out[row] = _bracketed_weights(arms, current, inputs[row], cost, cap_ratio, target)


def plan_bond(
    *,
    sizes: ArrayLike,
    arms: ArrayLike,
    contrast: ArrayLike,
    radii: ArrayLike,
    target: float,
    planning_variances: ArrayLike,
    binary: bool = False,
    caps: ArrayLike = 1.0,
    alpha: float = 0.025,
    discounts: ArrayLike | None = None,
) -> BondPlan:
    """Choose BOND weights using prespecified inputs, without observed group means.

    Radii and discount caps can be scalars, external-group vectors or group
    vectors. External groups follow input-column order. Planning variances are
    positive individual-level variances (or upper bounds), one per group.
    A vector of externally fixed discounts evaluates that alternative design.
    For optimized weights, planning power gives the normal-approximation lower
    bound when the planning variances bound the true variances. For fixed
    discounts, this interpretation also requires target >= 2 * bias_allowance.
    Current groups have
    discount one and discounted count equal to their concurrent sample size.
    """
    n = np.asarray(sizes, dtype=float)
    a = np.asarray(arms)
    c = np.asarray(contrast, dtype=float)
    r = np.asarray(radii, dtype=float)
    v = np.asarray(planning_variances, dtype=float)
    cap = np.asarray(caps, dtype=float)
    fixed = None if discounts is None else np.asarray(discounts, dtype=float)
    if (
        n.size <= 1024
        and n.ndim == a.ndim == c.ndim == 1
        and a.dtype.kind in "iu"
        and max(r.ndim, v.ndim, cap.ndim) <= 1
        and (fixed is None or fixed.ndim <= 1)
        and np.isscalar(target)
        and np.isscalar(alpha)
        and np.isscalar(binary)
    ):
        # Repeated calls with different observations often share the entire design.
        # Value keys detect in-place edits. Only small, unbatched plans are retained.
        result = _cached_plan(
            n.tobytes(),
            a.tobytes(),
            a.dtype.str,
            c.tobytes(),
            _vector_key(r),
            target,
            _vector_key(v),
            binary,
            _vector_key(cap),
            alpha,
            None if fixed is None else _vector_key(fixed),
        )
        return replace(
            result,
            weights=result.weights.copy(),
            discounts=result.discounts.copy(),
            discounted_counts=result.discounted_counts.copy(),
        )
    return _calculate_plan(n, a, c, r, target, v, binary, cap, alpha, fixed)


def _vector_key(array):
    return array.item() if array.ndim == 0 else array.tobytes()


@lru_cache(maxsize=128)
def _cached_plan(n, a, arm_dtype, c, r, target, v, binary, cap, alpha, fixed) -> BondPlan:
    def vector(value):
        return np.frombuffer(value, dtype=float) if isinstance(value, bytes) else value

    return _calculate_plan(
        vector(n),
        np.frombuffer(a, dtype=arm_dtype),
        vector(c),
        vector(r),
        target,
        vector(v),
        binary,
        vector(cap),
        alpha,
        vector(fixed),
    )


def _calculate_plan(
    sizes, arms, contrast, radii, target, planning_variances, binary, caps, alpha, discounts
) -> BondPlan:
    n, a, c, current, external = _layout(sizes, arms, contrast)
    if not np.isfinite(target) or target <= 0 or not 0 < alpha < 0.5:
        raise ValueError("target must be positive and alpha must be between 0 and 0.5.")
    r = _external_values(radii, external, "radii")
    if binary:
        r = np.minimum(r, 1.0)
    cap = _external_values(caps, external, "caps")
    v = np.asarray(planning_variances, dtype=float)
    if v.ndim == 0:
        v = np.broadcast_to(v, n.shape)
    if v.shape[-1] != len(n) or np.any(v <= 0) or not np.all(np.isfinite(v)):
        raise ValueError("Positive, finite planning variances are needed for every group.")
    q = c[a] ** 2 * v / n
    penalty = np.abs(c[a]) * r
    cap_ratio = cap * n / n[current[a]]
    # The multi-source solver writes through a row-major view of this buffer.
    weights = np.zeros(q.shape, dtype=float)
    weights[..., current] = 1.0
    # A positive external weight needs a marginal cost below its arm multiplier.
    # All arm multipliers are positive and sum to the target effect.
    eligible = external & (cap > 0) & (penalty < 0.5 * target)
    hist = np.flatnonzero(eligible)
    if discounts is not None:
        lam = _external_values(discounts, external, "discounts")
        if np.any(lam > cap):
            raise ValueError("A fixed discount exceeds its cap.")
        lam[current] = 1
        counts = lam * n
        weights[...] = counts / np.bincount(a, weights=counts)[a]
    elif len(hist) == 1:
        j = hist[0]
        i = current[a[j]]
        C, H = q[..., i], q[..., j]
        other = current[current != i]
        other_var = q[..., other[0]] if len(other) == 1 else q[..., other].sum(axis=-1)
        gain = target * C - 2 * penalty[j] * (C + other_var)
        current_term = target * H + 2 * penalty[j] * other_var
        ratio = np.minimum(np.maximum(gain, 0) / current_term, cap_ratio[j])
        current_weight = 1 / (1 + ratio)
        w = ratio * current_weight
        weights[..., j] = w
        weights[..., i] = current_weight
        lam = np.zeros_like(weights)
        lam[..., current] = 1.0
        lam[..., j] = ratio * (n[i] / n[j])
        bias = penalty[j] * w
        planning_se = np.sqrt(C * current_weight**2 + other_var + H * w**2)
        return _plan_result(weights, lam, n, bias, planning_se, target, alpha)
    elif len(hist) > 1:
        _many_weights(a, current, q, 2 * penalty, cap_ratio, eligible, target, weights)

    bias = (penalty * weights).sum(axis=-1)
    planning_se = np.sqrt((q * weights**2).sum(axis=-1))
    lam = weights / weights[..., current[a]] * (n[current[a]] / n)
    return _plan_result(weights, lam, n, bias, planning_se, target, alpha)


def _plan_result(weights, lam, n, bias, planning_se, target, alpha) -> BondPlan:
    criterion = (target - 2 * bias) / planning_se
    return BondPlan(
        weights, lam, lam * n, bias, planning_se, criterion, ndtr(criterion + ndtri(alpha))
    )


def _arm_means(means, weights, arms, arm_count):
    if arm_count <= 4 and (means.ndim > 1 or weights.ndim > 1):
        # For a few arms, matrix multiplication amortizes grouping over all replicates.
        grouping = np.zeros((len(arms), arm_count))
        if weights.ndim == 1:
            grouping[np.arange(len(arms)), arms] = weights
            return means @ grouping
        grouping[np.arange(len(arms)), arms] = 1
        return (means * weights) @ grouping
    weighted = means * weights
    if weighted.ndim == 1:
        return np.bincount(arms.astype(np.intp, copy=False), weights=weighted)
    sums = np.zeros((arm_count, *weighted.shape[:-1]))
    np.add.at(sums, arms, np.moveaxis(weighted, -1, 0))
    return np.moveaxis(sums, 0, -1)


def bond(
    *,
    sizes: ArrayLike,
    means: ArrayLike,
    variances: ArrayLike,
    arms: ArrayLike,
    contrast: ArrayLike,
    radii: ArrayLike,
    target: float,
    planning_variances: ArrayLike,
    binary: bool = False,
    caps: ArrayLike = 1.0,
    alpha: float = 0.025,
    discounts: ArrayLike | None = None,
) -> BondResult:
    """Estimate a contrast with BOND and perform the bias-aware Wald test.

    For external controls only, use arms=[0, 1, 0], contrast=[-1, 1] and
    pass [current control, current treatment, external control] summaries.
    Means, variances and optionally planning_variances accept a batch of rows.
    Use separate unbiased group variances for inference, or supply the known
    group variances. For binary data with y responses in n participants this
    variance is n * (y/n) * (1-y/n) / (n-1). A zero standard error gives a
    non-rejection and an uninformative interval (full contrast support).
    """
    plan = plan_bond(
        sizes=sizes,
        arms=arms,
        contrast=contrast,
        radii=radii,
        target=target,
        planning_variances=planning_variances,
        binary=binary,
        caps=caps,
        alpha=alpha,
        discounts=discounts,
    )
    n, a, c = np.asarray(sizes), np.asarray(arms), np.asarray(contrast)
    group_means = np.asarray(means, dtype=float)
    group_variances = np.asarray(variances, dtype=float)
    if (
        group_means.ndim == 0
        or group_means.shape[-1] != len(n)
        or group_variances.ndim == 0
        or group_variances.shape[-1] != len(n)
        or not np.all(np.isfinite(group_means))
        or not np.all(np.isfinite(group_variances))
        or np.any(group_variances < 0)
        or (binary and np.any((group_means < 0) | (group_means > 1)))
    ):
        raise ValueError("Supply valid means and finite nonnegative variances for every group.")
    by_arm = _arm_means(group_means, plan.weights, a, len(c))
    estimate = by_arm @ c
    variance_scale = c[a] ** 2 / n
    if plan.weights.ndim == 1:
        se = np.sqrt(group_variances @ (plan.weights**2 * variance_scale))
    else:
        se = np.sqrt((plan.weights**2 * group_variances * variance_scale).sum(axis=-1))
    estimate, se = np.broadcast_arrays(estimate, se)
    score = np.divide(
        estimate - plan.bias_allowance, se, out=np.full(estimate.shape, -np.inf), where=se > 0
    )
    z = -ndtri(alpha)
    width = plan.bias_allowance + z * se
    support = c[c > 0].sum() if binary else np.inf
    lower = np.where(se > 0, estimate - width, -support)
    upper = np.where(se > 0, estimate + width, support)
    return BondResult(
        **vars(plan),
        arm_means=by_arm,
        estimate=estimate,
        se=se,
        score=score,
        pvalue=ndtr(-score),
        lower=lower,
        upper=upper,
        reject=score > z,
    )
