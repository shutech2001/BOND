from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
from math import erf, exp, pi, sqrt

import numpy as np

KAPPAS = (0.0, 1 / 12, 1 / 6, 1 / 4, 1 / 2)


@dataclass(frozen=True)
class Design:
    id: str
    family: str
    sizes: tuple[int, ...]
    external_arms: tuple[int, ...]
    external_location: float
    alternative: float
    target: float
    planning_variances: tuple[float, ...]
    sampling_variances: tuple[float, ...]
    radius_options: tuple[tuple[float, ...], ...]
    extent: float
    step: float
    kind: str = "principal"
    known_variance: bool = True
    student: bool = False
    tau: float = 0.0
    allow_conditional: bool = False
    # Equal identifiers denote equal DGPs, e.g. a target sensitivity and its parent.
    dgp_id: str = ""

    @property
    def covariate(self):
        return self.kind == "covariate"

    @property
    def random_effects(self):
        return self.kind == "four_sources"


@dataclass(frozen=True)
class Scenario:
    id: str
    control_mean: float
    shifts: tuple[float, ...]
    gamma: float = 0.0
    offsets: tuple[float, ...] = ()
    random_current: bool = False

    @property
    def delta(self):
        return self.shifts[0]


@dataclass
class Batch:
    means: np.ndarray
    variances: np.ndarray
    true_control: np.ndarray
    true_shifts: np.ndarray
    # Known-variance tests use variances, whereas a plug-in optimizer can
    # separately access the empirical variances of the same participants.
    sample_variances: np.ndarray | None = None


def _design(
    label,
    family,
    sizes,
    location,
    effect,
    extent,
    step,
    *,
    external_arms=(0,),
    sd=1.0,
    kind="principal",
    conditional=False,
):
    if family == "binary":
        planning = (0.25,) * len(sizes)
        ps = (location, location + effect, *(location + a * effect for a in external_arms))
        sampling = tuple(p * (1 - p) for p in ps)
    else:
        planning = sampling = (sd**2,) * len(sizes)
    radii = tuple((k * effect,) * len(external_arms) for k in KAPPAS)
    return Design(
        label,
        family,
        sizes,
        external_arms,
        location,
        effect,
        effect,
        planning,
        sampling,
        radii,
        extent,
        step,
        kind,
        known_variance=family == "normal",
        allow_conditional=conditional,
        dgp_id=label,
    )


def designs() -> dict[str, Design]:
    """Return the numerical designs and the six allocation settings of Figure 1.

    Design IDs and DGP IDs are distinct so that methods sharing a data-generating
    law also share their random number streams. Each radius grid is retained
    when defining discrepancies, including for tables reporting one radius.
    """
    a = _design("A", "binary", (200, 200, 100), 0.65, 0.12, 0.20, 0.01, conditional=True)
    b = _design("B", "binary", (150, 300, 300), 0.40, 0.10, 0.15, 0.01, conditional=True)
    c = _design("C", "normal", (30, 60, 60), 0.0, 1.5, 2.7, 0.1, sd=3.0, conditional=True)
    entries = [
        a,
        b,
        c,
        _design(
            "B_low",
            "binary",
            (125, 250, 250),
            0.20,
            0.10,
            0.10,
            0.01,
            kind="low_rate",
            conditional=True,
        ),
        _design(
            "C_small",
            "normal",
            (175, 350, 350),
            0.0,
            0.6,
            2.7,
            0.1,
            sd=3.0,
            kind="small_effect",
            conditional=True,
        ),
        replace(
            c,
            id="C_unknown",
            kind="unknown_variance",
            known_variance=False,
            allow_conditional=False,
        ),
        replace(
            c,
            id="C_student",
            dgp_id="C_student",
            kind="student",
            known_variance=False,
            student=True,
            allow_conditional=False,
        ),
    ]
    entries.extend(
        (
            replace(c, id="C_target_2of3", kind="target", target=2 / 3 * c.alternative),
            replace(
                c,
                id="C_sd1.5",
                dgp_id="C_sd1.5",
                kind="unequal_variance",
                sampling_variances=(9.0, 9.0, 2.25),
                planning_variances=(9.0, 9.0, 20.25),
                allow_conditional=False,
            ),
            replace(
                c,
                id="C_sd4.5_plan9",
                dgp_id="C_sd4.5",
                kind="unequal_variance",
                sampling_variances=(9.0, 9.0, 20.25),
                allow_conditional=False,
            ),
        )
    )
    for nt, external_size in product((120, 160, 180), (120, 480)):
        entries.append(
            _design(
                f"alloc_normal_{nt}_{external_size}",
                "normal",
                (240 - nt, nt, external_size),
                0.0,
                0.30,
                0.60,
                0.05,
                kind="allocation",
            )
        )
    entries.append(
        _design(
            "cov_normal_control", "normal", (80, 160, 480), 0.0, 0.30, 0.60, 0.05, kind="covariate"
        )
    )
    two = _design(
        "two_normal_6_6",
        "normal",
        (80, 160, 240, 240),
        0.0,
        0.30,
        0.20,
        0.05,
        external_arms=(0, 0),
        kind="two_sources",
    )
    radius = (1 / 6) * two.alternative
    entries.append(replace(two, radius_options=((radius, radius),), dgp_id="two_normal"))
    four = _design(
        "four_tau0.2",
        "normal",
        (25, 50, 40, 50, 45, 55),
        0.0,
        0.5,
        0.6,
        0.05,
        external_arms=(0, 0, 0, 0),
        kind="four_sources",
    )
    entries.append(replace(four, tau=0.2))
    return {d.id: d for d in entries}


def _axis(extent, step, radii):
    steps = int(round(extent / step))
    values = {round(i * step, 12): i * step for i in range(-steps, steps + 1)}
    for r in radii:
        for v in (r, -r):
            if v != 0:
                values[round(v, 12)] = v
    return tuple(values[k] for k in sorted(values))


def _number(v):
    return format(v if v != 0 else 0.0, ".12g")


@lru_cache(maxsize=64)
def scenarios(design: Design) -> tuple[Scenario, ...]:
    """Return all scenarios, retaining each distinct generative configuration."""
    d = design
    if d.covariate:
        out = []
        for gamma, offset in product((-0.5, -0.2, -0.1, 0.0, 0.1, 0.2, 0.5), (-0.10, 0.0, 0.10)):
            drift = 0.5 * gamma + offset
            label = f"gamma={_number(gamma)},u={_number(offset)}"
            out.append(Scenario(label, d.external_location, (drift,), gamma, (offset,)))
        return tuple(out)
    if d.kind == "two_sources":
        axes = [_axis(d.extent, d.extent, (r,)) for r in d.radius_options[0]]
        return tuple(
            Scenario("delta=" + ",".join(map(_number, ds)), d.external_location, ds)
            for ds in product(*axes)
        )
    grid = _axis(d.extent, d.step, (rs[0] for rs in d.radius_options))
    out = []
    for v in grid:
        out.append(
            Scenario("delta=" + _number(v), d.external_location - v, (v,) * len(d.external_arms))
        )
    if d.random_effects:
        out.append(
            Scenario(
                "exchangeable_current",
                d.external_location,
                (0.0,) * len(d.external_arms),
                random_current=True,
            )
        )
    return tuple(out)


def wasserstein(design: Design, scenario: Scenario, theta: float) -> tuple[float, ...]:
    """Population W1 for fixed distributions. Random locations use Batch.true_shifts."""
    d, s = design, scenario
    if d.covariate:
        return tuple(0.25 * abs(s.gamma) + abs(v) for v in s.shifts)
    if d.random_effects and d.tau > 0:
        return (float("nan"),) * len(d.external_arms)
    w = []
    for j, (arm, v) in enumerate(zip(d.external_arms, s.shifts, strict=True)):
        spread = (
            abs(sqrt(d.sampling_variances[j + 2]) - sqrt(d.sampling_variances[arm]))
            if d.family == "normal"
            else 0.0
        )
        if spread > 0:
            x = abs(v) / spread
            w.append(spread * sqrt(2 / pi) * exp(-x * x / 2) + abs(v) * erf(x / sqrt(2)))
        else:
            w.append(abs(v))
    return tuple(w)


def scenario_info(design: Design, scenario: Scenario, theta: float) -> dict:
    """Parameters of fixed populations, and nominal centers for random effects."""
    c = scenario.control_mean
    means = (
        c,
        c + theta,
        *(c + a * theta + v for a, v in zip(design.external_arms, scenario.shifts, strict=True)),
    )
    variances = (
        tuple(p * (1 - p) for p in means)
        if design.family == "binary"
        else design.sampling_variances
    )
    return dict(
        control_mean=c,
        treatment_mean=c + theta,
        means=means,
        variances=variances,
        shifts=scenario.shifts,
        wasserstein=wasserstein(design, scenario, theta),
    )


def _truth_fields(s, size):
    return np.full(size, s.control_mean), np.broadcast_to(s.shifts, (size, len(s.shifts)))


def exact_counts(design: Design, scenario: Scenario, theta: float, counts) -> Batch:
    """Build binary sufficient statistics for rows of the integer count grid."""
    counts = np.asarray(counts)
    n = np.array(design.sizes)
    if (
        design.family != "binary"
        or counts.ndim != 2
        or counts.shape[1] != len(n)
        or not np.isfinite(counts).all()
        or np.any(counts < 0)
        or np.any(counts > n)
        or not np.equal(counts, np.floor(counts)).all()
    ):
        raise ValueError("Expected a binary design and valid integer counts in every group")
    means = counts / n
    variances = means * (1 - means) * n / (n - 1)
    control, shifts = _truth_fields(scenario, len(means))
    return Batch(means, variances, control, shifts, sample_variances=variances)


def _covariate_sample(d, s, theta, size, rng):
    ys = []
    for i, (arm, n) in enumerate(zip((0, 1, *d.external_arms), d.sizes, strict=True)):
        gamma, offset = (s.gamma, s.offsets[i - 2]) if i >= 2 else (0.0, 0.0)
        shape = (size, n)
        x = rng.normal(gamma, 1, shape)
        beta = (0.5, 0.8)[arm]
        y = arm * theta + beta * x + offset + rng.normal(0.0, sqrt(1 - beta**2), shape)
        ys.append(y)
    means = np.column_stack([y.mean(axis=1) for y in ys])
    sample_vars = np.column_stack([y.var(axis=1, ddof=1) for y in ys])
    var = np.broadcast_to(d.sampling_variances, means.shape) if d.known_variance else sample_vars
    control, shifts = _truth_fields(s, size)
    return Batch(means, var, control, shifts, sample_variances=sample_vars)


def draw(
    design: Design,
    scenario: Scenario,
    theta: float,
    size: int,
    rng: np.random.Generator,
    conditional: bool = False,
) -> Batch:
    """Generate a batch; use a fresh generator/seed stream per independent run.

    Conditional normal evaluations fix the external mean. For methods using a
    sample variance in weight selection the fixed external variance is its
    design value. Binary conditional evaluations fix the integer count.
    """
    d, s = design, scenario
    if size < 1:
        raise ValueError("size must be positive")
    if conditional and not d.allow_conditional:
        raise ValueError(f"Conditional external observations are unspecified in {d.id}")
    if d.covariate:
        return _covariate_sample(d, s, theta, size, rng)
    control, shifts = _truth_fields(s, size)
    if d.random_effects:
        if s.random_current:
            control = rng.normal(s.control_mean, d.tau, size)
        external = rng.normal(d.external_location, d.tau, (size, len(d.external_arms)))
        shifts = external - control[:, None]
    truth = np.column_stack(
        (control, control + theta, control[:, None] + theta * np.array(d.external_arms) + shifts)
    )
    n = np.array(d.sizes)
    if d.family == "binary":
        counts = rng.binomial(n, truth)
        if conditional:
            fixed = truth[0, 2:] * n[2:]
            if not np.allclose(np.rint(fixed), fixed):
                raise ValueError("Conditional external responses must have integer counts")
            counts[:, 2:] = np.rint(fixed).astype(int)
        return exact_counts(d, s, theta, counts)
    var = np.array(d.sampling_variances)
    if d.student:
        means = np.empty_like(truth)
        sample_vars = np.empty_like(means)
        for i, group_n in enumerate(n):
            # t5 has variance 5/3. Locations vary only between groups.
            errors = rng.standard_t(5, (size, group_n)) * sqrt(var[i] * 3 / 5)
            means[:, i] = truth[:, i] + errors.mean(axis=1)
            sample_vars[:, i] = errors.var(axis=1, ddof=1)
    else:
        # Normal sample means and centered sums of squares are independent.
        means = rng.normal(truth, np.sqrt(var / n))
        sample_vars = rng.chisquare(n - 1, means.shape) * var / (n - 1)
    if conditional:
        means[:, 2:] = truth[:, 2:]
        sample_vars[:, 2:] = var[2:]
    analysis_vars = np.broadcast_to(var, means.shape) if d.known_variance else sample_vars
    return Batch(means, analysis_vars, control, shifts, sample_variances=sample_vars)
