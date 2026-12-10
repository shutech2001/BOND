from functools import lru_cache

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.interpolate import PchipInterpolator
from scipy.signal import fftconvolve
from scipy.special import (
    betainc,
    betaln,
    expit,
    gammaln,
    logit,
    logsumexp,
    ndtr,
    ndtri,
    roots_legendre,
    xlog1py,
    xlogy,
)
from scipy.stats import norm

from .designs import Batch, Design

PRIMARY = (
    "current",
    "pooling",
    "ttp_difference",
    "ttp_equivalence",
    "fixed_power",
    "normalized_power",
    "commensurate",
    "robust_0.9",
    "robust_0.5",
    "sam",
)
SENSITIVITIES = (
    "ttp_difference_0.05",
    "ttp_difference_0.20",
    "ttp_equivalence_0.10",
    "fixed_power_0.2",
    "fixed_power_0.4",
    "fixed_power_0.6",
    "fixed_power_0.8",
    "commensurate_halfnormal",
    "robust_0.8",
)
KEYS = (
    "score",
    "estimate",
    "lower",
    "upper",
    "control",
    "borrowed",
    "sam_weight",
    "mixture_probability",
)
Z = ndtri(0.975)


def method_names(design: Design, sensitivities: bool = True) -> tuple[str, ...]:
    if design.id in {"B_low", "cov_normal_control"}:
        return ("current",)
    if design.kind != "principal":
        return ("current", "pooling")
    methods: tuple[str, ...] = PRIMARY + ("elastic",)
    if sensitivities:
        methods += SENSITIVITIES + (("sam_0.15",) if design.family == "binary" else ())
    return methods


def is_bayesian(method: str) -> bool:
    return method not in ("current", "pooling") and not method.startswith("ttp_")


def _columns(design, arm):
    return [arm] + [j + 2 for j, a in enumerate(design.external_arms) if a == arm]


def _suffix(method, default):
    return float(method.rsplit("_", 1)[1]) if method[-1].isdigit() else default


@lru_cache(maxsize=32)
def _quadrature(order):
    nodes, weights = roots_legendre(order)
    return (nodes + 1) / 2, weights / 2


@lru_cache(maxsize=16)
def _log_variance_quad(order):
    """Uniform log variance on [-30,30], resolving the transition near 0.

    Splitting the integration range gives accuracy in both the virtually
    exchangeable and the virtually independent regions with few ordinates.
    """
    edges = np.array([-30.0, -9.0, -4.0, 0.0, 4.0, 10.0, 30.0])
    width = np.diff(edges)[:, None]
    u, w = _quadrature(max(4, (order + 5) // 6))
    return np.exp((edges[:-1, None] + width * u).ravel()), (width * w / 60).ravel()


def _discount_quad(order):
    u, w = _quadrature(order)
    return u**2, 2 * u * w


def _normalize(logw):
    return np.exp(logw - logsumexp(logw, axis=-1, keepdims=True))


def _wald(method, d, mean, variance):
    n = np.asarray(d.sizes)
    final = []
    for arm in (0, 1):
        j = _columns(d, arm)
        sizes = n[j]
        ys, vs = mean[:, j], variance[:, j] / sizes
        diff = abs(ys[:, 1:] - ys[:, :1])
        se = np.sqrt(vs[:, 1:] + vs[:, :1])
        if method == "current":
            accept = np.zeros_like(diff, bool)
        elif method == "pooling":
            accept = np.ones_like(diff, bool)
        elif method.startswith("ttp_difference"):
            accept = diff <= ndtri(1 - _suffix(method, 0.1) / 2) * se
        else:
            margin = 0.10 if d.family == "binary" else 0.3 * np.sqrt(d.sampling_variances[arm])
            accept = np.where(
                se > 0, diff + ndtri(1 - _suffix(method, 0.05)) * se < margin, diff == 0
            )
        ns = np.column_stack((np.full(len(mean), sizes[0]), accept * sizes[1:]))
        weights = ns / ns.sum(axis=1, keepdims=True)
        final.append(
            ((weights * ys).sum(axis=1), (weights**2 * vs).sum(axis=1), ns[:, 1:].sum(axis=1))
        )
    control, vc, borrowed = final[0]
    estimate = final[1][0] - control
    se = np.sqrt(vc + final[1][1])
    score = np.divide(estimate, se, out=np.full_like(se, -np.inf), where=se > 0)
    bounds = (-1, 1) if d.family == "binary" else (-np.inf, np.inf)
    return dict(
        score=score,
        estimate=estimate,
        lower=np.where(se > 0, estimate - Z * se, bounds[0]),
        upper=np.where(se > 0, estimate + Z * se, bounds[1]),
        control=control,
        borrowed=borrowed,
        sam_weight=np.full_like(se, np.nan),
        mixture_probability=np.full_like(se, np.nan),
    )


def _bin_ll(s, n, p):
    return xlogy(s, p) + xlog1py(n - s, -p)


def _sam_weight(s, n, center, delta):
    # Compare with feasible displacements on the risk scale. At a boundary,
    # at least one of the two clinically meaningful alternatives exists.
    displaced = [v for v in (center - delta, center + delta) if 0 <= v <= 1]
    return expit(_bin_ll(s, n, center) - max(_bin_ll(s, n, v) for v in displaced))


def _step_stat(binary, cy, hy, nc, nh, cv, hv):
    if binary:
        p = (cy * nc + hy * nh) / (nc + nh)
        variance = p * (1 - p) * (1 / nc + 1 / nh)
        return np.divide(
            (cy - hy) ** 2,
            variance,
            out=np.zeros_like(np.asarray(variance), dtype=float),
            where=variance > 0,
        )
    pooled = ((nc - 1) * cv + (nh - 1) * hv) / (nc + nh - 2)
    return abs(cy - hy) / np.sqrt(pooled * (1 / nc + 1 / nh))


@lru_cache(maxsize=1024)
def _elastic_cutoff(binary, nc, nt, nh, center, sigma2, delta, alternative):
    """Jiang et al. step calibration, conditional on planning external data.

    Source Appendix A estimates a congruence-calibrated threshold at 5%,
    then maximizes power - psi - 2*max(psi-0.1,0) over q=.3,.4,...,.9.
    psi is the larger error for the feasible signed displacements. This
    internal utility calibration is separate from the manuscript's 2.5% tests.
    """
    rng = np.random.default_rng(np.random.SeedSequence([42, 501, nc, nt, nh]))
    length = 10000

    def sample(p, effect):
        if binary:
            cs = rng.binomial(nc, p, length)
            ts = rng.binomial(nt, p + effect, length)
            hs = round(nh * center)
            cy, hy = cs / nc, hs / nh
            # For an integer-shape treatment Beta posterior, superiority
            # equals a beta-binomial predictive CDF at the treatment count.
            # The table is evaluated once at each distinct control count.
            scores = []
            unique, inverse = np.unique(cs, return_inverse=True)
            k_events = np.arange(nt + 2)
            log_choose = gammaln(nt + 2) - gammaln(k_events + 1) - gammaln(nt + 2 - k_events)
            for k in (0, 1):
                a = (1 + unique + k * hs)[:, None]
                b = (1 + nc - unique + k * (nh - hs))[:, None]
                log_mass = log_choose + betaln(k_events + a, nt + 1 - k_events + b) - betaln(a, b)
                cdf = np.cumsum(_normalize(log_mass), axis=1)
                scores.append(cdf[inverse, ts])
            return _step_stat(True, cy, hy, nc, nh, 0, 0), *scores
        cy = rng.normal(p, np.sqrt(sigma2 / nc), length)
        ty = rng.normal(p + effect, np.sqrt(sigma2 / nt), length)
        cv = sigma2 * rng.chisquare(nc - 1, length) / (nc - 1)
        statistic = _step_stat(False, cy, center, nc, nh, cv, sigma2)
        scores = []
        for k in (0, 1):
            # Proper design baseline in both current arms.
            npost = nc + k * nh + 0.01
            ctr = (nc * cy + k * nh * center) / npost
            trt = nt * ty / (nt + 0.01)
            scores.append(ndtr((trt - ctr) / np.sqrt(sigma2 * (1 / npost + 1 / (nt + 0.01)))))
        return statistic, *scores

    null = sample(center, 0)
    alt = sample(center, alternative)
    adverse = [sample(p, 0) for p in (center + delta, center - delta) if not binary or 0 <= p <= 1]
    cutoffs = np.unique(np.quantile(null[0], np.arange(0.3, 0.91, 0.1), method="inverted_cdf"))

    def scores(dataset, cutoff):
        stat, none, full = dataset
        return np.where(stat <= cutoff, full, none)

    utilities = []
    for cutoff in cutoffs:
        critical = np.quantile(scores(null, cutoff), 0.95, method="inverted_cdf")
        power = np.mean(scores(alt, cutoff) > critical)
        psi = max(np.mean(scores(group, cutoff) > critical) for group in adverse)
        utilities.append(power - psi - 2 * max(psi - 0.1, 0))
    return cutoffs[np.argmax(utilities)]


def _elastic_mask(design, arm, columns, ys, vs):
    n = np.asarray(design.sizes)[columns]
    binary = design.family == "binary"
    delta = 0.1 if binary else design.alternative
    sigma2 = design.sampling_variances[arm] if not binary else 1.0
    center = design.external_location
    masks = []
    for j, nh in enumerate(n[1:], 1):
        cutoff = _elastic_cutoff(
            binary, n[0], design.sizes[1 - arm], nh, center, sigma2, delta, design.alternative
        )
        statistic = _step_stat(binary, ys[:, 0], ys[:, j], n[0], nh, vs[:, 0], vs[:, j])
        masks.append(statistic <= cutoff)
    return np.column_stack(masks)


@lru_cache(maxsize=16)
def _binary_grid(order):
    # The Dirac-like logistic-normal tails at p=0,1 need endpoint cells.
    p = np.linspace(0.0, 1.0, 16 * order + 1)
    edges = np.r_[0.0, (p[1:] + p[:-1]) / 2, 1.0]
    return p, edges


@lru_cache(maxsize=4096)
def _beta_mass(a, b, order):
    _, edges = _binary_grid(order)
    # Differences of both tails retain probabilities near one.
    lo = edges[1:] <= a / (a + b)
    mass = np.empty(len(edges) - 1)
    mass[lo] = betainc(a, b, edges[1:][lo]) - betainc(a, b, edges[:-1][lo])
    mass[~lo] = betainc(b, a, 1 - edges[:-1][~lo]) - betainc(b, a, 1 - edges[1:][~lo])
    return mass


def _normal_smooth(values, sd, spacing):
    """Cell-integrated Gaussian transition. Very small sd is the identity."""
    if sd < spacing * 0.08:
        return values
    offset = np.arange(1 - values.size, values.size)
    x = abs(offset) * spacing
    kernel = ndtr((0.5 * spacing - x) / sd) - ndtr((-0.5 * spacing - x) / sd)
    return np.maximum(fftconvolve(values, kernel, mode="same"), 0.0)


@lru_cache(maxsize=256)
def _logit_predictive(counts, sizes, halfnormal, order):
    """Predict the current log odds under the commensurate prior given external counts."""
    eta = np.linspace(-23, 23, max(4096, 64 * order) + 1)
    dx = eta[1] - eta[0]
    base = norm.pdf(eta, scale=2.5)
    base /= base.sum()
    successes, count = counts[0], sizes[0]
    log_likelihood = -successes * np.logaddexp(0.0, -eta) - (count - successes) * np.logaddexp(
        0.0, eta
    )
    latent = base * np.exp(log_likelihood - log_likelihood.max())
    if not halfnormal:
        # Cylinder widths range over 13 orders of magnitude. Split the
        # uniform log scale before applying Gauss quadrature so its sharp
        # transition near the external posterior SD is well resolved.
        q, w = _quadrature(max(6, (order + 7) // 8))
        breaks = np.arange(-15.0, 15.001, 2.5)
        logs = breaks[:-1, None] + 2.5 * q
        sds = np.exp(logs.ravel())
        weights = np.tile(w / 12, 12)
    else:
        u, weights = _quadrature(max(24, order))
        sds = ndtri((1 + u) / 2)
    _, edges = _binary_grid(order)
    bounds = logit(edges[1:-1])
    summed_density = np.zeros_like(eta)
    left_mass = 0.0
    total_mass = 0.0
    for sd, w in zip(sds, weights, strict=True):
        # For very diffuse precision priors, probability in unbounded
        # endpoint cells is essential when the current arm has 0 or n events.
        pred = _normal_smooth(latent, sd, dx)
        left = np.dot(ndtr((eta[0] - dx / 2 - eta) / sd), latent)
        summed_density += w * pred
        left_mass += w * left
        total_mass += w * latent.sum()
    # Interpolation after hyperparameter integration avoids discretization
    # artifacts when the current sample sharply concentrates the posterior.
    cdf = left_mass + PchipInterpolator(eta + dx / 2, np.cumsum(summed_density))(bounds)
    totals = np.maximum(np.diff(np.r_[0.0, cdf, total_mass]), 0.0)
    return totals / totals.sum()


@lru_cache(maxsize=8)
def _cell_rule(order):
    _, edges = _binary_grid(order)
    u, w = _quadrature(4)
    width = np.diff(edges)
    return edges[:-1, None] + width[:, None] * u, width[:, None] * w


@lru_cache(maxsize=128)
def _normalized_prior(hs, nh, order):
    # Integrating lambda before the current likelihood once per external
    # count eliminates repeated beta-CDF calculations for each control count.
    lam, w = _discount_quad(order)
    a, b = 1 + lam * hs, 1 + lam * (nh - hs)
    x, cell_w = _cell_rule(order)
    logp = _bin_ll(lam[:, None, None] * hs, lam[:, None, None] * nh, x)
    return logsumexp(logp + (np.log(w) - betaln(a, b))[:, None, None], axis=0) + np.log(cell_w)


@lru_cache(maxsize=8192)
def _binary_arm(method, counts, sizes, order, delta):
    p, _ = _binary_grid(order)
    s, n = counts[0], sizes[0]
    hs, nh = sum(counts[1:]), sum(sizes[1:])
    nan = np.nan

    def simple(discount):
        a = 1 + s + discount * hs
        b = 1 + n - s + discount * (nh - hs)
        return _beta_mass(a, b, order), a / (a + b), discount * nh, nan, nan

    if not nh or method.startswith("fixed_power") or method == "elastic":
        return simple(_suffix(method, 0.5) if method.startswith("fixed_power") else 1.0)
    if method == "normalized_power":
        lam, weights = _discount_quad(order)
        a, b = 1 + lam * hs, 1 + lam * (nh - hs)
        pr = _normalize(np.log(weights) + betaln(a + s, b + n - s) - betaln(a, b))
        x, _ = _cell_rule(order)
        if s in (0, n):
            # Noninteger shape parameters can have endpoint singularities.
            mass = sum(
                w * _beta_mass(aa + s, bb + n - s, order)
                for w, aa, bb in zip(pr, a, b, strict=True)
            )
        else:
            logmass = _normalized_prior(hs, nh, order) + _bin_ll(s, n, x)
            mass = np.exp(logsumexp(logmass, axis=1) - logsumexp(logmass))
        return mass, np.dot(pr, (a + s) / (a + b + n)), np.dot(pr, lam) * nh, nan, nan
    is_comm = method.startswith("commensurate")
    if is_comm:
        info = _logit_predictive(counts[1:], sizes[1:], method.endswith("halfnormal"), order)
        # Integrate the binomial likelihood against the prior cell masses.
        # Boundary cells represent p near 0 or 1 (including diffuse tails).
        with np.errstate(divide="ignore"):
            log_w = np.log(info) + _bin_ll(s, n, p)
        log_z = logsumexp(log_w)
        post = np.exp(log_w - log_z)
        return post, np.dot(post, p), nan, nan, nan
    else:
        log_z = betaln(1 + s + hs, 1 + n - s + nh - hs) - betaln(1 + hs, 1 + nh - hs)
        post = _beta_mass(1 + s + hs, 1 + n - s + nh - hs, order)
        info_mean = (1 + s + hs) / (2 + n + nh)
        center = hs / nh
    weight = _sam_weight(s, n, center, delta) if method.startswith("sam") else _suffix(method, 0.9)
    prob = _posterior_weight(weight, log_z, betaln(1 + s, 1 + n - s))
    vague = _beta_mass(1 + s, 1 + n - s, order)
    mass = prob * post + (1 - prob) * vague
    return (
        mass,
        prob * info_mean + (1 - prob) * (1 + s) / (n + 2),
        nan,
        weight if method.startswith("sam") else nan,
        prob,
    )


def _posterior_weight(prior, log_info, log_vague):
    with np.errstate(divide="ignore"):
        return expit(logit(prior) + log_info - log_vague)


@lru_cache(maxsize=12)
def _treatment_table(nt, order):
    mass = np.array([_beta_mass(1 + t, 1 + nt - t, order) for t in range(nt + 1)])
    nfft = next_fast_len(2 * mass.shape[1] - 1, real=True)
    fft = rfft(mass, nfft, axis=1)
    slopes = np.clip(np.gradient(mass, axis=1), -2 * mass, 2 * mass)
    return mass, slopes, fft, nfft


@lru_cache(maxsize=16)
def _beta_binomial_terms(nt):
    k = np.arange(nt + 2)
    return k, gammaln(nt + 2) - gammaln(k + 1) - gammaln(nt + 2 - k)


def _beta_superiority(nt, a, b):
    # If T~Beta(t+1,nt-t+1) and C~Beta(a,b), then Pr(T>C) is the CDF
    # of BetaBinomial(nt+1,a,b) at t, for all treatment counts at once.
    k, comb = _beta_binomial_terms(nt)
    a, b = np.atleast_1d(a)[:, None], np.atleast_1d(b)[:, None]
    mass = _normalize(comb + betaln(a + k, b + nt + 1 - k) - betaln(a, b))
    return np.cumsum(mass[:, :-1], axis=1)


@lru_cache(maxsize=2048)
def _control_table(method, counts, sizes, nt, order, delta, intervals):
    mass, mean, borrowed, sam, prob = _binary_arm(method, counts, sizes, order, delta)
    s, n = counts[0], sizes[0]
    h, nh = sum(counts[1:]), sum(sizes[1:])
    if not nh or method.startswith("fixed_power") or method == "elastic":
        discount = _suffix(method, 0.5) if method.startswith("fixed_power") else 1.0
        score = _beta_superiority(nt, 1 + s + discount * h, 1 + n - s + discount * (nh - h))[0]
    elif method == "normalized_power":
        lam, w = _discount_quad(order)
        a, b = 1 + lam * h, 1 + lam * (nh - h)
        pr = _normalize(np.log(w) + betaln(a + s, b + n - s) - betaln(a, b))
        score = pr @ _beta_superiority(nt, a + s, b + n - s)
    elif len(sizes) == 2 and not method.startswith("commensurate"):
        info = _beta_superiority(nt, 1 + s + h, 1 + n - s + nh - h)[0]
        vague = _beta_superiority(nt, 1 + s, 1 + n - s)[0]
        score = prob * info + (1 - prob) * vague
    else:
        table, tslopes, _, _ = _treatment_table(nt, order)
        slope = np.clip(np.gradient(mass), -2 * mass, 2 * mass)
        score = table @ (np.cumsum(mass) - mass / 2 - slope / 12) + tslopes @ (mass / 12)
    _, _, _, nfft = _treatment_table(nt, order)
    transform = rfft(mass[::-1], nfft) if intervals else None
    return np.clip(score, 0.0, 1.0), mean, borrowed, sam, prob, transform


def _count_contrast(method, d, ys, vs, order, intervals):
    # Exact summation commonly traverses all treatment counts for one pair
    # of control counts. Share posterior calculations and Fourier transforms
    # across the pair, including when a batch splits a count block.
    cols = _columns(d, 0)
    ns = np.asarray(d.sizes)[cols]
    counts = np.rint(ys[:, cols] * ns).astype(int)
    if method == "elastic":
        masks = _elastic_mask(d, 0, cols, ys[:, cols], vs[:, cols])
        flags = np.column_stack((counts, masks))
    else:
        flags = counts
    nt = d.sizes[1]
    trt = np.rint(ys[:, 1] * nt).astype(int)
    records, inv = np.unique(flags, axis=0, return_inverse=True)
    inv = inv.ravel()
    delta = _suffix(method, 0.1) if method.startswith("sam") else 0.1
    rows = []
    n_control_groups = len(ns)
    for v in records:
        keep = (
            np.r_[True, v[n_control_groups:].astype(bool)] if method == "elastic" else slice(None)
        )
        rows.append(
            _control_table(
                method,
                tuple(v[:n_control_groups][keep]),
                tuple(ns[keep]),
                nt,
                order,
                delta,
                intervals,
            )
        )
    scores, means, borrowed, sw, mp, transforms = zip(*rows, strict=True)
    score = np.asarray(scores)[inv, trt]
    cm = np.asarray(means)[inv]
    lo, hi = np.full(len(ys), np.nan), np.full(len(ys), np.nan)
    if intervals:
        _, _, fft, nfft = _treatment_table(nt, order)
        cells = 16 * order + 1
        # Bound temporary memory independently of the outer enumeration batch.
        control_fft = np.asarray(transforms)
        for start in range(0, len(ys), 256):
            sl = slice(start, start + 256)
            prod = fft[trt[sl]] * control_fft[inv[sl]]
            prob = np.maximum(irfft(prod, nfft, axis=1)[:, : 2 * cells - 1], 0.0)
            cdf = np.cumsum(prob, axis=1)
            for q, out in ((0.025, lo), (0.975, hi)):
                target = q * cdf[:, -1]
                k = (cdf < target[:, None]).sum(axis=1)
                row = np.arange(len(k))
                frac = (cdf[row, k] - target) / np.maximum(prob[row, k], np.finfo(float).tiny)
                out[sl] = np.clip((k - (cells - 1) + 0.5 - frac) / (cells - 1), -1.0, 1.0)
    values = (
        score,
        (trt + 1) / (nt + 2) - cm,
        lo,
        hi,
        cm,
        np.asarray(borrowed)[inv],
        np.asarray(sw)[inv],
        np.asarray(mp)[inv],
    )
    return dict(zip(KEYS, values, strict=True))


def _normal_logpdf(y, m, v):
    return -0.5 * (np.log(2 * np.pi * v) + (y - m) ** 2 / v)


def _known_normal_arm(method, d, arm, ys, vs, order):
    cols = _columns(d, arm)
    n = np.asarray(d.sizes, dtype=float)[cols]
    y = ys[:, cols]
    # Known group variances may differ across the external sources.
    groupvar = np.asarray(d.sampling_variances)[cols]
    sampling = groupvar / n
    base = 100 * groupvar[0]
    cy = y[:, :1]
    vc = sampling[0]
    nan = np.full(len(y), np.nan)
    borrowed = nan
    sam = post_info = nan
    if (
        len(cols) == 1
        or method.startswith("fixed_power")
        or method in ("elastic", "normalized_power")
    ):
        if len(cols) == 1:
            discount = np.zeros((1, 1, 0))
            w = np.ones(1)
        elif method == "elastic":
            discount = _elastic_mask(d, arm, cols, y, vs[:, cols])[:, None, :]
            w = np.ones(1)
        elif method == "normalized_power":
            lam, w = _discount_quad(order)
            discount = np.broadcast_to(lam[None, :, None], (1, len(lam), len(cols) - 1))
        else:
            discount = np.full((1, 1, len(cols) - 1), _suffix(method, 0.5))
            w = np.ones(1)
        prec = discount / sampling[1:]
        prior_v = 1 / (1 / base + prec.sum(axis=2))
        prior_m = prior_v * (prec * y[:, None, 1:]).sum(axis=2)
        logw = np.log(w)[None, :] + _normal_logpdf(cy, prior_m, prior_v + vc)
        weight = _normalize(logw)
        borrowed = (weight * (discount * n[1:]).sum(axis=2)).sum(axis=1)
    else:
        comm = method.startswith("commensurate")
        u, w = _quadrature(order)
        if comm:
            ev = 1 / (1 / base + 1 / sampling[1])
            em = ev * y[:, 1:2] / sampling[1]
            if method == "commensurate":
                tauvar, w = _log_variance_quad(order)
            else:
                tauvar = (0.5 * np.sqrt(groupvar[0]) * ndtri((1 + u) / 2)) ** 2
            prior_v = ev + tauvar[None, :]
            prior_m = np.broadcast_to(em, (len(y), len(w)))
            hyper_w = np.broadcast_to(w, prior_m.shape)
        else:
            prior_m, prior_v = y[:, 1:2], np.array([[sampling[1]]])
            hyper_w = np.ones_like(prior_m)
        if not comm:
            center = (prior_m * hyper_w).sum(axis=1)
            if method.startswith("sam"):
                delta = d.alternative
                log_null = _normal_logpdf(cy[:, 0], center, vc)
                alt = np.maximum(
                    _normal_logpdf(cy[:, 0], center + delta, vc),
                    _normal_logpdf(cy[:, 0], center - delta, vc),
                )
                sam = expit(log_null - alt)
                prior_weight = sam
            else:
                prior_weight = np.full(len(y), _suffix(method, 0.9))
            hyper_w = np.column_stack((hyper_w * prior_weight[:, None], 1 - prior_weight))
            prior_m = np.column_stack((prior_m, center))
            prior_v = np.concatenate((prior_v, np.array([[groupvar[0]]])), axis=1)
        with np.errstate(divide="ignore"):
            weight = _normalize(np.log(hyper_w) + _normal_logpdf(cy, prior_m, prior_v + vc))
        if not comm:
            post_info = weight[:, :-1].sum(axis=1)
    post_v = 1 / (1 / vc + 1 / prior_v)
    post_m = post_v * (cy / vc + prior_m / prior_v)
    return weight, post_m, np.broadcast_to(post_v, post_m.shape), borrowed, sam, post_info


def _normal_contrast(c, t, intervals):
    cw, cm, cv, borrowed, sw, mp = c
    tw, tm, tv = t[:3]
    estimate = (tw * tm).sum(axis=1) - (cw * cm).sum(axis=1)
    mix = (tw[:, :, None] * cw[:, None, :]).reshape(len(estimate), -1)
    dm = (tm[:, :, None] - cm[:, None, :]).reshape(len(estimate), -1)
    ds = np.sqrt(tv[:, :, None] + cv[:, None, :]).reshape(len(estimate), -1)
    score = np.clip((mix * ndtr(dm / ds)).sum(axis=1), 0, 1)

    def quantile(z):
        each = dm + z * ds
        lo, hi = each.min(axis=1), each.max(axis=1)
        q = ndtr(z)
        for _ in range(33 if mix.shape[1] > 1 else 0):
            mid = (lo + hi) / 2
            below = (mix * ndtr((mid[:, None] - dm) / ds)).sum(axis=1) < q
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return (lo + hi) / 2

    lower, upper = (quantile(-Z), quantile(Z)) if intervals else (np.full_like(score, np.nan),) * 2
    return dict(
        zip(
            KEYS,
            (score, estimate, lower, upper, (cw * cm).sum(axis=1), borrowed, sw, mp),
            strict=True,
        )
    )


def evaluate(
    method: str, design: Design, data: Batch, *, intervals: bool = True, order: int = 32
) -> dict[str, np.ndarray]:
    """Return per-replicate estimates, intervals, scores and borrowing summaries.

    Non-applicable borrowed counts, SAM weights and posterior informative
    probabilities are NaN. Zero frequentist standard errors produce a score
    of -inf (never rejects) and the entire parameter space as the interval.
    `intervals=False` skips Bayesian quantiles in calibration-only passes.
    """
    if method not in method_names(design):
        raise ValueError(f"Unknown comparator {method!r} for {design.id}")
    if order < 4:
        raise ValueError("Quadrature order must be at least 4")
    if not is_bayesian(method):
        return _wald(method, design, data.means, data.variances)
    if design.family == "binary":
        return _count_contrast(method, design, data.means, data.variances, order, intervals)
    outputs = []
    for start in range(0, len(data.means), 128):
        sl = slice(start, start + 128)
        y, v = data.means[sl], data.variances[sl]
        if method == "elastic" and data.sample_variances is not None:
            v = data.sample_variances[sl]
        control = _known_normal_arm(method, design, 0, y, v, order)
        treatment = _known_normal_arm(method, design, 1, y, v, order)
        result = _normal_contrast(control, treatment, intervals)
        outputs.append(result)
    return {k: np.concatenate([row[k] for row in outputs]) for k in KEYS}
