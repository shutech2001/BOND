from __future__ import annotations

import hashlib
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import binom

from .bond_method import evaluate_bond
from .comparators import evaluate
from .designs import draw, exact_counts, scenario_info


def generator(design, scenario, theta, conditional, stage):
    # Stable under job partitioning, method selection and process scheduling.
    key = repr((design.dgp_id, scenario.id, theta, conditional, stage)).encode()
    words = np.frombuffer(hashlib.blake2s(key, digest_size=16).digest(), dtype="<u4")
    return np.random.default_rng(np.random.SeedSequence([42, *map(int, words)]))


def current_score(data, sizes):
    se = np.sqrt(data.variances[:, 0] / sizes[0] + data.variances[:, 1] / sizes[1])
    return np.divide(
        data.means[:, 1] - data.means[:, 0], se, out=np.full(len(se), -np.inf), where=se > 0
    )


class TrialLaw:
    """Iterate outcomes with probability masses (exact) or unit weights (MC).

    An exact method is evaluated once per distinct count vector and its outputs
    are reused under each population probability. Cache files are temporary,
    per method and radius. No tail truncation is used.
    """

    def __init__(self, design, method, radii, conditional, config, directory):
        self.design = design
        self.method = method
        self.radii = radii
        self.conditional = conditional
        self.config = config
        self.exact = design.family == "binary" and config.binary == "exact"
        self.directory = Path(directory)
        self.cache_bytes = 0

    def calculate(self, data, scenario, intervals):
        if self.method.startswith("bond"):
            res = evaluate_bond(self.method, self.design, data, self.radii, scenario=scenario)
        else:
            res = evaluate(
                self.method, self.design, data, intervals=intervals, order=self.config.order
            )
        fields = ["score", "estimate", "control"] + (["lower", "upper"] if intervals else [])
        for field in fields:
            x = np.asarray(res[field])
            bad = np.isnan(x) if field in ("score", "lower", "upper") else ~np.isfinite(x)
            if bad.any():
                raise FloatingPointError(f"{field}: {bad.sum()}/{len(x)} invalid results")
        return res

    def batches(self, scenario, theta, stage):
        if self.exact:
            yield from self.count_batches(scenario, theta)
            return
        config = self.config
        n = (
            config.calibration
            if stage == "calibration"
            else (config.null if theta == 0 else config.alternative)
        )
        rng = generator(
            self.design,
            scenario,
            theta,
            self.conditional,
            "calibration" if stage == "calibration" else "evaluation",
        )
        for start in range(0, n, config.mc_batch):
            length = min(n - start, config.mc_batch)
            data = draw(self.design, scenario, theta, length, rng, conditional=self.conditional)
            yield (
                data,
                self.calculate(data, scenario, intervals=stage == "evaluation"),
                np.ones(length),
            )

    def count_batches(self, scenario, theta):
        design = self.design
        ps = scenario_info(design, scenario, theta)["means"]
        axes, pmfs = [], []
        fixed = []
        for col, (n, p) in enumerate(zip(design.sizes, ps, strict=True)):
            if self.conditional and col >= 2:
                count = int(round(n * p))
                if abs(count - n * p) > 1e-9:
                    raise ValueError("Nonintegral prespecified conditional count")
                axis, prob = np.array([count]), np.ones(1)
                fixed.append(count)
            elif col >= 2 and self.method == "current":
                # Marginalization is exact because this statistic ignores historical outcomes.
                axis, prob = np.array([0]), np.ones(1)
            else:
                axis = np.arange(n + 1)
                prob = binom.pmf(axis, n, p)
            axes.append(axis)
            pmfs.append(prob)
        # Consecutive treatment counts reuse the same control posterior.
        order = [*range(2, len(axes)), 0, 1]
        dims = tuple(len(axes[j]) for j in order)
        total = math.prod(dims)
        for start in range(0, total, self.config.exact_batch):
            locs = np.unravel_index(
                np.arange(start, min(start + self.config.exact_batch, total)), dims
            )
            counts = np.empty((len(locs[0]), len(axes)), dtype=int)
            mass = np.ones(len(counts))
            for j, loc in zip(order, locs, strict=True):
                counts[:, j] = axes[j][loc]
                mass *= pmfs[j][loc]
            data = exact_counts(design, scenario, theta, counts)
            tag = "_".join(map(str, fixed))
            path = self.directory / f"counts_{tag}_{start}.npz"
            if path.exists():
                with np.load(path) as f:
                    result = {k: f[k] for k in f}
            else:
                result = self.calculate(data, scenario, intervals=True)
                if self.method != "bond_plugin":
                    result = {k: v for k, v in result.items() if k not in ("discounts", "weights")}
                if (
                    self.cache_bytes + sum(np.asarray(v).nbytes for v in result.values())
                    <= self.config.cache_gib * 2**30
                ):
                    np.savez(path, **result)
                    self.cache_bytes += path.stat().st_size
            yield data, result, mass


class DiscreteQuantile:
    """Quantile of a mixture of sorted chunks, without loading the full support.

    Binary search over ordered float64 bit patterns returns the smallest
    attainable critical score whose cumulative probability is at least q.
    """

    def __init__(self, directory):
        self.temp = TemporaryDirectory(dir=directory)
        self.runs = []
        self.memory = 0
        self.mass = 0.0

    def add(self, scores, weights):
        use = weights > 0
        if not use.any():
            return
        ordered = np.argsort(scores[use], kind="stable")
        x = np.asarray(scores)[use][ordered]
        w = weights[use][ordered]
        starts = np.r_[0, np.flatnonzero(x[1:] != x[:-1]) + 1]
        x = x[starts]
        cdf = np.cumsum(np.add.reduceat(w, starts))
        self.mass += cdf[-1]
        if self.memory + 2 * x.nbytes <= 32 * 2**20:
            self.memory += 2 * x.nbytes
        else:
            path = Path(self.temp.name) / str(len(self.runs))
            np.save(str(path) + "x", x)
            np.save(str(path) + "f", cdf)
            x = np.load(str(path) + "x.npy", mmap_mode="r")
            cdf = np.load(str(path) + "f.npy", mmap_mode="r")
        self.runs.append((x, cdf))

    def quantile(self, q):
        mask = (1 << 64) - 1
        sign = 1 << 63

        def encode(value):
            bits = int(np.float64(value).view(np.uint64))
            return (~bits & mask) if bits & sign else bits ^ sign

        def decode(key):
            return np.uint64((key ^ sign) if key & sign else (~key & mask)).view(np.float64)

        target = q * self.mass
        lo = encode(min(x[0] for x, _ in self.runs))
        hi = encode(max(x[-1] for x, _ in self.runs))
        while lo < hi:
            middle = (lo + hi) // 2
            value = decode(middle)
            mass = 0.0
            for x, cdf in self.runs:
                i = x.searchsorted(value, side="right")
                if i:
                    mass += cdf[i - 1]
            if mass >= target:
                hi = middle
            else:
                lo = middle + 1
        return float(decode(lo))

    def close(self):
        self.runs.clear()
        self.temp.cleanup()
