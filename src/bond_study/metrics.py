import json

import numpy as np
from scipy.special import ndtri

_Z = float(ndtri(0.975))


class _Moments:
    """Combine weighted batch means and centered second moments stably."""

    def __init__(self):
        self.weight = self.squared_weights = self.mean = self.m2 = 0.0
        self.infinite = False

    def add(self, values, weights):
        values = np.broadcast_to(values, weights.shape)
        valid = (~np.isnan(values)) & (weights > 0)
        if not valid.any():
            return
        x, w = values[valid], weights[valid]
        if np.isposinf(x).any():
            # An uninformative normal interval has infinite width.
            self.infinite = True
        finite = np.isfinite(x)
        x, w = x[finite], w[finite]
        total = w.sum()
        if total == 0:
            return
        mean = np.dot(x, w) / total
        change = mean - self.mean
        delta = x - mean
        new_weight = self.weight + total
        self.m2 += np.dot(delta * delta, w) + change**2 * self.weight * total / new_weight
        self.mean += change * total / new_weight
        self.weight = new_weight
        self.squared_weights += np.dot(w, w)

    def value(self):
        if self.infinite:
            return np.inf
        return self.mean if self.weight > 0 else np.nan

    def variance(self):
        return self.m2 / self.weight if self.weight > 0 else np.nan

    def mcse(self, exact):
        if self.weight == 0 or self.infinite:
            return np.nan
        if exact:
            return 0.0
        neff = self.weight**2 / self.squared_weights
        return np.sqrt(self.variance() / neff)


def _equivalent(n, current, borrowed):
    if borrowed == 0:
        return np.inf if current > 0 else np.nan
    return n * (current / borrowed - 1)


class Accumulator:
    """Aggregate one method / radius vector / DGP configuration.

    thresholds maps regime to this method's critical score. fair_levels maps
    'within' and 'full' to the current-only levels used as fair benchmarks.
    An optional nested mapping by regime supports regime-specific fair levels.
    current_thresholds supplies the current-only cutoff for the *paired*
    comparison in each regime; default is its nominal critical value.

    update accepts unnormalized probability masses for exact enumeration and
    unit weights for independent Monte Carlo replicates. Observations must be
    paired across methods. Pass histogram=True for plug-in weight distributions.
    """

    def __init__(
        self,
        theta,
        radii,
        thresholds,
        fair_levels,
        n_control,
        *,
        histogram=False,
        current_thresholds=None,
    ):
        self.theta = theta
        self.radii = tuple(radii)
        self.thresholds = thresholds
        self.fair_levels = fair_levels
        self.n_control = n_control
        self.current_thresholds = current_thresholds or {}
        self.moments = {}
        self.histogram = histogram
        self.bin_edges = np.linspace(0.0, 1.0, 21)
        self.group_bins: np.ndarray | None = None
        self.group_zero: np.ndarray | None = None
        self.mass = 0.0
        self.n = 0

    def _add(self, key, values, w):
        m = self.moments.get(key)
        if m is None:
            m = self.moments[key] = _Moments()
        m.add(values, w)

    def update(self, data, result, weights, current_score):
        x = np.asarray(result["estimate"])
        w = np.broadcast_to(np.asarray(weights, dtype=float), x.shape)
        if not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Sampling weights must be finite and nonnegative")
        self.n += int(np.count_nonzero(w))
        self.mass += w.sum()
        current_effect = data.means[:, 1] - data.means[:, 0]
        error = x - self.theta
        current_error = current_effect - self.theta
        c = result["control"]
        true_c = data.true_control
        lo, hi = result["lower"], result["upper"]
        metrics = dict(
            bias=error,
            mse=error**2,
            relative_bias=x - current_effect,
            relative_mse=error**2 - current_error**2,
            current_bias=current_error,
            current_mse=current_error**2,
            control=c,
            current_control=data.means[:, 0],
            control_mse=(c - true_c) ** 2,
            current_control_mse=(data.means[:, 0] - true_c) ** 2,
            coverage=np.where(
                np.isnan(lo) | np.isnan(hi), np.nan, (lo <= self.theta) & (self.theta <= hi)
            ),
            mean_width=hi - lo,
            mean_drift_inside=(np.abs(data.true_shifts) <= np.asarray(self.radii) + 1e-12).all(
                axis=1
            ),
        )
        for name in ("borrowed", "sam_weight", "mixture_probability"):
            if name in result:
                metrics[name] = result[name]
        if "weight" in result:
            metrics["mean_weight"] = result["weight"]
        for key, values in metrics.items():
            self._add(key, values, w)
        if self.histogram and "weights" in result:
            group_weights = np.broadcast_to(result["weights"], data.means.shape)
            if self.group_bins is None:
                self.group_bins = np.zeros((group_weights.shape[1], len(self.bin_edges) - 1))
                self.group_zero = np.zeros(group_weights.shape[1])
            assert self.group_zero is not None
            for j, col in enumerate(group_weights.T):
                self.group_bins[j] += np.histogram(col, bins=self.bin_edges, weights=w)[0]
                self.group_zero[j] += w[col == 0].sum()
        for regime, critical in self.thresholds.items():
            if critical is None or np.isnan(critical):
                continue
            rejection = (result["score"] > critical).astype(float)
            ref = np.asarray(current_score) > self.current_thresholds.get(regime, _Z)
            self._add((regime, "rejection"), rejection, w)
            self._add((regime, "current_rejection"), ref, w)
            self._add((regime, "paired_rejection_difference"), rejection - ref, w)
            levels = self.fair_levels.get(regime, self.fair_levels)
            for scope in ("within", "full"):
                alpha = levels.get(scope)
                if alpha is None or np.isnan(alpha):
                    continue
                # -Phi^-1(alpha) remains accurate for tiny positive alpha.
                fair_ref = np.asarray(current_score) > -ndtri(np.clip(alpha, 0, 1))
                self._add((regime, "fair_current_power_" + scope), fair_ref, w)
                self._add((regime, "fair_difference_" + scope), rejection - fair_ref, w)

    def finish(self, exact: bool) -> list[dict]:
        def m(key):
            return self.moments.get(key, _Moments())

        def value(key):
            return m(key).value()

        common = {
            k: value(k)
            for k in (
                "bias",
                "mse",
                "current_bias",
                "current_mse",
                "relative_bias",
                "relative_mse",
                "coverage",
                "mean_width",
                "borrowed",
                "control_mse",
                "current_control_mse",
                "sam_weight",
                "mixture_probability",
                "mean_weight",
                "mean_drift_inside",
            )
        }
        for key in ("bias", "mse", "relative_bias", "relative_mse", "coverage"):
            common[key + "_mcse"] = m(key).mcse(exact)
        common.update(
            rmse=np.sqrt(common["mse"]),
            enumerated_or_simulated_rows=int(self.n),
            probability_mass_or_replicates=self.mass,
            control_mse_ess=_equivalent(
                self.n_control, value("current_control_mse"), value("control_mse")
            ),
            effective_controls=_equivalent(
                self.n_control, m("current_control").variance(), m("control").variance()
            ),
        )
        if self.group_bins is not None and self.group_zero is not None and self.mass > 0:
            common["weight_histogram"] = json.dumps(
                {
                    "edges": self.bin_edges.round(3).tolist(),
                    "group_probabilities": (self.group_bins / self.mass).tolist(),
                    "group_zero_probability": (self.group_zero / self.mass).tolist(),
                },
                separators=(",", ":"),
            )
        rows = []
        for regime, cutoff in self.thresholds.items():
            row = dict(common, regime=regime, threshold=cutoff)
            for col in (
                "rejection",
                "current_rejection",
                "paired_rejection_difference",
                "fair_difference_within",
                "fair_difference_full",
                "fair_current_power_within",
                "fair_current_power_full",
            ):
                regime_key = (regime, col)
                row[col] = value(regime_key)
                row["mcse" if col == "rejection" else col + "_mcse"] = m(regime_key).mcse(exact)
            rows.append(row)
        return rows
