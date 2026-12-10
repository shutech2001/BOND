import numpy as np
from numpy.typing import ArrayLike

from bond import bond

from .designs import Batch, Design, Scenario


def evaluate_bond(
    method: str, design: Design, data: Batch, radii: ArrayLike, *, scenario: Scenario | None = None
) -> dict[str, np.ndarray]:
    """Return replicate-level fields consumed by the common simulation runner."""
    binary = design.family == "binary"
    v: ArrayLike = design.planning_variances
    fixed = None
    if method == "bond_plugin":
        sample_variances = data.sample_variances
        if sample_variances is None:
            sample_variances = data.variances
        # A vanishing floor only regularizes weight selection. The test below
        # retains its own known or estimated group variances without flooring.
        v = np.maximum(sample_variances, np.asarray(v) / sum(design.sizes[:2]))
    elif method == "bond_planning":
        if not binary:
            raise ValueError("The Bernoulli planning-variance sensitivity requires binary data.")
        v = design.sampling_variances
    elif method.startswith("bond_fixed_"):
        fixed = float(method.removeprefix("bond_fixed_"))
    elif method != "bond":
        raise ValueError(f"Unrecognized BOND method {method!r}.")
    arms = (0, 1, *design.external_arms)
    result = bond(
        sizes=design.sizes,
        means=data.means,
        variances=data.variances,
        arms=arms,
        contrast=(-1, 1),
        radii=radii,
        target=design.target,
        planning_variances=v,
        discounts=fixed,
        binary=binary,
    )
    shape = data.means.shape
    weights = np.broadcast_to(result.weights, shape)
    discounts = np.broadcast_to(result.discounts, shape)
    controls = np.flatnonzero(np.asarray(arms[2:]) == 0) + 2
    counts = np.broadcast_to(result.discounted_counts, shape)
    return dict(
        score=result.score,
        estimate=result.estimate,
        lower=result.lower,
        upper=result.upper,
        control=result.arm_means[..., 0],
        borrowed=counts[:, controls].sum(axis=1),
        weights=weights,
        discounts=discounts,
        weight=weights[:, controls].sum(axis=1),
    )
