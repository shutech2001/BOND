from collections.abc import Iterator
from math import isclose
from typing import NamedTuple

from bond_study.comparators import PRIMARY, SENSITIVITIES, method_names
from bond_study.designs import designs

PRINCIPAL = ("A", "B", "C")
# These are the eleven additional designs actually reported, in manuscript order.
ADDITIONAL = {
    "B_low": "Lower response rate",
    "C_small": "Small effect",
    "C_unknown": "Estimated variances",
    "C_student": "Student t errors",
    "C_target_2of3": "Misspecified target effect",
    "C_sd1.5": "Smaller external variance",
    "C_sd4.5_plan9": "Larger external variance",
    "alloc_normal_160_480": "Larger external sample",
    "cov_normal_control": "Covariate shift",
    "two_normal_6_6": "Two external sources",
    "four_tau0.2": "Four external sources",
}


class StudyCell(NamedTuple):
    design: str
    method: str
    fixed_external: bool
    radius_index: int


def manuscript_cells() -> Iterator[StudyCell]:
    """Yield the evaluated cells in the printed tables' method order."""
    catalogue = designs()
    for name in PRINCIPAL:
        d = catalogue[name]
        for method in (*PRIMARY, "elastic", "bond", "bond_plugin"):
            for i in range(len(d.radius_options)):
                if method == "bond_plugin" and d.family == "binary" and i != 2:
                    continue
                yield StudyCell(name, method, False, i)

        # The fixed-external-data table reports only κ = 1/6.
        fixed_discounts = tuple(f"bond_fixed_{x}" for x in ("0.2", "0.4", "0.6", "0.8", "1"))
        methods = (
            *PRIMARY,
            "elastic",
            *SENSITIVITIES,
            "sam_0.15",
            *fixed_discounts,
            "bond",
            "bond_planning",
            "bond_plugin",
        )
        for method in methods:
            if name != "C" or method not in ("elastic", "bond_planning", "sam_0.15"):
                yield StudyCell(name, method, True, 2)

    for name in ADDITIONAL:
        d = catalogue[name]
        # The radius uses the generating alternative, including when the analysis target differs.
        index = next(
            i
            for i, rs in enumerate(d.radius_options)
            if all(isclose(r, d.alternative / 6) for r in rs)
        )
        for method in (*method_names(d), "bond"):
            yield StudyCell(name, method, False, index)
