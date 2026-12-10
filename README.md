# BOND: Borrowing under Optimal Nonparametric Distributional robustness

BOND estimates treatment effects by borrowing external data under prespecified bounds on how far external group means can differ from concurrent arm means.
The method is described in [Error-controlled borrowing from external data using Wasserstein ambiguity sets](https://arxiv.org/abs/2602.20503).
For installation and examples in R, see the [R package README](R/README.md).

## Python quick start

With Python 3.13 and Poetry installed, run the following commands from the repository root to install the package and open a Python session.

```sh
poetry install
poetry run python
```

Use `plan_bond()` to choose borrowing weights at the design stage and `bond()` to estimate a contrast from observed group summaries.
The example below estimates the treatment-minus-control risk difference, allowing the external and concurrent control risks to differ by up to two percentage points (`radii=0.02`).
The `variances` argument takes the individual-level variance in each group.

```python
import numpy as np

from bond import bond

sizes = np.array([475, 471, 610])  # Current control, current treatment, external control
means = np.array([61, 134, 224]) / sizes
result = bond(
    sizes=sizes,
    means=means,
    variances=sizes * means * (1 - means) / (sizes - 1),
    arms=[0, 1, 0],
    contrast=[-1, 1],
    radii=0.02,
    target=0.10,
    planning_variances=0.25,
    binary=True,
)
print(result.estimate, result.lower, result.upper, result.discounted_counts[2])
```

The estimated risk difference is **0.122** with a bias-adjusted 95% confidence interval of **0.071 to 0.173**.
The 610 external controls contribute a discounted count of **79.0**.

## Citation
```text
@article{tamano2026error,
    author={Tamano, Shu and Kimura, Yui},
    journal={arXiv preprint arXiv:2602.20503},
    title={Error-Controlled Borrowing from External Data Using {Wasserstein} Ambiguity Sets},
    year={2026},
}
```

## Contact
If you have any question, please feel free to contact: `tamano-shu212@g.ecc.u-tokyo.ac.jp`