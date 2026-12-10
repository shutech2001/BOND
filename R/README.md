# bond

The `bond` R package estimates treatment effects by borrowing external data under prespecified bounds on how far each external group mean can differ from its concurrent arm mean.
Use `plan_bond()` at the design stage to choose borrowing weights and `bond()` at the analysis stage to obtain a contrast estimate, a bias-adjusted confidence interval, and a one-sided p-value.
All calculations run in R.
For the statistical method, see the [BOND paper](https://arxiv.org/abs/2602.20503).

## Installation

Run this command from the repository root with a C++ compiler configured for R.
The package builds its multi-source weight solver during installation.

```sh
R CMD INSTALL ./R
```

With one eligible external group, `plan_bond()` uses the closed-form weight.
For multiple sources, the solver checks which weights reach zero or their discount caps using sums within each arm.
At fixed floating-point precision, work and storage per design scale linearly with the number of groups.

## Reproduce the binary outcome analysis

The manuscript example estimates the risk difference between treatment and control.
For both sample sizes (`n`) and event counts (`r`), list the concurrent control group first, the concurrent treatment group second, and the external control group third.
Setting `rho = 0.02` allows the true event probabilities in the external and concurrent control groups to differ by up to two percentage points in either direction.
The design assumes a treatment effect of `target = 0.10` on the risk-difference scale.

```r
library(bond)

n <- c(control = 475, treatment = 471, external = 610)
r <- c(61, 134, 224)
fit <- bond(n = n, r = r, rho = 0.02, target = 0.10)

coef(fit)
confint(fit)
fit$pvalue
fit$discounted_counts["external"]
```

The estimated risk difference is **0.12203**, with a 95% confidence interval of **0.07059 to 0.17346** and a one-sided p-value of **7.63 × 10⁻⁷**.
The discount of 0.12951 gives a discounted count of **79.00** out of 610 external controls.
The external group's weight in the estimated control mean is 0.14260, available as `fit$weights["external"]`.

## Plan borrowing before observing outcomes

```r
plan <- plan_bond(n = c(control = 150, treatment = 300, external = 300),
                  rho = 0.10 / 12, target = 0.10)
print(plan)
plan$weights["external"]            # 0.5625
plan$discounted_counts["external"]  # 192.8571
plan$planning_power                 # 0.6731
```

`planning_variance` specifies the individual-level variance for each group and defaults to 0.25 for binary outcomes.
With optimized weights, `planning_power` gives a normal-approximation lower bound on power at the target effect when the planning variances bound the true variances and all external mean discrepancies lie within their specified radii.
For a prespecified `discount`, this interpretation also requires `target >= 2 * plan$bias_allowance`.

## Continuous outcomes with multiple external controls

For continuous outcomes, set `family = "gaussian"` and supply a group mean (`m`) and an individual-level standard deviation (`sigma`) for the analysis.
Supply the prespecified individual-level variance for the design in `planning_variance`.
Express the discrepancy radii and the target effect in the same units as the outcome.
Each external group can have its own radius (`rho`) and upper limit on its discount (`cap`).

```r
gaussian_fit <- bond(
    n = c(control = 80, treatment = 100, external_1 = 60, external_2 = 120),
    m = c(10.0, 11.2, 10.1, 9.8), sigma = c(2.0, 2.1, 1.9, 2.2),
    rho = c(0.10, 0.30), target = 1, family = "gaussian",
    planning_variance = 2.5^2, cap = c(1, 0.5)
)
coef(gaussian_fit)
confint(gaussian_fit, level = 0.90)
gaussian_fit$discounts
```

Supply individual observations in `data` as a list with one vector per group.
Code binary observations as 0 or 1.
For continuous observations, `bond()` computes the sample standard deviation within each group.

```r
groups <- list(control = c(8, 10, 12), treatment = c(10, 12, 14),
               external = c(9, 10, 11, 12))
bond(data = groups, family = "gaussian", rho = 0.2, target = 1,
     planning_variance = 4)
```

## Group order and arguments

- By default, the first two groups are the concurrent control and treatment groups, respectively, followed by any external control groups.
  Each group must have at least two observations.
  Group names label the output, and the function matches input vectors by position.
- For external treatment groups or a trial with three or more arms, use `arm` to assign each group to an arm and name the `contrast` coefficients by arm.
  The first group listed for each arm is its concurrent group.
  For example, `arm = c("C", "T", "C", "T")` and `contrast = c(C = -1, T = 1)` specify treatment minus control with one external group in each arm.
- Each of `rho`, `cap`, and `discount` accepts a common scalar, one value per external group in input order, or one value per group.
  When you supply values for all groups, the function uses only the external entries.
  Each concurrent group has a discount of one.
  A cap of zero excludes that external group from borrowing.
  Setting `discount = 0.5` fixes each external group's discounted count at half its sample size.
- The one-sided significance level `alpha` defaults to 0.025.
  `fit$reject` reports whether the test rejects the null hypothesis of a nonpositive contrast.
  By default, `confint(fit)` returns a two-sided interval with confidence level `1 - 2 * alpha`.
  If the standard error is zero, the p-value is one and the interval spans the full range of the contrast.

The choice of individual observations or group summaries and the argument names follow conventions used in external borrowing packages.
For binary counts (`n`, `r`) and continuous summaries (`n`, `m`, `sigma`), see the documentation for [RBesT's `postmix()`](https://opensource.nibr.com/RBesT/reference/postmix.html) and [SAMprior's `SAM_weight()`](https://search.r-project.org/CRAN/refmans/SAMprior/html/SAM_weight.html).
After installation, use `?bond` and `?plan_bond` for the full list of arguments and return values.

## License

The package uses the repository's MIT License, copyright (c) 2026 Shu Tamano.
The [R package license file](LICENSE) identifies the copyright holder and year.
To locate the [full license text](inst/LICENSE.md) after installation, run `system.file("LICENSE.md", package = "bond")`.
