\name{bond}
\alias{bond}
\alias{plan_bond}
\alias{coef.bond_fit}
\alias{confint.bond_fit}
\alias{print.bond_fit}
\alias{print.bond_plan}
\title{Plan external borrowing and estimate a treatment contrast}
\description{
\code{plan_bond} chooses group weights from prespecified discrepancy radii,
sample sizes and planning variances. \code{bond} applies those weights to group
outcomes and performs bias-aware Wald inference for the specified contrast.
}
\usage{
plan_bond(n, rho, target, arm = NULL, contrast = c(control = -1, treatment = 1),
          family = c("binomial", "gaussian"), planning_variance = NULL,
          cap = 1, alpha = 0.025, discount = NULL)

bond(n = NULL, r = NULL, m = NULL, sigma = NULL, rho, target, arm = NULL,
     contrast = c(control = -1, treatment = 1),
     family = c("binomial", "gaussian"), planning_variance = NULL,
     cap = 1, alpha = 0.025, discount = NULL, data = NULL)

\method{coef}{bond_fit}(object, ...)
\method{confint}{bond_fit}(object, parm, level = 1 - 2 * object$alpha, ...)
\method{print}{bond_fit}(x, ...)
\method{print}{bond_plan}(x, ...)
}
\arguments{
  \item{n}{Integer sample size of each group, at least two. For the default
  two-arm contrast, input the concurrent control group first, the concurrent
  treatment group second, and then any external controls. Optional names on
  this vector label groups in the result.}
  \item{r}{Number of responses in each binomial group, in the same order as
  \code{n}. Use integers from zero through the respective group size.}
  \item{m}{Observed mean in each Gaussian group.}
  \item{sigma}{Individual-level standard deviation for inference with Gaussian
  outcomes. Supply a common value or one value per group, using known or
  sample standard deviations.}
  \item{rho}{Nonnegative bounds on the absolute mean difference between an
  external group and its concurrent arm, in outcome units. Binomial radii
  above one are truncated to one. Supply a scalar, one value per external
  group, or one per group. Only external entries of the full vector are used.
  Vectors are matched by position.}
  \item{target}{Positive treatment contrast at the design alternative.}
  \item{arm}{Arm label for each group. The first group encountered in each arm
  is concurrent. The default uses \code{"control"}, \code{"treatment"} and
  assigns any remaining groups to \code{"control"}.}
  \item{contrast}{Named, finite, nonzero coefficients for the arm means. The
  names identify the arms and the coefficients sum to zero. The default is
  treatment minus control.}
  \item{family}{Outcome family, either \code{"binomial"} (default) or
  \code{"gaussian"}.}
  \item{planning_variance}{Prespecified positive individual-level variance
  or variance bound, common or one per group. Defaults to 0.25 for binomial
  outcomes. Supply explicitly for Gaussian outcomes.}
  \item{cap}{Nonnegative upper bound on each external likelihood discount.
  Accepts the same vector layouts as \code{rho}. A zero cap excludes that
  source. The default cap of one permits all of its subjects to contribute.}
  \item{alpha}{One-sided type I error level between zero and 0.5.}
  \item{discount}{Optional fixed nonnegative external discounts, each at most
  its cap. Accepts the same vector layouts as \code{rho}. The default
  \code{NULL} optimizes the borrowing weights.}
  \item{data}{Alternatively supply a list of numeric outcome vectors, one per
  group, in the same group order. Binomial observations must be 0 or 1.
  Gaussian observations yield group means and sample standard deviations.
  Omit \code{n}, \code{r}, \code{m} and \code{sigma} when using this input.}
  \item{x, object}{A fitted \code{bond_fit} or (for printing a plan) a
  \code{bond_plan}.}
  \item{parm}{The single contrast, selected by \code{"contrast"} or index 1.
  Omit to return its interval.}
  \item{level}{Two-sided confidence level, strictly between zero and one.}
  \item{...}{Additional arguments to the S3 generics.}
}
\details{
Within each arm, the weights sum to one. A group's discount multiplies its
sample size. Normalizing those discounted counts within its arm gives the
weights used to estimate the arm mean. Each concurrent group's discount is
one. Optimized weights maximize the design criterion
\eqn{(\mathrm{target} - 2 B) / s_{\mathrm{plan}}}, where \eqn{B} is the sum of
the external weights times their radii and absolute arm contrast coefficients.
The calculation uses a closed form with one eligible external source.
With multiple sources the solver groups the sources at their discount caps
with the corresponding concurrent arm, solves for the remaining weights, and
checks the optimality conditions for all source bounds.

The one-sided test of a nonpositive contrast rejects when the estimate less
\eqn{B}, divided by its standard error, strictly exceeds the upper
\eqn{\alpha}{alpha} normal critical value. The two-sided interval adds and
subtracts \eqn{B} plus the chosen normal critical value times the observed
standard error. For binomial counts the individual variance estimate is
\eqn{n \hat p (1-\hat p)/(n-1)}. At zero standard error the test returns
a p-value of one and the interval spans the full contrast support.

When the radii cover the true external discrepancies and planning variances
bound the true variances, the optimized planning power gives a normal
approximation to a lower bound at the design alternative. For fixed discounts
this interpretation also requires \code{target >= 2 * bias_allowance}.
}
\value{
\code{plan_bond} returns a list of class \code{bond_plan} with \code{weights},
\code{discounts}, \code{discounted_counts}, \code{bias_allowance},
\code{planning_se}, \code{criterion}, \code{planning_power}, and the design
settings \code{n}, \code{arm}, \code{contrast}, \code{family}, \code{target},
\code{alpha}, \code{rho}, \code{cap} and \code{planning_variance}.

\code{bond} returns a \code{bond_fit} with these fields plus \code{arm_means},
the contrast \code{estimate}, its standard error \code{se}, the Wald
\code{score}, one-sided \code{pvalue}, two-sided limits \code{lower} and
\code{upper}, and the logical decision \code{reject}. \code{coef} returns the
named contrast estimate, \code{confint} returns a one-row matrix of confidence
limits, and the print methods return their argument invisibly.
}
\references{
\emph{Error-Controlled Borrowing from External Data Using Wasserstein
Ambiguity Sets}. \doi{10.48550/arXiv.2602.20503}.
}
\examples{
n <- c(control = 475, treatment = 471, external = 610)
fit <- bond(n, r = c(61, 134, 224), rho = 0.02, target = 0.10)
coef(fit)
confint(fit)
fit$discounted_counts["external"]

plan_bond(c(150, 300, 300), rho = 0.10 / 12, target = 0.10)

normal_fit <- bond(n = c(80, 100, 60, 120), m = c(10, 11.2, 10.1, 9.8),
                   sigma = 2, family = "gaussian", planning_variance = 4,
                   rho = c(0.1, 0.3), target = 1, cap = c(1, 0.5))
confint(normal_fit, level = 0.9)
}
