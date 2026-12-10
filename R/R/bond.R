bond <- function(n = NULL, r = NULL, m = NULL, sigma = NULL, rho, target,
                 arm = NULL, contrast = c(control = -1, treatment = 1),
                 family = c("binomial", "gaussian"), planning_variance = NULL,
                 cap = 1, alpha = 0.025, discount = NULL, data = NULL) {
    family <- match.arg(family)
    if (!is.null(data)) {
        if (!all(vapply(list(n, r, m, sigma), is.null, logical(1)))) {
            stop("Supply either data or group summaries (n, r, m, sigma).")
        }
        if (!is.list(data) || !length(data) ||
            !all(vapply(data, function(x) {
                numeric_vector(x) && length(x) >= 2L && all(is.finite(x))
            }, logical(1)))) {
            stop("data must be a list of groups with at least two finite observations each.")
        }
        n <- lengths(data)
        if (family == "binomial") {
            if (!all(vapply(data, function(x) all(x %in% c(0, 1)), logical(1)))) {
                stop("Binomial observations must be 0 or 1.")
            }
            r <- vapply(data, sum, numeric(1))
        } else {
            m <- vapply(data, mean, numeric(1))
            sigma <- vapply(data, stats::sd, numeric(1))
        }
    }

    plan <- plan_bond(n = n, rho = rho, target = target, arm = arm, contrast = contrast,
                      family = family, planning_variance = planning_variance,
                      cap = cap, alpha = alpha, discount = discount)
    if (family == "binomial") {
        if (!is.null(m) || !is.null(sigma)) {
            stop("For binomial summaries supply n and r.")
        }
        if (!valid_group_summary(r, length(n)) || any(r != floor(r) | r < 0 | r > n)) {
            stop("r must contain one integer response count between 0 and n for each group.")
        }
        m <- r / n
        variance <- (n / (n - 1)) * m * (1 - m)
    } else {
        if (!is.null(r)) {
            stop("For Gaussian summaries supply n, m and sigma.")
        }
        if (!valid_group_summary(m, length(n))) {
            stop("m must contain one finite mean for each group.")
        }
        if (!valid_group_summary(sigma, c(1L, length(n))) || any(sigma < 0)) {
            stop("sigma must supply a finite nonnegative common or group-specific SD.")
        }
        variance <- sigma^2
        if (any(!is.finite(variance))) {
            stop("sigma is too large to represent the individual-level variance.")
        }
    }

    weighted <- plan$weights * m
    arm_means <- group_sums(weighted, plan$arm, names(plan$contrast))
    names(arm_means) <- names(plan$contrast)
    estimate <- sum(plan$contrast * arm_means)
    se <- sqrt(sum((plan$weights * plan$contrast[plan$arm])^2 * variance / n))
    score <- if (se > 0) (estimate - plan$bias_allowance) / se else -Inf
    critical <- stats::qnorm(alpha, lower.tail = FALSE)
    bounds <- bond_interval(estimate, se, plan, critical)
    structure(c(plan, list(arm_means = arm_means, estimate = estimate, se = se,
                           score = score, pvalue = stats::pnorm(score, lower.tail = FALSE),
                           lower = bounds[1L], upper = bounds[2L],
                           reject = score > critical)),
              class = c("bond_fit", "bond_plan"))
}

valid_group_summary <- function(x, allowed_lengths) {
    numeric_vector(x) && length(x) %in% allowed_lengths && all(is.finite(x))
}

bond_interval <- function(estimate, se, plan, critical) {
    if (se == 0) {
        support <- if (plan$family == "binomial") sum(pmax(plan$contrast, 0)) else Inf
        return(c(-support, support))
    }
    width <- plan$bias_allowance + critical * se
    c(estimate - width, estimate + width)
}

coef.bond_fit <- function(object, ...) {
    c(contrast = object$estimate)
}

confint.bond_fit <- function(object, parm, level = 1 - 2 * object$alpha, ...) {
    if (!missing(parm) && !(length(parm) == 1L &&
        (identical(parm, "contrast") || (is.numeric(parm) && isTRUE(parm == 1))))) {
        stop("parm must select the contrast by name or by index 1.")
    }
    if (missing(level)) {
        alpha <- object$alpha
        bounds <- c(object$lower, object$upper)
    } else {
        if (!valid_group_summary(level, 1L) || level <= 0 || level >= 1) {
            stop("level must be a single number strictly between 0 and 1.")
        }
        alpha <- (1 - level) / 2
        bounds <- bond_interval(object$estimate, object$se, object,
                                stats::qnorm(alpha, lower.tail = FALSE))
    }
    columns <- paste(format(100 * c(alpha, 1 - alpha), digits = 7, trim = TRUE), "%")
    matrix(bounds, nrow = 1L, dimnames = list("contrast", columns))
}

print.bond_plan <- function(x, ...) {
    groups <- names(x$n)
    if (is.null(groups)) groups <- seq_along(x$n)
    cat("BOND borrowing plan\n")
    print(data.frame(group = groups, arm = x$arm, n = x$n, weight = x$weights,
                     discount = x$discounts, discounted_n = x$discounted_counts,
                     row.names = NULL), row.names = FALSE)
    cat("Bias allowance:", format(x$bias_allowance, digits = 5),
        "   Planning power:", format(x$planning_power, digits = 5), "\n")
    invisible(x)
}

print.bond_fit <- function(x, ...) {
    cat(sprintf("BOND contrast estimate: %.6g (SE %.6g)\n", x$estimate, x$se))
    cat(sprintf("%g%% bias-adjusted interval: [%.6g, %.6g]\n",
                100 * (1 - 2 * x$alpha), x$lower, x$upper))
    cat("One-sided p-value:", format.pval(x$pvalue, digits = 5),
        "   Reject:", x$reject, "\n")
    invisible(x)
}
