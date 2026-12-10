plan_bond <- function(n, rho, target, arm = NULL,
                      contrast = c(control = -1, treatment = 1),
                      family = c("binomial", "gaussian"), planning_variance = NULL,
                      cap = 1, alpha = 0.025, discount = NULL) {
    family <- match.arg(family)
    if (!numeric_vector(n) || length(n) < 2L || any(!is.finite(n)) ||
        any(n < 2 | n != floor(n))) {
        stop("n must give an integer sample size of at least two for every group.")
    }
    labels <- names(contrast)
    if (!numeric_vector(contrast) || length(contrast) < 2L || is.null(labels) ||
        anyNA(labels) || any(!nzchar(labels)) || anyDuplicated(labels) ||
        any(!is.finite(contrast)) || any(contrast == 0) ||
        !any(contrast > 0) || !any(contrast < 0) ||
        abs(sum(contrast / max(abs(contrast)))) > 1e-8) {
        stop("contrast must have distinct arm names and finite nonzero coefficients summing to zero.")
    }
    if (is.null(arm)) {
        arm <- c("control", "treatment", rep("control", length(n) - 2L))
    }
    if (!is.atomic(arm) || !is.null(dim(arm)) || length(arm) != length(n) ||
        anyNA(arm) || !setequal(as.character(arm), labels)) {
        stop("arm must assign every group to an arm named in contrast and include every arm.")
    }
    arm <- as.character(arm)
    arm_index <- match(arm, labels)
    current <- match(labels, arm)
    concurrent <- current[arm_index]
    external <- seq_along(n) != concurrent
    if (!numeric_vector(target) || length(target) != 1L || !is.finite(target) ||
        target <= 0) {
        stop("target must be a single positive finite effect.")
    }
    if (!numeric_vector(alpha) || length(alpha) != 1L || !is.finite(alpha) ||
        alpha <= 0 || alpha >= 0.5) {
        stop("alpha must be a single value strictly between zero and 0.5.")
    }
    if (is.null(planning_variance) && family == "binomial") planning_variance <- 0.25
    if (!numeric_vector(planning_variance) ||
        !length(planning_variance) %in% c(1L, length(n)) ||
        any(!is.finite(planning_variance)) || any(planning_variance <= 0)) {
        stop("planning_variance must be positive and finite, either common or one per group.")
    }
    planning_variance <- rep_len(planning_variance, length(n))
    rho <- external_values(rho, external, "rho")
    if (family == "binomial") rho <- pmin(rho, 1)
    cap <- external_values(cap, external, "cap")
    coefficient <- unname(contrast[arm_index])
    q <- coefficient^2 * planning_variance / n
    penalty <- abs(coefficient) * rho
    if (any(!is.finite(q)) || any(q <= 0) || any(!is.finite(penalty))) {
        stop("The planning variance or bias terms exceed the numerical range.")
    }

    weights <- numeric(length(n))
    weights[current] <- 1
    if (!is.null(discount)) {
        discounts <- external_values(discount, external, "discount")
        if (any(discounts > cap)) stop("An external discount exceeds its cap.")
        discounts[current] <- 1
        counts <- discounts * n
        if (any(!is.finite(counts))) stop("The discounted sample sizes exceed the numerical range.")
        totals <- group_sums(counts, arm_index, seq_along(contrast))
        if (any(!is.finite(totals))) {
            # Scale each arm before summing particularly large fixed discounts.
            by_arm <- split(seq_along(n), factor(arm_index, levels = seq_along(contrast)))
            scales <- vapply(by_arm, function(indices) max(counts[indices]), numeric(1))
            relative <- counts / scales[arm_index]
            weights <- relative / group_sums(relative, arm_index, seq_along(contrast))[arm_index]
        } else {
            weights <- counts / totals[arm_index]
        }
    } else {
        cap_ratio <- cap * (n / n[concurrent])
        if (any(!is.finite(cap_ratio))) stop("The cap and sample sizes exceed the numerical range.")
        # At the optimum the positive arm-sum multipliers add to target.
        # A source with positive weight must have twice its penalty below
        # its arm's multiplier. Drop impossible sources before projection.
        borrowable <- external & cap > 0 & 2 * penalty < target
        historical <- which(borrowable)
        if (length(historical) == 1L) {
            j <- historical
            i <- concurrent[j]
            gain <- target * q[i] - 2 * penalty[j] * sum(q[current])
            if (gain > 0) {
                other_variance <- sum(q[current[current != i]])
                current_term <- target * q[j] + 2 * penalty[j] * other_variance
                if (gain / current_term >= cap_ratio[j]) {
                    weights[i] <- 1 / (1 + cap_ratio[j])
                    weights[j] <- cap_ratio[j] * weights[i]
                } else {
                    denominator <- gain + current_term
                    weights[j] <- gain / denominator
                    weights[i] <- current_term / denominator
                }
            }
        } else if (length(historical) > 1L) {
            keep <- !external | borrowable
            weights[keep] <- .Call(C_bond_weights, q[keep], 2 * penalty[keep],
                                   cap_ratio[keep], arm_index[keep], as.double(target))
        }
        discounts <- (weights / weights[concurrent]) * (n[concurrent] / n)
        counts <- discounts * n
        if (any(!is.finite(counts))) stop("The discounted sample sizes exceed the numerical range.")
    }
    bias <- sum(penalty * weights)
    se <- sqrt(sum(q * weights^2))
    criterion <- (target - 2 * bias) / se
    names(weights) <- names(discounts) <- names(counts) <- names(n)
    structure(list(weights = weights, discounts = discounts, discounted_counts = counts,
                   bias_allowance = bias, planning_se = se, criterion = criterion,
                   planning_power = stats::pnorm(criterion + stats::qnorm(alpha)),
                   n = n, arm = arm, contrast = contrast, family = family,
                   target = target, alpha = alpha, rho = rho, cap = cap,
                   planning_variance = planning_variance), class = "bond_plan")
}

numeric_vector <- function(x) is.numeric(x) && is.null(dim(x))

external_values <- function(x, external, argument) {
    if (!numeric_vector(x)) stop(argument, " must be a numeric vector.")
    if (length(x) == length(external)) x <- x[external]
    if (!length(x) %in% c(1L, sum(external))) {
        stop(argument, " must have one value, one per external group, or one per group.")
    }
    if (any(!is.finite(x)) || any(x < 0)) stop(argument, " must be finite and nonnegative.")
    values <- numeric(length(external))
    values[external] <- x
    values
}

group_sums <- function(x, arm, labels) {
    if (length(labels) == 2L) {
        first <- arm == labels[1L]
        return(c(sum(x[first]), sum(x[!first])))
    }
    sums <- rowsum(x, arm, reorder = FALSE)
    as.numeric(sums[match(labels, rownames(sums)), 1L])
}
