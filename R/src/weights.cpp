#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#define R_NO_REMAP
// R 4.5.1's Boolean.h references a diagnostic removed from Apple Clang 21.
#if defined(__APPLE__) && defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-warning-option"
#endif
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>
#include <R_ext/Visibility.h>
#if defined(__APPLE__) && defined(__clang__)
#pragma clang diagnostic pop
#endif

namespace {

constexpr int max_steps = 80;
constexpr double tol = 8 * std::numeric_limits<double>::epsilon();
enum Face { lower, free_weight, upper };

struct Group {
    int index;
    double q, b, cap;
    Face face;
};

struct Arm {
    int current = -1;
    double qc = 0, precision = 0;
    std::vector<Group> sources;
    // On one face, the capped groups and the concurrent group form a bundle.
    double mass_factor, bundle_q, bundle_b, h, j;
};

// Scale-aware bracketing also handles roots near zero with widely differing variances.
double midpoint(double lo, double hi) {
    if (lo > 0 && hi / lo > 4) return std::sqrt(lo) * std::sqrt(hi);
    return lo + (hi - lo) / 2;
}

void describe_face(Arm& arm) {
    double d = 1, v = arm.qc, b = 0, h = 0, j = 0;
    for (const Group& g : arm.sources) {
        if (g.face == upper) {
            d += g.cap;
            v += (g.q * g.cap) * g.cap;
            b += g.cap * g.b;
        } else if (g.face == free_weight) {
            h += 1 / g.q;
            j += g.b / g.q;
        }
    }
    arm.mass_factor = d;
    arm.bundle_q = v / d / d;
    arm.bundle_b = b / d;
    arm.h = h + 1 / arm.bundle_q;
    arm.j = j + arm.bundle_b / arm.bundle_q;
}

// Homogenize arm sums to s. Minimize sum(q*x*x/2 + b*x) - target*s,
// subject to each arm having mass s, x >= 0, and x_h <= cap_h*x_c.
// Arm multipliers then sum to target. On a specified face lambda=(s+j)/h.
bool solve_faces(std::vector<Arm>& arms, double target, double* weights) {
    for (int iteration = 0; iteration < 12; ++iteration) {
        double intercept = 0, slope = 0;
        for (Arm& arm : arms) {
            describe_face(arm);
            intercept += arm.j / arm.h;
            slope += 1 / arm.h;
        }
        const double s = (target - intercept) / slope;
        if (!(s > 0 && std::isfinite(s))) return false;
        bool consistent = true;
        for (Arm& arm : arms) {
            const double lambda = (s + arm.j) / arm.h;
            const double xc = (lambda - arm.bundle_b) / arm.bundle_q / arm.mass_factor;
            if (!(xc > 0 && std::isfinite(xc))) return false;
            weights[arm.current] = xc;
            for (Group& g : arm.sources) {
                const double free = (lambda - g.b) / g.q;
                const double limit = g.cap * xc;
                Face next = free <= 0 ? lower : (free >= limit ? upper : free_weight);
                if (g.face != next) consistent = false;
                g.face = next;
                weights[g.index] = std::max(0.0, std::min(free, limit));
            }
        }
        if (consistent) return true;
    }
    return false;
}

// For fixed lambda, the current group satisfies
// qc*xc = lambda + sum cap_j * max(lambda - b_j - q_j*cap_j*xc, 0).
double current_mass(const Arm& arm, double lambda) {
    double lo = lambda / arm.qc, hi = lo;
    for (const Group& g : arm.sources) {
        hi = std::max(hi, ((lambda - g.b) / g.q) / g.cap);
    }
    double x = lo;
    for (int i = 0; i < max_steps; ++i) {
        double rhs = lambda, slope = arm.qc;
        for (const Group& g : arm.sources) {
            if (lambda - g.b > (g.q * g.cap) * x) {
                rhs += g.cap * (lambda - g.b);
                slope += (g.q * g.cap) * g.cap;
            }
        }
        const double next = rhs / slope;
        if (std::abs(next - x) <= tol * x || hi <= lo) return next;
        if (next > x) lo = x; else hi = x;
        x = (i < 12 && next > lo && next <= hi) ? next : midpoint(lo, hi);
        if (x == lo || x == hi) return x;
    }
    return x;
}

struct ArmPoint {
    double lambda;
    double marginal_slope;
};

ArmPoint fit_arm(const Arm& arm, double s, double* weights) {
    double lo = s / arm.precision, hi = arm.qc * s;
    double lambda = lo;
    for (int i = 0; ; ++i) {
        double xc = current_mass(arm, lambda);
        double mass = xc, d = 1, variance = arm.qc, precision = 0;
        weights[arm.current] = xc;
        for (const Group& g : arm.sources) {
            const double free = (lambda - g.b) / g.q;
            const double limit = g.cap * xc;
            double x = 0;
            if (free > 0 && free >= limit) {
                d += g.cap;
                variance += (g.q * g.cap) * g.cap;
                x = limit;
            } else if (free > 0) {
                precision += 1 / g.q;
                x = free;
            }
            weights[g.index] = x;
            mass += x;
        }
        const double slope = 1 / (precision + (d / variance) * d);
        if (std::abs(mass - s) <= tol * s || i == max_steps || hi <= lo)
            return {lambda, slope};
        if (mass < s) lo = lambda; else hi = lambda;
        const double next = lambda + (s - mass) * slope;
        const double trial = i < 12 && next > lo && next < hi ? next : midpoint(lo, hi);
        if (trial == lambda) return {lambda, slope};
        lambda = trial;
    }
}

// The fallback inverts monotone piecewise-linear mass and multiplier functions.
// Each bracket has a fixed double-precision iteration budget; no dense matrices.
void solve_bracketed(const std::vector<Arm>& arms, double target, double* weights) {
    double concurrent = 0, unconstrained = 0;
    for (const Arm& arm : arms) {
        concurrent += arm.qc;
        unconstrained += 1 / arm.precision;
    }
    double lo = target / concurrent, hi = target / unconstrained;
    double s = lo;
    for (int i = 0; ; ++i) {
        double total = 0, derivative = 0;
        for (const Arm& arm : arms) {
            ArmPoint point = fit_arm(arm, s, weights);
            total += point.lambda;
            derivative += point.marginal_slope;
        }
        if (std::abs(total - target) <= tol * target || hi <= lo || i == max_steps)
            return;
        if (total < target) lo = s; else hi = s;
        const double next = s + (target - total) / derivative;
        const double trial = i < 12 && next > lo && next < hi ? next : midpoint(lo, hi);
        if (trial == s) return;
        s = trial;
    }
}

void solve(int n, const double* q, const double* b, const double* cap,
           const int* arm_index, double target, double* weights) {
    const int narm = *std::max_element(arm_index, arm_index + n);
    if (narm <= 0 || narm > n) throw std::domain_error("Invalid number of arms.");
    std::vector<Arm> arms(narm);
    for (int i = 0; i < n; ++i) {
        if (arm_index[i] <= 0) throw std::domain_error("Invalid arm index.");
        Arm& arm = arms[arm_index[i] - 1];
        if (arm.current == -1) {
            arm.current = i;
            arm.qc = q[i];
        } else {
            arm.sources.push_back({i, q[i], b[i], cap[i], lower});
        }
        arm.precision += 1 / q[i];
    }
    for (const Arm& arm : arms) {
        if (arm.current == -1) throw std::domain_error("Missing concurrent group.");
    }
    if (!solve_faces(arms, target, weights)) solve_bracketed(arms, target, weights);
    for (const Arm& arm : arms) {
        double sum = weights[arm.current];
        for (const Group& g : arm.sources) sum += weights[g.index];
        if (!(sum > 0 && std::isfinite(sum) && weights[arm.current] > 0))
            throw std::domain_error("BOND weight calculation exceeds numerical precision.");
        weights[arm.current] /= sum;
        for (const Group& g : arm.sources) weights[g.index] /= sum;
    }
}

}  // namespace

extern "C" SEXP bond_weights(SEXP q, SEXP b, SEXP cap, SEXP arm, SEXP target) {
    const int n = Rf_length(q);
    if (!Rf_isReal(q) || !Rf_isReal(b) || !Rf_isReal(cap) || TYPEOF(arm) != INTSXP ||
        !Rf_isReal(target) || n == 0 || Rf_length(b) != n || Rf_length(cap) != n ||
        Rf_length(arm) != n || Rf_length(target) != 1) Rf_error("Invalid native BOND inputs.");
    SEXP weights = PROTECT(Rf_allocVector(REALSXP, n));
    try {
        solve(n, REAL(q), REAL(b), REAL(cap), INTEGER(arm), REAL(target)[0], REAL(weights));
    } catch (const std::exception& error) {
        Rf_error("%s", error.what());
    }
    UNPROTECT(1);
    return weights;
}

extern "C" void attribute_visible R_init_bond(DllInfo* dll) {
    static const R_CallMethodDef methods[] = {
        {"bond_weights", reinterpret_cast<DL_FUNC>(&bond_weights), 5},
        {nullptr, nullptr, 0}
    };
    R_registerRoutines(dll, nullptr, methods, nullptr, nullptr);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
