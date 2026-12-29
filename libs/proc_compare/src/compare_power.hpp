#pragma once
// Power of the tests in this library, shared by the sample-size and the hypothesis-test procedures.

#include "compare_common.hpp"

#include <boost/math/distributions/non_central_f.hpp>
#include <boost/math/distributions/non_central_t.hpp>
#include <boost/math/special_functions/gamma.hpp>

#include <algorithm>
#include <cmath>

namespace st::proc::cmp_detail {

// Exact noncentral t power helper
inline double nct_cdf_safe(double x, double df, double ncp) {
    try {
        boost::math::non_central_t dist(std::max(df, 1.0), ncp);
        return std::clamp(boost::math::cdf(dist, x), 0.0, 1.0);
    } catch (...) {
        return st::math::normal_cdf(x - ncp);
    }
}

inline double tail_alpha(double alpha, Tail tail) { return tail == Tail::TwoSided ? 0.5 * alpha : alpha; }

// ncp: true difference from H0 in standard errors
inline double t_test_power(double ncp, double df, double alpha, Tail tail) {
    const double tc = st::math::t_quantile(1.0 - tail_alpha(alpha, tail), df);
    double power = 0.0;
    if (tail != Tail::Less) power += nct_cdf_safe(-tc, df, -ncp);
    if (tail != Tail::Greater) power += nct_cdf_safe(-tc, df, ncp);
    return std::min(power, 1.0);
}

// shift: true difference from H0; se0 sets the critical value and se1 is the true standard error
inline double z_test_power(double shift, double se0, double se1, double alpha, Tail tail) {
    const double limit = st::math::normal_quantile(1.0 - tail_alpha(alpha, tail)) * se0;
    double power = 0.0;
    if (tail != Tail::Less) power += st::math::normal_cdf((shift - limit) / se1);
    if (tail != Tail::Greater) power += st::math::normal_cdf((-shift - limit) / se1);
    return std::min(power, 1.0);
}

// ratio: true variance divided by the variance under H0
inline double chi2_test_power(double ratio, double df, double alpha, Tail tail) {
    const double a = tail_alpha(alpha, tail);
    double power = 0.0;
    if (tail != Tail::Less) power += chi2_upper(st::math::chi2_quantile(1.0 - a, df) / ratio, df);
    if (tail != Tail::Greater) power += st::math::chi2_cdf(st::math::chi2_quantile(a, df) / ratio, df);
    return std::min(power, 1.0);
}

// ratio: true variance ratio divided by the ratio under H0
inline double f_test_power(double ratio, double df1, double df2, double alpha, Tail tail) {
    const double a = tail_alpha(alpha, tail);
    double power = 0.0;
    if (tail != Tail::Less) power += f_upper(st::math::f_quantile(1.0 - a, df1, df2) / ratio, df1, df2);
    if (tail != Tail::Greater) power += st::math::f_cdf(st::math::f_quantile(a, df1, df2) / ratio, df1, df2);
    return std::min(power, 1.0);
}

// One-way analysis of variance with k groups of n; lambda is the noncentrality of the F statistic.
inline double anova_power(double lambda, double df1, double df2, double alpha) {
    const double fc = st::math::f_quantile(1.0 - alpha, df1, df2);
    try {
        const boost::math::non_central_f dist(df1, df2, lambda);
        return std::clamp(boost::math::cdf(boost::math::complement(dist, fc)), 0.0, 1.0);
    } catch (...) {
        return 1.0;  // only a very large noncentrality fails to converge
    }
}

// Power of an exact test on a count X (binomial or Poisson). sf0/cdf0 are P(X >= x) and P(X <= x) under H0,
// sf1/cdf1 under H1. The rejection region holds every x whose tail probability is at most limit.
template <class Sf0, class Cdf0, class Sf1, class Cdf1>
double count_test_power(double x_max, double limit, Tail tail, Sf0 sf0, Cdf0 cdf0, Sf1 sf1, Cdf1 cdf1) {
    double power = 0.0;
    if (tail != Tail::Less) {
        double lo = 0.0, hi = x_max + 1.0;  // smallest x with sf0(x) <= limit
        while (hi - lo > 0.5) {
            const double mid = std::floor(0.5 * (lo + hi));
            if (sf0(mid) <= limit) hi = mid;
            else lo = mid + 1.0;
        }
        if (hi <= x_max) power += sf1(hi);
    }
    if (tail != Tail::Greater) {
        double lo = -1.0, hi = x_max;  // largest x with cdf0(x) <= limit
        while (hi - lo > 0.5) {
            const double mid = std::ceil(0.5 * (lo + hi));
            if (cdf0(mid) <= limit) lo = mid;
            else hi = mid - 1.0;
        }
        if (lo >= 0.0) power += cdf1(lo);
    }
    return std::min(power, 1.0);
}

inline double binomial_power(double n, double p0, double p1, double alpha, Tail tail) {
    auto sf = [n](double p) {
        return [n, p](double x) { return x <= 0.0 ? 1.0 : (x > n ? 0.0 : st::math::beta_cdf(p, x, n - x + 1.0)); };
    };
    auto cdf = [n](double p) {
        return [n, p](double x) { return x >= n ? 1.0 : st::math::beta_cdf(1.0 - p, n - x, x + 1.0); };
    };
    return count_test_power(n, tail_alpha(alpha, tail), tail, sf(p0), cdf(p0), sf(p1), cdf(p1));
}

// m0 and m1: expected counts under H0 and in truth
inline double poisson_power(double m0, double m1, double alpha, Tail tail) {
    auto sf = [](double mean) {
        return [mean](double x) { return x <= 0.0 ? 1.0 : boost::math::gamma_p(x, mean); };
    };
    auto cdf = [](double mean) { return [mean](double x) { return boost::math::gamma_q(x + 1.0, mean); }; };
    return count_test_power(std::ceil(m0 + 40.0 * std::sqrt(m0) + 200.0), tail_alpha(alpha, tail), tail,
                            sf(m0), cdf(m0), sf(m1), cdf(m1));
}

}  // namespace st::proc::cmp_detail
