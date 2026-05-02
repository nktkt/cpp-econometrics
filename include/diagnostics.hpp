#pragma once

#include "matrix.hpp"

#include <cstddef>
#include <iosfwd>
#include <vector>

namespace econ {
namespace diag {

// Durbin-Watson statistic for serial correlation in residuals. ~2 means no
// autocorrelation; <2 positive, >2 negative.
double durbin_watson(const std::vector<double>& residuals);

// Breusch-Pagan test for heteroskedasticity. Regresses squared residuals on
// the original regressors (with intercept) and returns LM = n * R^2,
// chi-squared distributed with (k-1) df under the null of homoskedasticity.
struct BreuschPaganResult {
    double lm_statistic;
    double p_value;
    std::size_t df;
};
BreuschPaganResult breusch_pagan(const Matrix& X,
                                 const std::vector<double>& residuals,
                                 bool add_intercept = true);

// White test (no cross terms): regress squared residuals on each regressor
// and its square, plus intercept. Returns LM = n * R^2, chi-squared with df =
// (number of added regressors).
struct WhiteResult {
    double lm_statistic;
    double p_value;
    std::size_t df;
};
WhiteResult white_test(const Matrix& X,
                       const std::vector<double>& residuals,
                       bool add_intercept = true);

// Jarque-Bera test of normality on residuals.
// JB = n/6 * (S^2 + (K-3)^2 / 4), chi-squared with 2 df.
struct JarqueBeraResult {
    double jb_statistic;
    double skewness;
    double kurtosis;       // raw (not excess)
    double p_value;
};
JarqueBeraResult jarque_bera(const std::vector<double>& residuals);

// Variance Inflation Factor for each column of X (excluding any intercept the
// caller already inserted at column 0; pass intercept_at_zero=true to skip
// the first column when computing VIFs). VIF_i = 1 / (1 - R^2_i) where R^2_i
// comes from regressing column i on the rest.
std::vector<double> vif(const Matrix& X, bool intercept_at_zero = true);

// Pretty-print a diagnostic report to the given stream.
void report(std::ostream& os,
            const Matrix& X,
            const std::vector<double>& residuals,
            bool add_intercept = true);

// Regularized upper incomplete gamma Q(a, x) = 1 - P(a, x). Exposed for reuse
// and testing. Uses series + continued-fraction approach.
double gammq(double a, double x);

// Chi-squared survival function P(X > x) for df degrees of freedom.
double chi2_sf(double x, double df);

} // namespace diag
} // namespace econ
