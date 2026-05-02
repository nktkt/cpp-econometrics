#pragma once

#include "matrix.hpp"

#include <cstddef>
#include <iosfwd>
#include <vector>

namespace econ {

struct OLSResult {
    std::vector<double> coefficients;   // beta hat, length k
    std::vector<double> std_errors;     // length k
    std::vector<double> t_values;       // length k
    std::vector<double> p_values;       // two-sided, length k
    std::vector<double> residuals;      // length n
    std::vector<double> fitted;         // length n
    Matrix cov_matrix;                  // k x k, sigma^2 * (X'X)^-1
    double r_squared = 0.0;
    double adj_r_squared = 0.0;
    double f_statistic = 0.0;           // overall F
    double f_p_value = 0.0;
    double sigma_squared = 0.0;         // RSS / (n - k)
    double rss = 0.0;                   // residual sum of squares
    double tss = 0.0;                   // total sum of squares
    std::size_t n = 0;
    std::size_t k = 0;                  // includes intercept if present
    bool has_intercept = false;

    void summary(std::ostream& os) const;
};

// Fit y = X beta + e. If add_intercept=true, prepend a column of ones to X.
OLSResult ols(const Matrix& X, const std::vector<double>& y, bool add_intercept = true);

// Convenience: simple regression y on x.
OLSResult ols_simple(const std::vector<double>& x, const std::vector<double>& y);

// Statistical helpers (exposed for testing / reuse).
double incomplete_beta(double a, double b, double x);
double student_t_sf_two_sided(double t, double df);   // P(|T| > |t|)
double f_sf(double f, double df1, double df2);        // P(F > f)

} // namespace econ
