#pragma once

#include "matrix.hpp"

#include <cstddef>
#include <vector>

namespace econ::ts {

// Autocorrelation function up to lag `max_lag` (lag 0 = 1.0).
std::vector<double> acf(const std::vector<double>& y, std::size_t max_lag);

// Partial autocorrelation function via Durbin-Levinson recursion.
std::vector<double> pacf(const std::vector<double>& y, std::size_t max_lag);

// First difference: d[t] = y[t] - y[t-1]. Result has length y.size() - order.
std::vector<double> diff(const std::vector<double>& y, std::size_t order = 1);

// Lag operator: returns y shifted by k positions (the first k entries are
// dropped to avoid NaN). Used to build design matrices for AR models.
std::vector<double> lag(const std::vector<double>& y, std::size_t k);

// AR(p) fit via OLS on lagged design matrix. coefficients[0] = intercept,
// coefficients[1..p] = phi_1..phi_p.
struct ARModel {
    std::size_t p = 0;
    std::vector<double> coefficients;   // [c, phi_1, ..., phi_p]
    std::vector<double> residuals;
    double sigma_squared = 0.0;
    double aic = 0.0;
    double bic = 0.0;
};

ARModel fit_ar(const std::vector<double>& y, std::size_t p);

// Forecast h steps ahead from the end of the series using the AR model.
std::vector<double> forecast_ar(const ARModel& m,
                                const std::vector<double>& y,
                                std::size_t h);

// Augmented Dickey-Fuller test (with constant; optional `lags` lagged
// differences). Returns the t-stat for the lagged level term.
struct ADFResult {
    double test_statistic = 0.0;   // t-stat on lagged level
    double estimate = 0.0;         // gamma hat
    double std_error = 0.0;
    std::size_t n_used = 0;
    std::size_t lags = 0;
};

ADFResult adf_test(const std::vector<double>& y, std::size_t lags = 0);

// Ljung-Box Q statistic on residual autocorrelations up to `h` lags.
struct LjungBoxResult {
    double q_statistic = 0.0;
    double p_value = 0.0;
    std::size_t df = 0;
};

LjungBoxResult ljung_box(const std::vector<double>& residuals, std::size_t h);

} // namespace econ::ts
