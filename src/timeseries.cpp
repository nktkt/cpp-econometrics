#include "timeseries.hpp"

#include "matrix.hpp"
#include "ols.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace econ::ts {

namespace {

// ---------------------------------------------------------------------------
// Regularized incomplete gamma function helpers (Numerical Recipes style).
// P(a, x) is the regularized lower incomplete gamma. Q(a, x) = 1 - P(a, x).
// ---------------------------------------------------------------------------

// Series representation, good for x < a + 1.
double gamma_series(double a, double x) {
    constexpr int max_iter = 200;
    constexpr double eps = 3.0e-16;

    if (x <= 0.0) {
        return 0.0;
    }
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= max_iter; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::fabs(del) < std::fabs(sum) * eps) {
            break;
        }
    }
    // P(a, x) = sum * exp(-x + a*ln(x) - lgamma(a))
    return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

// Continued-fraction representation, good for x >= a + 1.
double gamma_cf(double a, double x) {
    constexpr int max_iter = 200;
    constexpr double eps = 3.0e-16;
    constexpr double fpmin = 1.0e-300;

    double b = x + 1.0 - a;
    double c = 1.0 / fpmin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= max_iter; ++i) {
        double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < fpmin) d = fpmin;
        c = b + an / c;
        if (std::fabs(c) < fpmin) c = fpmin;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < eps) break;
    }
    // Q(a, x) = h * exp(-x + a*ln(x) - lgamma(a))
    return h * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

// Q(a, x) = upper regularized incomplete gamma.
double regularized_gamma_q(double a, double x) {
    if (x < 0.0 || a <= 0.0) {
        throw std::invalid_argument("regularized_gamma_q: invalid arguments");
    }
    if (x == 0.0) return 1.0;
    if (x < a + 1.0) {
        return 1.0 - gamma_series(a, x);
    }
    return gamma_cf(a, x);
}

// Chi-squared survival function: P(X > x) for X ~ chi2(df).
// chi2_sf(x, df) = Q(df/2, x/2).
double chi2_sf(double x, double df) {
    if (x <= 0.0) return 1.0;
    if (df <= 0.0) {
        throw std::invalid_argument("chi2_sf: degrees of freedom must be positive");
    }
    return regularized_gamma_q(df / 2.0, x / 2.0);
}

double sample_mean(const std::vector<double>& y) {
    double s = 0.0;
    for (double v : y) s += v;
    return s / static_cast<double>(y.size());
}

} // namespace

// ---------------------------------------------------------------------------
// ACF
// ---------------------------------------------------------------------------
std::vector<double> acf(const std::vector<double>& y, std::size_t max_lag) {
    const std::size_t n = y.size();
    if (n < 2) {
        throw std::invalid_argument("acf: series must contain at least 2 observations");
    }
    if (max_lag >= n) {
        throw std::invalid_argument("acf: max_lag must be smaller than series length");
    }

    const double ybar = sample_mean(y);

    // gamma(0) = (1/n) * sum (y_t - ybar)^2
    double gamma0 = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        const double d = y[t] - ybar;
        gamma0 += d * d;
    }
    gamma0 /= static_cast<double>(n);

    std::vector<double> rho(max_lag + 1, 0.0);
    rho[0] = 1.0;

    if (gamma0 <= 0.0) {
        // Constant series: autocorrelations are undefined; return zeros (with rho[0]=1).
        return rho;
    }

    for (std::size_t k = 1; k <= max_lag; ++k) {
        double gk = 0.0;
        for (std::size_t t = k; t < n; ++t) {
            gk += (y[t] - ybar) * (y[t - k] - ybar);
        }
        gk /= static_cast<double>(n);
        rho[k] = gk / gamma0;
    }
    return rho;
}

// ---------------------------------------------------------------------------
// PACF (Durbin-Levinson)
// ---------------------------------------------------------------------------
std::vector<double> pacf(const std::vector<double>& y, std::size_t max_lag) {
    if (max_lag == 0) {
        return std::vector<double>{1.0};
    }
    std::vector<double> rho = acf(y, max_lag);

    // Durbin-Levinson: at step k, phi_kk is the new PACF value, and the full
    // AR(k) coefficient vector is updated from the previous step.
    std::vector<double> result(max_lag + 1, 0.0);
    result[0] = 1.0;

    std::vector<double> phi(max_lag + 1, 0.0);       // current step
    std::vector<double> phi_prev(max_lag + 1, 0.0);  // previous step
    double v = 1.0;  // forward prediction error variance ratio

    for (std::size_t k = 1; k <= max_lag; ++k) {
        double num = rho[k];
        for (std::size_t j = 1; j < k; ++j) {
            num -= phi_prev[j] * rho[k - j];
        }
        const double phi_kk = (v > 0.0) ? num / v : 0.0;
        phi[k] = phi_kk;
        for (std::size_t j = 1; j < k; ++j) {
            phi[j] = phi_prev[j] - phi_kk * phi_prev[k - j];
        }
        v *= (1.0 - phi_kk * phi_kk);
        phi_prev = phi;
        result[k] = phi_kk;
    }
    return result;
}

// ---------------------------------------------------------------------------
// diff
// ---------------------------------------------------------------------------
std::vector<double> diff(const std::vector<double>& y, std::size_t order) {
    if (order == 0) return y;
    if (y.size() <= order) {
        throw std::invalid_argument("diff: series too short for requested order");
    }
    std::vector<double> cur = y;
    for (std::size_t o = 0; o < order; ++o) {
        std::vector<double> next(cur.size() - 1);
        for (std::size_t i = 1; i < cur.size(); ++i) {
            next[i - 1] = cur[i] - cur[i - 1];
        }
        cur = std::move(next);
    }
    return cur;
}

// ---------------------------------------------------------------------------
// lag
// ---------------------------------------------------------------------------
std::vector<double> lag(const std::vector<double>& y, std::size_t k) {
    if (k == 0) return y;
    if (y.size() <= k) {
        throw std::invalid_argument("lag: series too short for requested lag");
    }
    // Drop the first k entries to keep alignment well-defined.
    return std::vector<double>(y.begin(), y.begin() + (y.size() - k));
}

// ---------------------------------------------------------------------------
// AR(p) fit
// ---------------------------------------------------------------------------
ARModel fit_ar(const std::vector<double>& y, std::size_t p) {
    const std::size_t n = y.size();
    if (p == 0) {
        throw std::invalid_argument("fit_ar: p must be >= 1");
    }
    if (n <= p + 1) {
        throw std::invalid_argument("fit_ar: series too short for the requested order");
    }

    const std::size_t n_obs = n - p;       // number of regression rows
    const std::size_t k = p + 1;           // intercept + p lags

    Matrix X(n_obs, k, 0.0);
    std::vector<double> y_target(n_obs, 0.0);

    for (std::size_t i = 0; i < n_obs; ++i) {
        const std::size_t t = i + p;       // index into y for row i
        y_target[i] = y[t];
        X(i, 0) = 1.0;                     // explicit intercept
        for (std::size_t j = 1; j <= p; ++j) {
            X(i, j) = y[t - j];            // y_{t-j}
        }
    }

    OLSResult res = ols(X, y_target, /*add_intercept=*/false);

    ARModel m;
    m.p = p;
    m.coefficients = res.coefficients;     // [c, phi_1, ..., phi_p]
    m.residuals = res.residuals;

    // sigma^2 = RSS / n_obs (MLE-style for AIC/BIC).
    double rss = 0.0;
    for (double r : m.residuals) rss += r * r;
    const double n_obs_d = static_cast<double>(n_obs);
    m.sigma_squared = (n_obs > 0) ? rss / n_obs_d : 0.0;

    const double k_d = static_cast<double>(k);
    if (m.sigma_squared > 0.0 && n_obs > 0) {
        const double log_sig2 = std::log(m.sigma_squared);
        m.aic = n_obs_d * log_sig2 + 2.0 * k_d;
        m.bic = n_obs_d * log_sig2 + std::log(n_obs_d) * k_d;
    } else {
        m.aic = -std::numeric_limits<double>::infinity();
        m.bic = -std::numeric_limits<double>::infinity();
    }

    return m;
}

// ---------------------------------------------------------------------------
// AR forecast
// ---------------------------------------------------------------------------
std::vector<double> forecast_ar(const ARModel& m,
                                const std::vector<double>& y,
                                std::size_t h) {
    const std::size_t p = m.p;
    if (p == 0 || m.coefficients.size() != p + 1) {
        throw std::invalid_argument("forecast_ar: invalid AR model");
    }
    if (y.size() < p) {
        throw std::invalid_argument("forecast_ar: series too short for AR(p)");
    }
    if (h == 0) return {};

    const double c = m.coefficients[0];

    // Maintain a rolling window of the last p values, most-recent last.
    std::vector<double> window(y.end() - static_cast<std::ptrdiff_t>(p), y.end());

    std::vector<double> out;
    out.reserve(h);
    for (std::size_t step = 0; step < h; ++step) {
        double yhat = c;
        // phi_j multiplies y_{t-j}; window.back() is y_{t-1}, etc.
        for (std::size_t j = 1; j <= p; ++j) {
            yhat += m.coefficients[j] * window[p - j];
        }
        out.push_back(yhat);
        // Slide window: drop oldest, append yhat.
        for (std::size_t i = 0; i + 1 < p; ++i) {
            window[i] = window[i + 1];
        }
        window[p - 1] = yhat;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Augmented Dickey-Fuller test (with constant).
// Regression: Δy_t = alpha + gamma * y_{t-1} + sum_{i=1..lags} delta_i Δy_{t-i} + e_t
// for t = lags + 1 .. n - 1 (i.e. we need y[t-1] and Δy_{t-i}).
// ---------------------------------------------------------------------------
ADFResult adf_test(const std::vector<double>& y, std::size_t lags) {
    const std::size_t n = y.size();
    // We need at least: y_{t-1}, Δy_t, and `lags` previous Δy values.
    // Δ has length n-1; the regression uses indices t = lags .. n-2 of Δ.
    // Equivalently we need n >= lags + 3 to leave any rows + a degree of freedom.
    if (n < lags + 3) {
        throw std::invalid_argument("adf_test: series too short for the requested number of lags");
    }

    // Build differenced series d[i] = y[i+1] - y[i], length n - 1.
    const std::size_t m = n - 1;
    std::vector<double> d(m, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
        d[i] = y[i + 1] - y[i];
    }

    // Rows: i = lags .. m - 1, count = m - lags.
    const std::size_t n_obs = m - lags;
    const std::size_t k = 2 + lags;  // intercept, y_{t-1}, lagged diffs

    if (n_obs <= k) {
        throw std::invalid_argument("adf_test: not enough observations after lag truncation");
    }

    Matrix X(n_obs, k, 0.0);
    std::vector<double> target(n_obs, 0.0);

    for (std::size_t row = 0; row < n_obs; ++row) {
        const std::size_t i = row + lags;          // index into d
        // d[i] corresponds to Δy_t with t = i + 1 in y-indexing.
        target[row] = d[i];
        X(row, 0) = 1.0;                            // intercept
        X(row, 1) = y[i];                           // y_{t-1} (since Δy_t uses y[i+1]-y[i])
        for (std::size_t j = 1; j <= lags; ++j) {
            X(row, 1 + j) = d[i - j];               // Δy_{t-j}
        }
    }

    OLSResult res = ols(X, target, /*add_intercept=*/false);

    ADFResult out;
    out.estimate = res.coefficients[1];
    out.std_error = res.std_errors[1];
    out.test_statistic = res.t_values[1];
    out.n_used = n_obs;
    out.lags = lags;
    return out;
}

// ---------------------------------------------------------------------------
// Ljung-Box Q
// ---------------------------------------------------------------------------
LjungBoxResult ljung_box(const std::vector<double>& residuals, std::size_t h) {
    const std::size_t n = residuals.size();
    if (h == 0) {
        throw std::invalid_argument("ljung_box: h must be >= 1");
    }
    if (n <= h + 1) {
        throw std::invalid_argument("ljung_box: residual series too short for the requested h");
    }

    std::vector<double> rho = acf(residuals, h);

    const double n_d = static_cast<double>(n);
    double q = 0.0;
    for (std::size_t k = 1; k <= h; ++k) {
        const double denom = n_d - static_cast<double>(k);
        if (denom <= 0.0) break;
        q += (rho[k] * rho[k]) / denom;
    }
    q *= n_d * (n_d + 2.0);

    LjungBoxResult out;
    out.q_statistic = q;
    out.df = h;
    out.p_value = chi2_sf(q, static_cast<double>(h));
    return out;
}

} // namespace econ::ts
