#include "diagnostics.hpp"

#include "matrix.hpp"
#include "ols.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace econ {
namespace diag {

namespace {

// ---------------------------------------------------------------------------
// Numerical Recipes-style regularized incomplete gamma.
// ---------------------------------------------------------------------------

constexpr int kGammaMaxIter = 200;
constexpr double kGammaEps = 3.0e-12;
constexpr double kGammaFpMin = 1.0e-300;

// Series representation for P(a, x); valid for x < a + 1.
double gser(double a, double x) {
    if (x <= 0.0) {
        if (x < 0.0) {
            throw std::invalid_argument("gser: x must be non-negative");
        }
        return 0.0;
    }
    double ap = a;
    double sum = 1.0 / a;
    double del = sum;
    for (int n = 1; n <= kGammaMaxIter; ++n) {
        ap += 1.0;
        del *= x / ap;
        sum += del;
        if (std::fabs(del) < std::fabs(sum) * kGammaEps) {
            return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
        }
    }
    // Fall through; return best estimate.
    return sum * std::exp(-x + a * std::log(x) - std::lgamma(a));
}

// Continued fraction for Q(a, x); valid for x >= a + 1.
double gcf(double a, double x) {
    double b = x + 1.0 - a;
    double c = 1.0 / kGammaFpMin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= kGammaMaxIter; ++i) {
        double an = -static_cast<double>(i) * (static_cast<double>(i) - a);
        b += 2.0;
        d = an * d + b;
        if (std::fabs(d) < kGammaFpMin) d = kGammaFpMin;
        c = b + an / c;
        if (std::fabs(c) < kGammaFpMin) c = kGammaFpMin;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) <= kGammaEps) break;
    }
    return std::exp(-x + a * std::log(x) - std::lgamma(a)) * h;
}

// ---------------------------------------------------------------------------
// Matrix helpers
// ---------------------------------------------------------------------------

// Build a matrix from a list of column vectors (all same length).
Matrix make_from_cols(const std::vector<std::vector<double>>& cols) {
    return Matrix::from_columns(cols);
}

// R-squared from auxiliary regression: 1 - RSS/TSS using y mean.
double r_squared_of(const OLSResult& fit, const std::vector<double>& y) {
    const double ybar = econ::vec::mean(y);
    double tss = 0.0;
    for (double v : y) {
        double d = v - ybar;
        tss += d * d;
    }
    if (tss <= 0.0) return 0.0;
    return 1.0 - fit.rss / tss;
}

} // namespace

// ---------------------------------------------------------------------------
// Public: incomplete gamma / chi-squared
// ---------------------------------------------------------------------------

double gammq(double a, double x) {
    if (x < 0.0 || a <= 0.0) {
        throw std::invalid_argument("gammq: invalid arguments");
    }
    if (x == 0.0) return 1.0;
    if (x < a + 1.0) {
        return 1.0 - gser(a, x);
    }
    return gcf(a, x);
}

double chi2_sf(double x, double df) {
    if (df <= 0.0) {
        throw std::invalid_argument("chi2_sf: df must be positive");
    }
    if (x <= 0.0) return 1.0;
    return gammq(df / 2.0, x / 2.0);
}

// ---------------------------------------------------------------------------
// Durbin-Watson
// ---------------------------------------------------------------------------

double durbin_watson(const std::vector<double>& residuals) {
    if (residuals.size() < 2) {
        throw std::invalid_argument("durbin_watson: need at least 2 residuals");
    }
    double num = 0.0;
    double den = 0.0;
    for (std::size_t t = 1; t < residuals.size(); ++t) {
        double diff = residuals[t] - residuals[t - 1];
        num += diff * diff;
    }
    for (double r : residuals) {
        den += r * r;
    }
    if (den == 0.0) {
        throw std::invalid_argument("durbin_watson: residuals are all zero");
    }
    return num / den;
}

// ---------------------------------------------------------------------------
// Breusch-Pagan
// ---------------------------------------------------------------------------

BreuschPaganResult breusch_pagan(const Matrix& X,
                                 const std::vector<double>& residuals,
                                 bool add_intercept) {
    const std::size_t n = X.rows();
    if (residuals.size() != n) {
        throw std::invalid_argument(
            "breusch_pagan: residuals length must match X rows");
    }
    if (n < 2 || X.cols() == 0) {
        throw std::invalid_argument("breusch_pagan: insufficient observations");
    }

    std::vector<double> u2(n);
    for (std::size_t i = 0; i < n; ++i) {
        u2[i] = residuals[i] * residuals[i];
    }

    // Auxiliary regression: u^2 = Z gamma + v
    OLSResult aux = econ::ols(X, u2, add_intercept);
    double r2 = r_squared_of(aux, u2);
    if (r2 < 0.0) r2 = 0.0;
    if (r2 > 1.0) r2 = 1.0;

    BreuschPaganResult out;
    out.lm_statistic = static_cast<double>(n) * r2;
    // df = (k - 1) where k includes intercept in the auxiliary regression.
    if (aux.k == 0) {
        throw std::runtime_error("breusch_pagan: auxiliary regression has no regressors");
    }
    out.df = aux.k - 1;
    if (out.df == 0) {
        out.p_value = 1.0;
    } else {
        out.p_value = chi2_sf(out.lm_statistic, static_cast<double>(out.df));
    }
    return out;
}

// ---------------------------------------------------------------------------
// White test (no cross terms)
// ---------------------------------------------------------------------------

WhiteResult white_test(const Matrix& X,
                       const std::vector<double>& residuals,
                       bool add_intercept) {
    const std::size_t n = X.rows();
    if (residuals.size() != n) {
        throw std::invalid_argument(
            "white_test: residuals length must match X rows");
    }
    if (n < 2 || X.cols() == 0) {
        throw std::invalid_argument("white_test: insufficient observations");
    }

    // Determine which columns of X to include (skip a column of all-ones if
    // add_intercept=false but the user already inserted one) — but the
    // simplest faithful semantics: regressors come straight from X, and
    // squares are added for every X column. Constant columns produce zero
    // squared deviations beyond the intercept and may yield collinearity;
    // detect and skip those squares.
    const std::size_t kx = X.cols();

    auto is_constant_col = [&](std::size_t j) {
        double v0 = X(0, j);
        for (std::size_t i = 1; i < n; ++i) {
            if (X(i, j) != v0) return false;
        }
        return true;
    };

    std::vector<std::vector<double>> cols;
    cols.reserve(2 * kx);
    // Original regressors
    for (std::size_t j = 0; j < kx; ++j) {
        cols.push_back(X.col(j));
    }
    // Squares of non-constant regressors
    for (std::size_t j = 0; j < kx; ++j) {
        if (is_constant_col(j)) continue;
        std::vector<double> sq(n);
        for (std::size_t i = 0; i < n; ++i) {
            double v = X(i, j);
            sq[i] = v * v;
        }
        cols.push_back(std::move(sq));
    }

    Matrix Z = make_from_cols(cols);

    std::vector<double> u2(n);
    for (std::size_t i = 0; i < n; ++i) {
        u2[i] = residuals[i] * residuals[i];
    }

    OLSResult aux = econ::ols(Z, u2, add_intercept);
    double r2 = r_squared_of(aux, u2);
    if (r2 < 0.0) r2 = 0.0;
    if (r2 > 1.0) r2 = 1.0;

    WhiteResult out;
    out.lm_statistic = static_cast<double>(n) * r2;
    if (aux.k == 0) {
        throw std::runtime_error("white_test: auxiliary regression has no regressors");
    }
    out.df = aux.k - 1; // exclude intercept
    if (out.df == 0) {
        out.p_value = 1.0;
    } else {
        out.p_value = chi2_sf(out.lm_statistic, static_cast<double>(out.df));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Jarque-Bera
// ---------------------------------------------------------------------------

JarqueBeraResult jarque_bera(const std::vector<double>& residuals) {
    const std::size_t n = residuals.size();
    if (n < 4) {
        throw std::invalid_argument("jarque_bera: need at least 4 residuals");
    }
    double mean = 0.0;
    for (double r : residuals) mean += r;
    mean /= static_cast<double>(n);

    double m2 = 0.0, m3 = 0.0, m4 = 0.0;
    for (double r : residuals) {
        double d = r - mean;
        double d2 = d * d;
        m2 += d2;
        m3 += d2 * d;
        m4 += d2 * d2;
    }
    m2 /= static_cast<double>(n);
    m3 /= static_cast<double>(n);
    m4 /= static_cast<double>(n);

    if (m2 <= 0.0) {
        throw std::invalid_argument("jarque_bera: zero variance in residuals");
    }
    const double s = m3 / std::pow(m2, 1.5);
    const double k = m4 / (m2 * m2);

    JarqueBeraResult out;
    out.skewness = s;
    out.kurtosis = k;
    out.jb_statistic = static_cast<double>(n) / 6.0 *
                       (s * s + (k - 3.0) * (k - 3.0) / 4.0);
    out.p_value = chi2_sf(out.jb_statistic, 2.0);
    return out;
}

// ---------------------------------------------------------------------------
// VIF
// ---------------------------------------------------------------------------

std::vector<double> vif(const Matrix& X, bool intercept_at_zero) {
    const std::size_t n = X.rows();
    const std::size_t k = X.cols();
    if (k == 0) {
        throw std::invalid_argument("vif: empty design matrix");
    }
    if (intercept_at_zero && k < 2) {
        // Only an intercept column; nothing to report.
        return {};
    }
    if (n < 2) {
        throw std::invalid_argument("vif: need at least 2 observations");
    }

    const std::size_t start = intercept_at_zero ? 1 : 0;
    std::vector<double> out;
    out.reserve(k - start);

    for (std::size_t j = start; j < k; ++j) {
        // Build design matrix from all other non-intercept columns.
        std::vector<std::vector<double>> other_cols;
        other_cols.reserve(k - 1);
        for (std::size_t c = 0; c < k; ++c) {
            if (c == j) continue;
            if (intercept_at_zero && c == 0) continue; // skip explicit intercept; we'll add one
            other_cols.push_back(X.col(c));
        }

        std::vector<double> y = X.col(j);

        if (other_cols.empty()) {
            // No other regressors to project on -> R^2 = 0 -> VIF = 1.
            out.push_back(1.0);
            continue;
        }

        Matrix Z = make_from_cols(other_cols);
        // Always add an intercept for the auxiliary regression (regardless of
        // whether the original X had one).
        OLSResult aux = econ::ols(Z, y, true);
        double r2 = r_squared_of(aux, y);
        if (r2 < 0.0) r2 = 0.0;
        if (r2 > 1.0) r2 = 1.0;
        if (r2 > 1.0 - 1e-12) {
            out.push_back(std::numeric_limits<double>::infinity());
        } else {
            out.push_back(1.0 / (1.0 - r2));
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

void report(std::ostream& os,
            const Matrix& X,
            const std::vector<double>& residuals,
            bool add_intercept) {
    auto old_flags = os.flags();
    auto old_prec = os.precision();

    os << std::fixed << std::setprecision(6);
    os << "===== Regression Diagnostics =====\n";

    // Durbin-Watson
    try {
        double dw = durbin_watson(residuals);
        os << "Durbin-Watson:    " << dw << "\n";
    } catch (const std::exception& e) {
        os << "Durbin-Watson:    [error: " << e.what() << "]\n";
    }

    // Jarque-Bera
    try {
        JarqueBeraResult jb = jarque_bera(residuals);
        os << "Jarque-Bera:      JB=" << jb.jb_statistic
           << "  skew=" << jb.skewness
           << "  kurt=" << jb.kurtosis
           << "  p=" << jb.p_value << "\n";
    } catch (const std::exception& e) {
        os << "Jarque-Bera:      [error: " << e.what() << "]\n";
    }

    // Breusch-Pagan
    try {
        BreuschPaganResult bp = breusch_pagan(X, residuals, add_intercept);
        os << "Breusch-Pagan:    LM=" << bp.lm_statistic
           << "  df=" << bp.df
           << "  p=" << bp.p_value << "\n";
    } catch (const std::exception& e) {
        os << "Breusch-Pagan:    [error: " << e.what() << "]\n";
    }

    // White
    try {
        WhiteResult w = white_test(X, residuals, add_intercept);
        os << "White (no cross): LM=" << w.lm_statistic
           << "  df=" << w.df
           << "  p=" << w.p_value << "\n";
    } catch (const std::exception& e) {
        os << "White (no cross): [error: " << e.what() << "]\n";
    }

    // VIFs — operate on the design matrix as the caller passed it. If the
    // caller asked OLS to add an intercept, the original X has no intercept
    // column, so don't try to skip one.
    try {
        std::vector<double> vifs = vif(X, /*intercept_at_zero=*/!add_intercept);
        os << "VIFs:";
        if (vifs.empty()) {
            os << " (none)";
        } else {
            for (std::size_t i = 0; i < vifs.size(); ++i) {
                os << "  x" << i << "=" << vifs[i];
            }
        }
        os << "\n";
    } catch (const std::exception& e) {
        os << "VIFs:             [error: " << e.what() << "]\n";
    }

    os << "==================================\n";

    os.flags(old_flags);
    os.precision(old_prec);
}

} // namespace diag
} // namespace econ
