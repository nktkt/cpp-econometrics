#include "ols.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace econ {

namespace {

// Numerical Recipes-style continued fraction for the incomplete beta function.
// Returns the continued fraction evaluated by the modified Lentz method.
double betacf(double a, double b, double x) {
    constexpr int kMaxIt = 200;
    constexpr double kEps = 3.0e-12;
    constexpr double kFpMin = 1.0e-300;

    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;
    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::fabs(d) < kFpMin) d = kFpMin;
    d = 1.0 / d;
    double h = d;

    for (int m = 1; m <= kMaxIt; ++m) {
        const int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::fabs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::fabs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::fabs(del - 1.0) < kEps) {
            return h;
        }
    }
    // Did not converge; return best estimate rather than throwing.
    return h;
}

} // namespace

double incomplete_beta(double a, double b, double x) {
    if (x < 0.0 || x > 1.0) {
        throw std::invalid_argument("incomplete_beta: x must be in [0, 1]");
    }
    if (a <= 0.0 || b <= 0.0) {
        throw std::invalid_argument("incomplete_beta: a, b must be positive");
    }
    if (x == 0.0) return 0.0;
    if (x == 1.0) return 1.0;

    const double bt = std::exp(
        std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b)
        + a * std::log(x) + b * std::log(1.0 - x));

    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

double student_t_sf_two_sided(double t, double df) {
    if (df <= 0.0) {
        throw std::invalid_argument("student_t_sf_two_sided: df must be positive");
    }
    if (!std::isfinite(t)) {
        return 0.0;
    }
    const double x = df / (df + t * t);
    return incomplete_beta(df / 2.0, 0.5, x);
}

double f_sf(double f, double df1, double df2) {
    if (df1 <= 0.0 || df2 <= 0.0) {
        throw std::invalid_argument("f_sf: degrees of freedom must be positive");
    }
    if (!std::isfinite(f) || f <= 0.0) {
        return 1.0;
    }
    const double x = df2 / (df2 + df1 * f);
    return incomplete_beta(df2 / 2.0, df1 / 2.0, x);
}

OLSResult ols(const Matrix& X_in, const std::vector<double>& y, bool add_intercept) {
    if (X_in.rows() != y.size()) {
        throw std::invalid_argument("ols: X.rows() must equal y.size()");
    }
    if (X_in.rows() == 0 || X_in.cols() == 0) {
        throw std::invalid_argument("ols: empty design matrix");
    }

    const Matrix X = add_intercept ? X_in.with_intercept() : X_in;
    const std::size_t n = X.rows();
    const std::size_t k = X.cols();

    if (n <= k) {
        throw std::invalid_argument("ols: need n > k (more observations than parameters)");
    }

    // Normal equations: (X'X) beta = X'y
    const Matrix Xt = X.transpose();
    const Matrix XtX = Xt * X;
    const std::vector<double> Xty = Xt.mv(y);

    const std::vector<double> beta = Matrix::solve(XtX, Xty);

    // Fitted values and residuals.
    std::vector<double> fitted = X.mv(beta);
    std::vector<double> resid(n);
    for (std::size_t i = 0; i < n; ++i) {
        resid[i] = y[i] - fitted[i];
    }

    // RSS, TSS.
    double rss = 0.0;
    for (double r : resid) rss += r * r;

    const double y_mean = vec::mean(y);
    double tss = 0.0;
    for (double v : y) {
        const double d = v - y_mean;
        tss += d * d;
    }

    const double df_resid = static_cast<double>(n - k);
    const double sigma2 = rss / df_resid;

    // Covariance matrix: sigma^2 * (X'X)^-1
    const Matrix XtX_inv = XtX.inverse();
    Matrix cov(k, k, 0.0);
    for (std::size_t i = 0; i < k; ++i) {
        for (std::size_t j = 0; j < k; ++j) {
            cov(i, j) = sigma2 * XtX_inv(i, j);
        }
    }

    std::vector<double> se(k);
    std::vector<double> tvals(k);
    std::vector<double> pvals(k);
    for (std::size_t i = 0; i < k; ++i) {
        const double v = cov(i, i);
        se[i] = v > 0.0 ? std::sqrt(v) : 0.0;
        if (se[i] > 0.0) {
            tvals[i] = beta[i] / se[i];
            pvals[i] = student_t_sf_two_sided(tvals[i], df_resid);
        } else {
            tvals[i] = std::numeric_limits<double>::quiet_NaN();
            pvals[i] = std::numeric_limits<double>::quiet_NaN();
        }
    }

    // R^2 and adjusted R^2.
    double r2 = 0.0;
    if (tss > 0.0) {
        r2 = 1.0 - rss / tss;
    }
    double adj_r2 = std::numeric_limits<double>::quiet_NaN();
    if (n > k) {
        adj_r2 = 1.0 - (1.0 - r2) * static_cast<double>(n - 1) / df_resid;
    }

    // F statistic. Number of restricted parameters = k - 1 if intercept, else k.
    const std::size_t k_no_int = add_intercept ? (k - 1) : k;
    double f_stat = std::numeric_limits<double>::quiet_NaN();
    double f_p = std::numeric_limits<double>::quiet_NaN();
    if (k_no_int > 0 && tss > 0.0 && rss > 0.0) {
        const double df1 = static_cast<double>(k_no_int);
        const double df2 = df_resid;
        f_stat = ((tss - rss) / df1) / (rss / df2);
        f_p = f_sf(f_stat, df1, df2);
    } else if (k_no_int > 0 && rss == 0.0) {
        f_stat = std::numeric_limits<double>::infinity();
        f_p = 0.0;
    }

    OLSResult result;
    result.coefficients = beta;
    result.std_errors = std::move(se);
    result.t_values = std::move(tvals);
    result.p_values = std::move(pvals);
    result.residuals = std::move(resid);
    result.fitted = std::move(fitted);
    result.cov_matrix = std::move(cov);
    result.r_squared = r2;
    result.adj_r_squared = adj_r2;
    result.f_statistic = f_stat;
    result.f_p_value = f_p;
    result.sigma_squared = sigma2;
    result.rss = rss;
    result.tss = tss;
    result.n = n;
    result.k = k;
    result.has_intercept = add_intercept;
    return result;
}

OLSResult ols_simple(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() != y.size()) {
        throw std::invalid_argument("ols_simple: x and y must have same length");
    }
    Matrix X(x.size(), 1, 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
        X(i, 0) = x[i];
    }
    return ols(X, y, /*add_intercept=*/true);
}

void OLSResult::summary(std::ostream& os) const {
    const auto save_flags = os.flags();
    const auto save_prec = os.precision();

    os << "Ordinary Least Squares Regression\n";
    os << "=================================\n";
    os << "Observations (n): " << n << "\n";
    os << "Parameters (k):   " << k;
    if (has_intercept) os << " (intercept included)";
    os << "\n";
    os << std::fixed << std::setprecision(6);
    os << "R-squared:        " << r_squared << "\n";
    os << "Adj. R-squared:   " << adj_r_squared << "\n";
    os << "F-statistic:      " << f_statistic
       << "  (p = " << f_p_value << ")\n";
    os << "sigma^2:          " << sigma_squared << "\n";
    os << "RSS:              " << rss << "\n";
    os << "TSS:              " << tss << "\n";
    os << "---------------------------------------------------------------------------\n";
    os << std::setw(8)  << std::left  << "var"
       << std::setw(14) << std::right << "coef"
       << std::setw(14) << "std.err"
       << std::setw(12) << "t"
       << std::setw(14) << "P(>|t|)"
       << "\n";
    os << "---------------------------------------------------------------------------\n";

    for (std::size_t i = 0; i < k; ++i) {
        std::string name;
        if (has_intercept && i == 0) {
            name = "const";
        } else {
            const std::size_t idx = has_intercept ? (i - 1) : i;
            name = "x" + std::to_string(idx);
        }
        os << std::setw(8)  << std::left  << name
           << std::setw(14) << std::right << std::fixed << std::setprecision(6)
           << coefficients[i]
           << std::setw(14) << std_errors[i]
           << std::setw(12) << t_values[i]
           << std::setw(14) << p_values[i]
           << "\n";
    }
    os << "---------------------------------------------------------------------------\n";

    os.flags(save_flags);
    os.precision(save_prec);
}

} // namespace econ
