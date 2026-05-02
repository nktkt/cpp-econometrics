// Econometrics demo: exercises OLS, time-series, and diagnostics modules.
//
// DGPs:
//   1) Multiple regression: y = 2 + 1.5 x1 - 0.7 x2 + eps
//   2) AR(2): y_t = 0.6 y_{t-1} - 0.2 y_{t-2} + eps_t
//
// All "random" numbers come from a seeded std::mt19937, so output is
// reproducible across runs.

#include "matrix.hpp"
#include "ols.hpp"
#include "timeseries.hpp"
#include "diagnostics.hpp"

#include <iostream>
#include <iomanip>
#include <random>
#include <vector>

namespace {

void hr(const std::string& title) {
    std::cout << "\n================================================================\n";
    std::cout << "  " << title << "\n";
    std::cout << "================================================================\n";
}

void demo_ols() {
    hr("1. Multiple regression: y = 2 + 1.5*x1 - 0.7*x2 + eps");

    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 1.0);
    std::uniform_real_distribution<double> ux(-2.0, 2.0);

    const std::size_t n = 200;
    std::vector<double> x1(n), x2(n), y(n);
    for (std::size_t i = 0; i < n; ++i) {
        x1[i] = ux(rng);
        x2[i] = ux(rng);
        y[i]  = 2.0 + 1.5 * x1[i] - 0.7 * x2[i] + noise(rng);
    }

    econ::Matrix X = econ::Matrix::from_columns({x1, x2});
    econ::OLSResult fit = econ::ols(X, y, /*add_intercept=*/true);
    fit.summary(std::cout);

    hr("1b. Residual diagnostics for the regression above");
    econ::diag::report(std::cout, X, fit.residuals, /*add_intercept=*/true);
}

void demo_timeseries() {
    hr("2. Time series: simulate AR(2) with phi1=0.6, phi2=-0.2");

    std::mt19937 rng(7);
    std::normal_distribution<double> eps(0.0, 1.0);

    const std::size_t n = 300;
    std::vector<double> y(n, 0.0);
    for (std::size_t t = 2; t < n; ++t) {
        y[t] = 0.6 * y[t - 1] - 0.2 * y[t - 2] + eps(rng);
    }

    std::cout << std::fixed << std::setprecision(4);

    auto rho = econ::ts::acf(y, 8);
    std::cout << "ACF (lags 0..8):\n  ";
    for (double r : rho) std::cout << std::setw(8) << r << " ";
    std::cout << "\n";

    auto pacf = econ::ts::pacf(y, 8);
    std::cout << "PACF (lags 0..8):\n  ";
    for (double r : pacf) std::cout << std::setw(8) << r << " ";
    std::cout << "\n";

    hr("2b. Fit AR(2)");
    econ::ts::ARModel ar = econ::ts::fit_ar(y, 2);
    std::cout << "Coefficients: c=" << ar.coefficients[0]
              << "  phi1=" << ar.coefficients[1]
              << "  phi2=" << ar.coefficients[2] << "\n";
    std::cout << "sigma^2=" << ar.sigma_squared
              << "  AIC=" << ar.aic
              << "  BIC=" << ar.bic << "\n";

    hr("2c. Forecast 5 steps ahead");
    auto fc = econ::ts::forecast_ar(ar, y, 5);
    for (std::size_t h = 0; h < fc.size(); ++h) {
        std::cout << "  h=" << (h + 1) << ": " << fc[h] << "\n";
    }

    hr("2d. ADF test (lags=2)");
    auto adf = econ::ts::adf_test(y, 2);
    std::cout << "  t-stat = " << adf.test_statistic
              << "   gamma_hat = " << adf.estimate
              << "   se = " << adf.std_error
              << "   n_used = " << adf.n_used << "\n";
    std::cout << "  (MacKinnon 5% critical for 'with constant' is ~ -2.87;"
                 " more negative => reject unit root)\n";

    hr("2e. Ljung-Box on AR(2) residuals (h=10)");
    auto lb = econ::ts::ljung_box(ar.residuals, 10);
    std::cout << "  Q = " << lb.q_statistic
              << "   df = " << lb.df
              << "   p = " << lb.p_value << "\n";
}

void demo_simple_regression() {
    hr("3. Simple regression: y = 3 + 2 x + eps");
    std::mt19937 rng(123);
    std::normal_distribution<double> eps(0.0, 0.5);

    std::vector<double> x, y;
    for (int i = 0; i < 100; ++i) {
        double xi = i * 0.1;
        x.push_back(xi);
        y.push_back(3.0 + 2.0 * xi + eps(rng));
    }
    econ::OLSResult fit = econ::ols_simple(x, y);
    fit.summary(std::cout);
}

} // namespace

int main() {
    std::cout << "Econometrics library demo\n"
              << "C++17, single-translation-unit per module, no third-party deps.\n";

    demo_simple_regression();
    demo_ols();
    demo_timeseries();

    std::cout << "\nDone.\n";
    return 0;
}
