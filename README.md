# cpp-econometrics

A small, dependency-free **econometrics library in C++17**. Implements the
classical regression and time-series toolkit from scratch &mdash; only the C++
standard library, no Eigen, no BLAS, no Boost.

Built as a four-module library with a clean `econ::` namespace:

| Module | Header | What it does |
| --- | --- | --- |
| Linear algebra | `matrix.hpp` | Dense `Matrix`, LU with partial pivoting, inverse, determinant, `solve(A, b)` |
| Regression | `ols.hpp` | OLS with standard errors, t / p-values, F-statistic, R&sup2;, summary table |
| Time series | `timeseries.hpp` | ACF, PACF (Durbin-Levinson), AR(p) fit & forecast, ADF, Ljung-Box |
| Diagnostics | `diagnostics.hpp` | Durbin-Watson, Breusch-Pagan, White, Jarque-Bera, VIF |

Distribution functions (Student-t, F, &chi;&sup2;) are implemented via the
regularized incomplete beta / gamma functions, no external stats library.

## Build

```sh
make           # builds libecon.a and bin/demo
make run       # builds and runs the demo
make clean
```

Requires a C++17 compiler (`g++` or `clang++`). Tested on macOS with Apple
Clang.

## Quick example

```cpp
#include "matrix.hpp"
#include "ols.hpp"
#include <iostream>
#include <vector>

int main() {
    std::vector<double> x1 = { /* ... */ };
    std::vector<double> x2 = { /* ... */ };
    std::vector<double> y  = { /* ... */ };

    econ::Matrix X = econ::Matrix::from_columns({x1, x2});
    econ::OLSResult fit = econ::ols(X, y, /*add_intercept=*/true);
    fit.summary(std::cout);
}
```

## Demo output

`make run` simulates a multiple regression
`y = 2 + 1.5 x1 - 0.7 x2 + e` (n = 200) and an AR(2) process
`y_t = 0.6 y_{t-1} - 0.2 y_{t-2} + e_t` (n = 300), then fits and tests them.

```
Ordinary Least Squares Regression
=================================
Observations (n): 200
Parameters (k):   3 (intercept included)
R-squared:        0.806538
Adj. R-squared:   0.804574
F-statistic:      410.643807  (p = 0.000000)
sigma^2:          1.009257
RSS:              198.823619
TSS:              1027.713851
---------------------------------------------------------------------------
var               coef       std.err           t       P(>|t|)
---------------------------------------------------------------------------
const         2.032630      0.071520   28.420626      0.000000
x0            1.620951      0.061187   26.491872      0.000000
x1           -0.658706      0.062922  -10.468569      0.000000
---------------------------------------------------------------------------

===== Regression Diagnostics =====
Durbin-Watson:    2.309828
Jarque-Bera:      JB=1.100338  skew=-0.158878  kurt=2.823729  p=0.576852
Breusch-Pagan:    LM=1.446429  df=2  p=0.485190
White (no cross): LM=2.187758  df=4  p=0.701271
VIFs:  x0=1.000302  x1=1.000302
==================================

Fit AR(2)  ->  c=0.0354  phi1=0.6443  phi2=-0.3202
ADF t-stat  =  -10.5492     (rejects unit root)
Ljung-Box Q =  11.34, df=10, p=0.33   (residuals look white)
```

Coefficient recovery and the diagnostic battery match the data-generating
process within sampling noise.

## Project layout

```
include/        Public headers
src/            Implementation
examples/       Demo program
Makefile        g++ build
.clangd         IDE include-path config
```

## API summary

### `econ::Matrix`

```cpp
Matrix(rows, cols, fill = 0.0);
static Matrix identity(n);
static Matrix from_columns(cols);
static Matrix from_rows(rows);
Matrix operator+, -, *;          // matrix-matrix and matrix-scalar
Matrix transpose() const;
Matrix inverse() const;          // throws on singular
double determinant() const;
double trace() const;
static std::vector<double> solve(A, b);
std::vector<double> mv(v) const; // matrix x vector
Matrix with_intercept() const;   // prepend a column of ones
```

### `econ::ols`

```cpp
OLSResult ols(const Matrix& X,
              const std::vector<double>& y,
              bool add_intercept = true);

OLSResult ols_simple(const std::vector<double>& x,
                     const std::vector<double>& y);
```

`OLSResult` exposes coefficients, standard errors, t/p-values, residuals,
fitted values, the covariance matrix, R&sup2;, adjusted R&sup2;, F-statistic,
and a `summary(std::ostream&)` printer.

### `econ::ts`

```cpp
std::vector<double> acf (const std::vector<double>& y, std::size_t max_lag);
std::vector<double> pacf(const std::vector<double>& y, std::size_t max_lag);
std::vector<double> diff(const std::vector<double>& y, std::size_t order = 1);
std::vector<double> lag (const std::vector<double>& y, std::size_t k);

ARModel       fit_ar     (const std::vector<double>& y, std::size_t p);
std::vector<double> forecast_ar(const ARModel& m,
                                const std::vector<double>& y,
                                std::size_t h);
ADFResult     adf_test   (const std::vector<double>& y, std::size_t lags = 0);
LjungBoxResult ljung_box (const std::vector<double>& residuals, std::size_t h);
```

### `econ::diag`

```cpp
double durbin_watson(const std::vector<double>& residuals);

BreuschPaganResult breusch_pagan(const Matrix& X,
                                 const std::vector<double>& residuals,
                                 bool add_intercept = true);
WhiteResult        white_test   (const Matrix& X,
                                 const std::vector<double>& residuals,
                                 bool add_intercept = true);
JarqueBeraResult   jarque_bera  (const std::vector<double>& residuals);
std::vector<double> vif         (const Matrix& X, bool intercept_at_zero = true);

void report(std::ostream& os, const Matrix& X,
            const std::vector<double>& residuals,
            bool add_intercept = true);
```

## Status

Educational project. Numerics follow Numerical Recipes-style routines for
the special functions; not tuned for very large `n` or near-singular design
matrices.

## License

MIT
