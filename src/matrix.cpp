#include "matrix.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace econ {

// ---------------------------------------------------------------------------
// Constructors
// ---------------------------------------------------------------------------

Matrix::Matrix() : rows_(0), cols_(0), data_() {}

Matrix::Matrix(std::size_t rows, std::size_t cols, double fill)
    : rows_(rows), cols_(cols), data_(rows * cols, fill) {}

Matrix::Matrix(std::size_t rows, std::size_t cols,
               std::initializer_list<double> data)
    : rows_(rows), cols_(cols), data_(rows * cols, 0.0) {
    if (data.size() != rows * cols) {
        throw std::invalid_argument(
            "Matrix initializer_list size does not match rows*cols");
    }
    std::size_t k = 0;
    for (double v : data) {
        data_[k++] = v;
    }
}

// ---------------------------------------------------------------------------
// Static factories
// ---------------------------------------------------------------------------

Matrix Matrix::identity(std::size_t n) {
    Matrix m(n, n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        m.data_[i * n + i] = 1.0;
    }
    return m;
}

Matrix Matrix::from_columns(const std::vector<std::vector<double>>& cols) {
    if (cols.empty()) {
        return Matrix();
    }
    std::size_t r = cols[0].size();
    std::size_t c = cols.size();
    for (const auto& col : cols) {
        if (col.size() != r) {
            throw std::invalid_argument(
                "from_columns: inconsistent column lengths");
        }
    }
    Matrix m(r, c, 0.0);
    for (std::size_t j = 0; j < c; ++j) {
        for (std::size_t i = 0; i < r; ++i) {
            m.data_[i * c + j] = cols[j][i];
        }
    }
    return m;
}

Matrix Matrix::from_rows(const std::vector<std::vector<double>>& rows) {
    if (rows.empty()) {
        return Matrix();
    }
    std::size_t r = rows.size();
    std::size_t c = rows[0].size();
    for (const auto& row : rows) {
        if (row.size() != c) {
            throw std::invalid_argument(
                "from_rows: inconsistent row lengths");
        }
    }
    Matrix m(r, c, 0.0);
    for (std::size_t i = 0; i < r; ++i) {
        for (std::size_t j = 0; j < c; ++j) {
            m.data_[i * c + j] = rows[i][j];
        }
    }
    return m;
}

Matrix Matrix::column(const std::vector<double>& v) {
    Matrix m(v.size(), 1, 0.0);
    for (std::size_t i = 0; i < v.size(); ++i) {
        m.data_[i] = v[i];
    }
    return m;
}

// ---------------------------------------------------------------------------
// Element access
// ---------------------------------------------------------------------------

double& Matrix::operator()(std::size_t i, std::size_t j) {
    if (i >= rows_ || j >= cols_) {
        throw std::out_of_range("Matrix index out of range");
    }
    return data_[i * cols_ + j];
}

double Matrix::operator()(std::size_t i, std::size_t j) const {
    if (i >= rows_ || j >= cols_) {
        throw std::out_of_range("Matrix index out of range");
    }
    return data_[i * cols_ + j];
}

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

Matrix Matrix::operator+(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument(
            "Matrix::operator+: dimension mismatch");
    }
    Matrix r(rows_, cols_, 0.0);
    for (std::size_t k = 0; k < data_.size(); ++k) {
        r.data_[k] = data_[k] + other.data_[k];
    }
    return r;
}

Matrix Matrix::operator-(const Matrix& other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) {
        throw std::invalid_argument(
            "Matrix::operator-: dimension mismatch");
    }
    Matrix r(rows_, cols_, 0.0);
    for (std::size_t k = 0; k < data_.size(); ++k) {
        r.data_[k] = data_[k] - other.data_[k];
    }
    return r;
}

Matrix Matrix::operator*(const Matrix& other) const {
    if (cols_ != other.rows_) {
        throw std::invalid_argument(
            "Matrix::operator*: dimension mismatch");
    }
    Matrix r(rows_, other.cols_, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t k = 0; k < cols_; ++k) {
            double aik = data_[i * cols_ + k];
            if (aik == 0.0) continue;
            for (std::size_t j = 0; j < other.cols_; ++j) {
                r.data_[i * other.cols_ + j] +=
                    aik * other.data_[k * other.cols_ + j];
            }
        }
    }
    return r;
}

Matrix Matrix::operator*(double scalar) const {
    Matrix r(rows_, cols_, 0.0);
    for (std::size_t k = 0; k < data_.size(); ++k) {
        r.data_[k] = data_[k] * scalar;
    }
    return r;
}

// ---------------------------------------------------------------------------
// Transpose / trace
// ---------------------------------------------------------------------------

Matrix Matrix::transpose() const {
    Matrix r(cols_, rows_, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = 0; j < cols_; ++j) {
            r.data_[j * rows_ + i] = data_[i * cols_ + j];
        }
    }
    return r;
}

double Matrix::trace() const {
    if (rows_ != cols_) {
        throw std::invalid_argument("trace: matrix must be square");
    }
    double s = 0.0;
    for (std::size_t i = 0; i < rows_; ++i) {
        s += data_[i * cols_ + i];
    }
    return s;
}

// ---------------------------------------------------------------------------
// LU decomposition with partial pivoting (helper).
// Decomposes A (n x n) in-place into LU stored as a single matrix; piv holds
// the row permutation; sign reflects the parity of row swaps.
// Returns false if a pivot below tolerance was encountered.
// ---------------------------------------------------------------------------
namespace {

bool lu_decompose(std::vector<double>& a, std::size_t n,
                  std::vector<std::size_t>& piv, int& sign,
                  double tol = 1e-12) {
    piv.resize(n);
    for (std::size_t i = 0; i < n; ++i) piv[i] = i;
    sign = 1;

    for (std::size_t k = 0; k < n; ++k) {
        // Find pivot row.
        double maxv = std::fabs(a[k * n + k]);
        std::size_t maxr = k;
        for (std::size_t i = k + 1; i < n; ++i) {
            double v = std::fabs(a[i * n + k]);
            if (v > maxv) {
                maxv = v;
                maxr = i;
            }
        }
        if (maxv < tol) {
            return false;
        }
        if (maxr != k) {
            for (std::size_t j = 0; j < n; ++j) {
                std::swap(a[k * n + j], a[maxr * n + j]);
            }
            std::swap(piv[k], piv[maxr]);
            sign = -sign;
        }
        double pivot = a[k * n + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            double factor = a[i * n + k] / pivot;
            a[i * n + k] = factor;
            for (std::size_t j = k + 1; j < n; ++j) {
                a[i * n + j] -= factor * a[k * n + j];
            }
        }
    }
    return true;
}

} // namespace

// ---------------------------------------------------------------------------
// Determinant
// ---------------------------------------------------------------------------

double Matrix::determinant() const {
    if (rows_ != cols_) {
        throw std::invalid_argument("determinant: matrix must be square");
    }
    std::size_t n = rows_;
    if (n == 0) return 1.0;

    std::vector<double> a = data_;
    std::vector<std::size_t> piv;
    int sign = 1;
    bool ok = lu_decompose(a, n, piv, sign);
    if (!ok) {
        // Singular -> determinant is exactly zero.
        return 0.0;
    }
    double det = static_cast<double>(sign);
    for (std::size_t i = 0; i < n; ++i) {
        det *= a[i * n + i];
    }
    return det;
}

// ---------------------------------------------------------------------------
// Inverse
// ---------------------------------------------------------------------------

Matrix Matrix::inverse() const {
    if (rows_ != cols_) {
        throw std::invalid_argument("inverse: matrix must be square");
    }
    std::size_t n = rows_;
    std::vector<double> a = data_;
    std::vector<std::size_t> piv;
    int sign = 1;
    if (!lu_decompose(a, n, piv, sign)) {
        throw std::runtime_error("singular matrix");
    }

    // Solve A * X = I using LU with row permutation.
    Matrix inv(n, n, 0.0);
    std::vector<double> col(n, 0.0);
    std::vector<double> y(n, 0.0);
    std::vector<double> x(n, 0.0);

    for (std::size_t c = 0; c < n; ++c) {
        // Build permuted unit vector: b[i] = (piv[i] == c) ? 1 : 0.
        for (std::size_t i = 0; i < n; ++i) {
            col[i] = (piv[i] == c) ? 1.0 : 0.0;
        }
        // Forward substitution: L y = Pb, with L unit lower triangular.
        for (std::size_t i = 0; i < n; ++i) {
            double s = col[i];
            for (std::size_t j = 0; j < i; ++j) {
                s -= a[i * n + j] * y[j];
            }
            y[i] = s;
        }
        // Back substitution: U x = y.
        for (std::size_t ii = 0; ii < n; ++ii) {
            std::size_t i = n - 1 - ii;
            double s = y[i];
            for (std::size_t j = i + 1; j < n; ++j) {
                s -= a[i * n + j] * x[j];
            }
            double diag = a[i * n + i];
            if (std::fabs(diag) < 1e-12) {
                throw std::runtime_error("singular matrix");
            }
            x[i] = s / diag;
        }
        for (std::size_t i = 0; i < n; ++i) {
            inv.data_[i * n + c] = x[i];
        }
    }
    return inv;
}

// ---------------------------------------------------------------------------
// Solve A x = b via Gauss elimination with partial pivoting.
// ---------------------------------------------------------------------------

std::vector<double> Matrix::solve(const Matrix& A,
                                  const std::vector<double>& b) {
    if (A.rows_ != A.cols_) {
        throw std::invalid_argument("solve: matrix must be square");
    }
    if (A.rows_ != b.size()) {
        throw std::invalid_argument("solve: dimension mismatch");
    }
    std::size_t n = A.rows_;
    // Augmented matrix stored as n rows of (n+1) columns.
    std::vector<double> M(n * (n + 1), 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            M[i * (n + 1) + j] = A.data_[i * n + j];
        }
        M[i * (n + 1) + n] = b[i];
    }

    const double tol = 1e-12;
    for (std::size_t k = 0; k < n; ++k) {
        // Partial pivot.
        double maxv = std::fabs(M[k * (n + 1) + k]);
        std::size_t maxr = k;
        for (std::size_t i = k + 1; i < n; ++i) {
            double v = std::fabs(M[i * (n + 1) + k]);
            if (v > maxv) {
                maxv = v;
                maxr = i;
            }
        }
        if (maxv < tol) {
            throw std::runtime_error("singular matrix");
        }
        if (maxr != k) {
            for (std::size_t j = 0; j <= n; ++j) {
                std::swap(M[k * (n + 1) + j], M[maxr * (n + 1) + j]);
            }
        }
        double pivot = M[k * (n + 1) + k];
        for (std::size_t i = k + 1; i < n; ++i) {
            double factor = M[i * (n + 1) + k] / pivot;
            M[i * (n + 1) + k] = 0.0;
            for (std::size_t j = k + 1; j <= n; ++j) {
                M[i * (n + 1) + j] -= factor * M[k * (n + 1) + j];
            }
        }
    }

    // Back substitution.
    std::vector<double> x(n, 0.0);
    for (std::size_t ii = 0; ii < n; ++ii) {
        std::size_t i = n - 1 - ii;
        double s = M[i * (n + 1) + n];
        for (std::size_t j = i + 1; j < n; ++j) {
            s -= M[i * (n + 1) + j] * x[j];
        }
        double diag = M[i * (n + 1) + i];
        if (std::fabs(diag) < tol) {
            throw std::runtime_error("singular matrix");
        }
        x[i] = s / diag;
    }
    return x;
}

// ---------------------------------------------------------------------------
// Matrix-vector multiply
// ---------------------------------------------------------------------------

std::vector<double> Matrix::mv(const std::vector<double>& v) const {
    if (v.size() != cols_) {
        throw std::invalid_argument("mv: dimension mismatch");
    }
    std::vector<double> r(rows_, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < cols_; ++j) {
            s += data_[i * cols_ + j] * v[j];
        }
        r[i] = s;
    }
    return r;
}

// ---------------------------------------------------------------------------
// with_intercept: prepend a leading column of ones.
// ---------------------------------------------------------------------------

Matrix Matrix::with_intercept() const {
    Matrix r(rows_, cols_ + 1, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        r.data_[i * (cols_ + 1) + 0] = 1.0;
        for (std::size_t j = 0; j < cols_; ++j) {
            r.data_[i * (cols_ + 1) + (j + 1)] = data_[i * cols_ + j];
        }
    }
    return r;
}

// ---------------------------------------------------------------------------
// Column / row extraction
// ---------------------------------------------------------------------------

std::vector<double> Matrix::col(std::size_t j) const {
    if (j >= cols_) {
        throw std::out_of_range("col: index out of range");
    }
    std::vector<double> r(rows_, 0.0);
    for (std::size_t i = 0; i < rows_; ++i) {
        r[i] = data_[i * cols_ + j];
    }
    return r;
}

std::vector<double> Matrix::row(std::size_t i) const {
    if (i >= rows_) {
        throw std::out_of_range("row: index out of range");
    }
    std::vector<double> r(cols_, 0.0);
    for (std::size_t j = 0; j < cols_; ++j) {
        r[j] = data_[i * cols_ + j];
    }
    return r;
}

// ---------------------------------------------------------------------------
// Pretty-print
// ---------------------------------------------------------------------------

std::ostream& operator<<(std::ostream& os, const Matrix& m) {
    // Format each entry with fixed-width 6-decimal precision and align columns.
    std::vector<std::string> cells(m.rows_ * m.cols_);
    std::size_t width = 0;
    for (std::size_t i = 0; i < m.rows_; ++i) {
        for (std::size_t j = 0; j < m.cols_; ++j) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(6)
                << m.data_[i * m.cols_ + j];
            std::string s = oss.str();
            if (s.size() > width) width = s.size();
            cells[i * m.cols_ + j] = std::move(s);
        }
    }
    for (std::size_t i = 0; i < m.rows_; ++i) {
        os << "[";
        for (std::size_t j = 0; j < m.cols_; ++j) {
            os << " " << std::setw(static_cast<int>(width))
               << cells[i * m.cols_ + j];
        }
        os << " ]";
        if (i + 1 < m.rows_) os << "\n";
    }
    return os;
}

// ---------------------------------------------------------------------------
// vec helpers
// ---------------------------------------------------------------------------

namespace vec {

double sum(const std::vector<double>& v) {
    double s = 0.0;
    for (double x : v) s += x;
    return s;
}

double mean(const std::vector<double>& v) {
    if (v.empty()) {
        throw std::invalid_argument("mean: empty vector");
    }
    return sum(v) / static_cast<double>(v.size());
}

double variance(const std::vector<double>& v, bool sample) {
    std::size_t n = v.size();
    if (n == 0) {
        throw std::invalid_argument("variance: empty vector");
    }
    if (sample && n < 2) {
        throw std::invalid_argument(
            "variance: sample variance requires n >= 2");
    }
    double mu = mean(v);
    double ss = 0.0;
    for (double x : v) {
        double d = x - mu;
        ss += d * d;
    }
    double denom = sample ? static_cast<double>(n - 1)
                          : static_cast<double>(n);
    return ss / denom;
}

double stddev(const std::vector<double>& v, bool sample) {
    return std::sqrt(variance(v, sample));
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("dot: dimension mismatch");
    }
    double s = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        s += a[i] * b[i];
    }
    return s;
}

std::vector<double> sub(const std::vector<double>& a,
                        const std::vector<double>& b) {
    if (a.size() != b.size()) {
        throw std::invalid_argument("sub: dimension mismatch");
    }
    std::vector<double> r(a.size(), 0.0);
    for (std::size_t i = 0; i < a.size(); ++i) {
        r[i] = a[i] - b[i];
    }
    return r;
}

} // namespace vec

} // namespace econ
