#pragma once

#include <vector>
#include <cstddef>
#include <iosfwd>
#include <stdexcept>
#include <string>

namespace econ {

class Matrix {
public:
    Matrix();
    Matrix(std::size_t rows, std::size_t cols, double fill = 0.0);
    Matrix(std::size_t rows, std::size_t cols, std::initializer_list<double> data);

    static Matrix identity(std::size_t n);
    static Matrix from_columns(const std::vector<std::vector<double>>& cols);
    static Matrix from_rows(const std::vector<std::vector<double>>& rows);
    static Matrix column(const std::vector<double>& v);

    std::size_t rows() const noexcept { return rows_; }
    std::size_t cols() const noexcept { return cols_; }

    double& operator()(std::size_t i, std::size_t j);
    double operator()(std::size_t i, std::size_t j) const;

    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(double scalar) const;

    Matrix transpose() const;
    Matrix inverse() const;            // throws std::runtime_error if singular
    double determinant() const;
    double trace() const;

    // Solve A x = b for square A using Gauss elimination with partial pivoting.
    static std::vector<double> solve(const Matrix& A, const std::vector<double>& b);

    // Matrix-vector multiply
    std::vector<double> mv(const std::vector<double>& v) const;

    // Append a leading column of ones (for intercept terms).
    Matrix with_intercept() const;

    // Column / row extraction
    std::vector<double> col(std::size_t j) const;
    std::vector<double> row(std::size_t i) const;

    // Pretty-print
    friend std::ostream& operator<<(std::ostream& os, const Matrix& m);

private:
    std::size_t rows_ = 0;
    std::size_t cols_ = 0;
    std::vector<double> data_;  // row-major
};

// Small vector helpers used throughout the library.
namespace vec {
    double mean(const std::vector<double>& v);
    double variance(const std::vector<double>& v, bool sample = true);
    double stddev(const std::vector<double>& v, bool sample = true);
    double sum(const std::vector<double>& v);
    double dot(const std::vector<double>& a, const std::vector<double>& b);
    std::vector<double> sub(const std::vector<double>& a, const std::vector<double>& b);
}

} // namespace econ
