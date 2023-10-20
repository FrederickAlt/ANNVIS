#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "basic_math.h"

matrix::matrix(int rows, int cols) : rows(rows), cols(cols) {
    data = new double[rows * cols];
}

matrix::~matrix() {
    delete[] data;
}

matrix::matrix(const matrix& other) {
    std::size_t n = other.rows * other.cols;
    data = new double[n];
    std::memcpy(data, other.data, n);
}

matrix& matrix::operator=(const matrix& other) {
    if (this != &other) {
        std::size_t n = other.rows * other.cols;
        delete[] data;
        data = new double[n];
        std::memcpy(data, other.data, n);
        rows = other.rows;
        cols = other.cols;
    }
    return *this;
}

matrix matrix::operator*(const matrix& other) {
    if (this->cols != other.rows) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    matrix result(this->rows, other.cols);
    for (int i = 0; i < this->rows; i++) {
        for (int j = 0; j < other.cols; j++) {
            double sum = 0;
            for (int k = 0; k < this->cols; k++) {
                sum += this->data[i * this->cols + k] * other.data[k * other.cols + j];
            }
            result.data[i * result.cols + j] = sum;
        }
    }
    return result;
}

double* matrix::operator[](int i) const {
    return &data[i * cols];
}

vector::vector(int rows) : matrix(rows, 1) {
}
