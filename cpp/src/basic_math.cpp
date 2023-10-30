#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "basic_math.h"
#include "utils.h"
#include "geometry.h"

extern DynamicArray<Line> lines;

Matrix::Matrix()
{
    data = nullptr;
    rows = 0;
    cols = 0;
}

Matrix::Matrix(size_t rows, size_t cols) : rows(rows), cols(cols)
{
    data = new float[rows * cols];
}

Matrix::Matrix(size_t rows, size_t cols, float* buf) : rows(rows), cols(cols) {
    data = new float[rows * cols];
    std::memcpy(data, buf, rows * cols);
}

Matrix::Matrix(size_t rows, size_t cols, std::initializer_list<float> values) : rows(rows), cols(cols) {
    if (values.size() != rows * cols) {
        throw std::invalid_argument("Initializer list size does not match matrix dimensions.");
    }
    data = new float[rows * cols];
    std::copy(values.begin(), values.end(), data);

}

Matrix::~Matrix() {
    delete[] data;
}

Matrix::Matrix(const Matrix& other) {
    std::size_t n = other.rows * other.cols;
    data = new float[n];
    std::memcpy(data, other.data, n);
}

Matrix& Matrix::operator=(const Matrix& other) {
    if (this != &other) {
        std::size_t n = other.rows * other.cols;
        delete[] data;
        data = new float[n];
        std::memcpy(data, other.data, n);
        rows = other.rows;
        cols = other.cols;
    }
    return *this;
}

Matrix::Matrix(Matrix &&other) {
    data = other.data;
    rows = other.rows;
    cols = other.cols;
    other.data = nullptr;
}

Matrix& Matrix::operator=(Matrix&& other) {
    if (this != &other) {
        delete[] data;
        data = other.data;
        rows = other.rows;
        cols = other.cols;
        other.data = nullptr;
    }
    return *this;
}

Matrix Matrix::operator*(const Matrix& other) const{
    if (this->cols != other.rows) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    Matrix result(this->rows, other.cols);
    for (uint i = 0; i < this->rows; i++) {
        for (uint j = 0; j < other.cols; j++) {
            float sum = 0;
            for (uint k = 0; k < this->cols; k++) {
                sum += this->data[i * this->cols + k] * other.data[k * other.cols + j];
            }
            result.data[i * result.cols + j] = sum;
        }
    }
    return result;
}

Matrix Matrix::operator*(float t) const
{
    Matrix result(this->rows, this->cols);
    for (uint i = 0; i < this->rows; i++) {
        for (uint j = 0; j < this->cols; j++) {
            result.data[i * result.cols + j] = this->data[i * this->cols + j] * t;
        }
    }
    return result;
}

affine_linear Matrix::operator*(const affine_linear &other) const
{
    return affine_linear(*this * other.W, (Vector)(*this * other.b));
}

Matrix Matrix::operator+(const Matrix &other) const
{
    if (this->cols != other.cols || this->rows != other.rows) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    Matrix result(this->rows, other.cols);
    for (uint i = 0; i < this->rows; i++) {
        for (uint j = 0; j < other.cols; j++) {
            result.data[i * result.cols + j] = this->data[i * this->cols + j] + other.data[i * other.cols + j];
        }
    }
    return result;
}

Matrix Matrix::operator-(const Matrix &other) const
{
    if (this->cols != other.cols || this->rows != other.rows) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    Matrix result(this->rows, other.cols);
    for (uint i = 0; i < this->rows; i++) {
        for (uint j = 0; j < other.cols; j++) {
            result.data[i * result.cols + j] = this->data[i * this->cols + j] - other.data[i * other.cols + j];
        }
    }
    return result;
}

float* Matrix::operator[](int i) const {
    return &data[i * cols];
}

void Matrix::zero_out_row(int row)
{
    memset(&data[row * cols], 0, cols * sizeof(float));
}

Vector::Vector() : Matrix()
{

}

Vector::Vector(int rows) : Matrix(rows, 1)
{
}

Vector::Vector(int rows, float *buf) : Matrix(rows, 1, buf)
{
}

Vector::Vector(std::initializer_list<float> values) : Matrix(values.size(), 1, values)
{
}

Vector::Vector(Matrix&& matrix) : Matrix(std::move(matrix))
{
    if(matrix.cols != 1)
    {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
}

Vector Vector::operator+(const Vector &other) const
{
    return Vector(Matrix::operator+(other));
}

float Vector::operator[](int i) const
{
    return Matrix::operator[](i)[0];
}

float& Vector::operator[](int i)
{
    return Matrix::operator[](i)[0];
}

affine_linear::affine_linear(const Matrix &W,const Vector &b) : W(W), b(b)
{
    if(W.cols != b.rows)
    {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
}

affine_linear::affine_linear()
{
    W = Matrix();
    b = Vector();
}

Vector affine_linear::operator*(const Vector &other) const
{
    return W * other + b;
}

affine_linear affine_linear::operator+(const Vector &other)
{
    return affine_linear(W, b + other);
}

// find the level sets of the components of the affine linear function f(x) = Wx + b
Line& affine_linear::find_level_set(int i) const
{
    lines.emplace_back();
    Vector& v = lines.back().v;
    Vector& c = lines.back().b;

    v[0] = 1;
    v[1] = W[i*W.cols][0]/W[i*W.cols][1];
    c[0] = 0;
    c[1] = -b[i]/W[i*W.cols][1];

    return lines.back();
}

affine_linear::affine_linear(Matrix &&W, Vector &&b) : W(std::move(W)), b(std::move(b))
{
    if(W.cols != b.rows)
    {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
}

Vector affine_linear::eval(const Vector &v) const
{
    return W * v + b;
}

float affine_linear::eval(const Vector& v, int row) const
{
    float sum = 0;
    for(uint i = 0; i < v.rows; i++)
    {
        sum += W[row*W.cols + i][0] * v[i];
    }
    return sum + b[row];
}
