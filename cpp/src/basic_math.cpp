#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "basic_math.h"
#include "utils.h"
#include "geometry.h"
#include <sstream>
#include <cmath>

extern deque<Line> lines;

Matrix::Matrix() : _data(nullptr), _rows(0), _cols(0) {}

Matrix::Matrix(size_t rows, size_t cols) 
    : _data(std::make_unique<float[]>(rows * cols)), _rows(rows), _cols(cols) {}

Matrix::Matrix(size_t rows, size_t cols, float* buf) 
    : _data(std::make_unique<float[]>(rows * cols)), _rows(rows), _cols(cols) {
    std::copy(buf, buf + (rows * cols), _data.get());
}

Matrix::Matrix(size_t rows, size_t cols, std::initializer_list<float> values) 
    : _data(std::make_unique<float[]>(rows * cols)), _rows(rows), _cols(cols) {
    #ifdef DEBUG
    if (values.size() != _rows * _cols) {
        throw std::invalid_argument("Initializer list size does not match matrix dimensions.");
    }
    #endif
    std::copy(values.begin(), values.end(), _data.get());
}

Matrix::Matrix(const Matrix& other)
    : _data(std::make_unique<float[]>(other._rows * other._cols)), _rows(other._rows), _cols(other._cols) {
    std::copy(other._data.get(), other._data.get() + (_rows * _cols), _data.get());
}

Matrix& Matrix::operator=(const Matrix& other) {
    if (this != &other) {
        _rows = other._rows;
        _cols = other._cols;
        _data = std::make_unique<float[]>(_rows * _cols);
        std::copy(other._data.get(), other._data.get() + (_rows * _cols), _data.get());
    }
    return *this;
}

const std::size_t Matrix::rows() const { return _rows; }
const std::size_t Matrix::cols() const { return _cols; }

Matrix Matrix::operator*(const Matrix &other) const {
    #ifdef DEBUG
    if (this->_cols != other._rows) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    #endif
    Matrix result(this->_rows, other._cols);
    for (uint i = 0; i < this->_rows; i++) {
        for (uint j = 0; j < other._cols; j++) {
            float sum = 0;
            for (uint k = 0; k < this->_cols; k++) {
                sum += this->_data[i * this->_cols + k] * other._data[k * other._cols + j];
            }
            result._data[i * result._cols + j] = sum;
        }
    }
    return result;
}

Matrix Matrix::operator*(float t) const
{
    Matrix result(this->rows(), this->cols());
    for (uint i = 0; i < this->rows(); i++) {
        for (uint j = 0; j < this->cols(); j++) {
            result._data[i * result.cols() + j] = this->_data[i * this->cols() + j] * t;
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
    #ifdef DEBUG
    if (this->cols() != other.cols() || this->rows() != other.rows()) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    #endif
    Matrix result(this->rows(), other.cols());
    for (uint i = 0; i < this->rows(); i++) {
        for (uint j = 0; j < other.cols(); j++) {
            result._data[i * result.cols() + j] = this->_data[i * this->cols() + j] + other._data[i * other.cols() + j];
        }
    }
    return result;
}


Matrix Matrix::operator-(const Matrix &other) const
{
    #ifdef DEBUG
    if (this->cols() != other.cols() || this->rows() != other.rows()) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    #endif
    Matrix result(this->rows(), other.cols());
    for (uint i = 0; i < this->rows(); i++) {
        for (uint j = 0; j < other.cols(); j++) {
            result._data[i * result.cols() + j] = this->_data[i * this->cols() + j] - other._data[i * other.cols() + j];
        }
    }
    return result;
}

float* Matrix::operator[](size_t i) const {
    #ifdef DEBUG
    if (i >= this->rows()) {
        throw std::invalid_argument("Index out of bounds.");
    }
    #endif
    return &_data[i * cols()];
}

void Matrix::zero_out_row(size_t row)
{
    memset(&_data[row * cols()], 0, cols() * sizeof(float));
}

bool Matrix::operator==(const Matrix &other) const
{
    if (this->cols() != other.cols() || this->rows() != other.rows()) {
        return false;
    }
    for (uint i = 0; i < this->rows(); i++) {
        for (uint j = 0; j < other.cols(); j++) {
            if (fabs(this->_data[i * this->cols() + j] - other._data[i * other.cols() + j]) > 0.0001) {
                return false;
            }
        }
    }
    return true;
}

Vector::Vector() : Matrix(){}

Vector::Vector(int rows) : Matrix(rows, 1){}

Vector::Vector(int rows, float *buf) : Matrix(rows, 1, buf){}

Vector::Vector(std::initializer_list<float> values) : Matrix(values.size(), 1, values){}

Vector::Vector(Matrix&& matrix) : Matrix(std::move(matrix))
{
    #ifdef DEBUG
    if(matrix.cols() != 1)
    {
        throw std::invalid_argument("Vector cols larger than 1.");
    }
    #endif
}

Vector Vector::operator+(const Vector &other) const
{
    return Vector(Matrix::operator+(other));
}

float Vector::operator[](size_t i) const
{
    return Matrix::operator[](i)[0];
}

float& Vector::operator[](size_t i)
{
    return Matrix::operator[](i)[0];
}

affine_linear::affine_linear(const Matrix &W,const Vector &b) : W(W), b(b)
{
    #ifdef DEBUG
    if(W.rows() != b.rows())
    {
        std::ostringstream oss;
        oss << "Matrix dimensions do not match. W.rows = " << W.rows() << " b.rows = " << b.rows();
        throw std::invalid_argument(oss.str());
    }    
    #endif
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
Line* affine_linear::find_level_set(int i) const
{
    lines.emplace_back();
    Vector& v = lines.back().v;
    Vector& c = lines.back().b;

    v[0] = 1;
    v[1] = W[i][0]/W[i][1];
    c[0] = 0;
    c[1] = -b[i]/W[i][1];

    return &lines.back();
}

affine_linear::affine_linear(Matrix &&W, Vector &&b) : W(std::move(W)), b(std::move(b))
{
    #ifdef DEBUG
    if(W.rows() != b.rows())
    {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    #endif
}

Vector affine_linear::eval(const Vector &v) const
{
    return W * v + b;
}

float affine_linear::eval(const Vector& v, int row) const
{
    float sum = 0;
    for(uint i = 0; i < v.rows(); i++)
    {
        sum += W[row][i] * v[i];
    }
    return sum + b[row];
}
