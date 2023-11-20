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

Matrix::~Matrix()
{
    _data.reset();
    _rows = 0;
    _cols = 0;
}

Matrix::Matrix(size_t rows, size_t cols) 
    : _data(std::make_unique<double[]>(rows * cols)), _rows(rows), _cols(cols) {}

Matrix::Matrix(size_t rows, size_t cols, double* buf) 
    : _data(std::make_unique<double[]>(rows * cols)), _rows(rows), _cols(cols) {
    std::copy(buf, buf + (rows * cols), _data.get());
}

Matrix::Matrix(size_t rows, size_t cols, std::initializer_list<double> values) 
    : _data(std::make_unique<double[]>(rows * cols)), _rows(rows), _cols(cols) {
    #if DEBUG==2
    if (values.size() != _rows * _cols) {
        throw std::invalid_argument("Initializer list size does not match matrix dimensions.");
    }
    #endif
    std::copy(values.begin(), values.end(), _data.get());
}

Matrix::Matrix(const Matrix& other)
    : _data(std::make_unique<double[]>(other._rows * other._cols)), _rows(other._rows), _cols(other._cols) {
    std::copy(other._data.get(), other._data.get() + (_rows * _cols), _data.get());
}

Matrix& Matrix::operator=(const Matrix& other) {
    if (this != &other) {
        _rows = other._rows;
        _cols = other._cols;
        _data = std::make_unique<double[]>(_rows * _cols);
        std::copy(other._data.get(), other._data.get() + (_rows * _cols), _data.get());
    }
    return *this;
}

const std::size_t Matrix::rows() const { return _rows; }
const std::size_t Matrix::cols() const { return _cols; }

Matrix Matrix::operator*(const Matrix &other) const {
    #if DEBUG==2
    if (this->_cols != other._rows) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    #endif
    Matrix result(this->_rows, other._cols);
    for (uint32_t i = 0; i < this->_rows; i++) {
        for (uint32_t j = 0; j < other._cols; j++) {
            double sum = 0;
            for (uint32_t k = 0; k < this->_cols; k++) {
                sum += this->_data[i * this->_cols + k] * other._data[k * other._cols + j];
            }
            result._data[i * result._cols + j] = sum;
        }
    }
    return result;
}

Matrix Matrix::operator*(double t) const
{
    Matrix result(this->rows(), this->cols());
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < this->cols(); j++) {
            result._data[i * result.cols() + j] = this->_data[i * this->cols() + j] * t;
        }
    }
    return result;
}

affine_linear Matrix::operator*(const affine_linear &other) const
{
    Matrix product = *this * other.W;
    Vector b = *this * other.b;
    return affine_linear(std::move(product), std::move(b));
}

Matrix Matrix::operator+(const Matrix &other) const
{
    #if DEBUG==2
    if (this->cols() != other.cols() || this->rows() != other.rows()) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    #endif
    Matrix result(this->rows(), other.cols());
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < other.cols(); j++) {
            result._data[i * result.cols() + j] = this->_data[i * this->cols() + j] + other._data[i * other.cols() + j];
        }
    }
    return result;
}


Matrix Matrix::operator-(const Matrix &other) const
{
    #if DEBUG==2
    if (this->cols() != other.cols() || this->rows() != other.rows()) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    #endif
    Matrix result(this->rows(), other.cols());
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < other.cols(); j++) {
            result._data[i * result.cols() + j] = this->_data[i * this->cols() + j] - other._data[i * other.cols() + j];
        }
    }
    return result;
}

double* Matrix::operator[](size_t i) const {
    #if DEBUG==2
    if (i >= this->rows()) {
        throw std::invalid_argument("Index out of bounds.");
    }
    #endif
    return &_data[i * cols()];
}

void Matrix::zero_out_row(size_t row)
{
    memset(&_data[row * cols()], 0, cols() * sizeof(double));
}

bool Matrix::operator==(const Matrix &other) const
{
    if (this->cols() != other.cols() || this->rows() != other.rows()) {
        return false;
    }
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < other.cols(); j++) {
            if (fabs(this->_data[i * this->cols() + j] - other._data[i * other.cols() + j]) > PRECISION) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::operator!=(const Matrix &other) const
{
    return !(*this == other);
}

bool Matrix::operator==(const double val) const
{
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < this->cols(); j++) {
            if (fabs(this->_data[i * this->cols() + j] - val) > PRECISION) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::operator!=(const double val) const
{
    return !(*this == val);
}

bool Matrix::operator<(const double val) const
{
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < this->cols(); j++) {
            if (this->_data[i * this->cols() + j] >= val) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::operator>(const double val) const
{
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < this->cols(); j++) {
            if (this->_data[i * this->cols() + j] <= val) {
                return false;
            }
        }
    }
    return true;
}

bool Matrix::bounded_by(const double val) const
{
    for (uint32_t i = 0; i < this->rows(); i++) {
        for (uint32_t j = 0; j < this->cols(); j++) {
            if (this->_data[i * this->cols() + j] < -val || this->_data[i * this->cols() + j] > val) {
                return false;
            }
        }
    }
    return true;
}

Vector::Vector() : Matrix(){}

Vector::Vector(int rows) : Matrix(rows, 1){}

Vector::Vector(int rows, double *buf) : Matrix(rows, 1, buf){}

Vector::Vector(std::initializer_list<double> values) : Matrix(values.size(), 1, values){}

Vector::Vector(Matrix&& matrix) : Matrix(std::move(matrix))
{
    #if DEBUG==2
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

double Vector::operator[](size_t i) const
{
    return Matrix::operator[](i)[0];
}

double& Vector::operator[](size_t i)
{
    return Matrix::operator[](i)[0];
}

affine_linear::affine_linear(const Matrix &W,const Vector &b) : W(W), b(b)
{
    #if DEBUG==2
    if(W.rows() != b.rows())
    {
        std::ostringstream oss;
        oss << "Matrix dimensions do not match. W.rows = " << W.rows() << " b.rows = " << b.rows();
        throw std::invalid_argument(oss.str());
    }
    //check that neither W nor b contain invalid values
    for(uint32_t i = 0; i < W.rows(); i++)
    {
        for(uint32_t j = 0; j < W.cols(); j++)
        {
            if(std::isnan(W[i][j]) || std::isinf(W[i][j]))
            {
                throw std::invalid_argument("W contains invalid values.");
            }
        }
        if(std::isnan(b[i]) || std::isinf(b[i]))
        {
            throw std::invalid_argument("b contains invalid values.");
        }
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

bool affine_linear::matches(const affine_linear &other, int row) const
{
    if(row < 0){
        for(uint32_t i = 0; i < W.rows(); i++)
        {
            for(uint32_t j = 0; j < W.cols(); j++)
            {
                if(fabs(W[i][j] - other.W[i][j]) > PRECISION)
                {
                    return false;
                }
            }
            if(fabs(b[i] - other.b[i]) > PRECISION)
            {
                return false;
            }
        }        
    }
    else{
        for(uint32_t j = 0; j < W.cols(); j++)
        {
            if(fabs(W[row][j] - other.W[row][j]) > PRECISION)
            {
                return false;
            }
        }
        if(fabs(b[row] - other.b[row]) > PRECISION)
        {
            return false;
        }        
    }
    return true;
}

// find the level sets of the components of the affine linear function f(x) = Wx + b
Line affine_linear::find_level_set(int i) const
{   
    Line output; 
    std::pair<double,double>& v = output.v;
    std::pair<double,double>& c = output.b;

    if(fabs(W[i][1]) > fabs(W[i][0]))
    {
        v.first = 1;
        v.second = -W[i][0]/W[i][1];
        c.first = 0;
        c.second = -b[i]/W[i][1];
    }
    else{
        v.first = -W[i][1]/W[i][0];
        v.second = 1;
        c.first = -b[i]/W[i][0];
        c.second = 0;
    }

    #if DEBUG==2
    if(std::isnan(v.first) || std::isnan(v.second) || std::isnan(c.first) || std::isnan(c.second) || 
       std::isinf(v.first) || std::isinf(v.second) || std::isinf(c.first) || std::isinf(c.second))
  
    {
        throw std::invalid_argument("Line contains invalid values.");
    }
    #endif

    return output;
}


affine_linear::affine_linear(Matrix &&_W, Vector &&_b) : W(std::move(_W)), b(std::move(_b))
{
    #if DEBUG==2
    if(W.rows() != b.rows())
    {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }
    //check that neither W nor b contain invalid values
    for(uint32_t i = 0; i < W.rows(); i++)
    {
        for(uint32_t j = 0; j < W.cols(); j++)
        {
            if(std::isnan(W[i][j]) || std::isinf(W[i][j]))
            {
                throw std::invalid_argument("W contains invalid values.");
            }
        }
        if(std::isnan(b[i]) || std::isinf(b[i]))
        {
            throw std::invalid_argument("b contains invalid values.");
        }
    }
    #endif
}

Vector affine_linear::eval(const Vector &v) const
{
    return W * v + b;
}

double affine_linear::eval(const Vector& v, int row) const
{
    double sum = 0;
    for(uint32_t i = 0; i < v.rows(); i++)
    {
        sum += W[row][i] * v[i];
    }
    return sum + b[row];
}
