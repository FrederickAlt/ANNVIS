#ifndef BASIC_MATH_H
#define BASIC_MATH_H

#include <memory>

class affine_linear;
struct Line;

class Matrix
{
    protected:
    std::unique_ptr<double[]> _data;
    std::size_t _rows;
    std::size_t _cols;

    public:
    const std::size_t rows() const;
    const std::size_t cols() const;
    
    Matrix operator*(const Matrix& other) const;
    Matrix operator*(double t) const;
    affine_linear operator*(const affine_linear& other) const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    
    Matrix();
    ~Matrix();
    Matrix(size_t rows, size_t cols);
    Matrix(size_t rows, size_t cols, double* buf);
    Matrix(size_t rows, size_t cols, std::initializer_list<double> values);
    Matrix(const Matrix& other);
    Matrix& operator=(const Matrix& other);
    Matrix(Matrix&& other) = default;
    Matrix& operator=(Matrix&& other)=default;
    double* operator [] (size_t i) const;
    void zero_out_row(size_t row);
    bool operator==(const Matrix& other) const;
    bool operator!=(const Matrix& other) const;
    bool operator==(const double val) const;
    bool operator!=(const double val) const;
    bool operator<(const double val) const;
    bool operator>(const double val) const;
    bool bounded_by(const double val) const;
};

class Vector : public Matrix {
    public:
    Vector();
    Vector(int rows);
    Vector(int rows, double* buf);
    Vector(std::initializer_list<double> values);
    Vector(Matrix&& matrix);

    Vector operator+(const Vector& other) const;
    double operator[](size_t i) const;
    double& operator[](size_t i);
};

template<typename T>
class RelativePtr;

class affine_linear{
    public:
    Matrix W;
    Vector b;
    
    affine_linear();
    affine_linear(const Matrix& W, const Vector& b);
    affine_linear(Matrix&& W, Vector&& b);
    Vector operator*(const Vector& other) const;
    affine_linear operator+(const Vector& other);
    bool operator==(const affine_linear& other) const;
    bool operator!=(const affine_linear& other) const;
    Line* find_level_set(int i) const;
    double eval(const Vector& v, int row) const;
    Vector eval(const Vector& v) const;
};

#endif