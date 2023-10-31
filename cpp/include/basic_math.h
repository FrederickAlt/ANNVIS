#ifndef BASIC_MATH_H
#define BASIC_MATH_H

#include <memory>

class affine_linear;
class Line;

class Matrix
{
    protected:
    std::unique_ptr<float[]> data;

    public:
    std::size_t rows;
    std::size_t cols;

    Matrix operator*(const Matrix& other) const;
    Matrix operator*(float t) const;
    affine_linear operator*(const affine_linear& other) const;
    Matrix operator+(const Matrix& other) const;
    Matrix operator-(const Matrix& other) const;
    
    Matrix();
    Matrix(size_t rows, size_t cols);
    Matrix(size_t rows, size_t cols, float* buf);
    Matrix(size_t rows, size_t cols, std::initializer_list<float> values);
    Matrix(const Matrix& other);
    Matrix& operator=(const Matrix& other);
    Matrix(Matrix&& other) = default;
    Matrix& operator=(Matrix&& other)=default;
    float* operator [] (int i) const;
    void zero_out_row(int row);
};

class Vector : public Matrix {
    public:
    Vector();
    Vector(int rows);
    Vector(int rows, float* buf);
    Vector(std::initializer_list<float> values);
    Vector(Matrix&& matrix);

    Vector operator+(const Vector& other) const;
    float operator[](int i) const;
    float& operator[](int i);
};

class affine_linear{
    public:
    Matrix W;
    Vector b;
    
    affine_linear();
    affine_linear(const Matrix& W, const Vector& b);
    affine_linear(Matrix&& W, Vector&& b);
    Vector operator*(const Vector& other) const;
    affine_linear operator+(const Vector& other);
    Line& find_level_set(int i) const;
    float eval(const Vector& v, int row) const;
    Vector eval(const Vector& v) const;
};

#endif