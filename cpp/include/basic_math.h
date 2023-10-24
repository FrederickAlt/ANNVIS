#include "geometry.h"

#ifndef BASIC_MATH_H
#define BASIC_MATH_H

class matrix
{
    double* data;

    public:
    std::size_t rows;
    std::size_t cols;

    matrix operator*(const matrix& other);

    matrix(int rows, int cols);
    matrix(int rows, int cols, double* buf);
    ~matrix();
    matrix(const matrix& other);
    matrix& operator=(const matrix& other);    
    double* operator [] (int i) const;
};

class vector : public matrix {
    public:
    vector(int rows);
    double operator[](int i) const;
    double& vector::operator[](int i);
};

class affine_linear{
    matrix W;
    vector b;

    public:
    affine_linear(const matrix& W, const vector& b);
    vector operator*(const vector& other);
    void find_level_sets(line* l);
};

#endif