
#ifndef BASIC_MATH_H
#define BASIC_MATH_H

class matrix
{
    double* data;

    public:
    std::size_t rows;
    std::size_t cols;

    matrix(int rows, int cols);
    ~matrix();
    matrix(const matrix& other);
    matrix& operator=(const matrix& other);
    matrix operator*(const matrix& other);
    double* operator [] (int i) const;
};

class vector : public matrix {
    public:
    vector(int rows);
};

#endif