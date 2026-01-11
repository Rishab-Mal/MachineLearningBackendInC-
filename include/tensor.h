#pragma once
#include <vector>
#include <cmath>

class Tensor {
public:
    std::vector<float> data;
    int rows;
    int cols;

    Tensor() : rows(0), cols(0) {}               // default constructor
    Tensor(int r, int c);                        

    float& operator()(int r, int c);            // non-const
    const float& operator()(int r, int c) const;// const
};

// Matrix multiplication
Tensor matmul(const Tensor& A, const Tensor& B);
