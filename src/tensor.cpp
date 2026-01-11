#include "tensor.h"

// Constructor
Tensor::Tensor(int r, int c) : rows(r), cols(c) {
    data.resize(r * c, 0.0f);
}

// Indexing operators
float& Tensor::operator()(int r, int c) {
    return data[r * cols + c];
}

const float& Tensor::operator()(int r, int c) const {
    return data[r * cols + c];
}

// Matrix multiplication
Tensor matmul(const Tensor& A, const Tensor& B) {
    Tensor C(A.rows, B.cols);

    for (int i = 0; i < A.rows; i++) {
        for (int j = 0; j < B.cols; j++) {
            for (int k = 0; k < A.cols; k++) {
                C(i, j) += A(i, k) * B(k, j);
            }
        }
    }

    return C;
}
