#include "../include/layers.h"

// Constructor
Dense::Dense(int in, int out)
    : W(in, out), b(1, out), grad_W(in, out), grad_b(1, out), input_cache(1, in) {}

// Forward pass
Tensor Dense::forward(const Tensor& x) {
    input_cache = x;              
    Tensor y = matmul(x, W);      

    for (int j = 0; j < y.cols; j++) {
        y(0, j) += b(0, j);
    }

    return y;
}

// Backward pass
Tensor Dense::backward(const Tensor& grad_output) {
    // Compute grad_W = X^T * grad_output
    Tensor xT(input_cache.cols, input_cache.rows);
    for (int i = 0; i < input_cache.rows; i++) {
        for (int j = 0; j < input_cache.cols; j++) {
            xT(j, i) = input_cache(i, j);
        }
    }
    grad_W = matmul(xT, grad_output);

    // Gradient w.r.t bias
    for (int j = 0; j < grad_output.cols; j++) {
        grad_b(0, j) = grad_output(0, j);
    }

    // Gradient w.r.t input: grad_output * W^T
    Tensor W_T(W.cols, W.rows);
    for (int i = 0; i < W.rows; i++) {
        for (int j = 0; j < W.cols; j++) {
            W_T(j, i) = W(i, j);
        }
    }

    Tensor grad_input = matmul(grad_output, W_T);
    return grad_input;
}

// Update weights
void Dense::update_weights(float lr) {
    for (int i = 0; i < W.rows; i++) {
        for (int j = 0; j < W.cols; j++) {
            W(i, j) -= lr * grad_W(i, j);
        }
    }

    for (int j = 0; j < b.cols; j++) {
        b(0, j) -= lr * grad_b(0, j);
    }
}
