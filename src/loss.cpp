#include "../include/loss.h"
#include <cmath>
#include <algorithm>

// Cross-entropy loss
float cross_entropy(const Tensor& probs, int label) {
    float p = std::max(probs(0, label), 1e-10f); // avoid log(0)
    return -std::log(p);
}

// Gradient of cross-entropy w.r.t softmax output
Tensor cross_entropy_grad(const Tensor& probs, int label) {
    Tensor grad(probs.rows, probs.cols);
    for (int j = 0; j < probs.cols; j++) {
        grad(0, j) = probs(0, j);
    }
    grad(0, label) -= 1.0f; // dL/dz_i = p_i - 1 for true class
    return grad;
}
