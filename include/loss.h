#pragma once
#include "tensor.h"

// Cross-entropy loss for single example
float cross_entropy(const Tensor& probs, int label);

// Gradient of cross-entropy w.r.t softmax output
Tensor cross_entropy_grad(const Tensor& probs, int label);
