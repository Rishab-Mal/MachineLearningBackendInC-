#pragma once
#include "tensor.h"

class Dense {
public:
    Tensor W;
    Tensor b;

    Tensor grad_W;
    Tensor grad_b;

    Tensor input_cache; // stores input from forward

    Dense(int in, int out);

    Tensor forward(const Tensor& x);
    Tensor backward(const Tensor& grad_output);
    void update_weights(float lr);
};
