#pragma once

#include <torch/extension.h>
#include <vector>

inline constexpr int D = 64 ;
inline constexpr int Br = 16;
inline constexpr int Bc = 32;
inline constexpr int BLOCK_DIM_X = 32;
inline constexpr int BLOCK_DIM_Y = 16;

// Forward host function
std::vector<torch::Tensor> flash_attn_forward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v
);

// Backward host function
std::vector<torch::Tensor> flash_attn_backward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& out,
    const torch::Tensor& lse,
    const torch::Tensor& grad_out
);

// Forward CUDA launcher
void launch_forward_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    torch::Tensor& o,
    torch::Tensor& lse,
    int B,
    int H,
    int N_q,
    int N_kv
);

// Backward CUDA launcher
void launch_backward_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& o,
    const torch::Tensor& lse,
    const torch::Tensor& dO,
    torch::Tensor& dQ,                  
    torch::Tensor& dK,
    torch::Tensor& dV,
    int B,
    int H,
    int Nr,
    int Nc
);
