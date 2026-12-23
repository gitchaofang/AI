
#include "flash_attn.h"

#include <ATen/cuda/CUDAGuard.h>

std::vector<torch::Tensor> flash_attn_backward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& out,
    const torch::Tensor& lse,
    const torch::Tensor& grad_out,
) {
    TORCH_CHECK(q.is_cuda(), "Q must be CUDA");
    TORCH_CHECK(k.is_cuda(), "K must be CUDA");
    TORCH_CHECK(v.is_cuda(), "V must be CUDA");

    TORCH_CHECK(q.sizes() == k.sizes(), "K shape mismatch");
    TORCH_CHECK(q.sizes() == v.sizes(), "V shape mismatch");
    TORCH_CHECK(q.sizes() == out.sizes(), "O shape mismatch");
    TORCH_CHECK(q.sizes() == grad_out.sizes(),
                "dO shape mismatch");

    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() &&
                v.is_contiguous() && out.is_contiguous() &&
                grad_out.is_contiguous(),
                "All input tensors must be contiguous");

    TORCH_CHECK(lse.is_contiguous(), "LSE must be contiguous");
    TORCH_CHECK(lse.scalar_type() == torch::kFloat,
                "LSE must be FP32");

    TORCH_CHECK(q.scalar_type() == k.scalar_type() &&
                q.scalar_type() == v.scalar_type() &&
                q.scalar_type() == out.scalar_type() &&
                q.scalar_type() == grad_out.scalar_type(),
                "Input and gradient dtypes must match");

    c10::cuda::CUDAGuard device_guard(q.device());

    torch::Tensor dq = torch::empty_like(q);
    torch::Tensor dk = torch::empty_like(k);
    torch::Tensor dv = torch::empty_like(v);

    const int B = q.size(0);
    const int H = q.size(1);
    const int N_q = q.size(2);
    const int N_kv = k.size(2);

    launch_backward_cuda(
        q, k, v, out, lse, 
        grad_out, dq, dk, dv,
        B, H, Nq, Nkv
    );

    return {dq, dk, dv};
}
