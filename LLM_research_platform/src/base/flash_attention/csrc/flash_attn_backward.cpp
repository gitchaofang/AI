#include "flash_attn.h"
#include <ATen/cuda/CUDAGuard.h>

std::vector<torch::Tensor> flash_attn_backward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& out,
    const torch::Tensor& lse,
    const torch::Tensor& grad_out
) {
    for (const auto& x : {q, k, v, out, grad_out}) {
        TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 4 &&
                    x.size(3) == D && x.scalar_type() == torch::kBFloat16,
                    "Inputs must be contiguous CUDA BF16 [B,H,N,D]");
    }
    TORCH_CHECK(k.sizes() == v.sizes(), "K/V shape mismatch");
    TORCH_CHECK(q.size(0) == k.size(0) && q.size(1) == k.size(1), "B/H mismatch");
    TORCH_CHECK(out.sizes() == q.sizes() && grad_out.sizes() == q.sizes(),
                "O and dO must match Q");

    const int B = q.size(0), H = q.size(1), N_q = q.size(2), N_kv = k.size(2);

    TORCH_CHECK(lse.is_cuda() && lse.is_contiguous() &&
                lse.scalar_type() == torch::kFloat &&
                lse.sizes() == torch::IntArrayRef({B, H, N_q}),
                "LSE must be contiguous CUDA FP32 [B,H,N_q]");

    c10::cuda::CUDAGuard device_guard(q.device());

    auto opts = q.options().dtype(torch::kFloat);
    torch::Tensor dq = torch::zeros(q.sizes(), opts);
    torch::Tensor dk = torch::zeros(k.sizes(), opts);
    torch::Tensor dv = torch::zeros(v.sizes(), opts);

    launch_backward_cuda(q, k, v, out, lse, grad_out, dq, dk, dv, B, H, N_q, N_kv);

    return {dq, dk, dv};
}
