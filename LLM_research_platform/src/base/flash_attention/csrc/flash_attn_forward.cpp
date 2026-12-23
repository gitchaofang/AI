
#include "flash_attn.h"

#include <ATen/cuda/CUDAGuard.h>

std::vector<torch::Tensor> flash_attn_forward(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
) {
    TORCH_CHECK(q.is_cuda(), "Q must be CUDA");
    TORCH_CHECK(k.is_cuda(), "K must be CUDA");
    TORCH_CHECK(v.is_cuda(), "V must be CUDA");

    TORCH_CHECK(q.dim() == 4, "Q must have shape [B,H,N,D]");
    TORCH_CHECK(k.dim() == 4 , "K must have shape [B,H,N,D]");
    TORCH_CHECK(v.dim() == 4 , "V must have shape [B,H,N,D]");
    
    TORCH_CHECK(q.is_contiguous(), "Q must be contiguous");
    TORCH_CHECK(k.is_contiguous(), "K must be contiguous");
    TORCH_CHECK(v.is_contiguous(), "V must be contiguous");

    TORCH_CHECK(q.scalar_type() == k.scalar_type(),
                "Q and K dtype mismatch");
    TORCH_CHECK(q.scalar_type() == v.scalar_type(),
                "Q and V dtype mismatch");

    TORCH_CHECK(q.device() == k.device() &&
                q.device() == v.device(),
                "Q, K, V must be on the same device");
    TORCH_CHECK(D == q.size(3), "Head dimension mismatch");

    TORCH_CHECK(
        q.scalar_type() == torch::kBFloat16 ,
        "Input dtypes: BF16"
    );


    const int B = q.size(0);
    const int H = q.size(1);
    const int N_q = q.size(2);
    const int N_kv = k.size(2);

    c10::cuda::CUDAGuard device_guard(q.device());

    torch::Tensor out = torch::empty_like(q);

    torch::Tensor lse = torch::empty(
        {B, H, N_q},
        q.options()
    );

    launch_forward_cuda(
        q, k, v, out, lse, B, H, N_q, N_kv
    );

    return {out, lse};
}
