from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_CSRC = Path(__file__).parent / "csrc"

my_flash_attn_cpp = load(
    name="my_flash_attn_cpp",
    sources=[str(_CSRC / f) for f in (
        "bindings.cpp",
        "flash_attn_forward.cpp", "flash_attn_fwd_kernel.cu",
        "flash_attn_backward.cpp", "flash_attn_bwd_kernel.cu",
    )],
)


class FlashAttentionFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, k, v, causal=False):
        out, lse = my_flash_attn_cpp.forward(q, k, v)
        ctx.save_for_backward(q, k, v, out, lse)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        q, k, v, out, lse = ctx.saved_tensors
        dq, dk, dv = my_flash_attn_cpp.backward(
            q, k, v, out, lse, grad_out.contiguous()
        )
        return dq, dk, dv, None


def flash_attention(q, k, v, causal=False):
    if causal:
        raise NotImplementedError("Causal masking isn't in the CUDA kernels yet")
    return FlashAttentionFunction.apply(
        q.contiguous(), k.contiguous(), v.contiguous(), causal
    )

