import sys
from pathlib import Path
import time
import math

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# flash_attn.py is one folder up
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flash_attn import flash_attention

B, H, D = 2, 4, 64
TOLERANCE = 0.02

#def reference_attention(q, k, v):
#    scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
#    probs = torch.softmax(scores, dim=-1)

#    return probs @ v

def naive_matmul(A, B):
    # A: [B, H, M, K]
    # B: [B, H, K, N]
    batch, heads, M, K = A.shape
    N = B.shape[-1]

    C = torch.zeros(
        batch, heads, M, N,
        device=A.device,
        dtype=torch.float32
    )

    A = A.float()
    B = B.float()

    for i in range(M):
        for j in range(N):
            for k in range(K):
                C[:, :, i, j] += A[:, :, i, k] * B[:, :, k, j]

    return C


def reference_attention(q, k, v):
    D = q.shape[-1]

    scores = naive_matmul(q, k.transpose(-1, -2))
    scores = scores / math.sqrt(D)

    probs = torch.softmax(scores, dim=-1)

    out = naive_matmul(probs, v)

    return out
def rand(n):
    return torch.randn(B, H, n, D, device="cuda", dtype=torch.bfloat16)


def run_case(n_q, n_kv):
    q, k, v = (rand(n).requires_grad_() for n in (n_q, n_kv, n_kv))
    # FP32 reference using the same input values
    ref_q, ref_k, ref_v = (x.detach().float().requires_grad_() for x in (q, k, v))

    out = flash_attention(q, k, v)
    #with sdpa_kernel(SDPBackend.MATH):
    #  out_ref = F.scaled_dot_product_attention(ref_q, ref_k, ref_v)
    out_ref = reference_attention(ref_q, ref_k, ref_v)  
    dO = rand(n_q)
    out.backward(dO)
    out_ref.backward(dO.float())

    errors = {"out": (out.float() - out_ref).abs().max().item()}
    for name, x, ref in (("dQ", q, ref_q), ("dK", k, ref_k), ("dV", v, ref_v)):
        # relative error; the floor handles gradients that are exactly zero
        scale = ref.grad.abs().max().clamp_min(1e-3)
        errors[name] = ((x.grad.float() - ref.grad).abs().max() / scale).item()
    return errors


def test_flash_attention():
    torch.manual_seed(0)
    failed = []
    for n_q, n_kv in [(1, 1), (16, 32), (17, 33), (37, 75), (128, 128)]:
        errors = run_case(n_q, n_kv)
        ok = all(e < TOLERANCE for e in errors.values())  # NaN also fails
        report = "  ".join(f"{name}={e:.5f}" for name, e in errors.items())
        print(f"{'PASS' if ok else 'FAIL'}  N_q={n_q:<4} N_kv={n_kv:<4} {report}")
        if not ok:
            failed.append((n_q, n_kv))
    assert not failed, f"Failed cases: {failed}"


def time_ms(fn, warmup=5, repeats=20):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()  # wait for the GPU to finish
    return (time.perf_counter() - start) * 1000 / repeats


def benchmark(batch=8, heads=6):
    def make(n):
        return torch.randn(batch, heads, n, D, device="cuda", dtype=torch.bfloat16)

    print(f"\n{'N':>5} {'fwd mine':>10} {'fwd torch':>10} {'bwd mine':>10} {'bwd torch':>10}  (ms)")
    for n in (128, 512, 1024, 2048):
        q, k, v = (make(n).requires_grad_() for _ in range(3))
        dO = make(n)
        fwd, bwd = [], []
        # both get the same BF16 inputs
        for attention in (flash_attention, F.scaled_dot_product_attention):
            fwd.append(time_ms(lambda: attention(q, k, v)))
            out = attention(q, k, v)
            bwd.append(time_ms(
                lambda: torch.autograd.grad(out, (q, k, v), dO, retain_graph=True)))
        print(f"{n:>5} {fwd[0]:>10.3f} {fwd[1]:>10.3f} {bwd[0]:>10.3f} {bwd[1]:>10.3f}")


if __name__ == "__main__":
    test_flash_attention()
    benchmark()

