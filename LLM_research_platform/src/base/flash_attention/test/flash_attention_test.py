import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# flash_attn.py is one folder up
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flash_attn import flash_attention

B, H, D = 2, 4, 64
TOLERANCE = 0.02


def rand(n):
    return torch.randn(B, H, n, D, device="cuda", dtype=torch.bfloat16)


def run_case(n_q, n_kv):
    q, k, v = (rand(n).requires_grad_() for n in (n_q, n_kv, n_kv))
    # FP32 reference using the same input values
    ref_q, ref_k, ref_v = (x.detach().float().requires_grad_() for x in (q, k, v))

    out = flash_attention(q, k, v)
    out_ref = F.scaled_dot_product_attention(ref_q, ref_k, ref_v)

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


if __name__ == "__main__":
    test_flash_attention()

