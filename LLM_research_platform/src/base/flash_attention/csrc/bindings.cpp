#include "flash_attn.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "forward",
        &flash_attn_forward,
        "FlashAttention forward"
    );

    m.def(
        "backward",
        &flash_attn_backward,
        "FlashAttention backward"
    );
}

