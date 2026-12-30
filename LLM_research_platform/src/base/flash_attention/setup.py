from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension
)

setup(
    name="my_flash_attn_cpp",

    ext_modules=[
        CUDAExtension(
            name="my_flash_attn_cpp",

            sources=[
                "csrc/bindings.cpp",
                "csrc/flash_attn_forward.cpp",
                "csrc/flash_attn_fwd_kernel.cu",   # was flash_attn_forward_kernel.cu
                "csrc/flash_attn_backward.cpp",
                "csrc/flash_attn_bwd_kernel.cu",   # was flash_attn_backward_kernel.cu
            ],

            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3"],
            },
        )
    ],

    cmdclass={
        "build_ext": BuildExtension
    }
)

