#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <torch/extension.h>

#include "flash_attn.h"

using bf16 = __nv_bfloat16;

__global__ void flash_attn_forward_kernel(
    bf16* out,
    float* out_l,
    const bf16* Q_ptr,
    const bf16* V_ptr,
    const bf16* K_ptr,
    const float scaling,
    int B,
    int H,
    int N_q,
    int N_kv,
    int Tc
){
    // x is row indesx, y is column index.
    //initiate shared memory and register:
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bid_x = blockIdx.x;  // B
    int bid_y = blockIdx.y;  // H  
    int bid_z = blockIdx.z;  // N
    constexpr int Br_over_bdy = Br / BLOCK_DIM_Y;
    constexpr int d_over_bdx = D / BLOCK_DIM_X;
    constexpr int Bc_over_bdx = Bc / BLOCK_DIM_X;
    
    extern __shared__ char smem[];

    // shared memory
    bf16* Q = reinterpret_cast<bf16*>(smem); //bf16 Q[Br][D]: Q[i][j] => Q[i * D + j];
    bf16* V = Q + Br * D; // bf16 V[Bc][D]: V[i][j] => V[i * D + j];
    bf16* K = V + Bc * D; // bf16 K[Bc][D]: K[i][j] => K[i * D + j]
    float* S = reinterpret_cast<float*>(K + Bc * D); // float S[Br][Bc]: S[i][j] => S[i * Bc + j] 

    // register
    float m[Br_over_bdy];
    float l[Br_over_bdy];
    float O[Br_over_bdy][d_over_bdx];
    
    // offsets for loading Q
    int head = bid_x * H + bid_y;
    int q0 = bid_z * Br;
    int r0 = tid_y * Br_over_bdy;
    int c0 = tid_x * d_over_bdx;

    // set a float minimum
    float float_min = -INFINITY;

    // Load Q
    for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
        for (int j = tid_x; j < D; j += BLOCK_DIM_X){
            Q[i * D + j] = q0 + i < N_q 
            ? Q_ptr[(head * N_q + q0 + i) * D + j] : __float2bfloat16(0.f);
        }
    }

    __syncthreads();
    
    // initiate l, O and m
    for (int i = 0; i < Br_over_bdy; ++i){
        m[i] = float_min;
        l[i] = 0.f;
        for (int j = 0; j < d_over_bdx; ++j){
            O[i][j] = 0.f;
        }
    }

    for (int t = 0; t < Tc; ++t){
        // load K, V
        int k0 = t * Bc;
        for (int i = tid_y; i < Bc; i += BLOCK_DIM_Y){
            for (int j = tid_x; j < D; j += BLOCK_DIM_X){
                bool ok = k0 + i < N_kv;
                int idx = (head * N_kv + k0 + i) * D + j;
                V[i * D + j] = ok ? V_ptr[idx] : __float2bfloat16(0.f);
                K[i * D + j] = ok ? K_ptr[idx]: __float2bfloat16(0.f);
            }
        }
        __syncthreads();
        
        // calculate S with scaling
        for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
            for (int j = tid_x; j < Bc; j += BLOCK_DIM_X){
                float S_ij = 0.f;
                for (int k = 0; k < D; ++k){
                    S_ij += __bfloat162float(Q[i * D + k]) * __bfloat162float(K[j * D + k]);
                }
                S[i * Bc + j] = k0 + j < N_kv ? scaling * S_ij : float_min; 
            }
        }
        __syncthreads();
        
        // update m, l and O
        for (int i = 0; i < Br_over_bdy; ++i){
            int r = r0 + i;
            float m_new = m[i];
            // rowmax of S
            for (int j = 0; j < Bc; ++j) m_new = fmaxf(m_new, S[r * Bc + j]);
            
            float alpha = expf(m[i] - m_new);
            l[i] *= alpha;
            for (int k = 0; k < d_over_bdx; ++k) O[i][k] *= alpha;
            
            // rowsum of p
            for (int j = 0; j < Bc; ++j){
                float P_ij = expf(S[r * Bc + j] - m_new);
                l[i] += P_ij;
                // update O
                for (int k = 0; k < d_over_bdx; ++k) O[i][k] += P_ij * __bfloat162float(V[j * D + c0 + k]);
            }
            m[i] = m_new;
        }
        __syncthreads();
    }

    // write O and l into HBM
    for (int i = 0; i < Br_over_bdy; ++i){
        if(q0 + r0 + i >= N_q) break;
        int row = head * N_q + q0 + r0 + i;
        if(tid_x == 0) out_l[row] = m[i] + logf(l[i]);
        for(int j = 0; j < d_over_bdx; ++j){
            out[row * D + c0 + j] = __float2bfloat16(O[i][j] / l[i]);
        }
    }
}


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
) {
    // 1. Configure CUDA grid.
    dim3 grid(B, H, (N_q + Br - 1) / Br);
    int Tc = (N_kv + Bc - 1) / Bc;

    // 2. Configure threads per block.
    // Illustrative configuration only.
    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);

    // 3. Get CUDA pointers.
    const bf16* Q = reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>());
    const bf16* K = reinterpret_cast<const bf16*>(k.data_ptr<at::BFloat16>());
    const bf16* V = reinterpret_cast<const bf16*>(v.data_ptr<at::BFloat16>());

    bf16* O = reinterpret_cast<bf16*>(o.data_ptr<at::BFloat16>());
    float* LSE = lse.data_ptr<float>();

    // 4. Get PyTorch's current CUDA stream.
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    float scaling = 1.0f / sqrtf(static_cast<float>(D));
    // 5. Launch CUDA kernel.
    constexpr size_t shared_mem_bytes =
        Br * D * sizeof(bf16)
        + Bc * D * sizeof(bf16)
        + Bc * D * sizeof(bf16)
        + Br * Bc * sizeof(float);
    
    flash_attn_forward_kernel<<<grid, block, shared_mem_bytes, stream>>>(
        O, LSE, Q, V, K, scaling, B, H, N_q, N_kv, Tc);

    // 6. Check launch errors.
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
