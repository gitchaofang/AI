#include<cuda_bf16.h>
#include<math>
#include<torch/extension.h>
#include"flash_attn.h"

using bf16 = __nv_bfloat16;

extern "C" __global__ void flash_attn_forward_kernel(
    bf16* out,
    bf16* out_l,
    const bf16* Q_ptr,
    const bf16* V_ptr,
    const bf16* K_ptr,
    const float scaling,
    int B,
    int H,
    int N_q
    int Tc
){
    // x is row indesx, y is column index.
    //initiate shared memory and register:
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bdx = blockDim.x;
    int bdy = blockDim.y;
    int bid_x = blockIdx.x;  // B
    int bid_y = blockId.y;   // H  
    int bid = blockIdx.z;    // N
    int Br_over_bdy = Br / bdy;
    int d_over_bdx = D / bdx;
    int Bc_over_bdx = Bc / bdx;
    
    // shared memory
    __shared__ bf16 Q[Br][D];
    __shared__ bf16 V[Bc][D];
    __shared__ bf16 K[Bc][D];
    __shared__ float S[Br][Bc];

    // register
    float m[Br_over_bdy];
    float l[Br_over_bdy];
    float O[Br_over_bdy][d_over_bdx];

    // Load Q
    for (int i = tid_y; i < Br; i += bdy){
        for (int j = tid_x; j < D; j += bdx){
            Q[i][j] = Q_ptr[(bid * Br + i) * D + j];
        }
    }

    // initiate l, O and m
    for (int i = tid_y; i < Br_over_bdy; i += bdy){
        m[i] = 1e-30f;
        l[i] = 0.f;
        for (int j = tid_x; j < d_over_bdx; j += bdx){
            O[i][j] = 0.f;
        }
    }
    __syncthreads__();

    for (int t = 0; t < Tc; ++t){
        // load K, V
        for (int i = tid_y; i < Bc; i += bdy){
            for (int j = tid_x; j < D; j += bdx){
                V[i][j] = V_ptr[(t * Bc + i) * d + j];
                K[i][j] = K_ptr[(t * Bc + i) * d + j];
            }
        }
        
        // calculate S with scaling
        for (int i = tid_y; i < Br; i += bdx){
            for (int j = tid_x; j < Bc; j += bdy){
                float S_ij = 0.f;
                for (int k = 0; k < D; ++k){
                    S_ij += Q[i][k] * K[j][k];
                }
                S[i][j] = scaling * S_ij; 
            }
        }
        __syncthreads__();
        
        // update m, l and O
        for (int i = 0; i < Br_over_bdy; ++i){
            float rmax_s = 1e-30f;
            // rowmax of S
            for (int j = 0; j < Bc; ++j){
                rmax_s = std::max(rmax_s, S[i][j]);
            }
            float m_old = m[i];
            m[i] = max(m[i], rowmax_s);

            // rowsum of p
            float rsum_p = 0.f;
            float P_ij = 0.f;
            float pre_factor = expf(m_old - m[i]);
            l[i] *= pre_factor;
            for (int k = 0; k < d_over_bdx; ++k){
                O[i][k] /= pre_factor;
            }
            for (int j = 0; j < Bc; ++j){
                P_ij = expf(S[i][j] - m[i]);
                // update l
                l[i] += P_ij;
                // update O
                for (int k = 0; k < d_over_bdx; ++k){
                    O[i][k] += P_ij * V[j][k];
                }
            }
        }

    }

    // write O and l into HBM
    for (int i = 0; i < Br_over_bdy; ++i){
        out_l[(bid_x * H * N_q * Br + bid_y * N_q * Br + bid_z * Br + tid_y * Br_over_bdy + i)] = __float2bfloat16(m[i] + logf(l[i]));
        for(int j = 0; j < d_over_bdx; ++j){
            out[(bid_x * H * N_q * Br + bid_y * N_q * Br + bid * Br + tid_y * Br_over_bdy + i) * d + tid_x * D_over_bdx + j] = O[i][j] / l[i];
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

    bf16* O = reinterpret_cast<float*>(o.data_ptr<float>());
    bf16* LSE = reinterpret_cast<float*>(lse.data_ptr<float>());

    // 4. Get PyTorch's current CUDA stream.
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    float scaling = 1.0f / sqrtf(static_cast<float>(D));
    // 5. Launch CUDA kernel.
    flash_attn_forward_kernel<<<grid, block, 0, stream>>>(
        O, LSE, Q, V, K, scaling, B, H, N_q, Tc);

    // 6. Check launch errors.
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
