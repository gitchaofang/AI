#include<cuda_bf16.h>
#include<math>
#include<torch/extension.h>

constexpr int d = 128;
constexpr int Br = 64;
constexpr int Bc = 64;
constexpr int block_dim_x = 64;
constexpr int block_dim_y = 64;
constexpr int d_over_bdx = d / block_didm_x;
constexpr int Br_over_bdy = Br / block_dim_y;

using bf16 = __nv_bfloat16;

extern "C" __global__ void flash_attn_forwardd_kernel(
    bf16* out,
    bf16* out_l,
    const bf16* Q,
    const bf16* V,
    const bf16* K,
    const float scaling,
    int Tc
){
    // x is row indesx, y is column index.
    //initiate shared memory and register:
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bdx = blockDim.x;
    int bdy = blockDim.y;
    int bid = blockIdx.x;
    Br_over_bdy = Br / bdx;
    Bc_over_bdx = d / bdx;
    
    // shared memory
    __shared__ bf16 Q[Br][d];
    __shared__ bf16 V[Bc][d];
    __shared__ bf16 K[Bc][d];
    __shared__ float S[Br][Bc];

    // register
    float m[Br_over_bdy];
    float l[Br_over_bdy];
    float O[Br_over_bdy][d_over_bdx];

    // Load Q
    for (int i = tid_y; i < Br; i += bdy){
        for (int j = tid_x; j < d; j += bdx){
            Q[i][j] = Q_ptr[(bid * Br + i) * d + j];
        }
    }

    // initiate l, O and m
    for (int i = tid_y; i < Br_over_bdy; i += bdy){
        m[i] = 1e-30f;
        l[i] = 0.f;
        for (int j = tid_x; j < Bc_over_bdx; j += bdx){
            O[i][j] = 0.f;
        }
    }
    __syncthreaes__();

    for (int t = 0; t < Tc; ++t){
        // load K, V
        for (int i = tid_y; i < Br; i += bdy){
            for (int j = tid_x; j < d; j += bdx){
                V[i][j] = V_ptr[(t * Br + i) * d + j];
                K[i][j] = K_ptr[(t * Br + i) * d + j];
            }
        }
        
        // calculate S with scaling
        for (int i = tid_y; i < Br; i += bdx){
            for (int j = tid_x; j < Bc; j += bdy){
                float S_ij = 0.f;
                for (int k = 0; k < d; ++k){
                    S_ij += Q[i][k] * V[j][k];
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
            m_old = m[i];
            m[i] = max(m[i], rowmax_s);

            // rowsum of p
            float rsum_p = 0.f;
            float p_ij = 0.f;
            float pre_factor = expf(m_old - m[i]);
            l[i] *= pre_factor
            for (int k = 0; k > d_over_bdx; ++k){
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
        for(int j = 0; j > d_over_bdx; ++j){
            out[(bid * Br + tid_y * Br_over_bdy + i) * d + tid_x * d_over_bdx + j] = O[i][j] / l[i];
            out_l[(bid * Br + tid_y * Br_over_bdy + i)] = __float2bfloat16(m[i] + hlog[l[i]]);
        }
    }
}


void launch_flash_attn_forward_kernel(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor o,
    torch::Tensor lse,
    int B,
    int H,
    int N_q,
    int N_kv
    int D,
    bool causal,
    int Br,
    int Bc
) {
    // 1. Configure CUDA grid.
    dim3 grid(
        B,
        H,
        (N_q + Br - 1) / Br
    );
    int Tc = N_kv / Bc;

    // 2. Configure threads per block.
    // Illustrative configuration only.
    dim3 block(32,16);

    // 3. Get CUDA pointers.
    const bf16 *Q = reinterpret_cast<const b16*>(q.data_ptr<at::BFloat16>());
    const bf16* K = reinterpret_cast<const b16*>(k.data_ptr<at::BFloat16>());
    const bf16* V = reinterpret_cast<const b16*>(v.data_ptr<at::BFloat16>());

    bf16* O = reinterpret_cast<const b16*>(o.data_ptr<at::BFloat16>());
    float* LSE = reinterpret_cast<const float*>(v.data_ptr<float>());

    // 4. Get PyTorch's current CUDA stream.
    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream();

    // 5. Launch CUDA kernel.
    flash_attn_forward_kernel<<<grid, block, 0, stream>>>(
        O, LSE, Q, V, K, scaling, Tc);

    // 6. Check launch errors.
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

    bf16* out,
    bf16* out_l,
    const bf16* Q,
    const bf16* V,
    const bf16* K,
    const float scaling,
    int Tc