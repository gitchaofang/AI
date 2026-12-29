#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cuda_runtime.h>
#include "flash_attn.h"

using bf16 = __nv_bfloat16;

__global__ void flash_attn_backward_kernel(
  const bf16 *Q_ptr,
  const bf16 *K_ptr,
  const bf16 *V_ptr,
  const bf16 *O_ptr,
  const bf16 *dO_ptr,
  const float *L_ptr,
  float* dQ_ptr,
  float* dK_ptr,
  float* dV_ptr,
  int H,
  int N_q,
  int N_kv,
  int Tr
){
    // initiate shared memory and register:
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bid_x = blockIdx.x;  // B
    int bid_y = blockIdx.y;  // H
    int bid_z = blockIdx.z;  // N

    constexpr int Br_over_bdy = Br / BLOCK_DIM_Y;
    constexpr int Bc_over_bdx = Bc / BLOCK_DIM_X;
    constexpr int d_over_bdy = D / BLOCK_DIM_Y;
    constexpr int d_over_bdx = D / BLOCK_DIM_X; 

    // shared memory
    extern __shared__ char smem[];
    bf16* Q = reinterpret_cast<bf16*>(smem);  // Q[Br][D]
    bf16* V = Q + Br * D;                     // V[Bc][D]
    bf16* K = V + Bc * D;                     // K[Bc][D]
    float* dO = reinterpret_cast<float*>(K + Bc * D);  // FIX: missing ;
    float* L = dO + Br * D;                   // L[Br]
    float* Dsum = L + Br;                     // FIX: "D" hid the constant D
    float* P = Dsum + Br;                     // P[Br][Bc], shared with dS

    // register
    float dK[Bc_over_bdx][d_over_bdy];
    float dV[Bc_over_bdx][d_over_bdy];

    // offsets
    int head = bid_x * H + bid_y;
    int q0_x = bid_z * Bc;
    int r0 = tid_y * d_over_bdy;       // d offset for dK, dV
    int c0 = tid_x * Bc_over_bdx;      // Bc offset for dK, dV
    int q_r0 = tid_y * Br_over_bdy;    // dQ needs its own offsets
    int q_c0 = tid_x * d_over_bdx;
    float scaling = 1.0f / sqrtf(static_cast<float>(D));
    bf16 zero = __float2bfloat16(0.f);

    // load K and V to shared memory
    for (int i = tid_x; i < Bc; i += BLOCK_DIM_X){
      for (int j = tid_y; j < D; j += BLOCK_DIM_Y){    
        bool ok = q0_x + i < N_kv;                     // last partial tile
        int idx = (head * N_kv + q0_x + i) * D + j; 
        K[i * D + j] = ok ? K_ptr[idx] : zero;
        V[i * D + j] = ok ? V_ptr[idx] : zero;
      }
    }

    // initiate dK and dV
    for (int i = 0; i < Bc_over_bdx; ++i){
      for (int j = 0; j < d_over_bdy; ++j){
        dK[i][j] = 0.0f;
        dV[i][j] = 0.0f;
      }
    }

    // loop over Q blocks, calculate dV, dK, dQ
    for (int t = 0; t < Tr; ++t){
      // load Q, dO, L to shared memory 
      for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
        bool ok = t * Br + i < N_q;
        int row = head * N_q + t * Br + i;
        Dsum[i] = 0.0f;
        L[i] = ok ? L_ptr[row] : 0.0f;                
        for (int j = tid_x; j < D; j += BLOCK_DIM_X){
          Q[i * D + j] = ok ? Q_ptr[row * D + j] : zero;
          dO[i * D + j] = ok ? __bfloat162float(dO_ptr[row * D + j]) : 0.0f;
        }
      }
      __syncthreads();  // zero Dsum before any atomicAdd

      // D = sum(O * dO) per row
      for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
        if (t * Br + i >= N_q) break;
        int row = head * N_q + t * Br + i;
        float Di = 0.0f;
        for (int j = tid_x; j < D; j += BLOCK_DIM_X){
          Di += dO[i * D + j] * __bfloat162float(O_ptr[row * D + j]);
        }
        atomicAdd(Dsum + i, Di);
      }
      __syncthreads();

      // calculate P
      for (int j = tid_x; j < Bc; j += BLOCK_DIM_X){
        for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
          float S_ij = 0.0f;
          for (int l = 0; l < D; ++l){
            S_ij += __bfloat162float(Q[i * D + l]) * __bfloat162float(K[j * D + l]);
          }
          bool ok = t * Br + i < N_q && q0_x + j < N_kv;
          P[i * Bc + j] = ok ? expf(scaling * S_ij - L[i]) : 0.0f;
        }
      }
      __syncthreads();

      // calculate dV
      for (int i = 0; i < Bc_over_bdx; ++i){
        for (int j = 0; j < d_over_bdy; ++j){
          float P_dO = 0.0f;
          for (int k = 0; k < Br; ++k){
            P_dO += P[k * Bc + c0 + i] * dO[k * D + r0 + j];
          }
          dV[i][j] += P_dO;
        }
      }
      __syncthreads();

      // reuse the shared memory for P to store dS
      float *dS = P;
      for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
        for (int j = tid_x; j < Bc; j += BLOCK_DIM_X){
          float dO_V = 0.0f;
          for (int k = 0; k < D; ++k){
            dO_V += dO[i * D + k] * __bfloat162float(V[j * D + k]);
          }
          dS[i * Bc + j] = P[i * Bc + j] * (dO_V - Dsum[i]);
        }
      }
      __syncthreads();

      // update dQ atomically
      for (int i = 0; i < Br_over_bdy; ++i){
        if (t * Br + q_r0 + i >= N_q) break;
        for (int j = 0; j < d_over_bdx; ++j){
          float dS_K = 0.0f;
          for (int k = 0; k < Bc; ++k){
            dS_K += dS[(q_r0 + i) * Bc + k] * __bfloat162float(K[k * D + q_c0 + j]);
          }
          atomicAdd(dQ_ptr + (head * N_q + t * Br + q_r0 + i) * D + q_c0 + j,
                    scaling * dS_K);
        }
      }

      // calculate dK
      for (int i = 0; i < Bc_over_bdx; ++i){
        for (int j = 0; j < d_over_bdy; ++j){
          float dS_Q = 0.0f;
          for (int k = 0; k < Br; ++k){
            dS_Q += dS[k * Bc + c0 + i] * __bfloat162float(Q[k * D + r0 + j]);  // FIX: stride Bc
          }
          dK[i][j] += dS_Q;
        }
      }
      __syncthreads();  // FIX: finish before the next t overwrites Q, dO, P
    }

    // Write dK and dV into HBM
    for (int i = 0; i < Bc_over_bdx; ++i){
      if (q0_x + c0 + i >= N_kv) break;
      for (int j = 0; j < d_over_bdy; ++j){
        int idx = (head * N_kv + q0_x + c0 + i) * D + r0 + j;  // FIX: + c0
        dV_ptr[idx] = dV[i][j];
        dK_ptr[idx] = scaling * dK[i][j];
      }
    }
}

void launch_backward_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& o,
    const torch::Tensor& lse,
    const torch::Tensor& dO,  
    torch::Tensor& dQ,
    torch::Tensor& dK,
    torch::Tensor& dV,
    int B,
    int H,
    int N_q,
    int N_kv
) {
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    dim3 grid(B, H, (N_kv + Bc - 1) / Bc);
    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);

    int Tr = (N_q + Br - 1) / Br;

    const bf16 *Q = reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>());
    const bf16 *K = reinterpret_cast<const bf16*>(k.data_ptr<at::BFloat16>());
    const bf16 *V = reinterpret_cast<const bf16*>(v.data_ptr<at::BFloat16>());
    const bf16 *O = reinterpret_cast<const bf16*>(o.data_ptr<at::BFloat16>());
    const bf16 *dO_data = reinterpret_cast<const bf16*>(dO.data_ptr<at::BFloat16>());
    const float *L = lse.data_ptr<float>();
    float *dQ_data = dQ.data_ptr<float>();
    float *dK_data = dK.data_ptr<float>();
    float *dV_data = dV.data_ptr<float>();

    size_t smem_bytes = (Br + 2 * Bc) * D * sizeof(bf16)
                      + (Br * D + 2 * Br + Br * Bc) * sizeof(float);

    flash_attn_backward_kernel<<<grid, block, smem_bytes, stream>>>(
        Q, K, V, O, dO_data, L, dQ_data, dK_data, dV_data, H, N_q, N_kv, Tr);

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
