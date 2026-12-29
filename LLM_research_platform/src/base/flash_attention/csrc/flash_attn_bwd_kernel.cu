#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <torch/extension.h>
#include"flash_attn.h"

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
  int N_q,
  int N_kv,
  int Tr
){
    // x is column index, y is column index
    // initiate shared memory and register:
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bid_x = blockIdx.x;  // B
    int bid_y = blockIdx.y;  // H
    int bid_z = blockIdx.z;  // N

    constexpr int Br_over_bdy = Br / BLOCK_DIM_Y;
    constexpr int Bc_over_bdx = Bc / BLOCK_DIM_X;
    constexpr int d_over_bdy = D / BLOCK_DIM_Y;
    constexpr int d_over_bdx = D / BLOCK_DID_X; 

    // shared memory
    extern __shared__ char smem[];
    bf16* Q = reinterpret_cast<bf16*>(smem);  //bf16  Q[Br][D]: Q[i][j] => Q[i * D + j]
    bf16* V = Q + Br * D; // bf16  V[Bc][D]: V[i][j] => V[i * D + j];
    bf16* K = V + Bc * D; // bf16  K[Bc][D]: K => K[i * D + j];
    float* dO = reinterpret_cast<float*>(K + Bc * D)//float dO[Br][D]: => dO[i][j] => dO[i * D + j]; 
    float* L = dO + Br * D; // float L[Br];
    float* D  = L + Br; // float  D[Br];
    float* P = D + Br; //share with dS float  P[Br][Bc]: P[i][j]: => P[i * Bc + j]  

    // register
    float dK[Bc_over_bdx][d_over_bdy]; 
    float dV[Bc_over_bdx][d_over_bdy];

    //offsets for loading K,V
    int head = bid_x * H + bid_y;
    int q0_x = bid_z * Bc;
    int q0_y = bid_z * Br;
    int r0 = tid_y * Br_over_y;
    int c0 = tid_x * Bc_over_x;

    // load K and V to shared memory
    for (int i = tid_x; i < Bc; i += BLOCK_DIM_X){
      for (int j = tid_y; j < D; tid_y += BLOCK_DIM_Y){
        K[i * D + j] = K_ptr[(head * N_kv + q0_x + i) * D + j];
        V[i * D + j] = V_ptr[(head * N_kv * q0_x + i) * D + j];
      }
    }
    
    // dO, L, D
    for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
      D[i] = 0.0f;
      L[i] = L_ptr[(head * N_q + i) * D + i];
      float Di = 0.0f;
      for (int j = tid_x; j < D; j += BLOCK_DIM_X){
        dO[i * D + j] = __bfloat162float(dO_ptr[(head * N_q + q0_y + i) * D + j]);
        Di += dO[i * D + j] * O[(head * N_q + q0_y + i) * D + j];
      }
      // use atomicAdd because the summation is done in difference SMs
      atomicAdd(D + i, Di);
    }

    __syncthreads__();

    // initiate dK and dV
    for (int i = 0; i < Bc_over_bdx; ++i){
      for (int j = 0; j < d_over_bdy; ++j){
        dK[i][j] = 0.0f;  
        dV[i][j] = 0.0f;
      }  
    }

    // loop over Q blocks, calculalte dV,dK,dQ
    for (int t = 0; t < Tr; ++t){
      // load Q to shared memroy
      for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
  	    for(int j = tid_x; j < D; j += BLOCK_DIM_X){
 	        Q[i * D + j] = Q_ptr[(head * N_q + t * Br + i) * D + j];
        }
      }
      __syncthreads__();

      // calculate P
      for (int j = tid_x; j < Bc; j += BLOCK_DIM_X){
        for (int i = tid_y; i < Br: i += BLOCK_DIM_Y){
          float S_ij = 0.0f;
          for (int l = 0; l < D; ++l):
            S_ij += Q[i * D + l] * K[j * D + l];
          }
          P[i][j] = expf(S_ij - L[i]);
      } 
      __syncthreads__(); 
        
      // calcualte dV
      for (int i = 0; i < Bc_over_x; ++i){
	      for (int j = 0; j < d_over_y; ++j){	
          float P_dO = 0.0f; 
          for (int k = 0; k < Br; ++k){
	          P_dO += P[k * Bc + c0 + i]* dO[k * D + r0 + j];
          }
          dV[i][j] += P_dO;
        }
      }
      __synthreads__();  
    
      // reuse the shared_memory for P to store dS
      float *dS = P    
      for (int i = tid_y; i < Br; i += BLOCK_DIM_Y){
        for (int j = tid_x; j < Bc; j += BLOCK_DIM_X){
	        float dO_V = 0.0f;
	        for (int k = 0; k < D; ++k){
            dO_V += dO[i * D + k] * V[j * D + k]; 
          }  
          dS[i][j] = P[i * Bc + j] * (dO_V - D[i]);
        }
      } 
      __syncthreads__();

      // update dQ atomically 
      for (int i = 0; i < Br_over_y; ++i){
        for (int j = 0; j < d_over_x; ++j){
          float dS_K = 0.0f; 
          for (int k = 0; k < Bc: ++k){
            dS_k += dS[(r0 + i) * bC + k] * K[k * D + c0 + j];
          }
          // write into HBM atomically  
          accomicAdd(dQ_ptr + (head * N_q + t * Br + r0 + i) * D + c0 + j, dS_k); 
        }
      }
      
      // calculate dK
      for (int i = 0; i < Bc_over_x; ++i){
        for(int j = 0; j < d_over_y; ++j){
          float dS_K = 0.0f;
          for (int k = 0; k < Br; ++k){
            dS_K += dS[k * D + c0 + i] * Q[k * D + r0 + j];
          }
          dK[i][j] += dS_K; 
        }
      }
    }

    // Write dK and dV into HBM
    for (int i = 0 ; i < Bc_over_x; ++i){
      for (int j = 0; j < Br_over_y; ++j){
        dV_ptr[(head * N_kv + q0_x + i) * D + r0 + j] = dV[i][j];
        dK_ptr[(head * N_kv + q0_x + i) * D + r0 + j] = dL[i][j];
      }
    }
  }

void launch_backward_cuda(
    const torch::Tensor& q,
    const torch::Tensor& k,
    const torch::Tensor& v,
    const torch::Tensor& o,
    const torch::Tensor& lse,
    torch::Tensor& dO,
    torch::Tensor& dQ,                  
    torch::Tensor& dK,
    torch::Tensor& dV,
    int B,
    int H,
    int N_q,
    int N_kv
) {
    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream();   

    dim3 grid(B, H, (N_kv + Bc - 1) / Bc);
    
    dim3 block(BLOCK_DIM_X, BLOCK_DIM_Y);

    int Tr = (Nr + Br - 1) / Br;

    const bf16 *Q = reinterpret_cast<const bf16*>(q.data_ptr<at::BFloat16>());
    const bf16 *K = reinterpret_cast<const bf16*>(k.data_ptr<at::BFloat16>());
    const bf16 *V = reinterpret_cast<const bf16*>(v.data_ptr<at::BFloat16>());
    const bf16 *O = reinterpret_cast<const bf16*>(o.data_ptr<at::BFloat16>());
    const float *lse = lse.data_ptr<float>();
    const float *dO = reinterpret_cast<const bf16*>(grad_o.data_ptr<at::BFloat16>();
    const float *dQ = grad_q.data_ptr<float>();
    const float *dK = grad_q.data_ptr<float>();
    const float *dV = grad_v.data_ptr<float>();

    flash_attn_backward_kernel<scalar_t>
        <<<grid, block, 0, stream>>>(
            Q, K, V,
            O, dO, lse,
            dQ, dK, dV,
            N_kv, Tr
        );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
