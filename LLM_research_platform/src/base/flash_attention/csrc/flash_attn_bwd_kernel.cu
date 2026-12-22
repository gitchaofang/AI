#include <cuda_bf16.h>
#include <math>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

constexpr int d = 128;
constexpr int Br = 32;
constexpr int Bc = 32;
constexpr int block_dim_x = 32;
constexpr int block_dim_y = 8;
constexpr int d_over_bdx = d / block_didm_x;
constexpr int Br_over_bdy = Br / block_dim_y;

using bf16 = __nv_bfloat16;

extern "C" __global__ void flash_attn_backward_kernel(
  const bf16 *Q_ptr,
  const bf16 *K_ptr,
  const bf16 *V_ptr,
  const bf16 *O_ptr,
  const bf16 *dO_ptr,
  const float *L_ptr,
  float* dQ_ptr,
  float* dK_ptr,
  float* dV_ptr,
  int Tr
){
    // x is column index, y is column index
    // initiate shared memory and register:
    int tid_x = threadIdx.x;
    int tid_y = threadIdx.y;
    int bdx = blockDim.x;
    int bdy = blockDim.y;
    int bid = blockIdx.x;
    int Br_over_bdy = Br / bdy;
    int Bc_over_bdx = Bc / bdx;
    int d_over_bdy = d / bdy;
    int d_over_bdx = d / bdx; 

    // shared memory
    __shared__ bf16  Q[Br][d];
    __shared__ bf16  V[Bc][d];
    __shared__ bf16  K[Bc][d];
    __shared__ float dO[Br][d]; 
    __shared__ float  L[Br];
    __shared__ float  D[Br];
    __shared__ float  P[Br][Bc]; // share with dS

    // register
    float dK[Bc_over_bdx][d_over_bdy]; 
    float dV[Bc_over_bdx][d_over_bdy];

    // load K and V to shared memory
    for (int i = tid_x; i < Bc; i += bdx){
      for (int j = tid_y; j < d; tid_y += bdy){
        K[i][j] = K_ptr[(bid * Bc + i) * d + j];
        V[i][j] = V_ptr[(bid * Bc + i) * d + j];
      }
    }
    
    // dO, L, D
    for (int i = tid_y; i < Br; i += bdy){
      D[i] = 0.0f;
      L[i] = L_ptr[bid * Br + i];
      float Di = 0.0f;
      for (int j = tid_x; j < d; j += bdx){
        dO[i][j] = dO_ptr[(bid * Br + i) * d + j];
        Di += dO[i][j] * O[(bid * Br + i) * d + j];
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
      for (int i = tid_y; i < Br; i += bdy){
  	    for(int j = tid_x; j < d; j += bdx){
 	        Q[i][j] = Q_ptr[(t * Br + i) * d + j];
        }
      }
      __syncthreads__();

      // calculate P
      for (int j = tid_x; j < Bc; ++bdx){
        for (int i = tid_y; i < Br: ++bdy){
          float S_ij = 0.0f;
          for (int l = 0; l < d; ++l):
            S_ij += Q[i][l] * K[j][l];
          }
          P[i][j] = expf(S_ij - L[i]);
      } 
      __syncthreads__(); 
        
      // calcualte dV
      for (int i = 0; i < Bc_over_x; ++i){
	      for (int j = 0; j < d_over_y; ++j){	
          float P_dO = 0.0f; 
          for (int k = 0; k < Br; ++k){
	          P_dO += P[k][tid_x * Bc_over_x + i]* dO[k][tid_y * d_over_y + j];
          }
          dV[i][j] += P_dO;
        }
      }
      __synthreads__();  
    
      // reuse the shared_memory for P to store dS
      float *dS = P    
      for (int i = tid_y; i < Br; i += bdy){
        for (int j = tid_x; j < Bc; j += bdx){
	        float dO_V = 0.0f;
	        for (int k = 0; k < d; ++d){
            dO_V += dO[i][k] * V[j][k]; 
          }  
          dS[i][j] = P[i][j] * (dO_V - D[i]);
        }
      } 
      __syncthreads__();

      // update dQ atomically 
      for (int i = 0; i < Br_over_y; ++i){
        for (int j = 0; j < d_over_x; ++j){
          float dS_K = 0.0f; 
          for (int k = 0; k < Bc: ++k){
            dS_k += dS[tid_y * Br_over_y + i][k] * K[k][tid_x * d_over_x + j];
          }
          // write into HBM atomically  
          accomicAdd(dQ_ptr + (t * Br + tid_y * Br_over_y + i) * d + tid_x * d_over_x + j, dS_K); 
        }
      }
      
      // calculate dK
      for (int i = 0; i < Bc_over_x; ++i){
        for(int j = 0; j < d_over_y; ++j){
          float dS_K = 0.0f;
          for (int k = 0; k < Br; ++k){
            dS_K += dS[k][tid_x * Bc_over_x + i] * Q[k][tid_y * d_over_y + j];
          }
          dK[i][j] += dS_K; 
        }
      }
    }

    // Write dK and dV into HBM
    for (int i = 0 ; i < Bc_over_x; ++i){
      for (int j = 0; j < Br_over_y; ++j){
        dV_ptr[(bid * Bc + tid_x * Bc_over_x + i) * d + tid_y * Br_over_y + j] = dV[i][j];
        dK_ptr[(bid * Bc + tid_x * Bc_over_x + i) * d + tid_y * Br_over_y + j] = dL[i][j];
      }
      }
    }
  }



void launch_flash_attn_backward_kernel(
    torch::Tensor q,
    torch::Tensor k,
    torch::Tensor v,
    torch::Tensor o,
    torch::Tensor lse,
    torch::Tensor grad_o,
    torch::Tensor grad_q,                  
    torch::Tensor grad_k,
    torch::Tensor grad_v,
    int B,
    int H,
    int Nr,
    int Nc,
    int D,
    bool causal,
    int Br,
    int Bc
) {
    cudaStream_t stream =
        at::cuda::getCurrentCUDAStream();   

    dim3 grid(
        (N + Bc - 1) / Bc,
        H,
        B
    );

    dim3 block(32,16);

    int Tr = Nr / Br;

    const bf16 *Q = reinterpret_cast<const b16*>(q.data_ptr<at::BFloat16>());
    const bf16 *K = reinterpret_cast<const b16*>(k.data_ptr<at::BFloat16>());
    const bf16 *V = reinterpret_cast<const b16*>(v.data_ptr<at::BFloat16>());
    const bf16 *O = reinterpret_cast<const b16*>(o.data_ptr<at::BFloat16>());
    const bf16 *lse = reinterpret_cast<const b16*>(lse.data_ptr<at::BFloat16>());
    const bf16 *dO = reinterpret_cast<const b16*>(grad_o.data_ptr<at::BFloat16>());
    const bf16 *dQ = reinterpret_cast<const b16*>(grad_q.data_ptr<at::BFloat16>());
    const bf16 *dK = reinterpret_cast<const b16*>(grad_q.data_ptr<at::BFloat16>());
    const bf16 *dV = reinterpret_cast<const b16*>(grad_v.data_ptr<at::BFloat16>());

    flash_attn_backward_kernel<scalar_t>
        <<<grid, block, 0, stream>>>(
            Q, K, V,
            O, dO, dQ, lse,
            dQ, dK, dV,
            Tr
        );

    C10_CUDA_KERNEL_LAUNCH_CHECK();
}


  const bf16 *Q_ptr,
  const bf16 *K_ptr,
  const bf16 *V_ptr,
  const bf16 *O_ptr,
  const bf16 *dO_ptr,
  const float *L_ptr,
  float* dQ_ptr,
  float* dK_ptr,
  float* dV_ptr,
  int Tr