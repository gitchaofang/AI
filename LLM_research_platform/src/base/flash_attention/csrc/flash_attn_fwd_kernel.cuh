#include<cuda_bf16.h>
template<typename T>
constexpr int d = 128
constexpr int Br = 64
constexpr int Bc = 64
constexpr int block_dim_x = 64
constexpr int block_dim_y = 64
constexpr int d_over_bdx = d / block_didm_x
constexpr int Br_over_bdy = Br / block_dim_y
extern "C" __global__ void flash_attn_forwardd_kernel(
	const 


){



}
