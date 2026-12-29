#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <tuple>

using namespace std;
using namespace at;

#define KTHREADS 128
#define TILE_Q 16
#define TILE_H 128

__device__ inline float sigmoidf_(float z) { return 1.0f / (1.0f + expf(-z)); }
__device__ inline float bcef_(float z, float t) { return fmaxf(z, 0.0f) - z * t + log1pf(expf(-fabsf(z))); }

tuple<Tensor, Tensor, Tensor, Tensor> mask_loss_fwd(
    cosnt Tensor& q, 
    cosnt Tensor& h, 
    cosnt Tensor& target,
    cosnt Tensor& hit_pad,
    double logit_scale
) {
    const int64_t queries = q.size(0);
    const int64_t hits = h.size(0);
    const int64_t emb_dim = h.size(1);
    auto options = q.options().dtype(kFloat);

    Tensor bce = empty({queries}, options);
    Tensor overlap = empty({queries}, options);
    Tensor psum = empty({queries}, options);
    Tensor tsum = empty({queries}, options);

    auto q_f = q.to(at::kFloat).contiguous();
    auto h_f = h.to(at::kFloat).contiguous();
    auto target_f = target.to(at::kFloat).contiguous();
    auto hit_pad_f = hit_pad.to(at::kFloat).contiguous();



    dim3 grid((queries + TILE_Q - 1) / TILE_Q, (hits + TILE_H - 1) / TILE_H);
    mask_loss_forward<<<grid, KTHREADS, 0, at::cuda::getCurrentCUDAStream()>>>(
        q_f.data_ptr<float>(),
        h_f.data_ptr<float>(),
        target_f.data_ptr<float>(),
        hit_pad_f.data_ptr<bool>(),
        queries, hits, emb_dim,
        static_cast<float>(scale),
        bce.data_ptr<float>(),
        overlap.data_ptr<float>(),
        psum.data_ptr<float>(),
        tsum.data_ptr<float>(),
    );

    return std::make_tuple(bce, overlap, psum, tsum); 
}

__global__ void mask_loss_forward(
    const float* q,
    const float* h,
    const float* target,
    const bool* pad,
    const int64_t queries,
    const int64_t hits,
    const int64_t emb_dim,
    const float scale,
    float* bce,
    float* overlap,
    float* psum,
    float* tsum
    ){
    
    const int hit = blockIdx.y * TILE_H + threadIdx.x;
    const int query_start = blockIdx.x * TILE_Q;
    
    __shared__ float s_bce[KTHREADS];
    __shared__ float s_psum[KTHREADS];
    __shared__ float s_tsum[KTHREADS];
    __shared__ float s_overlap[KTHREADS];
    
    for(int i = query_start; i<query_start+TILE_Q; i++){
        if(i>=queries) break;
        float bce_v = 0, ov_v = 0, p_v = 0, t_v = 0;
        if(hit <hits && pad[hit]){
            float dot_prod=0;
            for(int j=0; j<emb_dim; j++){
                dot_prod += q[i * emb_dim + j] * h[hit * emb_dim + j];
            }
            dot_prod *= scale;
            float t = target[i*hits + hit];
            float p = sigmoidf_(dot_prod);
            bce_v = bcef_(dot_prod, t);

            p_v = p;
            t_v = t;
            ov_v = p * t;
        }

        s_bce[threadIdx.x] = bce_v;
        s_psum[threadIdx.x] = p_v;
        s_tsum[threadIdx.x] = t_v;
        s_overlap[threadIdx.x] = ov_v;
        __syncthreads();

        for(int j=KTHREADS/2; j>0; j/=2){
            if (threadIdx.x<j){
                s_bce[threadIdx.x] += s_bce[threadIdx.x + j];
                s_psum[threadIdx.x] += s_psum[threadIdx.x + j];
                s_tsum[threadIdx.x] += s_tsum[threadIdx.x + j];
                s_overlap[threadIdx.x] += s_overlap[threadIdx.x + j];
            }
            __syncthreads();
        }

        if (threadIdx.x == 0){
            atomicAdd(&bce[i], s_bce[0]);
            atomicAdd(&psum[i], s_psum[0]);
            atomicAdd(&tsum[i], s_tsum[0]);
            atomicAdd(&overlap[i], s_overlap[0]);
        }
    }
    
}
