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

    extern __shared__ float s_q[];

    int count = min(queries-query_start,(int64_t)TILE_Q) * emb_dim;

    for(int i = threadIdx.x; i < count; i += KTHREADS){
        s_q[i] = q[query_start * emb_dim + i];
    }
    __syncthreads();

    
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
                dot_prod += s_q[(i-query_start) * emb_dim + j] * h[j*hits + hit];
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

tuple<Tensor, Tensor, Tensor, Tensor> mask_loss_fwd(
    const Tensor& q, 
    const Tensor& h, 
    const Tensor& target,
    const Tensor& hit_pad,
    double logit_scale
) {
    const int64_t queries = q.size(0);
    const int64_t hits = h.size(0);
    const int64_t emb_dim = h.size(1);
    auto options = q.options().dtype(kFloat);

    Tensor bce = zeros({queries}, options);
    Tensor overlap = zeros({queries}, options);
    Tensor psum = zeros({queries}, options);
    Tensor tsum = zeros({queries}, options);

    auto q_f = q.to(at::kFloat).contiguous();
    auto h_f =  h.t().to(at::kFloat, false, false, at::MemoryFormat::Contiguous).contiguous();
    auto target_f = target.to(at::kFloat).contiguous();
    auto hit_pad_f = hit_pad.to(at::kBool).contiguous();



    dim3 grid((queries + TILE_Q - 1) / TILE_Q, (hits + TILE_H - 1) / TILE_H);
    mask_loss_forward<<<grid, KTHREADS, TILE_Q*emb_dim*sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
        q_f.data_ptr<float>(),
        h_f.data_ptr<float>(),
        target_f.data_ptr<float>(),
        hit_pad_f.data_ptr<bool>(),
        queries, hits, emb_dim,
        static_cast<float>(logit_scale),
        bce.data_ptr<float>(),
        overlap.data_ptr<float>(),
        psum.data_ptr<float>(),
        tsum.data_ptr<float>()
    );

    return std::make_tuple(bce, overlap, psum, tsum); 
}

__global__ void mask_loss_backward(
    const float* q,
    const float* h,
    const float* target,
    const bool* pad,
    const int64_t queries,
    const int64_t hits,
    const int64_t emb_dim,
    const float scale,
    const float* g_bce,
    const float* g_overlap,
    const float* g_psum,
    float* dq,
    float* dh
){
    const int hit = blockIdx.y * TILE_H + threadIdx.x;
    const int query_start = blockIdx.x * TILE_Q;

    extern __shared__ float s_q[];

    int count = min(queries-query_start,(int64_t)TILE_Q) * emb_dim;

    for(int i = threadIdx.x; i < count; i += KTHREADS){
        s_q[i] = q[query_start * emb_dim + i];
    }
    __syncthreads();

    __shared__ float s_w[TILE_Q][KTHREADS];

    for(int i = query_start; i<query_start+TILE_Q; i++){
        if(i>=queries) break;
        float w_acc = 0;
        if(hit <hits && pad[hit]){
            float dot_prod=0;
            for(int j=0; j<emb_dim; j++){
                dot_prod += s_q[(i-query_start) * emb_dim + j] * h[j*hits + hit];
            }
            dot_prod *= scale;
            float t = target[i*hits + hit];
            float p = sigmoidf_(dot_prod);
            
            w_acc = g_bce[i] * (p-t) + (g_overlap[i] * t + g_psum[i]) * p * (1.0f - p);
        }
        s_w[i-query_start][threadIdx.x] = w_acc;
    }
    __syncthreads();

    const int n_q = min(queries - query_start, (int64_t)TILE_Q);
    const int n_hits = min(hits - blockIdx.y * TILE_H, (int64_t)TILE_H);
    
    for (int i = threadIdx.x; i < n_q * emb_dim; i += KTHREADS) {
        float sumq = 0;
        for (int j = 0; j < n_hits; j ++){
            sumq += s_w[i/emb_dim][j] * h[hits * (i%emb_dim) + (blockIdx.y * TILE_H + j)];
        }
        atomicAdd(&dq[(query_start + i/emb_dim) * emb_dim + i%emb_dim], scale * sumq);
    }

    for (int i = threadIdx.x; i < n_hits * emb_dim; i += KTHREADS) {
        float sumh=0;
        for (int j = 0; j < n_q; j ++){
            sumh += s_w[j][i/emb_dim] * s_q[j * emb_dim + i % emb_dim];
        }
        atomicAdd(&dh[(blockIdx.y * TILE_H + i/emb_dim) * emb_dim + i % emb_dim], scale * sumh);
    }
        
}

tuple<Tensor, Tensor> mask_loss_bwd(
    const Tensor& q, 
    const Tensor& h, 
    const Tensor& target,
    const Tensor& hit_pad,
    double logit_scale,
    const Tensor& g_bce, 
    const Tensor& g_overlap,
    const Tensor& g_psum
) {
    const int64_t queries = q.size(0);
    const int64_t hits = h.size(0);
    const int64_t emb_dim = h.size(1);
    auto options = q.options().dtype(kFloat);

    Tensor dq = zeros({queries, emb_dim}, options);
    Tensor dh = zeros({hits, emb_dim}, options);


    auto q_f = q.to(at::kFloat).contiguous();
    auto h_f =  h.t().to(at::kFloat, false, false, at::MemoryFormat::Contiguous).contiguous();
    auto target_f = target.to(at::kFloat).contiguous();
    auto hit_pad_f = hit_pad.to(at::kBool).contiguous();

    auto g_bce_f = g_bce.to(at::kFloat).contiguous();
    auto g_overlap_f = g_overlap.to(at::kFloat).contiguous();
    auto g_psum_f = g_psum.to(at::kFloat).contiguous();

    dim3 grid((queries + TILE_Q - 1) / TILE_Q, (hits + TILE_H - 1) / TILE_H);
    mask_loss_backward<<<grid, KTHREADS, TILE_Q * emb_dim * sizeof(float), at::cuda::getCurrentCUDAStream()>>>(
        q_f.data_ptr<float>(),
        h_f.data_ptr<float>(),
        target_f.data_ptr<float>(),
        hit_pad_f.data_ptr<bool>(),
        queries, hits, emb_dim,
        static_cast<float>(logit_scale),
        g_bce_f.data_ptr<float>(),
        g_overlap_f.data_ptr<float>(),
        g_psum_f.data_ptr<float>(),
        dq.data_ptr<float>(),
        dh.data_ptr<float>()
    );

    return std::make_tuple(dq, dh); 
}

