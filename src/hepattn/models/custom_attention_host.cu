// Host-side launcher for the kernel in custom_attention_kernels.cuh (see custom_attention.py).
// No input checks (q_valid / kv_valid must be contiguous, custom_attention.py does that): q/k/v are CUDA (B, H, N, Dh) tensors of one dtype, head dim in {4, 8, 16, 32}.
#include "custom_attention_kernels.cuh"

using namespace std;
using namespace at;

// threads per block; override with -DKTHREADS=<n> (bench only). Must be a multiple of 32 and at most 1024.
#ifndef KTHREADS
#define KTHREADS 128
#endif
constexpr int kThreads = KTHREADS;

// Lanes per query for forward and dQ. Owners = query rows; add lanes until the 1-lane grid reaches kTargetBlocks.
static int pick_lanes(int Q, int K, int H, int B) {
  constexpr int kTargetBlocks = 304;
  constexpr int kMinKeysPerLane = 32;

  long long blocks1 = (long long)((Q + kThreads - 1) / kThreads) * H * B;

  int lanes = 1;
  while (lanes < 32 && blocks1 * lanes < kTargetBlocks && K/(lanes * 2) >= kMinKeysPerLane) {
    lanes *= 2;
  }
  return lanes;
}

template <typename T, int DH>
vector<Tensor> forward_one_lane(Tensor q, Tensor k, Tensor v,
                            optional<Tensor> mask, optional<Tensor> q_valid,
                            optional<Tensor> kv_valid, float scale) {
  int B = q.size(0);
  int H = q.size(1);
  int Q = q.size(2);
  int K = k.size(2);
 
  Tensor out = empty(q.sizes(), q.options());
  Tensor lse = empty({B, H, Q}, q.options().dtype(kFloat));

  Strides qs = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
  Strides ks = {k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
  Strides vs = {v.stride(0), v.stride(1), v.stride(2), v.stride(3)};

  // non mask allowed
  bool* mask_ptr = nullptr;
  MaskStrides ms = {0, 0, 0};
  if (mask.has_value()) {
    mask_ptr = mask->data_ptr<bool>();
    ms = {mask->stride(0), mask->stride(1), mask->stride(2)};
  }

  bool* qv_ptr = nullptr;
  bool* kv_ptr = nullptr;
  if (q_valid.has_value()) {
    qv_ptr = q_valid->data_ptr<bool>();
  }
  if (kv_valid.has_value()) {
    kv_ptr = kv_valid->data_ptr<bool>();
  }

  dim3 grid((Q + kThreads - 1) / kThreads, H, B);
  attention_forward_one_lane<T, DH><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ms, Q, K, H, scale, out.data_ptr<T>(), lse.data_ptr<float>());

  return {out, lse};
}



template <typename T, int DH, int LANES>
vector<Tensor> forward(Tensor q, Tensor k, Tensor v,
                            optional<Tensor> mask, optional<Tensor> q_valid,
                            optional<Tensor> kv_valid, float scale) {
  int B = q.size(0);
  int H = q.size(1);
  int Q = q.size(2);
  int K = k.size(2);
 
  Tensor out = empty(q.sizes(), q.options());
  Tensor lse = empty({B, H, Q}, q.options().dtype(kFloat));

  Strides qs = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
  Strides ks = {k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
  Strides vs = {v.stride(0), v.stride(1), v.stride(2), v.stride(3)};

  // non mask allowed
  bool* mask_ptr = nullptr;
  MaskStrides ms = {0, 0, 0};
  if (mask.has_value()) {
    mask_ptr = mask->data_ptr<bool>();
    ms = {mask->stride(0), mask->stride(1), mask->stride(2)};
  }

  bool* qv_ptr = nullptr;
  bool* kv_ptr = nullptr;
  if (q_valid.has_value()) {
    qv_ptr = q_valid->data_ptr<bool>();
  }
  if (kv_valid.has_value()) {
    kv_ptr = kv_valid->data_ptr<bool>();
  }

  dim3 grid(((Q * LANES) + kThreads - 1) / kThreads, H, B);
  attention_forward<T, DH, LANES><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ms, Q, K, H, scale, out.data_ptr<T>(), lse.data_ptr<float>());

  return {out, lse};
}


template <typename T, int DH>
vector<Tensor> forward_lanes(Tensor q, Tensor k, Tensor v,
                               optional<Tensor> mask, optional<Tensor> q_valid,
                               optional<Tensor> kv_valid, float scale, int lanes){
  if (lanes == 1){
    return forward<T, DH, 1>(q, k, v, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 2){
    return forward<T, DH, 2>(q, k, v, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 4){
    return forward<T, DH, 4>(q, k, v, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 8){
    return forward<T, DH, 8>(q, k, v, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 16){
    return forward<T, DH, 16>(q, k, v, mask, q_valid, kv_valid, scale);
  }
  
  return forward<T, DH, 32>(q, k, v, mask, q_valid, kv_valid, scale);
    
}

template <typename T>
vector<Tensor> forward_dh_one_lane(Tensor q, Tensor k, Tensor v,
                                   optional<Tensor> mask, optional<Tensor> q_valid,
                                   optional<Tensor> kv_valid, float scale) {
  int dh = q.size(3);
  if (dh == 4)  return forward_one_lane<T, 4>(q, k, v, mask, q_valid, kv_valid, scale);
  if (dh == 8)  return forward_one_lane<T, 8>(q, k, v, mask, q_valid, kv_valid, scale);
  if (dh == 16) return forward_one_lane<T, 16>(q, k, v, mask, q_valid, kv_valid, scale);
  return forward_one_lane<T, 32>(q, k, v, mask, q_valid, kv_valid, scale);
}



template <typename T>
vector<Tensor> forward_dh(Tensor q, Tensor k, Tensor v,
                               optional<Tensor> mask, optional<Tensor> q_valid,
                               optional<Tensor> kv_valid, float scale, int lanes) {
  int dh = q.size(3);
  if (dh == 4)  return forward_lanes<T, 4>(q, k, v, mask, q_valid, kv_valid, scale, lanes);
  if (dh == 8)  return forward_lanes<T, 8>(q, k, v, mask, q_valid, kv_valid, scale, lanes);
  if (dh == 16) return forward_lanes<T, 16>(q, k, v, mask, q_valid, kv_valid, scale, lanes);
  return forward_lanes<T, 32>(q, k, v, mask, q_valid, kv_valid, scale, lanes);
}



// Returns {out (q.dtype), lse (B, H, Q) float32, log2 domain}. `split` is unused (kept for the python signature).
vector<Tensor> attn_fwd(
    Tensor q, Tensor k, Tensor v,
    optional<Tensor> mask, optional<Tensor> q_valid, optional<Tensor> kv_valid,
    double scale, int64_t split) {
  c10::cuda::CUDAGuard guard(q.device());
  int K = k.size(2);

  // nxt power of 2. max 32 lanes. want about 800-1000 per block
  int lanes = pick_lanes(q.size(2), k.size(2), q.size(1), q.size(0)); 

  // force lanes
  if (split > 0){
     lanes = static_cast<int>(split);
  }

  float s = scale;
  if (split == -1) {
    if (q.scalar_type() == kFloat) return forward_dh_one_lane<float>(q, k, v, mask, q_valid, kv_valid, s);
    if (q.scalar_type() == kHalf)  return forward_dh_one_lane<Half>(q, k, v, mask, q_valid, kv_valid, s);
    return forward_dh_one_lane<BFloat16>(q, k, v, mask, q_valid, kv_valid, s);
  }
  if (q.scalar_type() == kFloat) return forward_dh<float>(q, k, v, mask, q_valid, kv_valid, s, lanes);
  if (q.scalar_type() == kHalf)  return forward_dh<Half>(q, k, v, mask, q_valid, kv_valid, s, lanes);
  return forward_dh<BFloat16>(q, k, v, mask, q_valid, kv_valid, s, lanes);
}



template <typename T, int DH, int LANES>
vector<Tensor> backward(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse,
                   optional<Tensor> mask, optional<Tensor> q_valid,
                   optional<Tensor> kv_valid, float scale) {
  int B = q.size(0);
  int H = q.size(1);
  int Q = q.size(2);
  int K = k.size(2);

  Tensor dq = empty(q.sizes(), q.options());
  Tensor dk = empty(k.sizes(), k.options());
  Tensor dv = empty(v.sizes(), v.options());

  // new delta
  Tensor delta = empty({B, H, Q}, q.options().dtype(kFloat));

  Strides qs = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
  Strides ks = {k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
  Strides vs = {v.stride(0), v.stride(1), v.stride(2), v.stride(3)};
  Strides ds = {dout.stride(0), dout.stride(1), dout.stride(2), dout.stride(3)};

  bool* mask_ptr = nullptr;
  MaskStrides ms = {0, 0, 0};
  if (mask.has_value()) {
    mask_ptr = mask->data_ptr<bool>();
    ms = {mask->stride(0), mask->stride(1), mask->stride(2)};
  }

  bool* qv_ptr = nullptr;
  bool* kv_ptr = nullptr;
  if (q_valid.has_value()) {
    qv_ptr = q_valid->data_ptr<bool>();
  }
  if (kv_valid.has_value()) {
    kv_ptr = kv_valid->data_ptr<bool>();
  }

  // lse are (B, H, Q) float32 contiguous
  dim3 grid(((Q * LANES)+ kThreads - 1) / kThreads, H, B);
  attention_backward_dq<T, DH, LANES><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(),
      delta.data_ptr<float>(), lse.data_ptr<float>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ds, ms, Q, K, H, scale, dq.data_ptr<T>());

  // dk / dv: one thread per key
  dim3 grid_kv((K + kThreads - 1) / kThreads, H, B);
  attention_backward_dkv<T, DH><<<grid_kv, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(),
      delta.data_ptr<float>(), lse.data_ptr<float>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ds, ms, Q, K, H, scale, dk.data_ptr<T>(), dv.data_ptr<T>());

  return {dq, dk, dv};
}


template <typename T, int DH>
vector<Tensor> backward_lanes(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse,
                               optional<Tensor> mask, optional<Tensor> q_valid,
                               optional<Tensor> kv_valid, float scale, int lanes){
  if (lanes == 1){
    return backward<T, DH, 1>(q, k, v,dout, lse, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 2){
    return backward<T, DH, 2>(q, k, v,dout, lse, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 4){
    return backward<T, DH, 4>(q, k, v,dout, lse, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 8){
    return backward<T, DH, 8>(q, k, v,dout, lse, mask, q_valid, kv_valid, scale);
  }
  if (lanes == 16){
    return backward<T, DH, 16>(q, k, v,dout, lse, mask, q_valid, kv_valid, scale);
  }
  
  return backward<T, DH, 32>(q, k, v,dout, lse, mask, q_valid, kv_valid, scale);
    
}



template <typename T>
vector<Tensor> backward_dh(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse,
                      optional<Tensor> mask, optional<Tensor> q_valid,
                      optional<Tensor> kv_valid, float scale, int lanes) {
  int dh = q.size(3);
  if (dh == 4)  return backward_lanes<T, 4>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale, lanes);
  if (dh == 8)  return backward_lanes<T, 8>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale, lanes);
  if (dh == 16) return backward_lanes<T, 16>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale, lanes);
  return backward_lanes<T, 32>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale, lanes);
}

// Benchmark only (split == -1): the original dQ kernel (one thread per query) + the same dK/dV kernel as the lane version.
template <typename T, int DH>
vector<Tensor> backward_one_lane(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse,
                   optional<Tensor> mask, optional<Tensor> q_valid,
                   optional<Tensor> kv_valid, float scale) {
  int B = q.size(0);
  int H = q.size(1);
  int Q = q.size(2);
  int K = k.size(2);

  Tensor dq = empty(q.sizes(), q.options());
  Tensor dk = empty(k.sizes(), k.options());
  Tensor dv = empty(v.sizes(), v.options());
  Tensor delta = empty({B, H, Q}, q.options().dtype(kFloat));

  Strides qs = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
  Strides ks = {k.stride(0), k.stride(1), k.stride(2), k.stride(3)};
  Strides vs = {v.stride(0), v.stride(1), v.stride(2), v.stride(3)};
  Strides ds = {dout.stride(0), dout.stride(1), dout.stride(2), dout.stride(3)};

  bool* mask_ptr = nullptr;
  MaskStrides ms = {0, 0, 0};
  if (mask.has_value()) {
    mask_ptr = mask->data_ptr<bool>();
    ms = {mask->stride(0), mask->stride(1), mask->stride(2)};
  }

  bool* qv_ptr = nullptr;
  bool* kv_ptr = nullptr;
  if (q_valid.has_value()) {
    qv_ptr = q_valid->data_ptr<bool>();
  }
  if (kv_valid.has_value()) {
    kv_ptr = kv_valid->data_ptr<bool>();
  }

  dim3 grid((Q + kThreads - 1) / kThreads, H, B);
  attention_backward_dq_one_lane<T, DH><<<grid, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(),
      delta.data_ptr<float>(), lse.data_ptr<float>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ds, ms, Q, K, H, scale, dq.data_ptr<T>());

  dim3 grid_kv((K + kThreads - 1) / kThreads, H, B);
  attention_backward_dkv<T, DH><<<grid_kv, kThreads, 0, at::cuda::getCurrentCUDAStream()>>>(
      q.data_ptr<T>(), k.data_ptr<T>(), v.data_ptr<T>(), dout.data_ptr<T>(),
      delta.data_ptr<float>(), lse.data_ptr<float>(), mask_ptr, qv_ptr, kv_ptr,
      qs, ks, vs, ds, ms, Q, K, H, scale, dk.data_ptr<T>(), dv.data_ptr<T>());

  return {dq, dk, dv};
}

template <typename T>
vector<Tensor> backward_dh_one_lane(Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse,
                      optional<Tensor> mask, optional<Tensor> q_valid,
                      optional<Tensor> kv_valid, float scale) {
  int dh = q.size(3);
  if (dh == 4)  return backward_one_lane<T, 4>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale);
  if (dh == 8)  return backward_one_lane<T, 8>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale);
  if (dh == 16) return backward_one_lane<T, 16>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale);
  return backward_one_lane<T, 32>(q, k, v, dout, lse, mask, q_valid, kv_valid, scale);
}

// `split` is unused (kept for the python signature).
vector<Tensor> attn_bwd(
    Tensor q, Tensor k, Tensor v, Tensor dout, Tensor lse,
    optional<Tensor> mask, optional<Tensor> q_valid, optional<Tensor> kv_valid,
    double scale, int64_t split) {
  c10::cuda::CUDAGuard guard(q.device());
  float s = scale;
  int K = k.size(2);

  int lanes = pick_lanes(q.size(2), k.size(2), q.size(1), q.size(0));

  if (split > 0){
     lanes = static_cast<int>(split);
  }

  if (split == -1) {
    if (q.scalar_type() == kFloat) return backward_dh_one_lane<float>(q, k, v, dout, lse, mask, q_valid, kv_valid, s);
    if (q.scalar_type() == kHalf)  return backward_dh_one_lane<Half>(q, k, v, dout, lse, mask, q_valid, kv_valid, s);
    return backward_dh_one_lane<BFloat16>(q, k, v, dout, lse, mask, q_valid, kv_valid, s);
  }

  if (q.scalar_type() == kFloat) return backward_dh<float>(q, k, v, dout, lse, mask, q_valid, kv_valid, s, lanes);
  if (q.scalar_type() == kHalf)  return backward_dh<Half>(q, k, v, dout, lse, mask, q_valid, kv_valid, s, lanes);
  return backward_dh<BFloat16>(q, k, v, dout, lse, mask, q_valid, kv_valid, s, lanes);
}
