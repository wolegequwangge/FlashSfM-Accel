// Modified in this fork to count both voting directions from one similarity tile.
// Reductions over half-precision similarity tiles + union-find track building.
#include "common.h"
#include <cuda_fp16.h>
#define TOP2(v)                                                                                                        \
  {                                                                                                                    \
    unsigned v_ = (v);                                                                                                 \
    unsigned m_ = min(v_, b1);                                                                                         \
    b2 = max(b2, m_);                                                                                                  \
    b1 = max(b1, v_);                                                                                                  \
  }
// similarities are >= 0, so half bits compare as integers; (bits<<16 | column) carries the argmax for free
DEV void warp_top2(const uint64_t *row, int n, unsigned &b1, unsigned &b2) {
  const int lane = threadIdx.x & 31;
  b1 = b2 = 0;
  for (int c = lane; c < n / 4; c += 32) {
    uint64_t q = row[c];
    unsigned lo = (unsigned)q, hi = (unsigned)(q >> 32), j = c * 4;
    // negative halves cannot occur (non-negative descriptors)
    TOP2((lo << 16) | j);
    TOP2((lo & 0xffff0000u) | (j + 1));
    TOP2((hi << 16) | (j + 2));
    TOP2((hi & 0xffff0000u) | (j + 3));
  }
  for (int s = 16; s; s >>= 1) {
    unsigned o1 = __shfl_xor_sync(~0u, b1, s), o2 = __shfl_xor_sync(~0u, b2, s);
    unsigned hi = max(b1, o1), lo = min(b1, o1);
    b2 = max(lo, max(b2, o2));
    b1 = hi;
  }
}
DEV float h2f(unsigned b) {
  half h;
  *(uint16_t *)&h = (uint16_t)(b >> 16);
  return __half2float(h);
}
DEV bool accept(unsigned b1, unsigned b2, float ratio, float maxd) {
  float d1 = acosf(fminf(h2f(b1), 1.f)), d2 = acosf(fminf(h2f(b2), 1.f));
  return d1 < maxd && d1 < ratio * d2;
}

// tile of (na x nb) images with k features each: votes[ia][ib] += ratio-test survivors
__global__ void k_vote(const uint16_t *S, int k, int stride, int ia, int ib, int nb, int N, const int *cnt, int *votes,
                       float ratio, float maxd) {
  const int w = threadIdx.x >> 5, row = blockIdx.x * (blockDim.x >> 5) + w, a = ia + row / k, b = ib + blockIdx.y;
  if (a >= N || b >= N || b <= a || row % k >= cnt[a])
    return;
  unsigned b1, b2;
  warp_top2((const uint64_t *)(S + (size_t)row * stride + blockIdx.y * k), k, b1, b2);
  if ((threadIdx.x & 31) == 0 && accept(b1, b2, ratio, maxd)) {
    atomicAdd(&votes[a * N + b], 1);
  }
}
API void fs_vote(const uint16_t *S, int k, int stride, int na, int nb, int ia, int ib, int N, const int *cnt,
                 int *votes, float ratio, float maxd) {
  k_vote<<<dim3((na * k + 7) / 8, nb), 256>>>(S, k, stride, ia, ib, nb, N, cnt, votes, ratio, maxd);
}

// Reverse votes from the same similarity tile. Eight warps split 512 source rows.
__global__ void k_vote_columns(const uint16_t *S, int stride, int ia, int ib, int N, const int *cnt, int *reverse) {
  const int a = ia + blockIdx.y, b = ib + blockIdx.x / 16;
  if (b <= a)
    return;
  const int x = threadIdx.x, y = threadIdx.y, c = blockIdx.x * 32 + x;
  const uint16_t *base = S + (blockIdx.y * 512 + y) * stride + c;
  unsigned b1 = 0, b2 = 0;
#pragma unroll 8
  for (unsigned r = 0; r < 512; r += 8)
    TOP2((unsigned(base[r * stride]) << 16) | (r + y));
  __shared__ unsigned top[16][32];
  top[2 * y][x] = b1;
  top[2 * y + 1][x] = b2;
  __syncthreads();
  if (y || c % 512 >= cnt[b])
    return;
#pragma unroll
  for (int i = 2; i < 16; ++i)
    TOP2(top[i][x]);
  if (accept(b1, b2, .8f, .7f))
    atomicAdd(&reverse[a * N + b], 1);
}

API void fs_vote_both(const uint16_t *S, int na, int nb, int ia, int ib, int N, const int *cnt, int *forward, int *reverse) {
  fs_vote(S, 512, nb * 512, na, nb, ia, ib, N, cnt, forward, .8f, .7f);
  k_vote_columns<<<dim3(nb * 16, na), dim3(32, 8)>>>(S, nb * 512, ia, ib, N, cnt, reverse);
}

// full matching: ratio test per row; column conflicts resolved by keeping the most similar row
__global__ void k_rows(const uint16_t *S, int K, int p0, const int2 *pairs, const int *cnt, unsigned *best,
                       unsigned *col, float ratio, float maxd) {
  const int w = threadIdx.x >> 5, r = blockIdx.x * (blockDim.x >> 5) + w, p = blockIdx.y;
  const int2 pr = pairs[p0 + p];
  if (r >= K)
    return;
  const int lane = threadIdx.x & 31;
  if (r >= cnt[pr.x]) {
    if (!lane)
      best[p * K + r] = 0;
    return;
  }
  unsigned b1, b2;
  warp_top2((const uint64_t *)(S + ((size_t)p * K + r) * K), K, b1, b2);
  if (lane)
    return;
  if (accept(b1, b2, ratio, maxd)) {
    best[p * K + r] = b1;
    atomicMax(&col[p * K + (b1 & 0xffff)], (b1 & 0xffff0000u) | r);
  } else
    best[p * K + r] = 0;
}
__global__ void k_emit(int K, int p0, const unsigned *best, unsigned *col, int2 *match, int *nm, int M) {
  const int p = blockIdx.x;
  __shared__ int n;
  if (!threadIdx.x)
    n = 0;
  __syncthreads();
  for (int r = threadIdx.x; r < K; r += blockDim.x) {
    unsigned b = best[p * K + r];
    if (!b)
      continue;
    int j = b & 0xffff;
    if ((col[p * K + j] & 0xffff) != (unsigned)r)
      continue;
    int i = atomicAdd(&n, 1);
    if (i < M)
      match[(size_t)(p0 + p) * M + i] = make_int2(r, j);
  }
  __syncthreads();
  if (!threadIdx.x)
    nm[p0 + p] = min(n, M);
}
API void fs_match(const uint16_t *S, int K, int P, int p0, const int2 *pairs, const int *cnt, unsigned *best,
                  unsigned *col, int2 *match, int *nm, int M, float ratio, float maxd) {
  CK(cudaMemsetAsync(col, 0, (size_t)P * K * 4));
  k_rows<<<dim3((K + 7) / 8, P), 256>>>(S, K, p0, pairs, cnt, best, col, ratio, maxd);
  k_emit<<<P, 256>>>(K, p0, best, col, match, nm, M);
}

// ---- lock-free union-find over keypoints (node = image*K + index)
DEV int root(int *L, int x) {
  int p = L[x];
  while (p != x) {
    int g = L[p];
    if (g != p)
      L[x] = g;
    x = p;
    p = g == p ? p : g;
    if (L[p] == p)
      return p;
  }
  return p;
}
__global__ void k_hook(int *L, const int2 *pairs, const int2 *match, const uint8_t *inl, const int *nm,
                       const uint8_t *use, int K, int M, int P) {
  int id = blockIdx.x * blockDim.x + threadIdx.x, p = id / M, m = id % M;
  if (p >= P || m >= nm[p] || !use[p] || !inl[id])
    return;
  int a = pairs[p].x * K + match[id].x, b = pairs[p].y * K + match[id].y;
  while (true) {
    a = root(L, a);
    b = root(L, b);
    if (a == b)
      return;
    if (a < b) {
      int t = a;
      a = b;
      b = t;
    }
    if (atomicCAS(&L[a], a, b) == a)
      return;
  }
}
__global__ void k_flat(int *L, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    L[i] = root(L, i);
}
__global__ void k_init(int *L, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    L[i] = i;
}
API void fs_tracks(int *L, int n, const int2 *pairs, const int2 *match, const uint8_t *inl, const int *nm,
                   const uint8_t *use, int K, int M, int P) {
  k_init<<<(n + 255) / 256, 256>>>(L, n);
  k_hook<<<(unsigned)(((size_t)P * M + 255) / 256), 256>>>(L, pairs, match, inl, nm, use, K, M, P);
  k_flat<<<(n + 255) / 256, 256>>>(L, n);
}
