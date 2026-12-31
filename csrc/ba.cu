// Modified in this fork to evaluate trial costs separately and invert point blocks in double precision.
// Global positioning and bundle adjustment. One kernel evaluates residuals, eliminates points and scatters the
// reduced camera system; one kernel back-substitutes and updates every parameter. Tracks are sorted by length so
// that a warp processes tracks of equal cost (thread = track).
#include "mat.h"
template <typename T>
DEV void inv3(const float *V, T *I) { // sym 00 01 02 11 12 22
  T a = V[0], b = V[1], c = V[2], d = V[3], e = V[4], f = V[5];
  T A = d * f - e * e, B = c * e - b * f, C = b * e - c * d;
  T id = T(1) / (a * A + b * B + c * C);
  I[0] = A * id;
  I[1] = B * id;
  I[2] = C * id;
  I[3] = (a * f - c * c) * id;
  I[4] = (b * c - a * e) * id;
  I[5] = (a * d - b * b) * id;
}
template <typename T>
DEV V3 smul(const T *I, V3 v) {
  return {float(I[0] * v.x + I[1] * v.y + I[2] * v.z), float(I[1] * v.x + I[3] * v.y + I[4] * v.z),
          float(I[2] * v.x + I[4] * v.y + I[5] * v.z)};
}
#define ADD(p, v) atomicAdd(&(p), v)
DEV V3 ld(const float *p, int i) {
  return {p[i * 3], p[i * 3 + 1], p[i * 3 + 2]};
}

// L^-T factor of the damped inverse: Vinv = F F^T, F upper-triangular (from the Cholesky of V)
DEV void factor(const float *V, float *F) {
  float l00 = sqrtf(V[0]), l10 = V[1] / l00, l20 = V[2] / l00, l11 = sqrtf(fmaxf(V[3] - l10 * l10, 1e-20f)),
        l21 = (V[4] - l20 * l10) / l11, l22 = sqrtf(fmaxf(V[5] - l20 * l20 - l21 * l21, 1e-20f));
  float a = 1 / l00, d = 1 / l11, f = 1 / l22, b = -l10 * a * d, e = -l21 * d * f, c = (l10 * l21 * d - l20) * a * f;
  F[0] = a;
  F[1] = b;
  F[2] = c;
  F[3] = d;
  F[4] = e;
  F[5] = f;
} // rows: [a b c; 0 d e; 0 0 f]
DEV void zrow(float *z, V3 w, const float *F) {
  z[0] += w.x * F[0];
  z[1] += w.x * F[1] + w.y * F[3];
  z[2] += w.x * F[2] + w.y * F[4] + w.z * F[5];
}
// ---------------- global positioning: r = v - d (X - c), depth d eliminated per observation
__global__ void k_gp(const int *__restrict__ ptr, const int *__restrict__ oc, const float *__restrict__ ov,
                     const float *__restrict__ c, const float *__restrict__ X, const float *__restrict__ d, int nt,
                     int n3, float lam, float hub, float *S, float *rhs, float *diag, float *Vi, double *cost, float *Z,
                     int nd) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  V3 x = ld(X, t);
  const int a = ptr[t], b = ptr[t + 1];
  float V[6] = {0, 0, 0, 0, 0, 0};
  V3 g = {0, 0, 0};
  float cs = 0;
#define GPOBS(o, A, gg)                                                                                                \
  V3 v = ld(ov, o), u = x - ld(c, oc[o]);                                                                              \
  float dd = d[o];                                                                                                     \
  V3 r = v - dd * u;                                                                                                   \
  float r2 = dot(r, r), rn = sqrtf(r2), w = rn <= hub ? 1.f : hub / rn;                                                \
  float h = dot(u, u) * (1 + lam) + 1e-12f;                                                                            \
  float A[6] = {w * dd * dd * (1 - u.x * u.x / h), -w * dd * dd * u.x * u.y / h, -w * dd * dd * u.x * u.z / h,         \
                w * dd * dd * (1 - u.y * u.y / h), -w * dd * dd * u.y * u.z / h, w * dd * dd * (1 - u.z * u.z / h)};   \
  V3 gg = (-dd * w) * (r - (dot(u, r) / h) * u);
  for (int o = a; o < b; o++) {
    GPOBS(o, A, go) for (int i = 0; i < 6; i++) V[i] += A[i];
    g = g + go;
    cs += rn <= hub ? .5f * r2 : hub * (rn - .5f * hub);
    int k = oc[o] * 3;
    ADD(S[(size_t)k * n3 + k], A[0]);
    ADD(S[(size_t)(k + 1) * n3 + k], A[1]);
    ADD(S[(size_t)(k + 2) * n3 + k], A[2]);
    ADD(S[(size_t)(k + 1) * n3 + k + 1], A[3]);
    ADD(S[(size_t)(k + 2) * n3 + k + 1], A[4]);
    ADD(S[(size_t)(k + 2) * n3 + k + 2], A[5]);
    ADD(diag[k], A[0]);
    ADD(diag[k + 1], A[3]);
    ADD(diag[k + 2], A[5]);
    ADD(rhs[k], go.x);
    ADD(rhs[k + 1], go.y);
    ADD(rhs[k + 2], go.z);
  }
  atomicAdd(cost, (double)cs);
  V[0] += V[0] * lam + 1e-9f;
  V[3] += V[3] * lam + 1e-9f;
  V[5] += V[5] * lam + 1e-9f;
  float I[6];
  inv3(V, I);
  for (int i = 0; i < 6; i++)
    Vi[t * 9 + i] = I[i];
  Vi[t * 9 + 6] = g.x;
  Vi[t * 9 + 7] = g.y;
  Vi[t * 9 + 8] = g.z;
  V3 Ig = smul(I, g);
  if (t < nd) {
    float F[6];
    factor(V, F);
    for (int o = a; o < b; o++) {
      GPOBS(o, A, go)(void) go;
      int k = oc[o] * 3;
      V3 s = smul(A, Ig);
      ADD(rhs[k], -s.x);
      ADD(rhs[k + 1], -s.y);
      ADD(rhs[k + 2], -s.z);
      V3 W[3] = {{A[0], A[1], A[2]}, {A[1], A[3], A[4]}, {A[2], A[4], A[5]}};
      for (int i = 0; i < 3; i++)
        zrow(Z + (size_t)(k + i) * 3 * nd + 3 * t, W[i], F);
    }
    return;
  }
  for (int o = a; o < b; o++) {
    GPOBS(o, A, go)(void) go; // W_o = -A
    float M[9] = {A[0], A[1], A[2], A[1], A[3], A[4], A[2], A[4], A[5]};
    float Y[9];
    for (int i = 0; i < 3; i++) {
      V3 y = smul(I, {M[i * 3], M[i * 3 + 1], M[i * 3 + 2]});
      Y[i * 3] = y.x;
      Y[i * 3 + 1] = y.y;
      Y[i * 3 + 2] = y.z;
    }
    int k = oc[o] * 3;
    V3 s = smul(A, Ig);
    ADD(rhs[k], -s.x);
    ADD(rhs[k + 1], -s.y);
    ADD(rhs[k + 2], -s.z);
    for (int q = a; q <= o; q++) {
      GPOBS(q, B, gq)(void) gq;
      float N[9] = {B[0], B[1], B[2], B[1], B[3], B[4], B[2], B[4], B[5]};
      int l = oc[q] * 3;
      for (int i = 0; i < 3; i++)
        for (int j = 0; j < (q == o ? i + 1 : 3); j++)
          ADD(S[(size_t)(k + i) * n3 + l + j], -(Y[i * 3] * N[j] + Y[i * 3 + 1] * N[3 + j] + Y[i * 3 + 2] * N[6 + j]));
    }
  }
}
// rhs convention: sum of +gradient wrt -(X)  -> camera step solves S dc = rhs_c with g_c = -g_X
__global__ void k_gp_up(const int *__restrict__ ptr, const int *__restrict__ oc, const float *__restrict__ ov,
                        const float *__restrict__ c, const float *__restrict__ dc, const float *__restrict__ X,
                        const float *__restrict__ d, int nt, float lam, float hub, const float *__restrict__ Vi,
                        float *X2, float *d2) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  V3 x = ld(X, t);
  const int a = ptr[t], b = ptr[t + 1];
  V3 g = ld(Vi + t * 9 + 6, 0);
  for (int o = a; o < b; o++) {
    GPOBS(o, A, go)(void) go;
    g = g - smul(A, ld(dc, oc[o]));
  }
  V3 dx = smul(Vi + t * 9, (-1.f) * g);
  V3 xn = x + dx;
  X2[t * 3] = xn.x;
  X2[t * 3 + 1] = xn.y;
  X2[t * 3 + 2] = xn.z;
  for (int o = a; o < b; o++) {
    V3 v = ld(ov, o), u = x - ld(c, oc[o]);
    V3 r = v - d[o] * u;
    float h = dot(u, u) * (1 + lam) + 1e-12f;
    d2[o] = fmaxf(1e-5f, d[o] + (dot(u, r) - d[o] * dot(u, dx - ld(dc, oc[o]))) / h);
  }
}
API void fs_gp_build(const int *ptr, const int *oc, const float *ov, const float *c, const float *X, const float *d,
                     int nt, int n3, float lam, float hub, float *S, float *rhs, float *diag, float *Vi, double *cost,
                     float *Z, int nd) {
  if (nd)
    CK(cudaMemsetAsync(Z, 0, (size_t)n3 * 3 * nd * 4));
  CK(cudaMemsetAsync(S, 0, (size_t)n3 * n3 * 4));
  CK(cudaMemsetAsync(rhs, 0, n3 * 4));
  CK(cudaMemsetAsync(diag, 0, n3 * 4));
  CK(cudaMemsetAsync(cost, 0, 8));
  k_gp<<<(nt + 127) / 128, 128>>>(ptr, oc, ov, c, X, d, nt, n3, lam, hub, S, rhs, diag, Vi, cost, Z, nd);
}
API void fs_gp_update(const int *ptr, const int *oc, const float *ov, const float *c, const float *dc, const float *X,
                      const float *d, int nt, float lam, float hub, const float *Vi, float *X2, float *d2) {
  k_gp_up<<<(nt + 127) / 128, 128>>>(ptr, oc, ov, c, dc, X, d, nt, lam, hub, Vi, X2, d2);
}

// ---------------- bundle adjustment. x = f (1 + k r^2) p + pp, p = R (X - c). camera step [w, dc], intrinsics [log f,
// k] aspect mode (fs_ba_mode(1)): no distortion, the second intrinsic is instead a = fy / fx - 1 NI = 4 (fs_ba_mode(2)
// or (3)): two more intrinsics, the offset of the principal point in pixels
struct Obs {
  float r[2], Jc[2][6], Jp[2][3], Ji[2][4], w, rho;
  bool ok;
};
DEV void ba_obs(const M3 &R, V3 c, float f, float k, int mode, float2 pp, float2 xy, V3 X, float s2, Obs &o) {
  V3 d = X - c, p = mul(R, d);
  o.ok = p.z > 1e-4f;
  if (!o.ok) {
    o.w = 0;
    o.rho = 8.f * s2;
    for (int i = 0; i < 2; i++) {
      o.r[i] = 0;
      for (int j = 0; j < 6; j++)
        o.Jc[i][j] = 0;
      for (int j = 0; j < 3; j++)
        o.Jp[i][j] = 0;
      for (int j = 0; j < 4; j++)
        o.Ji[i][j] = 0;
    }
    return;
  }
  const float as = mode ? 1 + k : 1.f;
  if (mode)
    k = 0;
  float iz = 1.f / p.z, x = p.x * iz, y = p.y * iz, q = x * x + y * y, dd = 1 + k * q;
  o.r[0] = f * dd * x + pp.x - xy.x;
  o.r[1] = as * f * dd * y + pp.y - xy.y;
  float a00 = f * (dd + 2 * k * x * x), a01 = f * 2 * k * x * y, a11 = f * (dd + 2 * k * y * y);
  float P[2][3] = {{a00 * iz, a01 * iz, -(a00 * x + a01 * y) * iz},
                   {as * a01 * iz, as * a11 * iz, -as * (a01 * x + a11 * y) * iz}};
  for (int i = 0; i < 2; i++) {
    float *g = P[i];
    for (int j = 0; j < 3; j++) {
      o.Jp[i][j] = g[0] * R.a[j] + g[1] * R.a[3 + j] + g[2] * R.a[6 + j];
      o.Jc[i][3 + j] = -o.Jp[i][j];
    }
    o.Jc[i][0] = g[2] * p.y - g[1] * p.z;
    o.Jc[i][1] = g[0] * p.z - g[2] * p.x;
    o.Jc[i][2] = g[1] * p.x - g[0] * p.y;
  }
  o.Ji[0][0] = f * dd * x;
  o.Ji[1][0] = as * f * dd * y;
  o.Ji[0][1] = mode ? 0 : f * q * x;
  o.Ji[1][1] = mode ? f * y : f * q * y;
  o.Ji[0][2] = o.Ji[1][3] = 1;
  o.Ji[0][3] = o.Ji[1][2] = 0;
  float e = o.r[0] * o.r[0] + o.r[1] * o.r[1];
  o.w = 1.f / (1.f + e / s2);
  o.rho = s2 * logf(1.f + e / s2);
} // Cauchy
struct Cam {
  const float *R, *c, *intr;
  const int *ci;
  const float2 *pp;
  int mode, ni;
}; // mode: aspect; ni: intrinsics per camera
DEV float2 ppof(const Cam &C, int im, int gi) {
  float2 p = C.pp[im];
  if (C.ni == 4)
    p.x += C.intr[gi * 4 + 2], p.y += C.intr[gi * 4 + 3];
  return p;
}
static int g_mode = 0;
API void fs_ba_mode(int m) {
  g_mode = m;
}
#define LOADCAM(o)                                                                                                     \
  const int im = oc[o], gi = C.ci[im];                                                                                 \
  const M3 &Rm = *(const M3 *)(C.R + im * 9);                                                                          \
  V3 cm = ld(C.c, im);                                                                                                 \
  Obs q;                                                                                                               \
  ba_obs(Rm, cm, C.intr[gi * C.ni], C.intr[gi * C.ni + 1], C.mode, ppof(C, im, gi), xy[o], x, s2, q);
// Use the same projection, Cauchy loss and per-track reduction as k_ba.
__global__ void k_ba_cost(const int *ptr, const int *oc, const float2 *xy, Cam C, const float *X,
                          int nt, float s2, double *cost) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  V3 x = ld(X, t);
  float cs = 0;
  for (int o = ptr[t]; o < ptr[t + 1]; o++) {
    LOADCAM(o) cs += q.rho;
  }
  atomicAdd(cost, (double)cs);
}
API void fs_ba_cost(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c, const float *intr,
                    const int *ci, const float2 *pp, const float *X, int nt, float scale, double *cost) {
  CK(cudaMemsetAsync(cost, 0, sizeof(double)));
  Cam C = {R, c, intr, ci, pp, g_mode & 1, g_mode & 2 ? 4 : 2};
  k_ba_cost<<<(nt + 127) / 128, 128>>>(ptr, oc, xy, C, X, nt, scale * scale, cost);
}
#define NW (18 + 3 * NI)
template <int NI>
__global__ void k_ba(const int *__restrict__ ptr, const int *__restrict__ oc, const float2 *__restrict__ xy, Cam C,
                     const float *__restrict__ X, int nt, int N, int n, float lam, float s2, float *S, float *rhs,
                     float *diag, float *Wo, float *Vi, double *cost, float *Z, int nd) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  V3 x = ld(X, t);
  const int a = ptr[t], b = ptr[t + 1];
  float V[6] = {0, 0, 0, 0, 0, 0};
  V3 g = {0, 0, 0};
  float cs = 0;
  for (int o = a; o < b; o++) {
    LOADCAM(o) cs += q.rho;
    float w = q.w;
    int c = 0;
    for (int i = 0; i < 3; i++)
      for (int j = i; j < 3; j++)
        V[c++] += w * (q.Jp[0][i] * q.Jp[0][j] + q.Jp[1][i] * q.Jp[1][j]);
    g = g + w * v3(q.Jp[0][0] * q.r[0] + q.Jp[1][0] * q.r[1], q.Jp[0][1] * q.r[0] + q.Jp[1][1] * q.r[1],
                   q.Jp[0][2] * q.r[0] + q.Jp[1][2] * q.r[1]);
    float *W = Wo + (size_t)o * NW;
    const int k = im * 6, z = N * 6 + gi * NI;
    for (int i = 0; i < 6; i++) {
      for (int j = 0; j < 3; j++)
        W[i * 3 + j] = w * (q.Jc[0][i] * q.Jp[0][j] + q.Jc[1][i] * q.Jp[1][j]);
      ADD(rhs[k + i], -w * (q.Jc[0][i] * q.r[0] + q.Jc[1][i] * q.r[1]));
      for (int j = 0; j <= i; j++) {
        float v = w * (q.Jc[0][i] * q.Jc[0][j] + q.Jc[1][i] * q.Jc[1][j]);
        ADD(S[(size_t)(k + i) * n + k + j], v);
        if (i == j)
          ADD(diag[k + i], v);
      }
      for (int j = 0; j < NI; j++)
        ADD(S[(size_t)(z + j) * n + k + i], w * (q.Ji[0][j] * q.Jc[0][i] + q.Ji[1][j] * q.Jc[1][i]));
    }
    for (int i = 0; i < NI; i++) {
      for (int j = 0; j < 3; j++)
        W[18 + i * 3 + j] = w * (q.Ji[0][i] * q.Jp[0][j] + q.Ji[1][i] * q.Jp[1][j]);
      ADD(rhs[z + i], -w * (q.Ji[0][i] * q.r[0] + q.Ji[1][i] * q.r[1]));
      for (int j = 0; j <= i; j++) {
        float v = w * (q.Ji[0][i] * q.Ji[0][j] + q.Ji[1][i] * q.Ji[1][j]);
        ADD(S[(size_t)(z + i) * n + z + j], v);
        if (i == j)
          ADD(diag[z + i], v);
      }
    }
  }
  atomicAdd(cost, (double)cs);
  float tr = (V[0] + V[3] + V[5]) * 1e-6f + 1e-12f;
  V[0] += V[0] * lam + tr;
  V[3] += V[3] * lam + tr;
  V[5] += V[5] * lam + tr;
  // Preserve precision through W * inv(V) for weak-parallax tracks.
  double I[6];
  inv3(V, I);
  for (int i = 0; i < 6; i++)
    Vi[t * 9 + i] = I[i];
  Vi[t * 9 + 6] = g.x;
  Vi[t * 9 + 7] = g.y;
  Vi[t * 9 + 8] = g.z;
  V3 Ig = smul(I, g);
  if (t < nd) {
    float F[6];
    factor(V, F);
    for (int o = a; o < b; o++) {
      const int k = oc[o] * 6, z = N * 6 + C.ci[oc[o]] * NI;
      const float *W = Wo + (size_t)o * NW;
      for (int i = 0; i < 6; i++) {
        V3 w = ld(W, i);
        ADD(rhs[k + i], dot(w, Ig));
        zrow(Z + (size_t)(k + i) * 3 * nd + 3 * t, w, F);
      }
      for (int i = 0; i < NI; i++) {
        V3 w = ld(W, 6 + i);
        ADD(rhs[z + i], dot(w, Ig));
        zrow(Z + (size_t)(z + i) * 3 * nd + 3 * t, w, F);
      }
    }
    return;
  }
  float Yz[NI][3] = {};
  int zi = -1; // intrinsics are usually shared by the whole track: accumulate once
  for (int o = a; o < b; o++) {
    const int im = oc[o], gi = C.ci[im], k = im * 6;
    const float *W = Wo + (size_t)o * NW;
    float Y[18];
    for (int i = 0; i < 6; i++) {
      V3 y = smul(I, ld(W, i));
      Y[i * 3] = y.x;
      Y[i * 3 + 1] = y.y;
      Y[i * 3 + 2] = y.z;
      ADD(rhs[k + i], W[i * 3] * Ig.x + W[i * 3 + 1] * Ig.y + W[i * 3 + 2] * Ig.z);
    }
    for (int p = a; p <= o; p++) {
      const int l = oc[p] * 6;
      const float *U = Wo + (size_t)p * NW;
      for (int i = 0; i < 6; i++)
        for (int j = 0; j < (p == o ? i + 1 : 6); j++)
          ADD(S[(size_t)(k + i) * n + l + j],
              -(Y[i * 3] * U[j * 3] + Y[i * 3 + 1] * U[j * 3 + 1] + Y[i * 3 + 2] * U[j * 3 + 2]));
    }
    if (zi < 0)
      zi = gi;
    if (gi == zi)
      for (int i = 0; i < 3 * NI; i++)
        Yz[i / 3][i % 3] += W[18 + i];
    else { /* mixed-camera track: second group handled per observation below */
    }
  }
  // border blocks: for every distinct intrinsics group h in the track, sum_h Q then couple with all cameras and groups
  for (int o = a; o < b; o++) {
    int gi = C.ci[oc[o]];
    bool first = true;
    for (int p = a; p < o; p++)
      if (C.ci[oc[p]] == gi) {
        first = false;
        break;
      }
    if (!first)
      continue;
    float Q[3 * NI];
    if (gi == zi)
      for (int i = 0; i < 3 * NI; i++)
        Q[i] = Yz[i / 3][i % 3];
    else {
      for (int i = 0; i < 3 * NI; i++)
        Q[i] = 0;
      for (int p = o; p < b; p++)
        if (C.ci[oc[p]] == gi)
          for (int i = 0; i < 3 * NI; i++)
            Q[i] += Wo[(size_t)p * NW + 18 + i];
    }
    const int z = N * 6 + gi * NI;
    V3 y[NI];
    for (int i = 0; i < NI; i++)
      y[i] = smul(I, ld(Q, i));
    for (int i = 0; i < NI; i++)
      ADD(rhs[z + i], dot(y[i], g));
    for (int p = a; p < b; p++) {
      const float *U = Wo + (size_t)p * NW;
      const int l = oc[p] * 6, h = N * 6 + C.ci[oc[p]] * NI;
      for (int i = 0; i < NI; i++) {
        for (int j = 0; j < 6; j++)
          ADD(S[(size_t)(z + i) * n + l + j], -dot(y[i], ld(U, j)));
        if (h <= z)
          for (int j = 0; j < (h == z ? i + 1 : NI); j++)
            ADD(S[(size_t)(z + i) * n + h + j], -dot(y[i], ld(U, 6 + j)));
      }
    }
  }
}
template <int NI>
__global__ void k_ba_pts(const int *__restrict__ ptr, const int *__restrict__ oc, const int *__restrict__ ci, int nt,
                         int N, const float *__restrict__ dx, const float *__restrict__ Wo,
                         const float *__restrict__ Vi, const float *__restrict__ X, float *X2) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  V3 g = ld(Vi + t * 9 + 6, 0);
  for (int o = ptr[t]; o < ptr[t + 1]; o++) {
    const float *W = Wo + (size_t)o * NW, *d = dx + oc[o] * 6, *z = dx + N * 6 + ci[oc[o]] * NI;
    for (int i = 0; i < 6; i++)
      g = g + d[i] * ld(W, i);
    for (int i = 0; i < NI; i++)
      g = g + z[i] * ld(W, 6 + i);
  }
  V3 x = ld(X, t) - smul(Vi + t * 9, g);
  X2[t * 3] = x.x;
  X2[t * 3 + 1] = x.y;
  X2[t * 3 + 2] = x.z;
}
template <int NI>
__global__ void k_ba_cam(int N, int G, const float *dx, const float *R, const float *c, const float *intr, float *R2,
                         float *c2, float *intr2) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N) {
    const float *d = dx + i * 6;
    *(M3 *)(R2 + i * 9) = orthonormal(mul(rodrigues({d[0], d[1], d[2]}), *(const M3 *)(R + i * 9)));
    for (int k = 0; k < 3; k++)
      c2[i * 3 + k] = c[i * 3 + k] + d[3 + k];
  }
  if (i < G) {
    intr2[i * NI] = intr[i * NI] * expf(dx[N * 6 + i * NI]);
    intr2[i * NI + 1] = intr[i * NI + 1] + dx[N * 6 + i * NI + 1];
    for (int k = 2; k < NI; k++)
      intr2[i * NI + k] = intr[i * NI + k] + dx[N * 6 + i * NI + k];
  }
}
API void fs_ba_build(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c, const float *intr,
                     const int *ci, const float2 *pp, const float *X, int nt, int N, int n, float lam, float scale,
                     float *S, float *rhs, float *diag, float *Wo, float *Vi, double *cost, float *Z, int nd) {
  if (nd)
    CK(cudaMemsetAsync(Z, 0, (size_t)n * 3 * nd * 4));
  CK(cudaMemsetAsync(S, 0, (size_t)n * n * 4));
  CK(cudaMemsetAsync(rhs, 0, n * 4));
  CK(cudaMemsetAsync(diag, 0, n * 4));
  CK(cudaMemsetAsync(cost, 0, 8));
  Cam C = {R, c, intr, ci, pp, g_mode & 1, g_mode & 2 ? 4 : 2};
  (C.ni == 4 ? k_ba<4> : k_ba<2>)<<<(nt + 127) / 128, 128>>>(ptr, oc, xy, C, X, nt, N, n, lam, scale * scale, S, rhs,
                                                             diag, Wo, Vi, cost, Z, nd);
}
API void fs_ba_update(const int *ptr, const int *oc, const int *ci, int nt, int N, int G, const float *dx,
                      const float *Wo, const float *Vi, const float *R, const float *c, const float *intr,
                      const float *X, float *R2, float *c2, float *intr2, float *X2) {
  const bool p4 = g_mode & 2;
  (p4 ? k_ba_pts<4> : k_ba_pts<2>)<<<(nt + 127) / 128, 128>>>(ptr, oc, ci, nt, N, dx, Wo, Vi, X, X2);
  (p4 ? k_ba_cam<4> : k_ba_cam<2>)<<<(max(N, G) + 127) / 128, 128>>>(N, G, dx, R, c, intr, R2, c2, intr2);
}

// ---------------- triangulation (robust GN from a weighted midpoint start) and observation statistics
__global__ void k_tri(const int *__restrict__ ptr, const int *__restrict__ oc, const float2 *__restrict__ xy, Cam C,
                      int nt, float s2, int iters, int init, float *X) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  const int a = ptr[t], b = ptr[t + 1];
  V3 x = ld(X, t);
  float I[6];
  if (init) { // IRLS on point-to-ray distance
    for (int it = 0; it < 4; it++) {
      float V[6] = {0, 0, 0, 0, 0, 0};
      V3 g = {0, 0, 0};
      for (int o = a; o < b; o++) {
        const int im = oc[o];
        const float *in = C.intr + C.ci[im] * C.ni;
        const float2 c0 = ppof(C, im, C.ci[im]);
        V3 c = ld(C.c, im);
        float u = (xy[o].x - c0.x) / in[0], v = (xy[o].y - c0.y) / (C.mode ? in[0] * (1 + in[1]) : in[0]);
        float q = u * u + v * v, s = 1.f / (1 + (C.mode ? 0 : in[1]) * q);
        V3 d = unit(tmul(*(const M3 *)(C.R + im * 9), v3(u * s, v * s, 1)));
        float w = 1;
        if (it) {
          V3 e = x - c;
          float z = dot(e, d);
          V3 p = e - z * d;
          float an = dot(p, p) / fmaxf(dot(e, e), 1e-12f);
          w = 1.f / (dot(e, e) * (1 + an * in[0] * in[0] / (16.f * s2)));
          if (z < 0)
            w *= .01f;
        }
        float A[6] = {w * (1 - d.x * d.x), -w * d.x * d.y, -w * d.x * d.z,
                      w * (1 - d.y * d.y), -w * d.y * d.z, w * (1 - d.z * d.z)};
        for (int i = 0; i < 6; i++)
          V[i] += A[i];
        g = g + smul(A, c);
      }
      float tr = (V[0] + V[3] + V[5]) * 1e-7f;
      V[0] += tr;
      V[3] += tr;
      V[5] += tr;
      inv3(V, I);
      x = smul(I, g);
    }
  }
  float lam = 1e-3f, last = 1e30f;
  V3 xb = x;
  for (int it = 0; it < iters; it++) {
    float V[6] = {0, 0, 0, 0, 0, 0};
    V3 g = {0, 0, 0};
    float cs = 0;
    for (int o = a; o < b; o++) {
      LOADCAM(o) cs += q.rho;
      int c = 0;
      for (int i = 0; i < 3; i++)
        for (int j = i; j < 3; j++)
          V[c++] += q.w * (q.Jp[0][i] * q.Jp[0][j] + q.Jp[1][i] * q.Jp[1][j]);
      g = g + q.w * v3(q.Jp[0][0] * q.r[0] + q.Jp[1][0] * q.r[1], q.Jp[0][1] * q.r[0] + q.Jp[1][1] * q.r[1],
                       q.Jp[0][2] * q.r[0] + q.Jp[1][2] * q.r[1]);
    }
    if (cs < last) {
      last = cs;
      xb = x;
      lam *= .3f;
    } else
      lam = lam * 10 + 1e-3f;
    if (it == iters - 1)
      break;
    for (int i = 0; i < 6; i += 1)
      if (i == 0 || i == 3 || i == 5)
        V[i] += V[i] * lam + 1e-9f;
    inv3(V, I);
    x = x - smul(I, g);
  }
  X[t * 3] = xb.x;
  X[t * 3 + 1] = xb.y;
  X[t * 3 + 2] = xb.z;
}
API void fs_triangulate(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c,
                        const float *intr, const int *ci, const float2 *pp, int nt, float scale, int iters, int init,
                        float *X) {
  Cam C = {R, c, intr, ci, pp, g_mode & 1, g_mode & 2 ? 4 : 2};
  k_tri<<<(nt + 127) / 128, 128>>>(ptr, oc, xy, C, nt, scale * scale, iters, init, X);
}
__global__ void k_stat(const int *__restrict__ ptr, const int *__restrict__ oc, const float2 *__restrict__ xy, Cam C,
                       const float *__restrict__ X, int nt, float th2, uint8_t *keep, int *len, float *cosang,
                       float *err) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= nt)
    return;
  const int a = ptr[t], b = ptr[t + 1];
  V3 x = ld(X, t);
  int n = 0;
  float mc = 1, es = 0;
  for (int o = a; o < b; o++) {
    const float s2 = 1.f;
    LOADCAM(o) float e = q.r[0] * q.r[0] + q.r[1] * q.r[1];
    bool k = q.ok && e < th2;
    keep[o] = k;
    if (k)
      n++, es += sqrtf(e);
  }
  for (int o = a; o < b; o++)
    if (keep[o]) {
      V3 u = unit(x - ld(C.c, oc[o]));
      for (int p = a; p < o; p++)
        if (keep[p])
          mc = fminf(mc, dot(u, unit(x - ld(C.c, oc[p]))));
    }
  len[t] = n;
  cosang[t] = mc;
  err[t] = n ? es / n : 1e9f;
}
API void fs_stats(const int *ptr, const int *oc, const float2 *xy, const float *R, const float *c, const float *intr,
                  const int *ci, const float2 *pp, const float *X, int nt, float thr, uint8_t *keep, int *len,
                  float *cosang, float *err) {
  Cam C = {R, c, intr, ci, pp, g_mode & 1, g_mode & 2 ? 4 : 2};
  k_stat<<<(nt + 127) / 128, 128>>>(ptr, oc, xy, C, X, nt, thr * thr, keep, len, cosang, err);
}
