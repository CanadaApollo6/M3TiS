// Offline REAP++. All external matrices are contiguous row-major.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

static __device__ float e2m1(unsigned q) {
    const float lut[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return (q & 8) ? -lut[q & 7] : lut[q & 7];
}

extern "C" __global__ void reap_mxfp4_dequant_f32(
    const unsigned char *nib, const unsigned char *sc, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = e2m1(nib[i / 2] >> (4 * (i & 1))) * __uint_as_float(unsigned(sc[i / 32]) << 23);
}

static __device__ unsigned reap_e2m1_rne(float v, float scale) {
    float a = fabsf(v) / scale;
    unsigned code = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f)
                  + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
    return v < 0 && code ? code | 8 : code;
}

// One warp per 32 columns. Store Q-W in compact row-major order for the
// trailing GPTQ update, but write packed values at the final matrix stride.
extern "C" __global__ void reap_mxfp4_quant_f32(
    const float *w, unsigned char *nib, unsigned char *sc, float *err,
    int *bad, int n, int stride, int start, int width, const float *diag, int search) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return; // n is a multiple of 32
    int pos = (i / width) * stride + start + i % width;
    float v = w[pos];
    if (!isfinite(v)) atomicExch(bad, 1);
    float amax = fabsf(v);
    for (int s = 16; s; s >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, s));
    // All subnormals saturate to the minimum encoded exponent.
    int exp = max(1, min(254, int(__float_as_uint(amax) >> 23) - 2));
    const int base = exp;
    // Prefer the OCP exponent on ties. Every lane must choose the same
    // exponent, so reduce the cost across the entire warp before comparing.
    double best = INFINITY;
    unsigned code = 0;
    float scale = 0.f;
    for (int t = 0; t < (search ? 3 : 1); ++t) {
        int e = max(1, min(254, base + (t == 1 ? -1 : t == 2 ? 1 : 0)));
        float s = __uint_as_float(unsigned(e) << 23);
        unsigned q = reap_e2m1_rne(v, s);
        if (search) {
            double delta = double(e2m1(q)) * s - v;
            double cost = delta * delta * (diag ? diag[pos % stride] : 1.f);
            for (int d = 16; d; d >>= 1)
                cost += __shfl_xor_sync(0xffffffff, cost, d);
            if (cost >= best) continue;
            best = cost;
        }
        scale = s;
        code = q;
        exp = e;
    }
    bool nonzero = __any_sync(0xffffffff, code != 0);
    unsigned hi = __shfl_xor_sync(0xffffffff, code, 1);
    if (!(i & 1)) nib[pos / 2] = code | (hi << 4);
    if (!(i & 31)) sc[pos / 32] = nonzero ? exp : 0;
    if (err) err[i] = e2m1(code) * scale - v;
}

static __device__ float reap_e4m3(unsigned code) {
    unsigned mag = code & 127;
    if (mag == 127) return 0.f;
    float x = mag < 8 ? mag / 512.f : __uint_as_float((mag << 20) + (120u << 23));
    return code & 128 ? -x : x;
}

static __device__ float reap_ue8(unsigned b) {
    return b == 0 ? 0x1p-127f : b == 255 ? 0.f : __uint_as_float(b << 23);
}

extern "C" __global__ void reap_mxfp8_dequant_f32(
    const uint8_t *codes, const uint8_t *scales, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = reap_e4m3(codes[i]) * reap_ue8(scales[i / 32]);
}

// Shared exponent floor(log2(amax)) - 8. Round once, including the
// subnormal-to-normal boundary, and saturate at the last finite code.
extern "C" __global__ void reap_mxfp8_quant_f32(
    const float *w, uint8_t *codes, uint8_t *scales, float *err,
    int *bad, int n, int cols, int col0, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int pos = (i / width) * cols + col0 + i % width;
    float v = w[pos];
    if (!isfinite(v)) atomicExch(bad, 1);
    float amax = fabsf(v);
    for (int s = 16; s; s >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, s));
    unsigned exp = max(0, int(__float_as_uint(amax) >> 23) - 8);
    float scale = reap_ue8(exp);
    float a = fminf(fabsf(v) / scale, 448.f);
    unsigned u = __float_as_uint(a);
    unsigned mag = a < 0x1p-6f ? __float2uint_rn(a * 512.f)
                              : ((u + 0x7ffffu + ((u >> 20) & 1)) >> 20) - (120u << 3);
    unsigned code = mag | ((__float_as_uint(v) >> 24) & 128);
    codes[pos] = code;
    if (!(i & 31)) scales[pos / 32] = exp;
    if (err) err[i] = reap_e4m3(code) * scale - v;
}

extern "C" __global__ void reap_swiglu_weighted_f32(
    const float *gate, const float *up, const float *g, float *out, int n, int h, float limit) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gf = float(__float2bfloat16_rn(gate[i]));
    float uf = float(__float2bfloat16_rn(up[i]));
    if (limit > 0.f) {
        gf = fminf(gf, limit);
        uf = fmaxf(-limit, fminf(uf, limit));
    }
    float y = (gf * (1.f / (1.f + expf(-gf)))) * uf * g[i / h];
    out[i] = float(__float2bfloat16_rn(y));
}

extern "C" __global__ void reap_clamped_relu2_weighted_f32(
    float *x, const float *g, int n, int h, float clamp_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || !isfinite(x[i])) return;
    float c = clamp_scale * tanhf(x[i] / clamp_scale);
    float r = fmaxf(0.f, float(__float2bfloat16_rn(c)));
    x[i] = float(__float2bfloat16_rn(r * r)) * g[i / h];
}

extern "C" __global__ void reap_situ_weighted_f32(
    const float *gate, const float *up, const float *g, float *out,
    int n, int h, float beta, float linear_beta) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float s = beta * tanhf(gate[i] / beta) * (1.f / (1.f + expf(-gate[i])))
              * (linear_beta * tanhf(up[i] / linear_beta));
    out[i] = float(__float2bfloat16_rn(s)) * g[i / h];
}

extern "C" __global__ void reap_col_l2_norms_f32(
    const float *x, float *norm, int rows, int cols) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= cols) return;
    float sum = 0;
    for (int i = 0; i < rows; ++i) sum += x[i * cols + j] * x[i * cols + j];
    norm[j] = sqrtf(sum);
}

extern "C" __global__ void reap_row_sq_f32(
    const float *x, const float *other, float *sq, int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float sum = 0;
    for (int col = lane; col < cols; col += 32) {
        int i = row * cols + col;
        float v = x[i] - (other ? other[i] : 0.f);
        sum += v * v;
    }
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    if (!lane) sq[row] = sum;
}

extern "C" __global__ void reap_gather_cols_f32(
    const float *x, const int *indices, float *out, int n, int cols, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[(i / k) * cols + indices[i % k]];
}

extern "C" __global__ void reap_axpy_f32(float *x, const float *y, int n, float a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += a * y[i];
}

extern "C" __global__ void reap_diag_f32(const float *x, float *out, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) out[i] = x[i * (k + 1)];
}

extern "C" __global__ void reap_add_diag_f32(float *x, int k, float ridge) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) x[i * (k + 1)] += ridge;
}

extern "C" __global__ void reap_add_diag_f64(double *x, int k, double ridge) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) x[i * (k + 1)] += ridge;
}

extern "C" __global__ void reap_widen(const float *x, double *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = x[i];
}

extern "C" __global__ void reap_narrow(const double *x, float *out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = float(x[i]);
}

extern "C" __global__ void reap_diag_f64(const double *x, double *out, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < k) out[i] = x[i * (k + 1)];
}

extern "C" __global__ void reap_mirror_lower(void *a, int k, int wide) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int col = i / k, row = i % k;
    if (col < k && row < col) {
        int j = row * k + col;
        if (wide) static_cast<double *>(a)[i] = static_cast<double *>(a)[j];
        else static_cast<float *>(a)[i] = static_cast<float *>(a)[j];
    }
}


// Column-major submatrix G[rows,cols] with arbitrary selected indices.
extern "C" __global__ void reap_subgram(
    const float *g, const int *rows, const int *cols, float *out, int h, int r, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = g[cols[i / r] * h + rows[i % r]];
}

// Scatter the retained W2 columns over -W_full. Unselected columns stay negative.
extern "C" __global__ void reap_difference(
    const float *full, const float *kept, const int *inverse, float *out, int h, int k, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int j = inverse[i % h];
    out[i] = (j < 0 ? 0.f : kept[(i / h) * k + j]) - full[i];
}

extern "C" __global__ void reap_row_dot(
    const float *a, const float *b, double *out, int rows, int cols) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    double sum = 0.;
    for (int j = lane; j < cols; j += 32) {
        int i = row * cols + j;
        sum += double(a[i]) * b[i];
    }
    for (int s = 16; s; s >>= 1) sum += __shfl_down_sync(0xffffffff, sum, s);
    if (!lane) out[row] = sum;
}
