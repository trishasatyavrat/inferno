#include "int8.h"
#include "pool.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace inferno {

static int8_t quantize_one(float w, float inv_scale) {
    const float r = std::nearbyint(w * inv_scale);
    return static_cast<int8_t>(std::max(-127.0f, std::min(127.0f, r)));
}

// scale = max|w| / 127. An all-zero channel gets scale 0 and q = 0,
// which dequantizes back to exactly 0.
static float scale_for(float max_abs) { return max_abs / 127.0f; }
static float inverse(float scale) { return scale > 0.0f ? 1.0f / scale : 0.0f; }

Int8Matrix quantize_cols(const Tensor& t) {
    if (t.shape().size() != 2) throw std::invalid_argument("quantize_cols: 2D tensors only");
    Int8Matrix q;
    q.rows = t.shape()[0];
    q.cols = t.shape()[1];
    q.axis = Int8Matrix::Axis::cols;
    q.data.resize(t.size());
    q.scale.assign(q.cols, 0.0f);
    const float* src = t.data();

    // Two passes over a row-major matrix, both walking rows in order so
    // memory is read front to back: first the max per column, then the
    // rounding.
    std::vector<float> max_abs(q.cols, 0.0f);
    for (size_t i = 0; i < q.rows; ++i)
        for (size_t j = 0; j < q.cols; ++j)
            max_abs[j] = std::max(max_abs[j], std::fabs(src[i * q.cols + j]));
    std::vector<float> inv(q.cols);
    for (size_t j = 0; j < q.cols; ++j) {
        q.scale[j] = scale_for(max_abs[j]);
        inv[j] = inverse(q.scale[j]);
    }
    for (size_t i = 0; i < q.rows; ++i)
        for (size_t j = 0; j < q.cols; ++j)
            q.data[i * q.cols + j] = quantize_one(src[i * q.cols + j], inv[j]);
    return q;
}

Int8Matrix quantize_rows(const Tensor& t) {
    if (t.shape().size() != 2) throw std::invalid_argument("quantize_rows: 2D tensors only");
    Int8Matrix q;
    q.rows = t.shape()[0];
    q.cols = t.shape()[1];
    q.axis = Int8Matrix::Axis::rows;
    q.data.resize(t.size());
    q.scale.assign(q.rows, 0.0f);
    const float* src = t.data();
    for (size_t i = 0; i < q.rows; ++i) {
        const float* row = src + i * q.cols;
        float m = 0.0f;
        for (size_t j = 0; j < q.cols; ++j) m = std::max(m, std::fabs(row[j]));
        q.scale[i] = scale_for(m);
        const float inv = inverse(q.scale[i]);
        for (size_t j = 0; j < q.cols; ++j) q.data[i * q.cols + j] = quantize_one(row[j], inv);
    }
    return q;
}

Tensor to_float(const Int8Matrix& q) {
    Tensor t({q.rows, q.cols});
    float* dst = t.data();
    for (size_t i = 0; i < q.rows; ++i)
        for (size_t j = 0; j < q.cols; ++j) {
            const float s = q.axis == Int8Matrix::Axis::cols ? q.scale[j] : q.scale[i];
            dst[i * q.cols + j] = static_cast<float>(q.data[i * q.cols + j]) * s;
        }
    return t;
}

#if defined(__ARM_NEON)
// 16 int8s -> four float32x4. int8 to int16 to int32 to float: three
// widening steps, all in registers. The cost is a few extra
// instructions per 16 weights; the gain is reading 16 bytes instead of
// 32 (float16) or 64 (float32).
static inline void widen16(const int8_t* p, float32x4_t& f0, float32x4_t& f1,
                           float32x4_t& f2, float32x4_t& f3) {
    const int8x16_t q = vld1q_s8(p);
    const int16x8_t lo = vmovl_s8(vget_low_s8(q)), hi = vmovl_high_s8(q);
    f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
    f1 = vcvtq_f32_s32(vmovl_high_s16(lo));
    f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
    f3 = vcvtq_f32_s32(vmovl_high_s16(hi));
}
#endif

// Rows [i0, i1), columns [j0, j1) of C = A @ B, B int8 with column
// scales. Same 1x16 register strip as the float32 and float16 kernels.
static void tile_q(const float* A, const int8_t* B, const float* S, float* C,
                   size_t K, size_t N, size_t i0, size_t i1, size_t j0, size_t j1) {
    for (size_t i = i0; i < i1; ++i) {
        const float* a_row = A + i * K;
        float* c_row = C + i * N;
        size_t j = j0;
#if defined(__ARM_NEON)
        for (; j + 16 <= j1; j += 16) {
            float32x4_t c0 = vdupq_n_f32(0.0f), c1 = c0, c2 = c0, c3 = c0;
            for (size_t k = 0; k < K; ++k) {
                const float32x4_t va = vdupq_n_f32(a_row[k]);
                float32x4_t b0, b1, b2, b3;
                widen16(B + k * N + j, b0, b1, b2, b3);
                c0 = vfmaq_f32(c0, va, b0);
                c1 = vfmaq_f32(c1, va, b1);
                c2 = vfmaq_f32(c2, va, b2);
                c3 = vfmaq_f32(c3, va, b3);
            }
            vst1q_f32(c_row + j,      vmulq_f32(c0, vld1q_f32(S + j)));
            vst1q_f32(c_row + j + 4,  vmulq_f32(c1, vld1q_f32(S + j + 4)));
            vst1q_f32(c_row + j + 8,  vmulq_f32(c2, vld1q_f32(S + j + 8)));
            vst1q_f32(c_row + j + 12, vmulq_f32(c3, vld1q_f32(S + j + 12)));
        }
#endif
        for (; j < j1; ++j) {
            float acc = 0.0f;
            for (size_t k = 0; k < K; ++k) acc += a_row[k] * static_cast<float>(B[k * N + j]);
            c_row[j] = acc * S[j];
        }
    }
}

Tensor matmul_q(const Tensor& a, const Int8Matrix& b) {
    if (a.shape().size() != 2 || a.shape()[1] != b.rows)
        throw std::invalid_argument("matmul_q: A must be (M, K) with K = B.rows");
    if (b.axis != Int8Matrix::Axis::cols)
        throw std::invalid_argument("matmul_q: B needs per-column scales");
    const size_t M = a.shape()[0], K = b.rows, N = b.cols;
    Tensor c({M, N});
    const float* A = a.data();
    const int8_t* B = b.data.data();
    const float* S = b.scale.data();
    float* C = c.data();
    const size_t n_threads = pool_threads(), oversub = 4;

    // Thresholds copied from matmul_h, so the three weight formats
    // differ only in the bytes they read.
    const size_t row_chunks = std::min(n_threads * oversub, std::max<size_t>(1, M / 16));
    if (row_chunks <= 1) {
        const size_t col_chunks = std::min(n_threads * oversub, std::max<size_t>(1, (M * K * N) >> 18));
        if (col_chunks <= 1 || N < 32) { tile_q(A, B, S, C, K, N, 0, M, 0, N); return c; }
        const size_t strip = ((N + col_chunks - 1) / col_chunks + 15) / 16 * 16;
        parallel_for((N + strip - 1) / strip, [&](size_t t) {
            const size_t j0 = t * strip;
            tile_q(A, B, S, C, K, N, 0, M, j0, std::min(N, j0 + strip));
        });
        return c;
    }
    const size_t rows_per = (M + row_chunks - 1) / row_chunks;
    parallel_for((M + rows_per - 1) / rows_per, [&](size_t t) {
        const size_t i0 = t * rows_per;
        tile_q(A, B, S, C, K, N, i0, std::min(M, i0 + rows_per), 0, N);
    });
    return c;
}

// Rows [i0, i1), columns [j0, j1) of C = A @ B^T, B (N, K) int8 with row
// scales: each output is dot(a_row, q_row) * scale[row].
static void bt_tile_q(const float* A, const int8_t* B, const float* S, float* C,
                      size_t K, size_t N, size_t i0, size_t i1, size_t j0, size_t j1) {
    for (size_t i = i0; i < i1; ++i) {
        const float* a_row = A + i * K;
        for (size_t j = j0; j < j1; ++j) {
            const int8_t* b_row = B + j * K;
            size_t k = 0;
            float acc = 0.0f;
#if defined(__ARM_NEON)
            float32x4_t v0 = vdupq_n_f32(0.0f), v1 = v0, v2 = v0, v3 = v0;
            for (; k + 16 <= K; k += 16) {
                float32x4_t b0, b1, b2, b3;
                widen16(b_row + k, b0, b1, b2, b3);
                v0 = vfmaq_f32(v0, vld1q_f32(a_row + k), b0);
                v1 = vfmaq_f32(v1, vld1q_f32(a_row + k + 4), b1);
                v2 = vfmaq_f32(v2, vld1q_f32(a_row + k + 8), b2);
                v3 = vfmaq_f32(v3, vld1q_f32(a_row + k + 12), b3);
            }
            acc = vaddvq_f32(vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)));
#endif
            for (; k < K; ++k) acc += a_row[k] * static_cast<float>(b_row[k]);
            C[i * N + j] = acc * S[j];
        }
    }
}

Tensor matmul_bt_q(const Tensor& a, const Int8Matrix& b) {
    if (a.shape().size() != 2 || a.shape()[1] != b.cols)
        throw std::invalid_argument("matmul_bt_q: A must be (M, K) with K = B.cols");
    if (b.axis != Int8Matrix::Axis::rows)
        throw std::invalid_argument("matmul_bt_q: B needs per-row scales");
    const size_t M = a.shape()[0], K = b.cols, N = b.rows;
    Tensor c({M, N});
    const float* A = a.data();
    const int8_t* B = b.data.data();
    const float* S = b.scale.data();
    float* C = c.data();
    const size_t chunks = pool_threads() * 4;
    if (static_cast<double>(M) * N * K < 1e6) { bt_tile_q(A, B, S, C, K, N, 0, M, 0, N); return c; }
    const size_t cols_per = (N + chunks - 1) / chunks;
    parallel_for((N + cols_per - 1) / cols_per, [&](size_t t) {
        const size_t j0 = t * cols_per;
        bt_tile_q(A, B, S, C, K, N, 0, M, j0, std::min(N, j0 + cols_per));
    });
    return c;
}

} // namespace inferno
