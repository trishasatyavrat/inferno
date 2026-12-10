#include "int8.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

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

} // namespace inferno
