#pragma once
#include "tensor.h"
#include <cstddef>
#include <cstdint>
#include <vector>

// int8 weight storage, one scale per output channel.
//
// float16 halved the bytes a decode step reads and bought 1.55x end to
// end. int8 halves them again. A float16 still carries its own exponent;
// an int8 is just a number from -127 to 127, so it needs a float scale
// beside it: w ~= q * scale.
//
// One scale for the whole matrix would let a single large weight crush
// every small one to zero. One scale per weight would cost as much as
// the weights. One scale per output channel sits in between: each
// output column (or row, for the tied embedding table) gets the scale
// that fits its own largest weight. That is 768 or 3072 extra floats
// against millions of int8s.
//
// Symmetric: scale = max|w| / 127, q = round(w / scale), so 0 stays
// exactly 0 and the rounding error of any weight is at most scale / 2.
namespace inferno {

struct Int8Matrix {
    // Which axis owns a scale. Cols: B is (K, N) in an x @ B layer, and
    // column j is output channel j. Rows: the (n_vocab, C) embedding
    // table, where row j is both token j's embedding and logit j's weights.
    enum class Axis { cols, rows };

    size_t rows = 0, cols = 0;
    Axis axis = Axis::cols;
    std::vector<int8_t> data;   // row-major, rows x cols
    std::vector<float> scale;   // cols entries (Axis::cols) or rows entries (Axis::rows)

    size_t size() const { return data.size(); }
    size_t bytes() const { return data.size() + scale.size() * sizeof(float); }
    bool empty() const { return data.empty(); }
};

// Quantize a 2D float32 Tensor with one scale per column / per row.
Int8Matrix quantize_cols(const Tensor& t);
Int8Matrix quantize_rows(const Tensor& t);

// Back to float32: q * scale for every entry.
Tensor to_float(const Int8Matrix& q);

// C = A @ B with A float32 (M, K) and B int8 (K, N), one scale per
// column. The scale is constant down a column, so it comes out of the
// sum: C[i][j] = scale[j] * sum_k A[i][k] * q[k][j]. The kernel sums
// raw int8s widened to float32 and multiplies by the scale once at the
// end. Same partitioning as matmul_h.
Tensor matmul_q(const Tensor& a, const Int8Matrix& b);

// C = A @ B^T with A float32 (M, K) and B int8 (N, K), one scale per
// row. For the tied LM head: logits = x @ wte^T.
Tensor matmul_bt_q(const Tensor& a, const Int8Matrix& b);

} // namespace inferno
