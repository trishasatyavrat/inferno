// int8 storage tests. Run via `make test`.
#include "../src/int8.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>

using namespace inferno;

// Every entry must come back within half a step of its own channel.
static void check_round_trip(const Tensor& w, const Int8Matrix& q, double& worst_steps) {
    Tensor r = to_float(q);
    for (size_t i = 0; i < q.rows; ++i)
        for (size_t j = 0; j < q.cols; ++j) {
            const float s = q.axis == Int8Matrix::Axis::cols ? q.scale[j] : q.scale[i];
            const float err = std::fabs(r.data()[i * q.cols + j] - w.data()[i * q.cols + j]);
            if (s == 0.0f) { assert(err == 0.0f); continue; }
            worst_steps = std::max(worst_steps, static_cast<double>(err / s));
            // 0.5 step plus float rounding in w / s and q * s.
            assert(err <= 0.5f * s * (1.0f + 1e-5f));
        }
}

int main() {
    // Hand-checked: column 0 has max 1.27 -> scale 0.01; column 1 is all
    // zeros -> scale 0 and q 0; column 2 has max 2.54 -> scale 0.02.
    {
        Tensor t({2, 3});
        const float v[6] = {1.27f, 0.0f, -2.54f,
                            -0.5f, 0.0f, 1.0f};
        for (int i = 0; i < 6; ++i) t.data()[i] = v[i];
        Int8Matrix q = quantize_cols(t);
        assert(q.rows == 2 && q.cols == 3 && q.scale.size() == 3);
        assert(std::fabs(q.scale[0] - 0.01f) < 1e-7f && q.scale[1] == 0.0f &&
               std::fabs(q.scale[2] - 0.02f) < 1e-7f);
        assert(q.data[0] == 127 && q.data[1] == 0 && q.data[2] == -127);
        assert(q.data[3] == -50 && q.data[4] == 0 && q.data[5] == 50);
        Tensor back = to_float(q);
        assert(back.data()[1] == 0.0f && back.data()[4] == 0.0f);
    }

    // Per-channel matters: one column of large weights must not wreck
    // the precision of a column of small ones.
    {
        Tensor t({4, 2});
        const float v[8] = {100.0f, 0.001f, -50.0f, 0.002f, 25.0f, -0.003f, 1.0f, 0.004f};
        for (int i = 0; i < 8; ++i) t.data()[i] = v[i];
        Tensor back = to_float(quantize_cols(t));
        for (int i = 1; i < 8; i += 2) assert(std::fabs(back.data()[i] - v[i]) < 0.004f / 127.0f);
    }

    // GPT-2-like weights at real layer shapes, both axes, plus a ragged
    // shape. Error must stay within half a step everywhere.
    std::mt19937 g(5);
    std::normal_distribution<float> d(0.0f, 0.1f);
    double worst = 0.0;
    size_t checked = 0;
    const size_t shapes[][2] = {{768, 2304}, {3072, 768}, {317, 333}};
    for (auto& s : shapes) {
        Tensor w({s[0], s[1]});
        for (size_t i = 0; i < w.size(); ++i) w.data()[i] = d(g);
        Int8Matrix qc = quantize_cols(w), qr = quantize_rows(w);
        assert(qc.scale.size() == s[1] && qr.scale.size() == s[0]);
        assert(qc.bytes() == w.size() + s[1] * 4);
        check_round_trip(w, qc, worst);
        check_round_trip(w, qr, worst);
        checked += 2 * w.size();
    }

    std::printf("int8 tests passed (hand-checked scales; per-channel keeps small columns; "
                "worst error %.3f steps over %zu weights, limit 0.5)\n", worst, checked);
    return 0;
}
