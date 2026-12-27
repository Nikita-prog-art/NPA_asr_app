// GigaAM-v4 Zapformer encoder on top of ggml (full-context inference).
//
// The reference implementation is the `ZapformerEncoder` of GigaAM-v4
// (HF ai-sage/GigaAM-v4, revision rnnt).  Only the full-context path is
// ported: bidirectional attention, causal 2-D convolutional front-end and
// RoPE, three encoder stacks (downsampling 1,2,1).
//
// Activations use ggml's channel-first layout [features, T].  The first
// stage (the 2-D front-end: conv1/conv2/conv3 + ConvNeXt + output projection)
// is small and irregular, so it runs in plain C++/f32 and its result is fed
// to the ggml graph as a leaf tensor.
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/model.h"

namespace asr {

class ZapformerEncoder {
public:
    ZapformerEncoder();
    ~ZapformerEncoder();
    ZapformerEncoder(const ZapformerEncoder &) = delete;
    ZapformerEncoder & operator=(const ZapformerEncoder &) = delete;

    bool init(const Model & model, std::string * err);

    // Number of encoder frames for a given number of mel frames.
    int enc_frames(int T_mel) const;

    // `mel` holds T_mel * n_mels floats, time-major (frame t at t*n_mels).
    // On success `out` holds T_enc * 768 floats, time-major (frame t at
    // t*768).  `dumps` receives named [T, D] buffers for numerical debugging.
    bool run(const float * mel, int T_mel, std::vector<float> & out, int * T_enc, std::string * err,
             std::vector<std::pair<std::string, std::vector<float>>> * dumps = nullptr);

    void set_n_threads(int n);

private:
    struct FrontendWeights {
        std::vector<float> conv1_w, conv1_b;
        std::vector<float> conv2_w, conv2_b;
        std::vector<float> conv3_w, conv3_b;
        std::vector<float> dw_w, dw_b;
        std::vector<float> pw1_w, pw1_b;
        std::vector<float> pw2_w, pw2_b;
    };

    bool load_frontend(std::string * err);
    void run_frontend(const float * mel, int T_mel, int T_fe, std::vector<float> & x960) const;

    ggml_tensor * w32(const std::string & name);
    ggml_tensor * w32_2d(const std::string & name, int d0, int d1);
    ggml_tensor * act(ggml_context * ctx, ggml_tensor * x, bool convnext) const;

    const Model * model_ = nullptr;
    ggml_context * wctx_ = nullptr;
    std::unordered_map<std::string, ggml_tensor *> w32_;
    ggml_gallocr_t galloc_ = nullptr;
    int n_threads_ = 0;
    FrontendWeights fe_;
    bool act_is_silu_ = true;
    ggml_tensor * swish_r_[4] = {nullptr, nullptr, nullptr, nullptr};
    ggml_tensor * swish_l_[4] = {nullptr, nullptr, nullptr, nullptr};
};

}  // namespace asr
