// GGUF model container for GigaAM-v3 (Conformer) and GigaAM-v4 (Zapformer).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ggml.h"
#include "ggml-backend.h"

namespace asr {

struct HParams {
    std::string model_name;
    // "conformer" (GigaAM-v3) or "zapformer" (GigaAM-v4)
    std::string arch = "conformer";
    // front-end
    int  sample_rate = 16000;
    int  n_mels      = 64;
    int  n_fft       = 320;
    int  win_length  = 320;
    int  hop_length  = 160;
    bool center      = false;
    // encoder (Conformer, v3)
    int   enc_n_layers       = 16;
    int   enc_d_model        = 768;
    int   enc_n_heads        = 16;
    int   enc_d_ff           = 3072;
    int   enc_conv_kernel    = 5;
    int   enc_subs_kernel    = 5;
    int   enc_subs_factor    = 4;
    int   enc_pos_emb_max_len = 5000;
    float enc_norm_eps       = 1e-5f;
    // decoder / joint
    int dec_pred_hidden   = 320;
    int dec_pred_layers   = 1;
    int dec_num_classes   = 1025;
    int dec_blank_id      = 1024;
    int dec_joint_hidden  = 320;
    int dec_max_symbols   = 10;
    // tokenizer(s); head_names[0] uses vocab, "raw" uses vocab_raw
    std::vector<std::string> head_names;
    std::vector<std::string> vocab;
    std::vector<std::string> vocab_raw;
    // "gigaam_spm" (SentencePiece) or "gigaam_char" (raw v3 rnnt alphabet)
    std::string tokenizer_model = "gigaam_spm";

    // ---- GigaAM-v4 / Zapformer encoder -----------------------------------
    struct ZapStack {
        int downsampling_factor = 1;
        int dim = 0;
        int n_layers = 0;
        int n_heads = 0;
        int q_head_dim = 0;
        int v_head_dim = 0;
        int ff_multiple = 4;
        int conv_kernel = 0;   // 0 = no convolution module / second FFN
    };
    int zap_embed_dim = 768;
    std::vector<ZapStack> zap_stacks;
    int zap_frontend_channels[3] = {16, 32, 64};
    int zap_in_channels = 64;
    bool zap_causal_frontend = true;
    int zap_max_seq_len = 10000;
    float zap_rope_base = 10000.0f;
    float zap_rms_eps = 1e-6f;
    float zap_layer_blend = 0.25f;
    std::string zap_activation = "silu";   // "silu" or "swish" (SwishR/SwishL)
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model &) = delete;
    Model & operator=(const Model &) = delete;

    bool load(const std::string & path, std::string * err);

    const HParams & hp() const { return hp_; }

    ggml_backend_t backend() const { return backend_; }
    void set_n_threads(int n);

    // Raw tensor (may be f16/q8_0/...). Returns nullptr when missing.
    ggml_tensor * tensor(const std::string & name) const;

    // Reads a (small) tensor into a float32 host buffer; cached.  Returns
    // nullptr when the tensor is missing.
    const float * f32(const std::string & name) const;

    // Reads a tensor into `out` (converted to f32), returns false when missing.
    bool read_f32(const std::string & name, std::vector<float> & out) const;

    const std::string & path() const { return path_; }
    size_t n_tensors() const { return tensors_.size(); }

private:
    HParams hp_;
    std::string path_;
    ggml_context * ctx_ = nullptr;
    ggml_backend_t backend_ = nullptr;
    ggml_backend_buffer_t buffer_ = nullptr;
    std::unordered_map<std::string, ggml_tensor *> tensors_;
    mutable std::unordered_map<std::string, std::vector<float>> f32_cache_;
    int n_threads_ = 0;
};

}  // namespace asr
