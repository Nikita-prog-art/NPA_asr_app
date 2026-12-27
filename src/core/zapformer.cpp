#include "core/zapformer.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "ggml-alloc.h"

namespace asr {

namespace {

struct BuildError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// ggml_add with a diagnostic instead of a bare GGML_ASSERT
ggml_tensor * add_bc(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * tag) {
    if (!ggml_can_repeat(b, a)) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "broadcast failed in %s: a=(%lld,%lld,%lld,%lld) b=(%lld,%lld,%lld,%lld)", tag,
                      (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3],
                      (long long) b->ne[0], (long long) b->ne[1], (long long) b->ne[2], (long long) b->ne[3]);
        throw BuildError(buf);
    }
    return ggml_add(ctx, a, b);
}

ggml_tensor * mm(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, const char * tag) {
    const bool ok = (a->ne[0] == b->ne[0]) && (b->ne[2] % a->ne[2] == 0) &&
                    (b->ne[3] % a->ne[3] == 0) && (a->nb[0] <= a->nb[1]);
    if (!ok) {
        char buf[320];
        std::snprintf(buf, sizeof(buf),
                      "mul_mat %s: a=(%lld,%lld,%lld,%lld) nb0=%zu nb1=%zu b=(%lld,%lld,%lld,%lld)", tag,
                      (long long) a->ne[0], (long long) a->ne[1], (long long) a->ne[2], (long long) a->ne[3],
                      (size_t) a->nb[0], (size_t) a->nb[1],
                      (long long) b->ne[0], (long long) b->ne[1], (long long) b->ne[2], (long long) b->ne[3]);
        throw BuildError(buf);
    }
    return ggml_mul_mat(ctx, a, b);
}

// y = W x + b  (W has ggml shape [in, out], x is [in, T])
ggml_tensor * linear(ggml_context * ctx, ggml_tensor * w, ggml_tensor * b, ggml_tensor * x) {
    ggml_tensor * y = mm(ctx, w, x, "linear");
    if (b != nullptr) y = add_bc(ctx, y, b, "linear_bias");
    return y;
}

// RMSNormTorch: x * rsqrt(mean(x^2) + eps) * weight
ggml_tensor * rms_norm(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, float eps) {
    return ggml_mul(ctx, ggml_rms_norm(ctx, x, eps), w);
}

// Rows [row_off, row_off+rows) of a 2-D weight tensor [in, total_rows].
ggml_tensor * view_rows(ggml_context * ctx, ggml_tensor * w, int rows, int row_off) {
    return ggml_view_2d(ctx, w, w->ne[0], rows, w->nb[1],
                        static_cast<size_t>(row_off) * w->nb[1]);
}

ggml_tensor * view_vec(ggml_context * ctx, ggml_tensor * v, int n, int off) {
    return ggml_view_1d(ctx, v, n, static_cast<size_t>(off) * sizeof(float));
}

// Depthwise 1-D convolution with a float32 im2col (kernel [K,1,C]).
ggml_tensor * conv1d_dw_f32(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int p0,
                            int d0) {
    ggml_tensor * nb = ggml_reshape_4d(ctx, b, b->ne[0], 1, b->ne[1], b->ne[2]);
    ggml_tensor * im2col = ggml_im2col(ctx, a, nb, s0, 0, p0, 0, d0, 0, false, GGML_TYPE_F32);
    ggml_tensor * r = ggml_mul_mat(ctx, a, im2col);  // [1, OW, C]
    return ggml_reshape_3d(ctx, r, r->ne[1], r->ne[2], 1);
}

// Appends `pad` all-zero frames to a [C, T] tensor.
ggml_tensor * pad_time_zero(ggml_context * ctx, ggml_tensor * x, int pad) {
    if (pad <= 0) return x;
    ggml_tensor * zero = ggml_scale(ctx, ggml_view_2d(ctx, x, x->ne[0], 1, x->nb[1], 0), 0.0f);
    for (int i = 0; i < pad; ++i) x = ggml_concat(ctx, x, zero, 1);
    return x;
}

// ---------------------------------------------------------------- scalar front-end

inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }

enum class ActKind { SiLU, SwishR, SwishL };

inline float act_f(float x, ActKind k) {
    if (k == ActKind::SiLU) return silu_f(x);
    if (k == ActKind::SwishR) {
        return silu_f(0.683202862739563f * x - 0.31602001190185547f) -
               0.012898006476461887f * x + 0.133248575988922f;
    }
    return silu_f(0.639521598815918f * x - 2.087040662765503f) -
           0.021007252857089043f * x + 0.2303316444158554f;
}

// 2-D convolution, channel-major [C][H][W], weight [OC][IC][KH][KW].
void conv2d_scalar(const float * in, int ic, int ih, int iw, const float * w, const float * b,
                   int oc, int kh, int kw, int sh, int sw, int pt, int pb, int pl, int pr,
                   float * out, int * oh_out, int * ow_out) {
    const int oh = (ih + pt + pb - kh) / sh + 1;
    const int ow = (iw + pl + pr - kw) / sw + 1;
    if (oh_out) *oh_out = oh;
    if (ow_out) *ow_out = ow;
    const size_t plane = static_cast<size_t>(oh) * ow;
    for (int o = 0; o < oc; ++o) {
        float * dst = out + static_cast<size_t>(o) * plane;
        const float bv = b ? b[o] : 0.0f;
        for (size_t i = 0; i < plane; ++i) dst[i] = bv;
        for (int i = 0; i < ic; ++i) {
            const float * src = in + static_cast<size_t>(i) * ih * iw;
            for (int ky = 0; ky < kh; ++ky) {
                for (int kx = 0; kx < kw; ++kx) {
                    const float wv = w[((static_cast<size_t>(o) * ic + i) * kh + ky) * kw + kx];
                    if (wv == 0.0f) continue;
                    for (int y = 0; y < oh; ++y) {
                        const int sy = y * sh + ky - pt;
                        if (sy < 0 || sy >= ih) continue;
                        const float * srow = src + static_cast<size_t>(sy) * iw;
                        float * drow = dst + static_cast<size_t>(y) * ow;
                        if (sw == 1) {
                            const int x0 = kx - pl;
                            const int lo = std::max(0, -x0);
                            const int hi = std::min(ow, iw - x0);
                            for (int x = lo; x < hi; ++x) drow[x] += wv * srow[x + x0];
                        } else {
                            for (int x = 0; x < ow; ++x) {
                                const int sx = x * sw + kx - pl;
                                if (sx >= 0 && sx < iw) drow[x] += wv * srow[sx];
                            }
                        }
                    }
                }
            }
        }
    }
}

// Depthwise 2-D convolution, weight [C][1][KH][KW].
void depthwise2d_scalar(const float * in, int c, int ih, int iw, const float * w, const float * b,
                        int kh, int kw, int pt, int pb, int pl, int pr, float * out,
                        int * oh_out, int * ow_out) {
    const int oh = (ih + pt + pb - kh) + 1;
    const int ow = (iw + pl + pr - kw) + 1;
    if (oh_out) *oh_out = oh;
    if (ow_out) *ow_out = ow;
    for (int ch = 0; ch < c; ++ch) {
        const float * src = in + static_cast<size_t>(ch) * ih * iw;
        float * dst = out + static_cast<size_t>(ch) * oh * ow;
        const float bv = b ? b[ch] : 0.0f;
        for (int y = 0; y < oh; ++y) {
            for (int x = 0; x < ow; ++x) {
                float acc = bv;
                for (int ky = 0; ky < kh; ++ky) {
                    const int sy = y + ky - pt;
                    if (sy < 0 || sy >= ih) continue;
                    for (int kx = 0; kx < kw; ++kx) {
                        const int sx = x + kx - pl;
                        if (sx < 0 || sx >= iw) continue;
                        acc += w[(static_cast<size_t>(ch) * kh + ky) * kw + kx] *
                               src[static_cast<size_t>(sy) * iw + sx];
                    }
                }
                dst[static_cast<size_t>(y) * ow + x] = acc;
            }
        }
    }
}

// 1x1 convolution (matrix multiply per spatial position), weight [OC][IC].
void pointwise_scalar(const float * in, int ic, int oc, int n, const float * w, const float * b,
                      float * out) {
    for (int o = 0; o < oc; ++o) {
        float * dst = out + static_cast<size_t>(o) * n;
        const float bv = b ? b[o] : 0.0f;
        for (int i = 0; i < n; ++i) dst[i] = bv;
        for (int i = 0; i < ic; ++i) {
            const float wv = w[static_cast<size_t>(o) * ic + i];
            const float * src = in + static_cast<size_t>(i) * n;
            for (int j = 0; j < n; ++j) dst[j] += wv * src[j];
        }
    }
}

}  // namespace

ZapformerEncoder::ZapformerEncoder() = default;

ZapformerEncoder::~ZapformerEncoder() {
    if (galloc_) ggml_gallocr_free(galloc_);
    if (wctx_) ggml_free(wctx_);
}

int ZapformerEncoder::enc_frames(int T_mel) const {
    auto conv = [](int n) { return n >= 1 ? (n - 1) / 2 + 1 : 0; };
    return conv(conv(T_mel));
}

bool ZapformerEncoder::load_frontend(std::string * err) {
    const HParams & hp = model_->hp();
    const int c1 = hp.zap_frontend_channels[0];
    const int c2 = hp.zap_frontend_channels[1];
    const int c3 = hp.zap_frontend_channels[2];

    struct Req {
        const char * name;
        std::vector<float> * dst;
        size_t n;
    };
    const Req reqs[] = {
        {"zap.embed.conv1.weight", &fe_.conv1_w, static_cast<size_t>(c1) * 9},
        {"zap.embed.conv1.bias", &fe_.conv1_b, static_cast<size_t>(c1)},
        {"zap.embed.conv2.weight", &fe_.conv2_w, static_cast<size_t>(c2) * c1 * 9},
        {"zap.embed.conv2.bias", &fe_.conv2_b, static_cast<size_t>(c2)},
        {"zap.embed.conv3.weight", &fe_.conv3_w, static_cast<size_t>(c3) * c2 * 9},
        {"zap.embed.conv3.bias", &fe_.conv3_b, static_cast<size_t>(c3)},
        {"zap.embed.convnext.depthwise_conv.weight", &fe_.dw_w, static_cast<size_t>(c3) * 9},
        {"zap.embed.convnext.depthwise_conv.bias", &fe_.dw_b, static_cast<size_t>(c3)},
        {"zap.embed.convnext.pointwise_conv1.weight", &fe_.pw1_w, static_cast<size_t>(3) * c3 * c3},
        {"zap.embed.convnext.pointwise_conv1.bias", &fe_.pw1_b, static_cast<size_t>(3) * c3},
        {"zap.embed.convnext.pointwise_conv2.weight", &fe_.pw2_w, static_cast<size_t>(c3) * 3 * c3},
        {"zap.embed.convnext.pointwise_conv2.bias", &fe_.pw2_b, static_cast<size_t>(c3)},
    };
    for (const auto & r : reqs) {
        if (!model_->read_f32(r.name, *r.dst)) {
            if (err) *err = std::string("missing tensor: ") + r.name;
            return false;
        }
        if (r.dst->size() != r.n) {
            if (err) *err = std::string("unexpected size of ") + r.name;
            return false;
        }
    }
    if (!model_->tensor("zap.embed.out.weight") || !model_->tensor("zap.embed.out.bias")) {
        if (err) *err = "missing zap.embed.out tensors";
        return false;
    }
    return true;
}

void ZapformerEncoder::run_frontend(const float * mel, int T_mel, int T_fe,
                                    std::vector<float> & x960) const {
    const HParams & hp = model_->hp();
    const int c1 = hp.zap_frontend_channels[0];
    const int c2 = hp.zap_frontend_channels[1];
    const int c3 = hp.zap_frontend_channels[2];
    const int f0 = hp.n_mels;
    const ActKind an = act_is_silu_ ? ActKind::SiLU : ActKind::SwishR;
    const ActKind ac = act_is_silu_ ? ActKind::SiLU : ActKind::SwishL;

    int t1 = 0, f1 = 0;
    std::vector<float> a1(static_cast<size_t>(c1) * T_mel * f0);
    // the raw mel tensor is already [1, T, F] (time-major)
    conv2d_scalar(mel, 1, T_mel, f0, fe_.conv1_w.data(), fe_.conv1_b.data(), c1, 3, 3, 1, 1,
                  2, 0, 1, 1, a1.data(), &t1, &f1);
    for (float & v : a1) v = act_f(v, an);

    int t2 = 0, f2 = 0;
    std::vector<float> a2(static_cast<size_t>(c2) * ((t1 - 1) / 2 + 1) * ((f1 - 3) / 2 + 1));
    conv2d_scalar(a1.data(), c1, t1, f1, fe_.conv2_w.data(), fe_.conv2_b.data(), c2, 3, 3, 2, 2,
                  1, 1, 0, 0, a2.data(), &t2, &f2);
    for (float & v : a2) v = act_f(v, an);

    int t3 = 0, f3 = 0;
    std::vector<float> a3(static_cast<size_t>(c3) * ((t2 - 1) / 2 + 1) * ((f2 - 3) / 2 + 1));
    conv2d_scalar(a2.data(), c2, t2, f2, fe_.conv3_w.data(), fe_.conv3_b.data(), c3, 3, 3, 2, 2,
                  1, 1, 0, 0, a3.data(), &t3, &f3);
    for (float & v : a3) v = act_f(v, an);

    if (t3 != T_fe) {
        throw BuildError("front-end output length mismatch: got " + std::to_string(t3) +
                         ", expected " + std::to_string(T_fe));
    }

    const size_t n3 = static_cast<size_t>(c3) * t3 * f3;
    std::vector<float> dw(n3);
    int th = 0, tw = 0;
    depthwise2d_scalar(a3.data(), c3, t3, f3, fe_.dw_w.data(), fe_.dw_b.data(), 3, 3, 2, 0, 1, 1,
                       dw.data(), &th, &tw);

    const int n_pix = t3 * f3;
    std::vector<float> pw1(static_cast<size_t>(3 * c3) * n_pix);
    pointwise_scalar(dw.data(), c3, 3 * c3, n_pix, fe_.pw1_w.data(), fe_.pw1_b.data(), pw1.data());
    for (float & v : pw1) v = act_f(v, ac);

    // ConvNeXt residual: the activation happens after the first pointwise conv,
    // not after the depthwise one.
    std::vector<float> pw2(n3);
    pointwise_scalar(pw1.data(), 3 * c3, c3, n_pix, fe_.pw2_w.data(), fe_.pw2_b.data(), pw2.data());
    for (size_t i = 0; i < n3; ++i) pw2[i] += a3[i];

    // flatten (channel, freq) per frame in c-major / f-fastest order
    const int d_flat = c3 * f3;
    x960.assign(static_cast<size_t>(t3) * d_flat, 0.0f);
    for (int t = 0; t < t3; ++t) {
        for (int c = 0; c < c3; ++c) {
            const float * src = pw2.data() + (static_cast<size_t>(c) * t3 + t) * f3;
            std::memcpy(x960.data() + (static_cast<size_t>(t) * d_flat + static_cast<size_t>(c) * f3),
                        src, static_cast<size_t>(f3) * sizeof(float));
        }
    }
}

ggml_tensor * ZapformerEncoder::w32(const std::string & name) {
    auto it = w32_.find(name);
    if (it != w32_.end()) return it->second;
    ggml_tensor * mt = model_->tensor(name);
    if (!mt) throw BuildError("missing tensor: " + name);
    const float * src = model_->f32(name);
    if (!src) throw BuildError("missing f32 tensor: " + name);
    const int64_t n = ggml_nelements(mt);
    ggml_tensor * t = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, n);
    if (!t) throw BuildError("out of memory for the encoder weight context");
    std::memcpy(t->data, src, static_cast<size_t>(n) * sizeof(float));
    w32_.emplace(name, t);
    return t;
}

ggml_tensor * ZapformerEncoder::w32_2d(const std::string & name, int d0, int d1) {
    const std::string key = name + "@2d";
    auto it = w32_.find(key);
    if (it != w32_.end()) return it->second;
    ggml_tensor * mt = model_->tensor(name);
    if (!mt) throw BuildError("missing tensor: " + name);
    if (ggml_nelements(mt) != static_cast<int64_t>(d0) * d1) {
        throw BuildError("size mismatch for " + name);
    }
    const float * src = model_->f32(name);
    if (!src) throw BuildError("missing f32 tensor: " + name);
    ggml_tensor * t = ggml_new_tensor_2d(wctx_, GGML_TYPE_F32, d0, d1);
    if (!t) throw BuildError("out of memory for the encoder weight context");
    std::memcpy(t->data, src, static_cast<size_t>(d0) * d1 * sizeof(float));
    w32_.emplace(key, t);
    return t;
}

ggml_tensor * ZapformerEncoder::act(ggml_context * ctx, ggml_tensor * x, bool convnext) const {
    if (act_is_silu_) return ggml_silu(ctx, x);
    ggml_tensor * const * c = convnext ? swish_l_ : swish_r_;
    if (c[0] == nullptr) throw BuildError("swish constants are not initialized");
    const float a = *reinterpret_cast<const float *>(c[0]->data);
    const float c2 = *reinterpret_cast<const float *>(c[2]->data);
    ggml_tensor * t = ggml_silu(ctx, add_bc(ctx, ggml_scale(ctx, x, a), c[1], "swish_a"));
    t = add_bc(ctx, t, ggml_scale(ctx, x, c2), "swish_c");
    return add_bc(ctx, t, c[3], "swish_d");
}

bool ZapformerEncoder::init(const Model & model, std::string * err) {
    model_ = &model;
    try {
        const HParams & hp = model_->hp();
        if (hp.arch != "zapformer") {
            if (err) *err = "not a Zapformer model";
            return false;
        }
        std::string actname = hp.zap_activation;
        std::transform(actname.begin(), actname.end(), actname.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        act_is_silu_ = actname.empty() || actname == "silu";
        if (!load_frontend(err)) return false;

        ggml_init_params ip{};
        ip.mem_size = 16u * 1024 * 1024;
        ip.mem_buffer = nullptr;
        ip.no_alloc = false;
        wctx_ = ggml_init(ip);
        if (!wctx_) {
            if (err) *err = "ggml_init failed for the encoder weight context";
            return false;
        }
        if (!act_is_silu_) {
            const float r[4] = {0.683202862739563f, -0.31602001190185547f,
                                -0.012898006476461887f, 0.133248575988922f};
            const float l[4] = {0.639521598815918f, -2.087040662765503f,
                                -0.021007252857089043f, 0.2303316444158554f};
            auto mk = [&](ggml_tensor ** dst, const float * v) {
                for (int i = 0; i < 4; ++i) {
                    dst[i] = ggml_new_tensor_1d(wctx_, GGML_TYPE_F32, 1);
                    if (!dst[i]) throw BuildError("out of memory for the swish constants");
                    *reinterpret_cast<float *>(dst[i]->data) = v[i];
                }
            };
            mk(swish_r_, r);
            mk(swish_l_, l);
        }
        galloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(model.backend()));
        if (!galloc_) {
            if (err) *err = "ggml_gallocr_new failed";
            return false;
        }
        return true;
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        return false;
    }
}

void ZapformerEncoder::set_n_threads(int n) {
    n_threads_ = n;
    if (model_) const_cast<Model *>(model_)->set_n_threads(n);
}

bool ZapformerEncoder::run(const float * mel, int T_mel, std::vector<float> & out, int * T_enc,
                           std::string * err,
                           std::vector<std::pair<std::string, std::vector<float>>> * dumps_out) {
    const HParams & hp = model_->hp();
    const int E = hp.zap_embed_dim;
    const int T_fe = enc_frames(T_mel);
    if (T_fe <= 0) {
        if (err) *err = "audio too short for the encoder";
        return false;
    }

    ggml_context * ctx = nullptr;
    try {
        std::vector<float> x960;
        run_frontend(mel, T_mel, T_fe, x960);

        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * 32768 + ggml_graph_overhead();
        ip.mem_buffer = nullptr;
        ip.no_alloc = true;
        ctx = ggml_init(ip);
        if (!ctx) throw BuildError("ggml_init failed for the graph context");

        std::vector<std::pair<std::string, ggml_tensor *>> dump_tensors;
        auto add_dump = [&](const std::string & name, ggml_tensor * t) {
            if (dumps_out == nullptr) return;
            ggml_set_output(t);
            dump_tensors.emplace_back(name, t);
        };

        // front-end output projection: [C3*F, T] -> [E, T]
        ggml_tensor * wout = model_->tensor("zap.embed.out.weight");
        if (!wout) throw BuildError("missing tensor: zap.embed.out.weight");
        const int d_flat = static_cast<int>(wout->ne[0]);
        if (x960.size() != static_cast<size_t>(T_fe) * static_cast<size_t>(d_flat)) {
            throw BuildError("front-end output size does not match zap.embed.out.weight");
        }
        ggml_tensor * x960_in = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_flat, T_fe);
        ggml_tensor * x = linear(ctx, wout, w32("zap.embed.out.bias"), x960_in);
        add_dump("frontend", x);

        std::vector<std::pair<ggml_tensor *, int>> pos_tensors;

        const float blend = hp.zap_layer_blend;
        const float rms_eps = hp.zap_rms_eps;

        for (size_t si = 0; si < hp.zap_stacks.size(); ++si) {
            const HParams::ZapStack & st = hp.zap_stacks[si];
            const int ds = st.downsampling_factor;
            const int dim = st.dim;
            const int H = st.n_heads;
            const int qdim = st.q_head_dim;
            const int vdim = st.v_head_dim;
            const int in_dim = ds * E;

            // fold ds frames into the feature dimension (with zero padding)
            int t_pad = T_fe;
            if (ds > 1) {
                t_pad = ((T_fe + ds - 1) / ds) * ds;
                x = pad_time_zero(ctx, x, t_pad - T_fe);
                x = ggml_reshape_2d(ctx, x, in_dim, t_pad / ds);
            }
            const int T = t_pad / ds;

            ggml_tensor * pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
            pos_tensors.emplace_back(pos, T);

            const std::string sp = "zap.stack" + std::to_string(si);
            ggml_tensor * wproj = model_->tensor(sp + ".proj.weight");
            if (!wproj) throw BuildError("missing tensor: " + sp + ".proj.weight");
            if (wproj->ne[0] != in_dim || wproj->ne[1] != dim) {
                throw BuildError("unexpected shape of " + sp + ".proj.weight");
            }
            const ggml_tensor * rs_t = model_->tensor(sp + ".residual_scales");
            const float * rs = model_->f32(sp + ".residual_scales");
            const float * iscale_p = model_->f32(sp + ".input_scale");
            if (!rs_t || !rs || iscale_p == nullptr) {
                throw BuildError("missing residual_scales/input_scale in " + sp);
            }
            if (ggml_nelements(rs_t) < st.n_layers + 1) {
                throw BuildError("residual_scales too short in " + sp);
            }

            ggml_tensor * residual = x;
            ggml_tensor * proj = mm(ctx, wproj, x, "stack_proj");
            ggml_tensor * bypass = ggml_scale(ctx, proj, rs[0]);
            ggml_tensor * xl = ggml_scale(ctx, proj, *iscale_p);

            for (int li = 0; li < st.n_layers; ++li) {
                const std::string p = sp + ".layers." + std::to_string(li) + ".";
                auto W = [&](const std::string & suffix) -> ggml_tensor * {
                    ggml_tensor * t = model_->tensor(p + suffix);
                    if (!t) throw BuildError("missing tensor: " + p + suffix);
                    return t;
                };
                auto B = [&](const std::string & suffix) -> ggml_tensor * { return w32(p + suffix); };
                const bool dump_this = dumps_out != nullptr && li == 0 && (si == 0 || si == 1);
                const std::string dn = "s" + std::to_string(si) + "l0.";

                ggml_tensor * xl_orig = xl;

                // ---- FF1
                ggml_tensor * h1 = linear(ctx, W("feed_forward1.in_proj.weight"),
                                          B("feed_forward1.in_proj.bias"), xl_orig);
                h1 = act(ctx, h1, false);
                h1 = linear(ctx, W("feed_forward1.out_proj.weight"),
                            B("feed_forward1.out_proj.bias"), h1);
                ggml_tensor * x1 = ggml_add(ctx, xl_orig, h1);
                if (dump_this) add_dump(dn + "ff1", h1);

                // ---- self attention (Q/K from the layer input, V/gates from x1)
                ggml_tensor * qk_in = rms_norm(ctx, xl_orig, B("self_attn.in_norm.weight"), rms_eps);
                ggml_tensor * wqk = W("self_attn.qk_in_proj.weight");
                ggml_tensor * bqk = B("self_attn.qk_in_proj.bias");
                ggml_tensor * q = linear(ctx, view_rows(ctx, wqk, H * qdim, 0),
                                         view_vec(ctx, bqk, H * qdim, 0), qk_in);
                ggml_tensor * k = linear(ctx, view_rows(ctx, wqk, H * qdim, H * qdim),
                                         view_vec(ctx, bqk, H * qdim, H * qdim), qk_in);
                q = ggml_reshape_3d(ctx, q, qdim, H, T);
                k = ggml_reshape_3d(ctx, k, qdim, H, T);
                q = ggml_rope_ext(ctx, q, pos, nullptr, qdim, GGML_ROPE_TYPE_NORMAL,
                                  hp.zap_max_seq_len, hp.zap_rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
                k = ggml_rope_ext(ctx, k, pos, nullptr, qdim, GGML_ROPE_TYPE_NORMAL,
                                  hp.zap_max_seq_len, hp.zap_rope_base, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);

                ggml_tensor * wvg = W("self_attn.vg_in_proj.weight");
                ggml_tensor * bvg = B("self_attn.vg_in_proj.bias");
                ggml_tensor * vf = linear(ctx, view_rows(ctx, wvg, H * vdim, 0),
                                          view_vec(ctx, bvg, H * vdim, 0), x1);
                ggml_tensor * gi = linear(ctx, view_rows(ctx, wvg, H * vdim, H * vdim),
                                          view_vec(ctx, bvg, H * vdim, H * vdim), x1);
                ggml_tensor * go = linear(ctx, view_rows(ctx, wvg, H * vdim, 2 * H * vdim),
                                          view_vec(ctx, bvg, H * vdim, 2 * H * vdim), x1);
                vf = ggml_mul(ctx, vf, ggml_sigmoid(ctx, gi));
                ggml_tensor * v3 = ggml_reshape_3d(ctx, vf, vdim, H, T);
                v3 = ggml_cont(ctx, ggml_permute(ctx, v3, 1, 2, 0, 3));  // [T, vdim, H]

                ggml_tensor * q3 = ggml_permute(ctx, q, 0, 2, 1, 3);  // [qdim, T, H]
                ggml_tensor * k3 = ggml_permute(ctx, k, 0, 2, 1, 3);
                ggml_tensor * kq = mm(ctx, k3, q3, "attn_scores");     // [T, T, H]
                ggml_tensor * pr = ggml_soft_max_ext(
                    ctx, kq, nullptr, 1.0f / std::sqrt(static_cast<float>(qdim)), 0.0f);
                ggml_tensor * at = mm(ctx, v3, pr, "attn_values");     // [vdim, T, H]
                at = ggml_permute(ctx, at, 0, 2, 1, 3);
                at = ggml_cont(ctx, at);
                at = ggml_reshape_2d(ctx, at, H * vdim, T);
                at = ggml_mul(ctx, at, ggml_sigmoid(ctx, go));
                at = linear(ctx, W("self_attn.out_proj.weight"), B("self_attn.out_proj.bias"), at);
                ggml_tensor * x2 = ggml_add(ctx, x1, at);
                if (dump_this) {
                    add_dump(dn + "attn", at);
                    add_dump(dn + "attn.in0", xl_orig);
                    add_dump(dn + "attn.in1", x1);
                }

                // ---- convolution module
                ggml_tensor * x3 = x2;
                if (st.conv_kernel > 0) {
                    ggml_tensor * wci = W("conv_module.in_proj.weight");
                    ggml_tensor * bci = B("conv_module.in_proj.bias");
                    ggml_tensor * xin = linear(ctx, view_rows(ctx, wci, dim, 0),
                                               view_vec(ctx, bci, dim, 0), x2);
                    ggml_tensor * gate = linear(ctx, view_rows(ctx, wci, dim, dim),
                                                view_vec(ctx, bci, dim, dim), x2);

                    ggml_tensor * xt = ggml_cont(ctx, ggml_transpose(ctx, xin));  // [T, dim]
                    xt = ggml_reshape_3d(ctx, xt, T, dim, 1);
                    ggml_tensor * dw = conv1d_dw_f32(ctx, W("conv_module.depthwise_conv.weight"), xt,
                                                     1, (st.conv_kernel - 1) / 2, 1);
                    dw = add_bc(ctx, dw,
                                w32_2d(p + "conv_module.depthwise_conv.bias", 1, dim), "dw_bias");
                    ggml_tensor * yt = ggml_reshape_2d(ctx, dw, T, dim);
                    yt = ggml_cont(ctx, ggml_transpose(ctx, yt));                 // [dim, T]

                    ggml_tensor * xT = ggml_cont(ctx, ggml_transpose(ctx, xin));  // [T, dim]
                    ggml_tensor * sum = ggml_sum_rows(ctx, xT);                   // [1, dim]
                    sum = ggml_reshape_2d(ctx, sum, dim, 1);
                    sum = ggml_scale(ctx, sum, 1.0f / static_cast<float>(T));
                    ggml_tensor * wmean = w32(p + "conv_module.weighted_mean.weights");
                    wmean = ggml_reshape_2d(ctx, wmean, dim, 1);
                    ggml_tensor * mean = ggml_mul(ctx, sum, wmean);
                    ggml_tensor * pre = add_bc(ctx, yt, mean, "conv_mean");
                    pre = ggml_mul(ctx, pre, ggml_sigmoid(ctx, gate));
                    pre = act(ctx, pre, false);
                    ggml_tensor * cm = linear(ctx, W("conv_module.out_proj.weight"),
                                              B("conv_module.out_proj.bias"), pre);
                    x3 = ggml_add(ctx, x2, cm);
                    if (dump_this) {
                        add_dump(dn + "conv", cm);
                        add_dump(dn + "conv.in0", x2);
                    }
                } else if (dump_this) {
                    // no conv module in the middle stack
                }

                // ---- FF2
                ggml_tensor * x4 = x3;
                if (st.conv_kernel > 0) {
                    ggml_tensor * h2 = linear(ctx, W("feed_forward2.in_proj.weight"),
                                              B("feed_forward2.in_proj.bias"), x3);
                    h2 = act(ctx, h2, false);
                    h2 = linear(ctx, W("feed_forward2.out_proj.weight"),
                                B("feed_forward2.out_proj.bias"), h2);
                    x4 = ggml_add(ctx, x3, h2);
                    if (dump_this) add_dump(dn + "ff2", h2);
                }

                // ---- residual blend + RMSNorm
                ggml_tensor * mix = ggml_add(ctx, ggml_scale(ctx, xl_orig, 1.0f - blend),
                                             ggml_scale(ctx, x4, blend));
                xl = rms_norm(ctx, mix, B("norm.weight"), rms_eps);
                if (dump_this) {
                    add_dump(dn + "norm", xl);
                    add_dump(dn + "norm.in0", mix);
                }

                bypass = ggml_add(ctx, bypass, ggml_scale(ctx, xl, rs[static_cast<size_t>(li) + 1]));
            }

            ggml_tensor * wpt = ggml_cont(ctx, ggml_transpose(ctx, wproj));
            ggml_tensor * proj_t = mm(ctx, wpt, bypass, "stack_proj_t");
            x = ggml_add(ctx, residual, proj_t);
            add_dump("stack" + std::to_string(si), x);

            if (ds > 1) {
                x = ggml_reshape_2d(ctx, x, E, T * ds);
                if (T * ds > T_fe) {
                    x = ggml_view_2d(ctx, x, E, T_fe, x->nb[1], 0);
                }
            }
        }

        // ---- final normalisation (RmsNorm: x * scale / sqrt(mean(x^2)+eps^2))
        const float * eps_p = model_->f32("zap.out_norm.eps");
        const float * scale_p = model_->f32("zap.out_norm.scale");
        if (!eps_p || !scale_p) throw BuildError("missing zap.out_norm tensors");
        const float eps2 = (*eps_p) * (*eps_p);
        x = ggml_scale(ctx, ggml_rms_norm(ctx, x, eps2), *scale_p);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 16384, false);
        ggml_build_forward_expand(gf, x);
        for (auto & [name, dt] : dump_tensors) ggml_build_forward_expand(gf, dt);

        if (!ggml_gallocr_alloc_graph(galloc_, gf)) {
            throw BuildError("ggml_gallocr_alloc_graph failed (out of memory?)");
        }

        // ---- inputs
        ggml_backend_tensor_set(x960_in, x960.data(), 0, x960.size() * sizeof(float));
        for (auto & [pt, n] : pos_tensors) {
            std::vector<int32_t> pos(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) pos[static_cast<size_t>(i)] = i;
            ggml_backend_tensor_set(pt, pos.data(), 0, pos.size() * sizeof(int32_t));
        }

        const ggml_status st = ggml_backend_graph_compute(model_->backend(), gf);
        if (st != GGML_STATUS_SUCCESS) {
            throw BuildError("graph compute failed: " + std::to_string(static_cast<int>(st)));
        }

        out.resize(static_cast<size_t>(E) * T_fe);
        ggml_backend_tensor_get(x, out.data(), 0, out.size() * sizeof(float));
        if (T_enc) *T_enc = T_fe;

        if (dumps_out) {
            dumps_out->clear();
            for (auto & [name, dt] : dump_tensors) {
                if (dt->buffer == nullptr) {
                    std::fprintf(stderr, "[zapformer] dump '%s' has no buffer, skipped\n", name.c_str());
                    continue;
                }
                std::vector<float> buf(static_cast<size_t>(ggml_nelements(dt)));
                ggml_backend_tensor_get(dt, buf.data(), 0, buf.size() * sizeof(float));
                dumps_out->emplace_back(name, std::move(buf));
            }
        }
        ggml_free(ctx);
        return true;
    } catch (const std::exception & e) {
        if (err) *err = e.what();
        if (ctx) ggml_free(ctx);
        return false;
    }
}

}  // namespace asr
