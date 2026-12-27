#!/usr/bin/env python3
"""Convert GigaAM checkpoints into a GGUF file that the ggml/llama.cpp
ecosystem can read.

Supported families:
  * GigaAM-v3 `e2e_rnnt`  (HF ai-sage/GigaAM-v3, revision e2e_rnnt, SentencePiece)
  * GigaAM-v3 raw `rnnt`  (HF ai-sage/GigaAM-v3, revision rnnt, 33 chars, no punctuation)
  * GigaAM-v4 `rnnt`      (HF ai-sage/GigaAM-v4, revision rnnt)

The family is detected from config.json.

Design notes
------------
* Tensors are stored with the *same numpy shapes as PyTorch*: gguf-py writes the
  dimensions reversed, so a numpy array of shape (out, in) becomes a ggml tensor
  with ne = (in, out) - exactly what `ggml_mul_mat(w, x)` wants.  Conv1d weights
  (out_ch, in_ch, k) become ggml (k, in_ch, out_ch), i.e. `ggml_conv_1d` layout.
  No transposes are needed anywhere except for the mel filterbank.
* The mel filterbank is stored as (n_mels, n_fft/2+1) so that ggml ne is
  (n_fft/2+1, n_mels) and `ggml_mul_mat(fb, power_spectrogram)` yields mel bands.
  The 320-point Hann window is stored verbatim.
* The vocabulary is embedded as an array of strings, so the runtime needs no
  `tokenizer.model` file.  `tokenizer.ggml.model` says how to decode it:
  `gigaam_spm` (SentencePiece, the e2e models) or `gigaam_char` (plain
  concatenation, the raw GigaAM-v3 rnnt revision).  GigaAM-v4 has two heads with
  their own SentencePiece vocabularies: `tokenizer.ggml.tokens` (e2e) and
  `tokenizer.ggml.raw_tokens`.

Usage:
  convert_gigaam_to_gguf.py --model-dir DIR --out FILE [--quant f16|q8_0|q5_0|q4_0]
  convert_gigaam_to_gguf.py --list-tensors
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFWriter
from gguf.constants import GGMLQuantizationType, LlamaFileType
from gguf.quants import quantize

ARCH = "gigaam"
QUANTS = {
    "f32": GGMLQuantizationType.F32,   # reference build, for numerical checks
    "f16": GGMLQuantizationType.F16,
    "q8_0": GGMLQuantizationType.Q8_0,
    "q5_0": GGMLQuantizationType.Q5_0,
    "q4_0": GGMLQuantizationType.Q4_0,
}
FILE_TYPES = {
    "f32": LlamaFileType.ALL_F32,
    "f16": LlamaFileType.MOSTLY_F16,
    "q8_0": LlamaFileType.MOSTLY_Q8_0,
    "q5_0": LlamaFileType.MOSTLY_Q5_0,
    "q4_0": LlamaFileType.MOSTLY_Q4_0,
}

FAMILY_INFO = {
    "v3": {
        "id": "gigaam-v3-e2e_rnnt",
        "name": "GigaAM-v3 e2e_rnnt",
        "repo": "https://huggingface.co/ai-sage/GigaAM-v3",
        "revision": "e2e_rnnt",
        "display": "GigaAM-v3 e2e_rnnt",
    },
    "v3_raw": {
        "id": "gigaam-v3-rnnt",
        "name": "GigaAM-v3 rnnt (raw)",
        "repo": "https://huggingface.co/ai-sage/GigaAM-v3",
        "revision": "rnnt",
        "display": "GigaAM-v3 rnnt (raw)",
    },
    "v4": {
        "id": "gigaam-v4-rnnt",
        "name": "GigaAM-v4 rnnt",
        "repo": "https://huggingface.co/ai-sage/GigaAM-v4",
        "revision": "rnnt",
        "display": "GigaAM-v4 rnnt",
    },
}

# ---------------------------------------------------------------- v3 name mapping

LAYER_RENAMES = {
    "feed_forward1.linear1": "ff1.linear1",
    "feed_forward1.linear2": "ff1.linear2",
    "feed_forward2.linear1": "ff2.linear1",
    "feed_forward2.linear2": "ff2.linear2",
    "self_attn.linear_q": "attn.q",
    "self_attn.linear_k": "attn.k",
    "self_attn.linear_v": "attn.v",
    "self_attn.linear_out": "attn.out",
    "conv.pointwise_conv1": "conv.pw1",
    "conv.depthwise_conv": "conv.dw",
    "conv.pointwise_conv2": "conv.pw2",
    "conv.batch_norm": "conv.norm",
    "norm_feed_forward1": "norm_ff1",
    "norm_feed_forward2": "norm_ff2",
    "norm_self_att": "norm_att",
    "norm_conv": "norm_conv",
    "norm_out": "norm_out",
}

TOP_RENAMES = {
    "preprocessor.featurizer.0.spectrogram.window": "mel.window",
    "head.decoder.embed.weight": "dec.embed.weight",
    "head.decoder.lstm.weight_ih_l0": "dec.lstm.w_ih",
    "head.decoder.lstm.weight_hh_l0": "dec.lstm.w_hh",
    "head.decoder.lstm.bias_ih_l0": "dec.lstm.b_ih",
    "head.decoder.lstm.bias_hh_l0": "dec.lstm.b_hh",
}

RE_LAYER = re.compile(r"^encoder\.layers\.(\d+)\.(.+)$")
RE_SUBS = re.compile(r"^encoder\.pre_encode\.conv\.(\d+)\.(.+)$")


def map_name_v3(key: str) -> str:
    if key.startswith("model."):
        key = key[len("model.") :]
    if key == "preprocessor.featurizer.0.mel_scale.fb":
        return "mel.fb"
    m = RE_SUBS.match(key)
    if m:
        return f"subs.conv{m.group(1)}.{m.group(2)}"
    m = RE_LAYER.match(key)
    if m:
        blk, rest = m.group(1), m.group(2)
        for src, dst in LAYER_RENAMES.items():
            if rest.startswith(src + "."):
                return f"blk.{int(blk)}.{dst}.{rest[len(src) + 1:]}"
        raise KeyError(f"unmapped encoder layer tensor: {key}")
    if key in TOP_RENAMES:
        return TOP_RENAMES[key]
    for src, dst in (
        ("head.joint.enc.", "joint.enc."),
        ("head.joint.pred.", "joint.pred."),
        ("head.joint.joint_net.1.", "joint.out."),
    ):
        if key.startswith(src):
            return dst + key[len(src) :]
    raise KeyError(f"unmapped tensor: {key}")


# ---------------------------------------------------------------- v4 name mapping

RE_HEAD_LSTM = {
    "decoder.lstm.weight_ih_l0": "dec.lstm.w_ih",
    "decoder.lstm.weight_hh_l0": "dec.lstm.w_hh",
    "decoder.lstm.bias_ih_l0": "dec.lstm.b_ih",
    "decoder.lstm.bias_hh_l0": "dec.lstm.b_hh",
    "decoder.embed.weight": "dec.embed.weight",
    "joint.enc.weight": "joint.enc.weight",
    "joint.enc.bias": "joint.enc.bias",
    "joint.pred.weight": "joint.pred.weight",
    "joint.pred.bias": "joint.pred.bias",
    "joint.joint_net.1.weight": "joint.out.weight",
    "joint.joint_net.1.bias": "joint.out.bias",
}


def map_name_v4(key: str) -> str | None:
    """v4 state-dict key -> GGUF tensor name (None = computed at runtime)."""
    if key.startswith("model."):
        key = key[len("model.") :]
    if "rope_bank" in key:
        return None  # cos/sin tables are recomputed in the runtime
    if key == "preprocessor.featurizer.0.mel_scale.fb":
        return "mel.fb"
    if key == "preprocessor.featurizer.0.spectrogram.window":
        return "mel.window"
    if key.startswith("encoder.encoder_embed."):
        return "zap.embed." + key[len("encoder.encoder_embed.") :]
    if key.startswith("encoder.encoder.out_norm."):
        return "zap.out_norm." + key[len("encoder.encoder.out_norm.") :]
    if key.startswith("encoder.encoder.encoders."):
        rest = key[len("encoder.encoder.encoders.") :]
        stack, _, tail = rest.partition(".")
        return f"zap.stack{int(stack)}.{tail}"
    if key.startswith("heads."):
        rest = key[len("heads.") :]
        head, _, tail = rest.partition(".")
        if tail in RE_HEAD_LSTM:
            return f"head.{head}.{RE_HEAD_LSTM[tail]}"
        raise KeyError(f"unmapped v4 head tensor: {key}")
    raise KeyError(f"unmapped v4 tensor: {key}")


def is_quantizable(name: str, arr: np.ndarray) -> bool:
    """Only 2D matmul weights whose fastest dim is a multiple of 32."""
    if arr.ndim != 2:
        return False
    if name.startswith("mel."):
        return False
    return arr.shape[1] % 32 == 0


def keep_f32_v3(name: str) -> bool:
    """The decoder/joint and the mel front-end are fp32 in the original
    checkpoint, so keep them exact.  The encoder is fp16 natively, hence f16
    storage is lossless for it."""
    return name.startswith(("dec.", "joint.", "mel."))


def keep_f32_v4(name: str, arr: np.ndarray) -> bool:
    """Keep the heads (small, fp32 in the checkpoint), the mel tables, the
    scalar front-end weights and every bias/norm/scale tensor exact; only the
    big 2D/3D/4D encoder weights are stored as f16 or quantized."""
    if name.startswith(("head.", "mel.", "zap.embed.")):
        return True
    # Stack projections are needed in transposed form as well; ggml cannot
    # transpose a quantized tensor, so they stay f32.
    if name.startswith("zap.stack") and name.endswith(".proj.weight"):
        return True
    return arr.ndim <= 1


# ---------------------------------------------------------------- vocab


def read_vocab(model_dir: Path) -> list[str]:
    return read_vocab_file(model_dir / "tokenizer.model")


def read_vocab_file(path: Path) -> list[str]:
    from sentencepiece import SentencePieceProcessor

    sp = SentencePieceProcessor()
    if not sp.load(str(path)):
        raise RuntimeError(f"cannot load {path}")
    return [sp.id_to_piece(i) for i in range(sp.get_piece_size())]


# ---------------------------------------------------------------- config helpers


def detect_family(cfg: dict) -> str:
    c = cfg.get("cfg", {})
    enc = c.get("encoder", {})
    if isinstance(enc, dict) and "Zapformer" in str(enc.get("_target_", "")):
        return "v4"
    if "heads" in c and "encoder" in c and "model" not in c:
        return "v4"
    inner = c.get("model", {}).get("cfg", {})
    decoding = inner.get("decoding", {}) if isinstance(inner, dict) else {}
    vocab = decoding.get("vocabulary") if isinstance(decoding, dict) else None
    if isinstance(vocab, list) and vocab and not decoding.get("model_path"):
        return "v3_raw"
    return "v3"


def validate_v3(cfg: dict) -> str | None:
    """Returns an error message for unsupported GigaAM-v3 revisions."""
    inner = cfg.get("cfg", {}).get("model", {}).get("cfg", {})
    if inner.get("model_class") != "rnnt":
        return (f"only the RNN-T revisions of GigaAM-v3 are supported "
                f"(model_class={inner.get('model_class')!r})")
    head = inner.get("head", {})
    if not str(head.get("_target_", "")).endswith("RNNTHead"):
        return f"only the RNN-T revisions of GigaAM-v3 are supported (head={head.get('_target_')!r})"
    return None


def validate_v4(cfg: dict) -> str | None:
    """Returns an error message for unsupported GigaAM-v4 revisions."""
    c = cfg.get("cfg", {})
    heads = c.get("heads") or {}
    if not heads:
        return "GigaAM-v4 without ASR heads (the 'ssl' revision) is not supported"
    for name, head in heads.items():
        target = str(head.get("_target_", ""))
        if not target.endswith("RNNTHead"):
            return (f"only the RNNT revision of GigaAM-v4 is supported "
                    f"(head '{name}' is {target or 'unknown'})")
    return None


def zap_tuple(value, count: int | None = None) -> tuple[int, ...]:
    if isinstance(value, str):
        values = tuple(int(x) for x in value.split(","))
    elif isinstance(value, int):
        values = (value,)
    else:
        values = tuple(int(x) for x in value)
    if count is not None and len(values) == 1:
        values *= count
    return values


# ---------------------------------------------------------------- conversion


def build_writer_v3(model_dir: Path, cfg: dict, quant: str, out: Path) -> GGUFWriter:
    inner = cfg["cfg"]["model"]["cfg"]
    enc = inner["encoder"]
    pre = inner["preprocessor"]
    dec = inner["head"]["decoder"]
    joint = inner["head"]["joint"]
    decoding = inner.get("decoding", {})
    char_vocab = decoding.get("vocabulary")
    charwise = isinstance(char_vocab, list) and len(char_vocab) > 0
    if charwise:
        vocab = [str(piece) for piece in char_vocab]
        tokenizer_model = "gigaam_char"
        heads = "raw"
    else:
        vocab = read_vocab(model_dir)
        tokenizer_model = "gigaam_spm"
        heads = "e2e"
    if int(dec["num_classes"]) != len(vocab) + 1:
        raise RuntimeError(f"decoder num_classes={dec['num_classes']} != len(vocab)+1={len(vocab) + 1}")

    w = GGUFWriter(str(out), arch=ARCH)
    w.add_name(f"GigaAM-v3 {inner['model_name']}")
    w.add_string(f"{ARCH}.arch", "conformer")
    w.add_string(f"{ARCH}.model_name", inner["model_name"])
    # front-end
    w.add_uint32(f"{ARCH}.sample_rate", pre["sample_rate"])
    w.add_uint32(f"{ARCH}.n_mels", pre["features"])
    w.add_uint32(f"{ARCH}.n_fft", pre["n_fft"])
    w.add_uint32(f"{ARCH}.win_length", pre["win_length"])
    w.add_uint32(f"{ARCH}.hop_length", pre["hop_length"])
    w.add_bool(f"{ARCH}.center", bool(pre.get("center", False)))
    # encoder
    w.add_uint32(f"{ARCH}.encoder.n_layers", enc["n_layers"])
    w.add_uint32(f"{ARCH}.encoder.d_model", enc["d_model"])
    w.add_uint32(f"{ARCH}.encoder.n_heads", enc["n_heads"])
    w.add_uint32(f"{ARCH}.encoder.d_ff", enc["d_model"] * enc["ff_expansion_factor"])
    w.add_uint32(f"{ARCH}.encoder.conv_kernel", enc["conv_kernel_size"])
    w.add_uint32(f"{ARCH}.encoder.subs_kernel", enc["subs_kernel_size"])
    w.add_uint32(f"{ARCH}.encoder.subsampling_factor", enc["subsampling_factor"])
    w.add_uint32(f"{ARCH}.encoder.pos_emb_max_len", enc["pos_emb_max_len"])
    w.add_uint32(f"{ARCH}.encoder.rope_base", enc["pos_emb_max_len"])
    w.add_float32(f"{ARCH}.encoder.norm_eps", 1e-5)
    w.add_string(f"{ARCH}.encoder.attn", enc["self_attention_model"])
    w.add_string(f"{ARCH}.encoder.conv_norm", enc["conv_norm_type"])
    # decoder / joint
    w.add_uint32(f"{ARCH}.decoder.pred_hidden", dec["pred_hidden"])
    w.add_uint32(f"{ARCH}.decoder.pred_layers", dec["pred_rnn_layers"])
    w.add_uint32(f"{ARCH}.decoder.num_classes", dec["num_classes"])
    w.add_uint32(f"{ARCH}.decoder.blank_id", dec["num_classes"] - 1)
    w.add_uint32(f"{ARCH}.decoder.joint_hidden", joint["joint_hidden"])
    w.add_uint32(f"{ARCH}.decoder.max_symbols_per_step", 10)
    w.add_uint32(f"{ARCH}.vocab_size", len(vocab))
    w.add_string(f"{ARCH}.heads", heads)
    # tokenizer: SentencePiece pieces or the raw char-wise alphabet
    w.add_string("tokenizer.ggml.model", tokenizer_model)
    w.add_array("tokenizer.ggml.tokens", vocab)
    return w


def build_writer_v4(model_dir: Path, cfg: dict, quant: str, out: Path) -> GGUFWriter:
    inner = cfg["cfg"]
    enc = inner["encoder"]
    pre = inner["preprocessor"]
    heads = inner["heads"]
    head_names = [h for h in ("e2e", "raw") if h in heads]
    if not head_names:
        head_names = sorted(heads)
    head = heads[head_names[0]]
    dec = head["decoder"]
    joint = head["joint"]
    decodings = inner.get("decodings", {})
    max_symbols = int(decodings.get(head_names[0], {}).get("max_symbols_per_step", 10))

    ds = zap_tuple(enc["downsampling_factor"])
    n = len(ds)
    dims = zap_tuple(enc["encoder_dim"], n)
    layers = zap_tuple(enc["num_encoder_layers"], n)
    nheads = zap_tuple(enc["num_heads"], n)
    qh = enc.get("query_head_dim")
    qdims = (zap_tuple(qh, n) if qh is not None else
             tuple(d // h for d, h in zip(dims, nheads)))
    vh = enc.get("value_head_dim", 32)
    vdims = zap_tuple(vh, n)
    mult = zap_tuple(enc["feedforward_multiple"], n)
    kernels = zap_tuple(enc["conv_params"], n)
    front = zap_tuple(enc["frontend_channels"], 3)
    embed_dim = int(enc.get("embed_dim") or dims[0])
    activation = str(enc.get("activation", "swish"))

    vocab = read_vocab_file(model_dir / "e2e_tokenizer.model")
    vocab_raw = read_vocab_file(model_dir / "raw_tokenizer.model")

    w = GGUFWriter(str(out), arch=ARCH)
    w.add_name(f"GigaAM-v4 {inner.get('model_name', 'rnnt')}")
    w.add_string(f"{ARCH}.arch", "zapformer")
    w.add_string(f"{ARCH}.model_name", "v4_rnnt")
    # front-end
    w.add_uint32(f"{ARCH}.sample_rate", pre["sample_rate"])
    w.add_uint32(f"{ARCH}.n_mels", pre["features"])
    w.add_uint32(f"{ARCH}.n_fft", pre["n_fft"])
    w.add_uint32(f"{ARCH}.win_length", pre["win_length"])
    w.add_uint32(f"{ARCH}.hop_length", pre["hop_length"])
    w.add_bool(f"{ARCH}.center", bool(pre.get("center", False)))
    # encoder: generic fields kept for display / the streaming window check
    w.add_uint32(f"{ARCH}.encoder.n_layers", sum(layers))
    w.add_uint32(f"{ARCH}.encoder.d_model", embed_dim)
    w.add_uint32(f"{ARCH}.encoder.n_heads", nheads[0])
    w.add_uint32(f"{ARCH}.encoder.d_ff", 0)
    w.add_uint32(f"{ARCH}.encoder.subsampling_factor", 4)
    w.add_uint32(f"{ARCH}.encoder.subs_kernel", 4)
    w.add_uint32(f"{ARCH}.encoder.pos_emb_max_len", 10000)
    w.add_float32(f"{ARCH}.encoder.norm_eps", 1e-6)
    # encoder: Zapformer layout
    w.add_uint32(f"{ARCH}.encoder.embed_dim", embed_dim)
    w.add_uint32(f"{ARCH}.encoder.n_stacks", n)
    w.add_string(f"{ARCH}.encoder.frontend_channels", ",".join(map(str, front)))
    w.add_uint32(f"{ARCH}.encoder.in_channels", int(enc["in_channels"]))
    w.add_bool(f"{ARCH}.encoder.causal_frontend", bool(enc.get("causal_frontend", False)))
    w.add_uint32(f"{ARCH}.encoder.max_seq_len", 10000)
    w.add_float32(f"{ARCH}.encoder.rope_base", 10000.0)
    w.add_float32(f"{ARCH}.encoder.rms_eps", 1e-6)
    w.add_float32(f"{ARCH}.encoder.layer_blend", 0.25)
    w.add_string(f"{ARCH}.encoder.activation", activation)
    for i in range(n):
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.downsampling_factor", ds[i])
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.dim", dims[i])
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.n_layers", layers[i])
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.n_heads", nheads[i])
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.q_head_dim", qdims[i])
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.v_head_dim", vdims[i])
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.ff_multiple", mult[i])
        w.add_uint32(f"{ARCH}.encoder.stack.{i}.conv_kernel", kernels[i])
    # decoder / joint
    w.add_uint32(f"{ARCH}.decoder.pred_hidden", dec["pred_hidden"])
    w.add_uint32(f"{ARCH}.decoder.pred_layers", dec["pred_rnn_layers"])
    w.add_uint32(f"{ARCH}.decoder.num_classes", dec["num_classes"])
    w.add_uint32(f"{ARCH}.decoder.blank_id", dec["num_classes"] - 1)
    w.add_uint32(f"{ARCH}.decoder.joint_hidden", joint["joint_hidden"])
    w.add_uint32(f"{ARCH}.decoder.max_symbols_per_step", max_symbols)
    w.add_uint32(f"{ARCH}.vocab_size", len(vocab))
    w.add_string(f"{ARCH}.heads", ",".join(head_names))
    # tokenizers (head 0 -> tokens, raw head -> raw_tokens)
    w.add_string("tokenizer.ggml.model", "gigaam_spm")
    w.add_array("tokenizer.ggml.tokens", vocab)
    if "raw" in heads:
        w.add_array("tokenizer.ggml.raw_tokens", vocab_raw)
    return w


def build_writer(model_dir: Path, cfg: dict, quant: str, out: Path) -> tuple[GGUFWriter, dict]:
    family = detect_family(cfg)
    if family == "v4":
        w = build_writer_v4(model_dir, cfg, quant, out)
    else:
        w = build_writer_v3(model_dir, cfg, quant, out)
    w.add_file_type(int(FILE_TYPES[quant].value))
    w.add_quantization_version(2)
    return w, {"family": family, "quant": quant}


def convert(model_dir: Path, out: Path, quant: str) -> dict:
    cfg = json.loads((model_dir / "config.json").read_text())
    family = detect_family(cfg)
    w, info = build_writer(model_dir, cfg, quant, out)
    qtype = QUANTS[quant]
    n_quant = 0
    total = 0
    n_skipped = 0

    if family == "v4":
        from safetensors.torch import load_file

        sd = load_file(str(model_dir / "model.safetensors"))
        if "state_dict" in sd:
            sd = sd["state_dict"]
        for key in sorted(sd.keys()):
            name = map_name_v4(key)
            if name is None:
                n_skipped += 1
                continue
            t = sd[key]
            if not hasattr(t, "numpy"):
                raise TypeError(f"{key}: not a tensor ({type(t)})")
            arr = t.detach().to(torch.float32).numpy()
            if name == "mel.fb":
                arr = np.ascontiguousarray(arr.T)  # (n_freq, n_mels) -> ggml ne=(n_freq, n_mels)
            if name.startswith("zap.stack") and name.endswith(".proj.weight"):
                # OrthogonalLinear multiplies its matrix by in_channels^-0.5 / 0.3
                arr = arr * (arr.shape[1] ** -0.5 / 0.3)
            total += arr.size
            if quant == "f32" or keep_f32_v4(name, arr):
                w.add_tensor(name, arr)
            elif quant != "f16" and is_quantizable(name, arr):
                qarr = quantize(arr, qtype)
                w.add_tensor(name, qarr.view(np.uint8), raw_dtype=qtype)
                n_quant += 1
            else:
                w.add_tensor(name, arr.astype(np.float16))
        n_source = len(sd)
    else:
        sd = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=False)
        if "state_dict" in sd:
            sd = sd["state_dict"]
        for key in sorted(sd.keys()):
            name = map_name_v3(key)
            t = sd[key]
            if not hasattr(t, "numpy"):
                raise TypeError(f"{key}: not a tensor ({type(t)})")
            arr = t.detach().to(torch.float32).numpy()
            if name == "mel.fb":
                arr = np.ascontiguousarray(arr.T)  # (n_mels, n_freq) -> ggml ne=(n_freq, n_mels)
            total += arr.size
            if quant == "f32" or keep_f32_v3(name):
                w.add_tensor(name, arr)
            elif quant != "f16" and is_quantizable(name, arr):
                qarr = quantize(arr, qtype)
                # `raw_shape` is NOT the element shape: gguf-py takes it as the shape
                # of the *quantized bytes* and converts it back to elements itself
                # (quant_shape_from_byte_shape).  Passing the element shape here makes
                # gguf-py read the row length as a byte count and abort with
                # "bytes per row (768) is not a multiple of Q8_0 type size (34)".
                w.add_tensor(name, qarr.view(np.uint8), raw_dtype=qtype)
                n_quant += 1
            else:
                w.add_tensor(name, arr.astype(np.float16))
        n_source = len(sd)
    print(f"[convert] {family}: tensors: {n_source} (skipped {n_skipped})  params: {total/1e6:.1f}M  "
          f"quantized: {n_quant}  quant={quant}")

    out.parent.mkdir(parents=True, exist_ok=True)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()

    data = out.read_bytes()
    info.update(
        {
            "file": out.name,
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "params": total,
        }
    )
    print(f"[convert] wrote {out} ({len(data)/1e6:.1f} MB) sha256={info['sha256'][:16]}...")
    return info


def update_manifest(path: Path, family: str, quant: str, info: dict, release_base: str,
                    recommend: bool) -> None:
    """Adds/updates this quantization in the catalogue the application reads.

    Kept separate from main() so the manifest logic can be exercised without
    running the (slow) conversion.
    """
    fam = FAMILY_INFO[family]
    manifest = {"schema": 1, "models": []}
    if path.exists():
        manifest = json.loads(path.read_text())
    entry = next((m for m in manifest["models"] if m["id"] == fam["id"]), None)
    if entry is None:
        entry = {
            "id": fam["id"],
            "name": fam["name"],
            "repo": fam["repo"],
            "revision": fam["revision"],
            "license": "MIT",
            "files": [],
        }
        manifest["models"].append(entry)
    entry["files"] = [f for f in entry["files"] if f["quant"] != quant]
    if recommend:
        # Only one quantization is suggested, so the mark moves with the flag.
        for f in entry["files"]:
            f.pop("recommended", None)
    entry["files"].append(
        {
            "quant": quant,
            "url": f"{release_base.rstrip('/')}/{info['file']}" if release_base else info["file"],
            "size": info["size"],
            "sha256": info["sha256"],
            "params": info["params"],
            **({"recommended": True} if recommend else {}),
        }
    )
    entry["files"].sort(key=lambda f: -f["size"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"[convert] manifest -> {path}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("models/hf/gigaam-v3-e2e_rnnt"))
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quant", default="f16", choices=sorted(QUANTS))
    ap.add_argument("--list-tensors", action="store_true")
    ap.add_argument("--manifest", type=Path, help="write/update a JSON manifest entry")
    ap.add_argument("--release-base", default="", help="URL prefix for the download link")
    ap.add_argument("--recommend", action="store_true",
                    help="mark this quantization as the suggested one in the manifest "
                         "(clears the mark from the other quantizations of the model)")
    args = ap.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text())
    family = detect_family(cfg)
    bad = validate_v4(cfg) if family == "v4" else validate_v3(cfg)
    if bad:
        print(f"error: {bad}", file=sys.stderr)
        return 2

    if args.list_tensors:
        if family == "v4":
            from safetensors.torch import load_file

            sd = load_file(str(args.model_dir / "model.safetensors"))
            for key in sorted(sd.keys()):
                name = map_name_v4(key)
                if name is not None:
                    print(f"{name:55s} <- {key}")
        else:
            sd = torch.load(args.model_dir / "pytorch_model.bin", map_location="cpu",
                            weights_only=False)
            if "state_dict" in sd:
                sd = sd["state_dict"]
            for key in sorted(sd.keys()):
                print(f"{map_name_v3(key):45s} <- {key}")
        return 0

    default_out = {
        "v3": "gigaam-v3-e2e_rnnt",
        "v3_raw": "gigaam-v3-rnnt",
        "v4": "gigaam-v4-rnnt",
    }[family] + f"-{args.quant}.gguf"
    out = args.out or (args.model_dir / default_out)
    info = convert(args.model_dir, out, args.quant)

    if args.manifest:
        update_manifest(args.manifest, family, args.quant, info, args.release_base, args.recommend)
    return 0


if __name__ == "__main__":
    sys.exit(main())
