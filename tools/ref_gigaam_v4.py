#!/usr/bin/env python3
"""PyTorch reference pipeline for GigaAM-v4 (HF ai-sage/GigaAM-v4, revision rnnt).

Builds the official `modeling_gigaam.py` from the downloaded checkpoint, runs it
on a wav file and dumps intermediate tensors as goldens for the C++/ggml
implementation.  GigaAM-v4 has two RNN-T heads sharing the Zapformer encoder:
"e2e" (formatted text, stored as `tokens`) and "raw" (verbatim, `tokens_raw`).

Usage:
  tools/ref_gigaam_v4.py <wav> [--model-dir DIR] [--dump OUT.npz] [--layers]

The model directory must contain config.json, model.safetensors,
e2e_tokenizer.model and raw_tokenizer.model (the rnnt revision of the HF repo).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = ROOT / "models" / "hf" / "gigaam-v4-rnnt"


def load_model(model_dir: Path):
    sys.path.insert(0, str(model_dir))
    import modeling_gigaam as mg  # noqa: E402
    from safetensors.torch import load_file  # noqa: E402

    conf = json.loads((model_dir / "config.json").read_text())
    cfg = mg.GigaAMConfig(cfg=conf["cfg"])
    # GigaAMModel.__init__ resolves the decoding tokenizers through this map
    # when the model is built by hand instead of through from_pretrained().
    cfg._tokenizer_paths = {
        "e2e_tokenizer.model": str(model_dir / "e2e_tokenizer.model"),
        "raw_tokenizer.model": str(model_dir / "raw_tokenizer.model"),
    }
    model = mg.GigaAMModel(cfg)
    sd = load_file(str(model_dir / "model.safetensors"))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing or unexpected:
        print(f"[ref] missing={missing[:5]} unexpected={unexpected[:5]}", file=sys.stderr)
    model.eval().float()
    return model, mg


def run(model, mg, wav_path: Path, dump_layers: bool):
    inner = model.model
    wav = mg.load_audio(str(wav_path)).unsqueeze(0)
    out = {}
    with torch.inference_mode():
        mel, mel_len = inner.preprocessor(wav, torch.tensor([wav.shape[-1]]))
        out["wav"] = wav.numpy()
        out["mel"] = mel.numpy()
        out["mel_len"] = np.asarray([int(mel_len)])

        captures = {}
        hooks = []
        if dump_layers:
            def hook(name, with_inputs=False):
                def fn(mod, inp, outp):
                    if with_inputs:
                        for i, a in enumerate(inp):
                            if isinstance(a, torch.Tensor) and a.is_floating_point():
                                captures[f"{name}.in{i}"] = a.detach().cpu().numpy()
                    t = outp[0] if isinstance(outp, tuple) else outp
                    captures[name] = t.detach().cpu().numpy()
                return fn

            enc = inner.encoder
            hooks.append(enc.encoder_embed.register_forward_hook(hook("frontend")))
            for si, stack in enumerate(enc.encoder.encoders):
                hooks.append(stack.register_forward_hook(hook(f"stack{si}")))
                for li, layer in enumerate(stack.layers):
                    if si > 1 or li > 0:
                        continue
                    p = f"s{si}l0."
                    hooks.append(layer.feed_forward1.register_forward_hook(hook(p + "ff1")))
                    hooks.append(layer.self_attn.register_forward_hook(hook(p + "attn", True)))
                    if layer.conv_module is not None:
                        hooks.append(layer.conv_module.register_forward_hook(hook(p + "conv", True)))
                        hooks.append(layer.feed_forward2.register_forward_hook(hook(p + "ff2")))
                    hooks.append(layer.norm.register_forward_hook(hook(p + "norm", True)))
            enc, enc_len = inner.encoder(mel, mel_len)
            for h in hooks:
                h.remove()

            # The reference runs the first stack on the padded time axis; the
            # C++ graph trims the (masked) trailing frame, so trim the dumps too.
            t_valid = captures["frontend"].shape[1]
            for k, v in list(captures.items()):
                if v.ndim == 3 and v.shape[1] > t_valid:
                    captures[k] = v[:, :t_valid, :]
            out.update(captures)
        else:
            enc, enc_len = inner.encoder(mel, mel_len)

        out["enc"] = enc.numpy()
        out["enc_len"] = np.asarray([int(enc_len)])

        texts = {}
        for name in ("e2e", "raw"):
            head = inner.heads[name]
            dec = inner.decodings[name]
            text, toks, frames = dec.decode(head, enc, enc_len)[0]
            key = "tokens" if name == "e2e" else f"tokens_{name}"
            fkey = "frames" if name == "e2e" else f"frames_{name}"
            out[key] = np.asarray(toks, dtype=np.int64)
            out[fkey] = np.asarray(frames, dtype=np.int64)
            texts[name] = text
    return out, texts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--dump", type=Path)
    ap.add_argument("--layers", action="store_true")
    args = ap.parse_args()

    model, mg = load_model(args.model_dir)
    out, texts = run(model, mg, Path(args.wav), args.layers)
    print(f"[ref] mel {out['mel'].shape} enc {out['enc'].shape} enc_len {int(out['enc_len'][0])}")
    print(f"[ref] e2e: {texts['e2e']}")
    print(f"[ref] raw: {texts['raw']}")
    print(f"[ref] e2e tokens {len(out['tokens'])}  raw tokens {len(out['tokens_raw'])}")
    if args.dump:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.dump, **out)
        print(f"[ref] wrote {args.dump}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
