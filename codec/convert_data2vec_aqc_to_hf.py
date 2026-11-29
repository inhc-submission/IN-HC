#!/usr/bin/env python
"""Convert a fairseq data2vec-AQC checkpoint into a HuggingFace Data2VecAudioModel.

Why this exists
---------------
data2vec-aqc adds augmentation, quantization and clustering to data2vec's
*training* setup. Its checkpoint declares `cfg.model._name: data2vec_audio`, and
every AQC-specific tensor (`quantizer`, `project_q`, `contr_proj`) is a
training-only head, as are data2vec's own `final_proj` and `_ema`. The forward
path -- conv extractor -> projection -> layer norm -> transformer -- is stock
data2vec-audio.

So the model can be used as a plain HF model, which means the codec never needs
fairseq installed: run this converter once, then load the result like any other
HuggingFace checkpoint.

Usage
-----
    python convert_data2vec_aqc_to_hf.py \
        --fairseq-ckpt /path/to/data2vec_aqc_large.pt \
        --out-dir ./data2vec-aqc-hf

The converted copy used to train IN-HC is in the Hugging Face model repo
(teacher/data2vec-aqc-large), so this is only needed for another checkpoint.
"""

import argparse
import os

import torch


# fairseq name -> HF name, for the per-layer transformer blocks.
LAYER_MAP = {
    "self_attn.k_proj": "attention.k_proj",
    "self_attn.v_proj": "attention.v_proj",
    "self_attn.q_proj": "attention.q_proj",
    "self_attn.out_proj": "attention.out_proj",
    "self_attn_layer_norm": "layer_norm",
    "fc1": "feed_forward.intermediate_dense",
    "fc2": "feed_forward.output_dense",
    "final_layer_norm": "final_layer_norm",
}


def build_config(fairseq_cfg):
    """Derive the HF config from the fairseq one.

    Two fields here are load-bearing and easy to get wrong:
      * extractor_mode "layer_norm" -> feat_extract_norm "layer" (HF defaults to
        "group", which would silently build a different conv stack).
      * layer_norm_first -> do_stable_layer_norm (pre- vs post-LN transformer).
    """
    from transformers import Data2VecAudioConfig

    mc = fairseq_cfg["model"]
    conv_layers = eval(mc["conv_feature_layers"])  # fairseq stores this as a str
    conv_dim = tuple(c[0] for c in conv_layers)
    conv_kernel = tuple(c[1] for c in conv_layers)
    conv_stride = tuple(c[2] for c in conv_layers)

    extractor_mode = str(mc.get("extractor_mode", "group_norm"))
    feat_extract_norm = "layer" if "layer" in extractor_mode else "group"

    return Data2VecAudioConfig(
        hidden_size=mc["encoder_embed_dim"],
        num_hidden_layers=mc["encoder_layers"],
        num_attention_heads=mc["encoder_attention_heads"],
        intermediate_size=mc["encoder_ffn_embed_dim"],
        conv_dim=conv_dim,
        conv_kernel=conv_kernel,
        conv_stride=conv_stride,
        conv_bias=bool(mc.get("conv_bias", False)),
        feat_extract_norm=feat_extract_norm,
        do_stable_layer_norm=bool(mc.get("layer_norm_first", False)),
        num_conv_pos_embedding_groups=int(mc.get("conv_pos_groups", 16)),
        # fairseq stores conv_pos as the TOTAL receptive field and splits it
        # across pos_conv_depth layers (k = conv_pos // depth). HF wants the
        # per-layer kernel. Passing conv_pos straight through builds a 95-wide
        # kernel against a 19-wide weight.
        conv_pos_kernel_size=int(mc.get("conv_pos", 95)) // int(mc.get("pos_conv_depth", 5)),
        num_conv_pos_embeddings=int(mc.get("pos_conv_depth", 5)),
        hidden_act=str(mc.get("activation_fn", "gelu")),
    )


def convert_state_dict(sd, n_layers):
    """Map fairseq keys onto HF keys, dropping training-only heads."""
    out = {}
    unmatched = []

    for k, v in sd.items():
        # --- training-only heads: intentionally dropped -------------------
        if k.startswith(("quantizer", "project_q", "contr_proj", "final_proj", "_ema")):
            continue

        # --- masked spec embedding ---------------------------------------
        if k == "mask_emb":
            out["masked_spec_embed"] = v
            continue

        # --- conv feature extractor --------------------------------------
        # fairseq: conv_layers.{i}.0.weight        -> the conv
        #          conv_layers.{i}.2.1.{w,b}       -> its layer norm
        if k.startswith("feature_extractor.conv_layers."):
            parts = k.split(".")
            i = parts[2]
            if parts[3] == "0":
                out[f"feature_extractor.conv_layers.{i}.conv.weight"] = v
            elif parts[3] == "2":
                out[f"feature_extractor.conv_layers.{i}.layer_norm.{parts[-1]}"] = v
            else:
                unmatched.append(k)
            continue

        # --- feature projection ------------------------------------------
        if k.startswith("post_extract_proj."):
            out[f"feature_projection.projection.{k.split('.')[-1]}"] = v
            continue
        if k.startswith("layer_norm."):  # top-level, pre-projection
            out[f"feature_projection.layer_norm.{k.split('.')[-1]}"] = v
            continue

        # --- positional conv ----------------------------------------------
        # fairseq: encoder.pos_conv.{i}.0.{w,b}
        if k.startswith("encoder.pos_conv."):
            parts = k.split(".")
            out[f"encoder.pos_conv_embed.layers.{parts[2]}.conv.{parts[-1]}"] = v
            continue

        # --- transformer blocks -------------------------------------------
        if k.startswith("encoder.layers."):
            parts = k.split(".")
            i, rest, suffix = parts[2], ".".join(parts[3:-1]), parts[-1]
            if rest in LAYER_MAP:
                out[f"encoder.layers.{i}.{LAYER_MAP[rest]}.{suffix}"] = v
            else:
                unmatched.append(k)
            continue

        # --- encoder-level layer norm --------------------------------------
        if k.startswith("encoder.layer_norm."):
            out[k] = v
            continue

        unmatched.append(k)

    return out, unmatched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fairseq-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from transformers import Data2VecAudioModel, Wav2Vec2FeatureExtractor

    print(f"loading {args.fairseq_ckpt}")
    ck = torch.load(args.fairseq_ckpt, map_location="cpu", weights_only=False)
    name = ck["cfg"]["model"]["_name"]
    if name != "data2vec_audio":
        raise SystemExit(
            f"expected cfg.model._name == 'data2vec_audio', got {name!r}. "
            "This converter only handles the stock data2vec forward path."
        )

    cfg = build_config(ck["cfg"])
    print(f"  {cfg.num_hidden_layers} layers, hidden {cfg.hidden_size}, "
          f"feat_extract_norm={cfg.feat_extract_norm}, "
          f"do_stable_layer_norm={cfg.do_stable_layer_norm}")

    new_sd, unmatched = convert_state_dict(ck["model"], cfg.num_hidden_layers)
    if unmatched:
        raise SystemExit(f"unmapped fairseq keys: {unmatched[:10]}")

    model = Data2VecAudioModel(cfg)
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    # HF keeps a few buffers that fairseq stores inside weight-norm; anything
    # else missing means the mapping is wrong.
    hard_missing = [k for k in missing if not k.endswith(("weight_g", "weight_v"))]
    if hard_missing or unexpected:
        raise SystemExit(f"missing={hard_missing[:10]} unexpected={unexpected[:10]}")

    os.makedirs(args.out_dir, exist_ok=True)
    model.save_pretrained(args.out_dir)

    # waveform normalisation is cfg.task.normalize in fairseq; carry it across
    # so callers cannot forget it
    normalize = bool(ck["cfg"]["task"].get("normalize", True))
    Wav2Vec2FeatureExtractor(
        feature_size=1, sampling_rate=16000, padding_value=0.0,
        do_normalize=normalize, return_attention_mask=True,
    ).save_pretrained(args.out_dir)

    print(f"wrote {args.out_dir}  (do_normalize={normalize})")


if __name__ == "__main__":
    main()
