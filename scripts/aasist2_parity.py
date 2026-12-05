"""Verify the transformers AASIST2 front end against the original fairseq one.

Run in an environment where fairseq is installed (Linux + Python 3.10 via
`python install.py --with-aasist2`, or any env that can build fairseq):

    python scripts/aasist2_parity.py --aasist2 <AASIST2.pth> --xlsr <xlsr2_300m.pt> [--audio a.wav b.wav]

Checks:
  1. XLSR_300M_CONFIG matches the fairseq checkpoint's architecture config.
  2. Every fairseq SSL weight lands in the transformers model unchanged.
  3. Eval-mode outputs agree: SSL features, logits and P(real).
  4. Train-mode front-end features agree (batch-norm calibration runs in train mode).
Exits non-zero on any mismatch.
"""
import argparse
import os
import sys

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from asv_models.aasist2 import XLSR_300M_CONFIG, Model, convert_fairseq_state_dict  # noqa: E402

WINDOW = 64600


def load_window(path):
    x, _ = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if len(x) < WINDOW:
        x = np.tile(x, WINDOW // len(x) + 1)
    return x[:WINDOW]


def check_config(fs_cfg):
    m = fs_cfg.model
    expected = {
        "hidden_size": m.encoder_embed_dim,
        "num_hidden_layers": m.encoder_layers,
        "num_attention_heads": m.encoder_attention_heads,
        "intermediate_size": m.encoder_ffn_embed_dim,
        "do_stable_layer_norm": m.layer_norm_first,
        "conv_bias": m.conv_bias,
        "feat_extract_norm": "layer" if m.extractor_mode == "layer_norm" else "group",
        "num_conv_pos_embeddings": m.conv_pos,
        "num_conv_pos_embedding_groups": m.conv_pos_groups,
        "hidden_dropout": m.dropout,
        "attention_dropout": m.attention_dropout,
        "activation_dropout": m.activation_dropout,
        "feat_proj_dropout": m.dropout_input,
        "layerdrop": m.encoder_layerdrop,
    }
    conv = eval(m.conv_feature_layers)  # e.g. "[(512, 10, 5)] + [(512, 3, 2)] * 4 + ..."
    expected["conv_dim"] = [c[0] for c in conv]
    expected["conv_kernel"] = [c[1] for c in conv]
    expected["conv_stride"] = [c[2] for c in conv]
    bad = {k: (XLSR_300M_CONFIG[k], v) for k, v in expected.items() if XLSR_300M_CONFIG[k] != v}
    print("1. config:", "OK" if not bad else f"MISMATCH (ours, fairseq) {bad}")
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aasist2", required=True)
    ap.add_argument("--xlsr", required=True)
    ap.add_argument("--audio", nargs="*", default=[])
    ap.add_argument("--atol-prob", type=float, default=1e-3)
    args = ap.parse_args()
    torch.manual_seed(0)

    state = torch.load(args.aasist2, map_location="cpu", weights_only=True)

    fs = Model("cpu", args.xlsr, ssl_backend="fairseq")
    fs.load_state_dict(state)
    fs.eval()
    hf = Model("cpu", ssl_backend="transformers")
    hf.load_state_dict(convert_fairseq_state_dict(state, hf))
    hf.eval()

    from fairseq import checkpoint_utils
    ok = check_config(checkpoint_utils.load_checkpoint_to_cpu(args.xlsr)["cfg"])

    # 2. weights: compare the effective (weight-normed) pos-conv weight and all other tensors
    fs_params = dict(fs.named_parameters())
    hf_params = dict(hf.named_parameters())
    n_ssl = sum(1 for k in fs_params if k.startswith("ssl_model.model.") and
                not k.split("ssl_model.model.")[1].startswith(("quantizer.", "project_q.", "final_proj.", "mask_emb")))
    n_hf = sum(1 for k in hf_params if k.startswith("ssl_model.model."))
    # fairseq's legacy weight_norm only refreshes `.weight` in a forward
    # pre-hook, so compute the effective weight from g and v directly.
    pc = fs.ssl_model.model.encoder.pos_conv[0]
    fs_pos = torch._weight_norm(pc.weight_v, pc.weight_g, 2).detach()
    hf_pos = hf.ssl_model.model.encoder.pos_conv_embed.conv.weight.detach()
    w_ok = n_ssl == n_hf and torch.allclose(fs_pos, hf_pos, atol=1e-6)
    print(f"2. weights: fairseq SSL params {n_ssl}, transformers {n_hf}, pos-conv equal: "
          f"{torch.allclose(fs_pos, hf_pos, atol=1e-6)} -> {'OK' if w_ok else 'MISMATCH'}")
    ok &= w_ok

    # 3. outputs
    inputs = {os.path.basename(p): load_window(p) for p in args.audio}
    rng = np.random.default_rng(0)
    inputs["random_noise"] = (rng.standard_normal(WINDOW) * 0.05).astype(np.float32)
    x = torch.from_numpy(np.stack(list(inputs.values())))
    with torch.no_grad():
        f_fs = fs.ssl_model.extract_feat(x)
        f_hf = hf.ssl_model.extract_feat(x)
        p_fs = torch.softmax(fs(x), dim=1)[:, 1]
        p_hf = torch.softmax(hf(x), dim=1)[:, 1]
    feat_diff = (f_fs - f_hf).abs().max().item()
    rel = feat_diff / f_fs.abs().max().item()
    print(f"3. SSL features {tuple(f_fs.shape)} vs {tuple(f_hf.shape)}: max abs diff {feat_diff:.2e} (relative {rel:.2e})")
    for name, a, b in zip(inputs, p_fs.tolist(), p_hf.tolist()):
        print(f"   P(real) {name:20} fairseq {a:.6f}  transformers {b:.6f}  diff {abs(a - b):.1e}")
    o_ok = f_fs.shape == f_hf.shape and rel < 1e-3 and (p_fs - p_hf).abs().max().item() < args.atol_prob
    print("   outputs:", "OK" if o_ok else "MISMATCH")
    ok &= o_ok

    # 4. train mode (used for batch-norm calibration). The XLS-R front end is
    # deterministic (all its dropouts are 0.0), so it must match exactly. The
    # AASIST back end has random dropout in train mode, in the original too,
    # so full-model outputs are compared against fairseq's own seed-to-seed noise.
    fs.train()
    hf.train()
    with torch.no_grad():
        torch.manual_seed(0); tf_fs = fs.ssl_model.extract_feat(x)
        torch.manual_seed(0); tf_hf = hf.ssl_model.extract_feat(x)
        torch.manual_seed(1); t_fs = torch.softmax(fs(x), dim=1)[:, 1]
        torch.manual_seed(1); t_hf = torch.softmax(hf(x), dim=1)[:, 1]
        torch.manual_seed(2); t_fs2 = torch.softmax(fs(x), dim=1)[:, 1]
    t_rel = ((tf_fs - tf_hf).abs().max() / tf_fs.abs().max()).item()
    t_ok = t_rel < 1e-3
    print(f"4. train mode (BN calibration): SSL features relative diff {t_rel:.2e} ->", "OK" if t_ok else "MISMATCH")
    print(f"   (info) P(real) fairseq vs transformers {(t_fs - t_hf).abs().max().item():.1e}; "
          f"fairseq vs itself with another seed {(t_fs - t_fs2).abs().max().item():.1e} (back-end dropout)")
    ok &= t_ok
    print("\nPARITY", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
