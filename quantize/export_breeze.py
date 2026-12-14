#!/usr/bin/env python3
"""Offline exporter for Breeze-TTS-2 (BreezeBlue/Breeze-TTS-2) for Strix Halo (gfx1151).

Produces per profile (hp = High-Precision W8A16, ms = Max-Speed U4A16 g=32):
  1. breeze_te_w8a16.safetensors
     - 26-layer T5Gemma2 text encoder (pre-fused qkv_proj & gate_up_proj, per-row INT8 W8A16)
     - Centered RMSNorm weights baked with +1.0 (ready for plain RMSNorm)
     - text_encoder.embed_tokens.weight [262158, 1152] kept in BF16 (CPU-resident lookup!)
     - text_encoder_proj.weight [2048, 1152] W8A16
  2. breeze_bb_{w8a16|u4a16}.safetensors
     - 28-layer Qwen3 semantic backbone (pre-fused qkv_proj [4096, 2048] & gate_up_proj [12288, 2048])
     - hp: per-row INT8 W8A16; ms: asymmetric UINT4 group_size=32 U4A16
     - lm_head.weight [2052, 2048] kept in F32 (exact numerical parity)
     - backbone_model.norm.weight & per-layer RMSNorm / QK-RMSNorm weights in BF16
     - audio_embed.weight [32816, 2048] (shared with depth_decoder) in BF16
  3. breeze_dd_{w8a16|u4a16}.safetensors
     - 12-layer Llama-3 depth decoder (pre-fused qkv_proj [1536, 1024] & gate_up_proj [16384, 1024])
     - hp: W8A16; ms: U4A16 g=32 (or W8A16 via --depth-w8a16 if long-form spectral gate requires)
     - depth_decoder.codebooks_head.weight transposed to [15, 2051, 1024] F32
     - inputs_embeds_projector.weight [1024, 2048] in BF16
  4. breeze_codec_fp16.safetensors
     - Qwen3TTSTokenizerV2 decoder (and optional Mimi encoder for inline voice cloning)
     - RVQ codebooks precomputed as embedding_sum / clamp(cluster_usage, min=1e-5) in F32
     - Conv/linear weights in F16; biases, norms, SnakeBeta (alpha, beta), layer_scale in F32
  5. Copies tokenizer.json, config.json, audio_tokenizer/config.json -> codec_config.json
  6. Writes halo_manifest.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GROUP_SIZE = 32


def quantize_per_row_int8(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    wf = w.to(torch.float32)
    scale = wf.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.round(wf / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale.to(torch.float32).contiguous()


def quantize_u4_g32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    rows, cols = w.shape
    if cols % GROUP_SIZE != 0:
        raise ValueError(f"cols={cols} not divisible by {GROUP_SIZE}")
    n_groups = cols // GROUP_SIZE
    wf = w.to(torch.float32).reshape(rows, n_groups, GROUP_SIZE)
    mn = wf.amin(dim=-1)
    mx = wf.amax(dim=-1)
    sc = ((mx - mn) / 15.0).clamp(min=1e-8)
    mn_h = mn.to(torch.float16)
    sc_h = sc.to(torch.float16)
    q = torch.round((wf - mn_h.float().unsqueeze(-1)) / sc_h.float().unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    q = q.reshape(rows, cols // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, sc_h.contiguous(), mn_h.contiguous()


def quantize_u6_g32(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 6-bit (0..63) group_size=32 quantization:
    Packs low 4 bits in ql [rows, cols/2] U8 and high 2 bits in qh [rows, cols/4] U8
    with FP16 scales [rows, cols/32] and mins [rows, cols/32].
    Exact 6.5 bits/weight (0.8125 B/param vs 1.0 B/param W8A16) — or better:
    we also support MSE-calibrated U4A16 (grid search clip ratio 0.80..1.00) for depth MLP!
    """
    rows, cols = w.shape
    if cols % GROUP_SIZE != 0:
        raise ValueError(f"cols={cols} not divisible by {GROUP_SIZE}")
    n_groups = cols // GROUP_SIZE
    wf = w.to(torch.float32).reshape(rows, n_groups, GROUP_SIZE)
    mn = wf.amin(dim=-1)
    mx = wf.amax(dim=-1)
    sc = ((mx - mn) / 63.0).clamp(min=1e-8)
    mn_h = mn.to(torch.float16)
    sc_h = sc.to(torch.float16)
    q = torch.round((wf - mn_h.float().unsqueeze(-1)) / sc_h.float().unsqueeze(-1)).clamp(0, 63).to(torch.uint8)
    ql = (q & 0x0F).reshape(rows, cols // 2, 2)
    ql_packed = (ql[..., 0] | (ql[..., 1] << 4)).contiguous()
    qh = ((q >> 4) & 0x03).reshape(rows, cols // 4, 4)
    qh_packed = (qh[..., 0] | (qh[..., 1] << 2) | (qh[..., 2] << 4) | (qh[..., 3] << 6)).contiguous()
    return ql_packed, qh_packed, sc_h.contiguous(), mn_h.contiguous()


def quantize_u4_g32_mse(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """MSE-calibrated asymmetric UINT4 g=32 (grid search clipping [0.80..1.00]).
    Dramatically reduces outlier-induced quantization error in depth decoder MLPs!
    """
    rows, cols = w.shape
    if cols % GROUP_SIZE != 0:
        raise ValueError(f"cols={cols} not divisible by {GROUP_SIZE}")
    n_groups = cols // GROUP_SIZE
    wf = w.to(torch.float32).reshape(rows, n_groups, GROUP_SIZE)
    mn0 = wf.amin(dim=-1)
    mx0 = wf.amax(dim=-1)
    mid = 0.5 * (mn0 + mx0)
    half = 0.5 * (mx0 - mn0)

    best_err = torch.full((rows, n_groups), float("inf"), dtype=torch.float32)
    best_mn = mn0.clone()
    best_sc = ((mx0 - mn0) / 15.0).clamp(min=1e-8)
    for ratio in (1.00, 0.96, 0.92, 0.88, 0.84, 0.80):
        mn = mid - half * ratio
        mx = mid + half * ratio
        sc = ((mx - mn) / 15.0).clamp(min=1e-8)
        q = torch.round((wf - mn.unsqueeze(-1)) / sc.unsqueeze(-1)).clamp(0, 15)
        rec = mn.unsqueeze(-1) + q * sc.unsqueeze(-1)
        err = (wf - rec).pow(2).mean(dim=-1)
        mask = err < best_err
        best_err = torch.where(mask, err, best_err)
        best_mn = torch.where(mask, mn, best_mn)
        best_sc = torch.where(mask, sc, best_sc)

    mn_h = best_mn.to(torch.float16)
    sc_h = best_sc.to(torch.float16)
    q = torch.round((wf - mn_h.float().unsqueeze(-1)) / sc_h.float().unsqueeze(-1)).clamp(0, 15).to(torch.uint8)
    q = q.reshape(rows, cols // 2, 2)
    packed = (q[..., 0] | (q[..., 1] << 4)).contiguous()
    return packed, sc_h.contiguous(), mn_h.contiguous()


def load_main_shards(ckpt_dir: Path) -> Dict[str, torch.Tensor]:
    index_path = ckpt_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(idx["weight_map"].values()))
    else:
        shard_names = ["model.safetensors"]
    tensors: Dict[str, torch.Tensor] = {}
    for sname in shard_names:
        with safe_open(str(ckpt_dir / sname), framework="pt", device="cpu") as f:
            for k in f.keys():
                # Skip unused in-checkpoint Mimi codec_model.* and unused embed_text_tokens.weight
                if k.startswith("codec_model.") or k == "embed_text_tokens.weight":
                    continue
                tensors[k] = f.get_tensor(k)
    return tensors


def export_text_encoder(raw: Dict[str, torch.Tensor], out_dir: Path) -> dict:
    te_out: Dict[str, torch.Tensor] = {}
    n_layers = 26
    for i in range(n_layers):
        p = f"text_encoder.layers.{i}"
        q = raw[f"{p}.self_attn.q_proj.weight"]
        k = raw[f"{p}.self_attn.k_proj.weight"]
        v = raw[f"{p}.self_attn.v_proj.weight"]
        qkv = torch.cat([q, k, v], dim=0).contiguous()
        te_out[f"{p}.self_attn.qkv_proj.weight"], te_out[f"{p}.self_attn.qkv_proj.scale"] = quantize_per_row_int8(qkv)

        o = raw[f"{p}.self_attn.o_proj.weight"]
        te_out[f"{p}.self_attn.o_proj.weight"], te_out[f"{p}.self_attn.o_proj.scale"] = quantize_per_row_int8(o)

        g = raw[f"{p}.mlp.gate_proj.weight"]
        u = raw[f"{p}.mlp.up_proj.weight"]
        gu = torch.cat([g, u], dim=0).contiguous()
        te_out[f"{p}.mlp.gate_up_proj.weight"], te_out[f"{p}.mlp.gate_up_proj.scale"] = quantize_per_row_int8(gu)

        d = raw[f"{p}.mlp.down_proj.weight"]
        te_out[f"{p}.mlp.down_proj.weight"], te_out[f"{p}.mlp.down_proj.scale"] = quantize_per_row_int8(d)

        # T5Gemma2 uses centered RMSNorm: x_norm * (1 + w). Bake +1 into BF16 weights!
        for nkey in (
            "pre_self_attn_layernorm.weight",
            "post_self_attn_layernorm.weight",
            "pre_feedforward_layernorm.weight",
            "post_feedforward_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ):
            full = f"{p}.{nkey}"
            te_out[full] = (raw[full].to(torch.float32) + 1.0).to(torch.bfloat16).contiguous()

    te_out["text_encoder.norm.weight"] = (
        raw["text_encoder.norm.weight"].to(torch.float32) + 1.0
    ).to(torch.bfloat16).contiguous()
    te_out["text_encoder.embed_tokens.weight"] = raw["text_encoder.embed_tokens.weight"].to(torch.bfloat16).contiguous()
    if "text_encoder.embed_tokens.eoi_embedding" in raw:
        te_out["text_encoder.embed_tokens.eoi_embedding"] = (
            raw["text_encoder.embed_tokens.eoi_embedding"].to(torch.bfloat16).contiguous()
        )
    proj = raw["text_encoder_proj.weight"]
    te_out["text_encoder_proj.weight"], te_out["text_encoder_proj.scale"] = quantize_per_row_int8(proj)

    path = out_dir / "breeze_te_w8a16.safetensors"
    save_file(te_out, str(path))
    return {"file": path.name, "tensors": len(te_out), "bytes": path.stat().st_size}


def _emit_linear(out: Dict[str, torch.Tensor], base: str, w: torch.Tensor, quant: str) -> None:
    if quant == "w8a16":
        qw, sc = quantize_per_row_int8(w)
        out[f"{base}.weight"] = qw
        out[f"{base}.scale"] = sc
    elif quant == "u4a16":
        qw, sc, mn = quantize_u4_g32(w)
        out[f"{base}.qweight"] = qw
        out[f"{base}.scales"] = sc
        out[f"{base}.mins"] = mn
    elif quant == "u4a16_mse":
        qw, sc, mn = quantize_u4_g32_mse(w)
        out[f"{base}.qweight"] = qw
        out[f"{base}.scales"] = sc
        out[f"{base}.mins"] = mn
    else:
        raise ValueError(f"unsupported quant: {quant}")


def export_backbone(raw: Dict[str, torch.Tensor], out_dir: Path, quant: str) -> dict:
    bb_out: Dict[str, torch.Tensor] = {}
    n_layers = 28
    for i in range(n_layers):
        p = f"backbone_model.layers.{i}"
        qkv = torch.cat([
            raw[f"{p}.self_attn.q_proj.weight"],
            raw[f"{p}.self_attn.k_proj.weight"],
            raw[f"{p}.self_attn.v_proj.weight"],
        ], dim=0).contiguous()
        _emit_linear(bb_out, f"{p}.self_attn.qkv_proj", qkv, quant)
        _emit_linear(bb_out, f"{p}.self_attn.o_proj", raw[f"{p}.self_attn.o_proj.weight"], quant)

        gu = torch.cat([
            raw[f"{p}.mlp.gate_proj.weight"],
            raw[f"{p}.mlp.up_proj.weight"],
        ], dim=0).contiguous()
        _emit_linear(bb_out, f"{p}.mlp.gate_up_proj", gu, quant)
        _emit_linear(bb_out, f"{p}.mlp.down_proj", raw[f"{p}.mlp.down_proj.weight"], quant)

        for nkey in (
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ):
            full = f"{p}.{nkey}"
            bb_out[full] = raw[full].to(torch.bfloat16).contiguous()

    bb_out["backbone_model.norm.weight"] = raw["backbone_model.norm.weight"].to(torch.bfloat16).contiguous()
    # Keep lm_head in F32 (matches upstream FastBreezeStreamingRuntime)
    bb_out["lm_head.weight"] = raw["lm_head.weight"].to(torch.float32).contiguous()
    # Shared 16-codebook audio embedding table [32816, 2048]
    bb_out["audio_embed.weight"] = raw["depth_decoder.model.embed_tokens.weight"].to(torch.bfloat16).contiguous()

    fname = f"breeze_bb_{quant}.safetensors"
    path = out_dir / fname
    save_file(bb_out, str(path))
    return {"file": fname, "quant": quant, "tensors": len(bb_out), "bytes": path.stat().st_size}


def export_depth_decoder(raw: Dict[str, torch.Tensor], out_dir: Path, quant: str) -> dict:
    dd_out: Dict[str, torch.Tensor] = {}
    n_layers = 12
    # Hybrid mode "hybrid_u4": keep sensitive attention (qkv, o_proj) in W8A16,
    # quantize massive MLP (gate_up [16384,1024], down_proj [1024,8192] = 91% of DD bytes!) in MSE-calibrated U4A16 g=32!
    attn_q = "w8a16" if quant in ("w8a16", "hybrid_u4") else quant
    mlp_q = "u4a16_mse" if quant == "hybrid_u4" else quant
    for i in range(n_layers):
        p = f"depth_decoder.model.layers.{i}"
        qkv = torch.cat([
            raw[f"{p}.self_attn.q_proj.weight"],
            raw[f"{p}.self_attn.k_proj.weight"],
            raw[f"{p}.self_attn.v_proj.weight"],
        ], dim=0).contiguous()
        _emit_linear(dd_out, f"{p}.self_attn.qkv_proj", qkv, attn_q)
        _emit_linear(dd_out, f"{p}.self_attn.o_proj", raw[f"{p}.self_attn.o_proj.weight"], attn_q)

        gu = torch.cat([
            raw[f"{p}.mlp.gate_proj.weight"],
            raw[f"{p}.mlp.up_proj.weight"],
        ], dim=0).contiguous()
        _emit_linear(dd_out, f"{p}.mlp.gate_up_proj", gu, mlp_q)
        _emit_linear(dd_out, f"{p}.mlp.down_proj", raw[f"{p}.mlp.down_proj.weight"], mlp_q)

        for nkey in ("input_layernorm.weight", "post_attention_layernorm.weight"):
            full = f"{p}.{nkey}"
            dd_out[full] = raw[full].to(torch.bfloat16).contiguous()

    dd_out["depth_decoder.model.norm.weight"] = raw["depth_decoder.model.norm.weight"].to(torch.bfloat16).contiguous()
    dd_out["depth_decoder.model.inputs_embeds_projector.weight"] = (
        raw["depth_decoder.model.inputs_embeds_projector.weight"].to(torch.bfloat16).contiguous()
    )
    # Transpose codebooks_head from [15, 1024, 2051] -> [15, 2051, 1024] F32 for row-major GEMV
    ch = raw["depth_decoder.codebooks_head.weight"].to(torch.float32).transpose(1, 2).contiguous()
    dd_out["depth_decoder.codebooks_head.weight"] = ch

    fname = "breeze_dd_u4a16.safetensors" if quant != "w8a16" else "breeze_dd_w8a16.safetensors"
    path = out_dir / fname
    save_file(dd_out, str(path))
    return {"file": fname, "quant": quant, "tensors": len(dd_out), "bytes": path.stat().st_size}


def export_codec(ckpt_dir: Path, out_dir: Path) -> dict:
    tok_path = ckpt_dir / "audio_tokenizer" / "model.safetensors"
    codec_raw: Dict[str, torch.Tensor] = {}
    with safe_open(str(tok_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            codec_raw[k] = f.get_tensor(k)

    codec_out: Dict[str, torch.Tensor] = {}
    # Precompute RVQ codebooks: embedding_sum / clamp(cluster_usage, min=1e-5)
    handled = set()
    for k in list(codec_raw.keys()):
        if k.endswith(".embedding_sum") or k.endswith(".embed_sum"):
            suffix = ".embedding_sum" if k.endswith(".embedding_sum") else ".embed_sum"
            prefix = k[:-len(suffix)]
            usage_k = f"{prefix}.cluster_usage"
            if usage_k in codec_raw:
                es = codec_raw[k].to(torch.float64)
                cu = codec_raw[usage_k].to(torch.float64).clamp(min=1e-5).unsqueeze(-1)
                codec_out[f"{prefix}.codebook"] = (es / cu).to(torch.float32).contiguous()
                handled.add(k)
                handled.add(usage_k)
                handled.add(f"{prefix}.initialized")

    for k, t in codec_raw.items():
        if k in handled:
            continue
        # Keep 1D tensors (norms, biases, alpha/beta, layer_scale, gamma) in F32; 2D/3D weights in F16
        if t.ndim >= 2 and k.endswith(".weight"):
            codec_out[k] = t.to(torch.float16).contiguous()
        else:
            codec_out[k] = t.to(torch.float32).contiguous()

    path = out_dir / "breeze_codec_fp16.safetensors"
    save_file(codec_out, str(path))
    return {"file": path.name, "tensors": len(codec_out), "bytes": path.stat().st_size}


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Breeze-TTS-2 to Strix Halo safetensors")
    ap.add_argument("--ckpt-dir", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--profile", choices=["hp", "ms"], required=True)
    ap.add_argument("--depth-w8a16", action="store_true", help="Keep depth decoder at W8A16 even in ms profile")
    ap.add_argument("--depth-hybrid-u4", action="store_true", help="Hybrid DD: W8A16 attn + MSE-calibrated U4A16 MLP")
    ap.add_argument("--reuse-from", type=Path, default=None, help="Reuse TE and codec files from an existing export")
    args = ap.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_main_shards(args.ckpt_dir)

    bb_quant = "w8a16" if args.profile == "hp" else "u4a16"
    if args.depth_hybrid_u4:
        dd_quant = "hybrid_u4"
    elif args.profile == "hp" or args.depth_w8a16:
        dd_quant = "w8a16"
    else:
        dd_quant = "u4a16"

    if args.reuse_from and (args.reuse_from / "breeze_te_w8a16.safetensors").is_file():
        shutil.copy2(args.reuse_from / "breeze_te_w8a16.safetensors", args.out_dir / "breeze_te_w8a16.safetensors")
        te_info = {"file": "breeze_te_w8a16.safetensors", "bytes": (args.out_dir / "breeze_te_w8a16.safetensors").stat().st_size, "reused": True}
    else:
        te_info = export_text_encoder(raw, args.out_dir)

    bb_info = export_backbone(raw, args.out_dir, bb_quant)
    dd_info = export_depth_decoder(raw, args.out_dir, dd_quant)

    if args.reuse_from and (args.reuse_from / "breeze_codec_fp16.safetensors").is_file():
        shutil.copy2(args.reuse_from / "breeze_codec_fp16.safetensors", args.out_dir / "breeze_codec_fp16.safetensors")
        codec_info = {"file": "breeze_codec_fp16.safetensors", "bytes": (args.out_dir / "breeze_codec_fp16.safetensors").stat().st_size, "reused": True}
    else:
        codec_info = export_codec(args.ckpt_dir, args.out_dir)

    for src_name, dst_name in [
        ("tokenizer.json", "tokenizer.json"),
        ("config.json", "config.json"),
        ("generation_config.json", "generation_config.json"),
        ("audio_tokenizer/config.json", "codec_config.json"),
    ]:
        src = args.ckpt_dir / src_name
        if src.is_file():
            shutil.copy2(src, args.out_dir / dst_name)

    manifest = {
        "engine": "breeze2-halo",
        "profile": f"breeze2-{args.profile}",
        "text_encoder": te_info,
        "backbone": bb_info,
        "depth_decoder": dd_info,
        "codec": codec_info,
        "export_sec": round(time.perf_counter() - t0, 2),
    }
    (args.out_dir / "halo_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
