#!/usr/bin/env python3
"""Generate Phase 0 per-stage BF16/FP32 golden reference fixtures for breeze2-halo.

Runs upstream breezeblue-ai/breeze-tts on ROCm PyTorch (gfx1151) in eager mode
and dumps deterministic golden tensors into /stage/golden/:
  - golden_text_enc.safetensors: input_ids, text_hidden [1, S, 2048] (after text_encoder_proj)
  - golden_backbone.safetensors: prefill_embeds [1, S, 2048], prefill_logits [1, 2052],
                                 step0_frame [16], step0_hidden [1, 2048], step0_logits [1, 2052]
  - golden_depth.safetensors:    backbone_hidden [1, 2048], cb0_token [1],
                                 depth_logits [15, 2051], depth_tokens [15] (greedy)
  - golden_codec.safetensors:    codes [1, 16, T], pcm_f32 [T * 1920]
  - golden_meta.json:            prompt text, timings, shapes
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("MIOPEN_DEBUG_CONV_WINOGRAD", "0")

sys.path.insert(0, "/stage/upstream/breeze-tts")

import torch
from safetensors.torch import save_file

from breeze_infer.runtime import load_runtime, set_all_seeds, update_generation_config_for_breeze
from breeze_infer.templates import get_template, prepare_inputs, select_template_name

CKPT_DIR = Path("/stage/upstream/Breeze-TTS-2")
OUT_DIR = Path("/stage/golden")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = "cuda:0"
    print("Loading upstream Breeze-TTS-2 in eager BF16...", flush=True)
    t0 = time.perf_counter()
    tokenizer, model, audio_tokenizer = load_runtime(
        CKPT_DIR, device=device, attn_implementation="eager"
    )
    update_generation_config_for_breeze(model)
    model.eval()
    print(f"Loaded in {time.perf_counter() - t0:.2f}s", flush=True)

    prompt_text = "Good evening. All systems on the library host are nominal."
    instruction = "Speak clearly and naturally."
    request = {
        "id": "golden-0",
        "text": prompt_text,
        "instruction": instruction,
        "speaker": "S0",
    }
    tpl = get_template(select_template_name(request))
    set_all_seeds(42)
    inputs = prepare_inputs(
        tokenizer, audio_tokenizer, model, [request], tpl,
        guidance_scale=1.0, guidance_scale_ref=None, guidance_scale_ins=None,
    )

    with torch.inference_mode():
        # 1. Text encoder + projection
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        text_ids_mask = inputs["text_ids_mask"]
        text_ids_len = inputs["text_ids_len"]

        t1 = time.perf_counter()
        merged = model._merge_input_ids_with_input_values(
            input_ids=input_ids,
            attention_mask=attention_mask,
            text_ids_mask=text_ids_mask,
            text_ids_len=text_ids_len,
            input_values=inputs.get("input_values"),
        )
        te_ms = (time.perf_counter() - t1) * 1000.0
        inputs_embeds = merged["inputs_embeds"]
        print(f"Text encoder: input_ids={tuple(input_ids.shape)} -> embeds={tuple(inputs_embeds.shape)} in {te_ms:.1f}ms", flush=True)

        # Also capture raw text_encoder output before proj
        raw_te_out = model.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        save_file({
            "input_ids": input_ids.cpu().to(torch.int32).contiguous(),
            "te_last_hidden": raw_te_out.cpu().to(torch.float32).contiguous(),
            "inputs_embeds": inputs_embeds.cpu().to(torch.float32).contiguous(),
        }, str(OUT_DIR / "golden_text_enc.safetensors"))

        # 2. Backbone prefill
        t2 = time.perf_counter()
        bb_out = model.backbone_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=True,
        )
        prefill_ms = (time.perf_counter() - t2) * 1000.0
        bb_hidden = bb_out[0]
        prefill_logits = model.lm_head(bb_hidden[:, -1:, :]).float()  # [1, 1, 2052]
        cb0_token = prefill_logits[0, 0, :2048].argmax().view(1)
        print(f"Backbone prefill: S={inputs_embeds.shape[1]} in {prefill_ms:.1f}ms, cb0={int(cb0_token.item())}", flush=True)

        # 3. Depth decoder (15 sequential steps, greedy)
        t3 = time.perf_counter()
        depth_hidden = bb_hidden[:, -1, :]  # [1, 2048]
        dd = model.depth_decoder
        dd_cache = None
        depth_logits_list = []
        depth_tokens = []
        # Step 0: prefill 2 tokens: [backbone_hidden, cb0_embed]
        # Note: call dd.model + dd.codebooks_head explicitly (same as DepthDecoderGraph)
        dd_in_ids = torch.zeros((1, 2), dtype=torch.long, device=device)
        dd_in_ids[0, 1] = cb0_token[0]
        dd_m = dd.model(
            input_ids=dd_in_ids,
            backbone_last_hidden_state=depth_hidden,
            cache_position=torch.arange(2, dtype=torch.long, device=device),
            use_cache=True,
            return_dict=True,
        )
        dd_cache = dd_m.past_key_values
        l0 = dd.codebooks_head(
            dd_m.last_hidden_state[:, -1:, :],
            cache_position=torch.tensor([1], dtype=torch.long, device=device),
        )[:, -1, :].float()  # [1, 2051]
        depth_logits_list.append(l0[0])
        tok = l0[0, :2048].argmax()
        depth_tokens.append(tok)

        for cb in range(1, 15):
            # BreezeDepthDecoderModel adds (cache_position - 1) * vocab_size internally!
            cur_id = tok.view(1, 1)
            cache_pos = torch.tensor([cb + 1], dtype=torch.long, device=device)
            dd_m = dd.model(
                input_ids=cur_id,
                past_key_values=dd_cache,
                cache_position=cache_pos,
                use_cache=True,
                return_dict=True,
            )
            dd_cache = dd_m.past_key_values
            lc = dd.codebooks_head(dd_m.last_hidden_state, cache_position=cache_pos)[:, -1, :].float()
            depth_logits_list.append(lc[0])
            tok = lc[0, :2048].argmax()
            depth_tokens.append(tok)
        dd_ms = (time.perf_counter() - t3) * 1000.0
        depth_logits_t = torch.stack(depth_logits_list, dim=0)  # [15, 2051]
        depth_tokens_t = torch.stack(depth_tokens, dim=0)       # [15]
        frame0 = torch.cat([cb0_token, depth_tokens_t], dim=0)  # [16]
        print(f"Depth decoder 15 steps in {dd_ms:.1f}ms, tokens={depth_tokens_t.tolist()[:6]}...", flush=True)

        save_file({
            "backbone_hidden": depth_hidden.cpu().to(torch.float32).contiguous(),
            "cb0_token": cb0_token.cpu().to(torch.int32).contiguous(),
            "depth_logits": depth_logits_t.cpu().to(torch.float32).contiguous(),
            "depth_tokens": depth_tokens_t.cpu().to(torch.int32).contiguous(),
        }, str(OUT_DIR / "golden_depth.safetensors"))

        # 4. Backbone decode step 0 (feed frame0 back into backbone)
        t4 = time.perf_counter()
        # Sum embeddings of all 16 codebooks with offset cb * 2051
        offsets = torch.arange(16, device=device, dtype=torch.long) * model.config.vocab_size
        frame0_emb = model.depth_decoder.model.embed_tokens(frame0 + offsets).sum(dim=0, keepdim=True).unsqueeze(0)
        bb_step = model.backbone_model(
            inputs_embeds=frame0_emb,
            past_key_values=bb_out.past_key_values,
            use_cache=True,
        )
        bb_step_ms = (time.perf_counter() - t4) * 1000.0
        step0_hidden = bb_step[0][:, -1, :]
        step0_logits = model.lm_head(step0_hidden).float()
        print(f"Backbone step 0 in {bb_step_ms:.1f}ms, next_cb0={int(step0_logits[0, :2048].argmax().item())}", flush=True)

        save_file({
            "prefill_embeds": inputs_embeds.cpu().to(torch.float32).contiguous(),
            "prefill_hidden": depth_hidden.cpu().to(torch.float32).contiguous(),
            "prefill_logits": prefill_logits[0, 0].cpu().to(torch.float32).contiguous(),
            "frame0": frame0.cpu().to(torch.int32).contiguous(),
            "frame0_emb": frame0_emb[0, 0].cpu().to(torch.float32).contiguous(),
            "step0_hidden": step0_hidden[0].cpu().to(torch.float32).contiguous(),
            "step0_logits": step0_logits[0].cpu().to(torch.float32).contiguous(),
        }, str(OUT_DIR / "golden_backbone.safetensors"))

        # 5. Codec decode on 25 frames (2.0 s of audio) using synthetic/real codes
        # Generate 25 greedy frames so the codec sees realistic speech codes
        frames = [frame0]
        cur_past = bb_step.past_key_values
        cur_hidden = step0_hidden
        cur_cb0 = step0_logits[0, :2048].argmax().view(1)
        for _ in range(24):
            dd_in = torch.zeros((1, 2), dtype=torch.long, device=device)
            dd_in[0, 1] = cur_cb0[0]
            dm = dd.model(
                input_ids=dd_in,
                backbone_last_hidden_state=cur_hidden,
                cache_position=torch.arange(2, dtype=torch.long, device=device),
                use_cache=True,
                return_dict=True,
            )
            dc = dm.past_key_values
            lg = dd.codebooks_head(
                dm.last_hidden_state[:, -1:, :],
                cache_position=torch.tensor([1], dtype=torch.long, device=device),
            )
            t_cb = lg[0, -1, :2048].argmax()
            toks = [cur_cb0[0], t_cb]
            for cb in range(1, 15):
                cid = t_cb.view(1, 1)
                cpos = torch.tensor([cb + 1], dtype=torch.long, device=device)
                dm = dd.model(
                    input_ids=cid,
                    past_key_values=dc,
                    cache_position=cpos,
                    use_cache=True,
                    return_dict=True,
                )
                dc = dm.past_key_values
                lg = dd.codebooks_head(dm.last_hidden_state, cache_position=cpos)
                t_cb = lg[0, -1, :2048].argmax()
                toks.append(t_cb)
            fr = torch.stack(toks, dim=0)
            frames.append(fr)
            femb = model.depth_decoder.model.embed_tokens(fr + offsets).sum(dim=0, keepdim=True).unsqueeze(0)
            bo = model.backbone_model(inputs_embeds=femb, past_key_values=cur_past, use_cache=True)
            cur_past = bo.past_key_values
            cur_hidden = bo[0][:, -1, :]
            cur_cb0 = model.lm_head(cur_hidden).float()[0, :2048].argmax().view(1)

        codes_t = torch.stack(frames, dim=0).unsqueeze(0).contiguous()  # [1, T=25, 16]
        t5 = time.perf_counter()
        dec_out = audio_tokenizer.decode({"audio_codes": codes_t})
        codec_ms = (time.perf_counter() - t5) * 1000.0
        # audio_tokenizer.decode returns (wavs, sr) or list
        if isinstance(dec_out, tuple):
            wav_arr = dec_out[0][0]
            sr = dec_out[1]
        else:
            wav_arr = dec_out[0]
            sr = 24000
        pcm_t = torch.as_tensor(wav_arr, dtype=torch.float32).reshape(-1).contiguous()
        print(f"Codec decode 25 frames ({pcm_t.numel()/sr:.2f}s) in {codec_ms:.1f}ms, sr={sr}, rms={pcm_t.pow(2).mean().sqrt().item():.4f}", flush=True)

        save_file({
            "codes": codes_t.cpu().to(torch.int32).contiguous(),
            "pcm_f32": pcm_t.cpu().contiguous(),
        }, str(OUT_DIR / "golden_codec.safetensors"))

    meta = {
        "prompt_text": prompt_text,
        "instruction": instruction,
        "input_ids_len": int(input_ids.shape[1]),
        "te_ms": round(te_ms, 2),
        "prefill_ms": round(prefill_ms, 2),
        "depth_15steps_ms": round(dd_ms, 2),
        "backbone_step_ms": round(bb_step_ms, 2),
        "codec_25frames_ms": round(codec_ms, 2),
        "sample_rate": int(sr),
        "codec_samples": int(pcm_t.numel()),
    }
    (OUT_DIR / "golden_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote golden fixtures:", json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()
