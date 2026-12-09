# Looped-Qwen4-35B-A3B-Sol62 on a 12 GB RTX 3080 Ti

This is a port of Jason Titus's Open-Channel v4 `Looped-Qwen4-35B-A3B` (previously 80 GB H100 `vLLM` / Apple Silicon `sushi` only) into Strata's C++/CUDA engine. It reuses the existing MoE weights (+22.8 MiB adapter VRAM) and adds:

- `</think>` phase switching (`STRATA_LOOP_THINK_ONLY=1`),
- a batched 2-launch GDN commit,
- `128-bit uint2` CUDA bridge kernels,
- a core-weighted `64/88/64` 12 GB expert quota.

The 22.8 MB bridge was then post-trained for ~$0.90 (27 min on a Spot RTX PRO 6000 Blackwell) on 147 execution-verified `GPT-6.2 Sol` traces.

The results table is in the [README](../README.md#results).

## Validation

- Held-out validation (17 unseen coding + Olympiad math tasks): `loop_gain_t3` went from `-0.00680` to `+0.02246` (`+0.02926 Δ`, `KL=0.01339`, zero LoRA bloat).
- Direct-code speed (`--spec 5`, 512 tok): `Direct_Sol62v1_T2 = 178.27 tok/s @ 65.4% acc`, `Direct_Sol62v1_T3 = 124.36 tok/s @ uniq4=0.88 (PASS)`.

## Files in `looped-sol62/`

- `weights/loop_adapter_sol62_v1.safetensors` (22.8 MB) and `.json`
- `profiles/expert-profile-sol62-quota.bin` (`64/88/64` 12 GB core-weighted quota)
- `patch/strata-looped-sol62.patch` and `patch/loop_adapter.hpp` (C++/CUDA implementation)
- `dataset/train_sol62_verified.jsonl` (130 tasks) and `val_heldout_verified.jsonl` (17 tasks)
- `scripts/make_8panel_chart.py` (draws `sol62_8panel_dashboard.png`)

A longer write-up is in [POST_SOL62_LOOPED.md](POST_SOL62_LOOPED.md).
