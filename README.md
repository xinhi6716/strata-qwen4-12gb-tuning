# Strata Qwen4-35B-A3B Tuning, Native Looped-Qwen4 (`Sol62-v1`) & Dual-GPU Benchmarks

An honest, execution-verified engineering breakdown of running **Qwen4-35B-A3B (`UD-IQ4_XS`)** and **72-layer `Looped-Qwen4-35B-A3B-Sol62`** natively on **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — from a **$400 12 GB RTX 3080 Ti** up to a **96 GB RTX PRO 6000 Blackwell** — plus our upstream PR ([Niko1221/Strata#7936](https://github.com/Niko1221/Strata/pull/7936)) and a zero-dependency MCP sub-agent server.

---

## NEW: Native 72-Layer `Looped-Qwen4-35B-A3B-Sol62` on 12 GB RTX 3080 Ti (+ <$1 Frontier Post-Training)

![Looped-Qwen4-35B-A3B-Sol62 8-Panel Benchmark Dashboard](./sol62_8panel_dashboard.png)

We ported Jason Titus's **Open-Channel v4 `Looped-Qwen4-35B-A3B`** (previously 80 GB H100 `vLLM` / Apple Silicon `sushi` only) natively into Strata's C++/CUDA engine with **0 duplicated MoE weights (+22.8 MiB adapter VRAM)**, added **zero-drift `</think>` phase switching**, **batched 2-launch GDN commit**, **`128-bit uint2` CUDA bridge kernels**, and a **core-weighted `64/88/64` 12 GB expert quota**, then spent **~$0.90 (27 min on a Spot RTX PRO 6000 Blackwell)** post-training the 22.8 MB bridge on **147 execution-verified `GPT-6.2 Sol` traces**:

| Engine / Config (RTX 3080 Ti 12 GB, `UD-IQ4_XS`, `int8` KV) | Eff. Layers | Avg Speed | Peak Speed | Spec Acc. | Total `<think>` Tok | AIME Math `<think>` | 4-Task Wall-Clock |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Stock Qwen4-35B-A3B (`T=1`) | 40L | 227.7 tok/s | 237.2 tok/s | 52.3% | 9,042 | 2,817 (FAIL) | 41.80 s |
| Orig Looped (`T=3`, Strata CUDA) | 72L | 140.5 tok/s | 152.2 tok/s | 59.3% | 7,328 (-19.0%) | 1,158 (PASS) | 57.26 s |
| **Sol62 Quota + ThinkOnly (`T=2`)** | 56L | **187.9 tok/s** | **215.8 tok/s** | **63.1% (72.5% pk)** | 7,157 (-20.8%) | 663 (PASS) | **43.03 s** |
| **Sol62-v1 Post-Trained (`T=2`)** | 56L | 168.3 tok/s | 192.7 tok/s | **63.9%** | 6,576 (-27.3%) | 607 (PASS) | 43.94 s |
| **Sol62-v1 Post-Trained (`T=3`)** | **72L** | 142.3 tok/s | **163.9 tok/s** | **63.8% (67.2% pk)** | **4,933 (-45.4%)** | **543 (PASS)** | **43.78 s** |

- **Zero-leakage held-out validation (17 unseen coding + Olympiad math tasks):** `loop_gain_t3` flipped from `-0.00680` → **`+0.02246`** (`+0.02926 Δ`, `KL=0.01339`, zero LoRA bloat).
- **Direct-code speed (`--spec 5`, 512 tok):** `Direct_Sol62v1_T2 = 178.27 tok/s @ 65.4% acc`, `Direct_Sol62v1_T3 = 124.36 tok/s @ uniq4=0.88 (PASS)`.
- **Included in [`looped-sol62/`](./looped-sol62/):**
  - `weights/loop_adapter_sol62_v1.safetensors` (22.8 MB) & `.json`
  - `profiles/expert-profile-sol62-quota.bin` (`64/88/64` 12 GB core-weighted quota)
  - `patch/strata-looped-sol62.patch` & `patch/loop_adapter.hpp` (full C++/CUDA implementation)
  - `dataset/train_sol62_verified.jsonl` (130 tasks) & `val_heldout_verified.jsonl` (17 tasks)
  - `scripts/make_8panel_chart.py` & [`POST_SOL62_LOOPED.md`](./POST_SOL62_LOOPED.md)

---

## Previous: Dual-GPU Baseline & Upstream PR Benchmarks

![Strata Monitor — Qwen4-35B-A3B Dual-GPU Benchmark Card](./strata_tui_card.png)

![Qwen4-35B-A3B Strata Dual-GPU Benchmarks](./benchmark_chart.png)

---

## Key Findings (No Hype, Verified with `ast.parse()` + 4-gram Uniqueness)

### 1. NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`, 100% VRAM Resident — Zero Pruning)
All 10,240 `UD-IQ4_XS` experts (16.25 GB) fit in VRAM with zero CPU offload and zero layer skipping:

| Build / Flags | Decode tok/s | MTP Acceptance | Tokens/round | `uniq4` | Python `ast.parse` | Full `get/put/RLock` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Upstream `main` (`v0.2.27`, `--spec 7 --spec-min-p 0.25`) | `385.56` | `50.2%` (313/624) | `2.56` | `0.94` | PASS | PASS |
| **`+ STRATA_MTP_DROP_TAIL=2` (`--spec 7 --spec-min-p 0.35`)** | **`405.52` (+5.2%)** | **`59.4%` (+9.2 pp)** | `2.56` | `0.91` | PASS | PASS |

### 2. NVIDIA RTX 3080 Ti (12 GB, `sm_86`) + i9-13900K (Partial VRAM)
16.25 GB of 4-bit experts cannot physically fit in 12 GB VRAM (~33% / 3,424 slots resident):

| Mode (`UD-IQ4_XS`, 40 layers unless noted) | Decode tok/s | Acceptance | `uniq4` | `ast.parse` | Real Usability |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline (260K, `--kv int8`, `--spec 3`) | `66.3` | — | `0.95` | PASS | Slow baseline |
| **512K Lossless Daily (`RANKS=2-7`, `MTP_DROP_TAIL=2`)** | **`196.95`** | `53.2%` | `0.94` | PASS | Zero degradation (ZH/EN/Code/512K) |
| **64K Stable Peak Strict (`RANKS=1-7`, `MTP_DROP_TAIL=2`)** | **`225.73`** | `64.7%` | `0.80` | PASS | Rank-0 exact (98.5% GPU hit, ~0.45 CPU exp/layer) |
| **64K Stable Peak Guarded (`RANKS=1-7`, `MARGIN=1.5` + 3-gram guard)** | **`239.85`** | `72.1%` | `0.84` | PASS | 3.62x baseline, zero repetition |
| *Experimental Toy (`RANKS=0-7` + Skip 6 GDN + Skip 8 MoE + `MARGIN=2.5`)* | *`627.7–684.6`* | *`97.6–98.9%`* | *`0.02–0.23`* | *FAIL* | **Trap**: evicting 67% of experts (incl. rank-0) induces repetition loops that inflate MTP acceptance |

> **Main Takeaway:** On 12 GB GPUs, keeping **rank-0 exact (`STRATA_ROUTE_RESIDENT_RANKS=1-7`)** is the hard floor for coherent, non-repetitive code generation (~225–240 tok/s). Pushing `RANKS=0-7` + heavy layer skipping hits 600–684 tok/s on paper, but fails real JSON extraction, bug review, and `ast.parse()`.

---

## Upstream PR ([Niko1221/Strata#7936](https://github.com/Niko1221/Strata/pull/7936))

Three clean, opt-in / geometry-generalizing improvements submitted upstream:
1. **Generalize `STRATA_ROUTE_RESIDENT` to `kCompiledGeometry`** (`native_router.cu`, `verify.cpp`): replaces hardcoded `512` experts / `top-10` so `q4_lite` (256 experts / top-8) works on 12–16 GB GPUs.
2. **Opt-in `STRATA_MTP_DROP_TAIL` & `STRATA_MTP_MIN_CUM_P`** (`mtp.cpp`): stops sending the doomed `< min_p` tail draft token to the verifier (+5.2% speed & +9.2 pp acceptance on 96 GB Blackwell; +18.5 pp acceptance on 12 GB 3080 Ti).
3. **Chunk `STRATA_HC_PERSIST` for `T > 8`** (`fused_gr.cu`): keeps the persistent hyper-connection kernel active in `-DSTRATA_WINDOW_MAX_T=16` builds.

---

## What's in This Repo

- `configs/config-512k-lossless.json`: 512K zero-degradation daily driver (`RANKS=2-7`, `UMWAIT`, 6 P-cores, 19 bit-exact `sm_86` kernels).
- `configs/config-64k-stable-peak.json`: 64K AST-verified stable peak (`RANKS=1-7`, `STRATA_MTP_DROP_TAIL=2`, 225–240 tok/s on 12 GB).
- `mcp/strata_subagent_mcp.py`: Zero-dependency stdio MCP server exposing `strata_health`, `strata_ask`, and `strata_analyze_files` for Antigravity / Codex CLI.
- `experimental/repack_q2_0.cpp`: Fast 16-thread C++ MSE-optimal `UD-IQ4_XS -> Q2_0` (2.25 bpw) expert repacker (included for research/ablation; 2-bit hurts MTP acceptance and quality).
- `REDDIT_POST.md`: Summary write-up posted to r/LocalLLM.

## License
MIT
