# Strata Qwen4-35B-A3B Tuning & Dual-GPU Benchmarks (12 GB RTX 3080 Ti vs 96 GB RTX PRO 6000 Blackwell)

An honest, AST- and n-gram-verified engineering breakdown of running **Qwen4-35B-A3B (`UD-IQ4_XS`)** on **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — from a **12 GB RTX 3080 Ti** up to a **96 GB RTX PRO 6000 Blackwell** — plus our upstream PR ([Niko1221/Strata#7936](https://github.com/Niko1221/Strata/pull/7936)) and a zero-dependency MCP sub-agent server.

![Strata Monitor — Qwen4-35B-A3B Dual-GPU Benchmark Card](./strata_tui_card.png)

<details>
<summary>View Bar Chart Comparison (3080 Ti 12 GB vs RTX PRO 6000 Blackwell 96 GB)</summary>

![Qwen4-35B-A3B Strata Dual-GPU Benchmarks](./benchmark_chart.png)

</details>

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
