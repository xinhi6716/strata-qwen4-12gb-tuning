# Dual-GPU Benchmarks and Upstream PR

Qwen4-35B-A3B (`UD-IQ4_XS`) on Strata. Every run was checked with Python `ast.parse()` and 4-gram uniqueness (`uniq4`).

## NVIDIA RTX PRO 6000 Blackwell (96 GB, `sm_120`)

All 10,240 `UD-IQ4_XS` experts (16.25 GB) fit in VRAM with no CPU offload and no layer skipping.

| Build / Flags | Decode tok/s | MTP Acceptance | Tokens/round | `uniq4` | Python `ast.parse` | Full `get/put/RLock` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Upstream `main` (`v0.2.27`, `--spec 7 --spec-min-p 0.25`) | `385.56` | `50.2%` (313/624) | `2.56` | `0.94` | PASS | PASS |
| `+ STRATA_MTP_DROP_TAIL=2` (`--spec 7 --spec-min-p 0.35`) | `405.52` (+5.2%) | `59.4%` (+9.2 pp) | `2.56` | `0.91` | PASS | PASS |

## NVIDIA RTX 3080 Ti (12 GB, `sm_86`) + i9-13900K

16.25 GB of 4-bit experts cannot fit in 12 GB VRAM (~33% / 3,424 slots resident).

| Mode (`UD-IQ4_XS`, 40 layers unless noted) | Decode tok/s | Acceptance | `uniq4` | `ast.parse` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Baseline (260K, `--kv int8`, `--spec 3`) | `66.3` | — | `0.95` | PASS | Slow baseline |
| 512K Lossless Daily (`RANKS=2-7`, `MTP_DROP_TAIL=2`) | `196.95` | `53.2%` | `0.94` | PASS | Zero degradation (ZH/EN/Code/512K) |
| 64K Stable Peak Strict (`RANKS=1-7`, `MTP_DROP_TAIL=2`) | `225.73` | `64.7%` | `0.80` | PASS | Rank-0 exact (98.5% GPU hit, ~0.45 CPU exp/layer) |
| 64K Stable Peak Guarded (`RANKS=1-7`, `MARGIN=1.5` + 3-gram guard) | `239.85` | `72.1%` | `0.84` | PASS | 3.62x baseline, zero repetition |
| Experimental (`RANKS=0-7` + Skip 6 GDN + Skip 8 MoE + `MARGIN=2.5`) | `627.7–684.6` | `97.6–98.9%` | `0.02–0.23` | FAIL | Evicting 67% of experts (incl. rank-0) causes repetition loops that inflate MTP acceptance |

On 12 GB GPUs, keeping rank-0 exact (`STRATA_ROUTE_RESIDENT_RANKS=1-7`) is needed for coherent, non-repetitive code generation (~225–240 tok/s). `RANKS=0-7` with heavy layer skipping reaches 600–684 tok/s but fails JSON extraction, bug review and `ast.parse()`.

The two 12 GB configs are in `configs/`:

- `config-512k-lossless.json`: 512K daily config (`RANKS=2-7`, `UMWAIT`, 6 P-cores, 19 bit-exact `sm_86` kernels).
- `config-64k-stable-peak.json`: 64K config (`RANKS=1-7`, `STRATA_MTP_DROP_TAIL=2`, 225–240 tok/s on 12 GB).

`experimental/repack_q2_0.cpp` is a 16-thread C++ MSE-optimal `UD-IQ4_XS -> Q2_0` (2.25 bpw) expert repacker, kept for research; 2-bit hurts MTP acceptance and quality.

## Upstream PR ([Niko1221/Strata#7936](https://github.com/Niko1221/Strata/pull/7936))

1. Generalize `STRATA_ROUTE_RESIDENT` to `kCompiledGeometry` (`native_router.cu`, `verify.cpp`): replaces hardcoded `512` experts / `top-10` so `q4_lite` (256 experts / top-8) works on 12–16 GB GPUs.
2. Opt-in `STRATA_MTP_DROP_TAIL` and `STRATA_MTP_MIN_CUM_P` (`mtp.cpp`): stops sending the `< min_p` tail draft token to the verifier (+5.2% speed and +9.2 pp acceptance on 96 GB Blackwell; +18.5 pp acceptance on 12 GB 3080 Ti).
3. Chunk `STRATA_HC_PERSIST` for `T > 8` (`fused_gr.cu`): keeps the persistent hyper-connection kernel active in `-DSTRATA_WINDOW_MAX_T=16` builds.

The r/LocalLLM write-up is in [REDDIT_POST.md](REDDIT_POST.md).
