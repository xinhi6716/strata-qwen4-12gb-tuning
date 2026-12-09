# Title
Honest Qwen4-35B-A3B Benchmarks on Strata: 12GB RTX 3080 Ti (66 -> 240 tok/s AST-verified, why 684 tok/s is a trap) vs 96GB RTX PRO 6000 Blackwell (405 tok/s lossless) + Upstream PR

# Body
I spent the last day deep-profiling **Qwen4-35B-A3B (`UD-IQ4_XS`)** on [Niko1221/Strata](https://github.com/Niko1221/Strata) across both a **12 GB RTX 3080 Ti (i9-13900K)** and a **96 GB RTX PRO 6000 Blackwell** (GCP `g4-standard-48` Spot).

Instead of cherry-picking raw `tok/s`, I gated every run with **Python `ast.parse()`**, **4-gram uniqueness (`uniq4`, to catch repetition loops)**, and **real sub-agent tasks (JSON extraction, C++ bug review, Chinese summary)**.

### 1. 96 GB RTX PRO 6000 Blackwell (100% VRAM Resident, Zero Pruning, Lossless Q4)
All 10,240 experts (16.25 GB) sit in VRAM with the zero-doorbell CUDA Graph:

- **Upstream `v0.2.27` (`--spec 7 --spec-min-p 0.25`)**: **`385.56 tok/s`** | `50.2%` acc (313/624) | `uniq4=0.94` | `ast=PASS`
- **+ our `STRATA_MTP_DROP_TAIL=2` (`--spec 7 --spec-min-p 0.35`)**: **`405.52 tok/s` (+5.2%)** | **`59.4%` acc (+9.2 pp, 313/527)** | `uniq4=0.91` | `ast=PASS`

Why `STRATA_MTP_DROP_TAIL` helps: when MTP stops drafting because step `j` falls below `--spec-min-p`, Strata still appended that doomed sub-threshold token and sent it to the verifier. Dropping it removes ~100 wasted draft verifications per 512 tokens with zero quality change.

### 2. 12 GB RTX 3080 Ti (Partial VRAM, 33% of Experts in VRAM)
- **Baseline (260K, `--kv int8`, `--spec 3`)**: `66.3 tok/s`
- **512K Lossless Daily (`STRATA_ROUTE_RESIDENT_RANKS=2-7` + `MTP_DROP_TAIL=2`)**: **`196.95 tok/s`** | `uniq4=0.94` | `ast=PASS`
- **64K Stable Peak (`RANKS=1-7` — rank-0 kept exact on CPU, 98.5% GPU hit)**: **`225.73 tok/s`** strict (`64.7%` acc) / **`239.85 tok/s`** with 3-gram-guarded margin (`72.1%` acc, `uniq4=0.84`, `ast=PASS`)

### 3. Why 600–684 tok/s on 12 GB Is a Trap (Anti-Hype Reality Check)
By forcing `RANKS=0-7` (100% VRAM-only from only 33% of experts) + skipping 6 GDN layers + 8 MoE layers, I actually hit **`627.7 tok/s @ 98.9% acc`** and **`684.6 tok/s @ 97.6% acc`** on the 12 GB 3080 Ti.

**Don't believe numbers like that without quality checks.** Once you evict rank-0/rank-1 experts on a 12 GB card, `uniq4` collapses to `0.02–0.23` and the model falls into repetition loops (`import time\nimport time...`), which artificially inflates speculative acceptance to 98%. On real sub-agent tasks (JSON extraction, bug review, short summaries), it completely breaks even with `temp=0.4`. Keeping **rank-0 exact (`RANKS=1-7`)** is the real physical floor on 12 GB (~225–240 tok/s).

### Links
- **Upstream PR (generalizes `STRATA_ROUTE_RESIDENT` to 256x8, chunks `STRATA_HC_PERSIST` for T>8, adds opt-in `STRATA_MTP_DROP_TAIL`)**: https://github.com/Niko1221/Strata/pull/7936
- **Tuning configs, benchmarks & zero-dependency MCP sub-agent server**: https://github.com/xinhi6716/strata-qwen4-12gb-tuning
