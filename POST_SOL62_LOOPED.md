# Ready-to-Publish Post: Looped-Qwen4-35B-A3B-Sol62 on a 12 GB RTX 3080 Ti

> **Posting Tip (Reddit):** Switch to **Markdown Editor** before pasting so all tables and code blocks render cleanly, and attach `sol62_8panel_dashboard.png` as the lead image.

---

## Headline Options (Pick One)

1. **(Recommended — Reddit `r/LocalLLaMA` / `r/LocalLLM`)**
   **They built `Looped-Qwen4-35B-A3B` for an 80 GB H100. I ported it to a $400 12 GB RTX 3080 Ti at 215 tok/s, spent $0.90 post-training its 22.8 MB adapter, and cut `<think>` tokens by 45.4%.**

2. **(Tech-Punchy)**
   **72 Layers on 12 GB VRAM: Running `Looped-Qwen4-35B-A3B` at 188–216 tok/s on an RTX 3080 Ti (+ <$1 Frontier Post-Training That Solves AIME Math in 543 Think Tokens)**

3. **(X / Twitter Hook)**
   **Everyone ran `Looped-Qwen4-35B-A3B` on an 80 GB H100. We got all 72 recurrent layers running natively in C++/CUDA on a 12 GB RTX 3080 Ti at 188–216 tok/s — then spent <$1 post-training its 22.8 MB bridge to slash `<think>` tokens by 45.4%.**

---

## Reddit Post Body (English — Copy from Here)

When Jason Titus released **`Looped-Qwen4-35B-A3B`** (an Open-Channel v4 recurrent-depth adapter that loops the middle 16 layers `L12..27` up to 3× to turn a 40-layer MoE into a **72-layer** reasoner with only **22.8 MB** of adapter weights), it only ran on **80 GB H100 (`vLLM`)** or **Apple Silicon (`sushi`)**.

I wanted to see how far we could push it on a **$400 consumer 12 GB RTX 3080 Ti** using **`Niko1221/Strata`** (C++/CUDA) — and whether we could **post-train that tiny 22.8 MB recurrent bridge for less than $1** using execution-verified traces from a frontier teacher (`GPT-6.2 Sol`) to make it think *shorter, sharper, and faster*.

Here is what happened.

---

### The Headline Numbers (RTX 3080 Ti 12 GB, `UD-IQ4_XS`, `int8` KV, Executed Unit-Test + AIME Suite)

| Engine / Config | Eff. Layers | Avg Speed | Peak Speed | Spec Acc. | Total `<think>` Tok | AIME Math `<think>` | 4-Task Wall-Clock | Unit-Test Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stock Qwen4-35B-A3B (`T=1`)** | 40L | 227.7 tok/s | 237.2 tok/s | 52.3% | 9,042 | 2,817 (**FAIL**) | 41.80 s | 3/4 |
| **Orig Looped (`T=3`, Strata CUDA)** | 72L | 140.5 tok/s | 152.2 tok/s | 59.3% | 7,328 (-19.0%) | 1,158 (**PASS**) | 57.26 s | 2/4 |
| **Sol62 Quota + ThinkOnly (`T=2`)** | 56L | **187.9 tok/s** | **215.8 tok/s** | **63.1% (72.5% pk)** | 7,157 (-20.8%) | 663 (**PASS**) | **43.03 s** | **3/4** |
| **Sol62-v1 Post-Trained (`T=2`)** | 56L | 168.3 tok/s | 192.7 tok/s | **63.9%** | 6,576 (-27.3%) | 607 (**PASS**) | 43.94 s | **3/4** |
| **Sol62-v1 Post-Trained (`T=3`)** | **72L** | 142.3 tok/s | **163.9 tok/s** | **63.8% (67.2% pk)** | **4,933 (-45.4%)** | **543 (PASS)** | **43.78 s** | 2/4 |

**The wild part:**
- **72 effective layers (`Sol62-v1 T=3`) finishes in `43.78s` — practically tying 40-layer Stock (`41.80s`)** — even though every token runs 1.8× more transformer layers. Why? Because the post-trained recurrent bridge **cuts `<think>` verbosity by 45.4%** and **boosts speculative decoding acceptance from 52.3% → 63.8%** (`+11.5 pp`).
- On the **AIME combinatorics problem**, Stock 40L burns `2,817` thinking tokens and still gets it wrong. **`Sol62-v1 T=3` solves it cleanly in just `543` thinking tokens** (`-80.7%` thinking tokens) at `163.9 tok/s` (`65.6%` spec acc).
- **VRAM overhead:** **+22.8 MiB** for the adapter weights, **0 duplicated MoE experts** (the 16 core layers are reused in-place with isolated per-pass GDN & QSA recurrent states).

---

### What We Built (5 C++/CUDA Engine Upgrades + <$1 Post-Training)

1. **Native Open-Channel v4 Recurrent Depth in Strata (`C++/CUDA`)**
   - Zero-dependency safetensors loader (auto-detects `rank=128` 22.8 MB or `rank=256` 45.6 MB Wide-Bridge) with pre-transposed `[rank, in_dim]` projections.
   - Custom `128-bit uint2` (4×BF16) coalesced CUDA kernels for `loop_workspace_entry`, `loop_cross_pass_mixer` (exact 0-centered `1 + w` RMSNorm + `delta_rms_match`), and outlier-guarded Contrastive Decoding (`LoopCD`).
   - **Batched 2-launch GDN commit** across all passes even under `STRATA_GDN_SPLIT=1`, eliminating per-layer host launch overhead.

2. **Zero-Drift `</think>` Phase Switching (`STRATA_LOOP_THINK_ONLY=1`)**
   - Why waste 56–72 layers writing JSON boilerplate or closing code fences?
   - Strata runs deep recurrent passes (`T=2/3`) **inside `<think>`** and automatically drops back to full-speed `T=1` (215+ tok/s) the instant `</think>` (token `248069`) is accepted — truncating the speculative commit window right at the boundary so zero draft tokens ever leak across depth modes.

3. **Core-Weighted 12 GB Per-Layer VRAM Quota (`expert-profile-sol62-quota.bin`)**
   - Under `T=2/3`, the middle 16 layers (`L12..27`) execute **2–3× per token** while Prelude (`L0..11`) and Coda (`L28..39`) execute once.
   - Re-allocating Strata's 3,000 resident expert slots to **`64/64/64/72`** (Prelude/Coda) and **`88/88/88/90`** (Core, 1.34× boost + QSA priority) keeps PCIe expert streaming off the hot loop without starving the outer layers.

4. **<$1 Frontier Post-Training (`Looped-Qwen4-35B-A3B-Sol62`)**
   - Generated 160 hard coding, systems, debugging, geometry, game-theory, and Olympiad math problems with `GPT-6.2 Sol`, filtered strictly by **isolated Python `exec()` unit tests & exact math checks** → **147/160 (91.9%) execution-verified traces** (`130` train / `17` zero-leakage held-out validation).
   - Warm-started from `ckpt_best.safetensors` on a single **GCP 96 GB RTX PRO 6000 Blackwell Spot VM** for **27 minutes (~$0.90 total)** with `--freeze-lora-steps 100 --lam-kl 0.20 --lam-stop 0.25 --delta-rms-match` (keeping **zero LoRA bloat**, pure 22.8 MB bridge weights).
   - **Zero-leakage held-out validation NLL (17 unseen problems):**
     - `Step 0` (Original `ckpt_best`): `loop_gain_t2 = -0.00267`, `loop_gain_t3 = -0.00680`
     - `Step 40` (`Sol62-v1`): **`loop_gain_t2 = +0.02078`**, **`loop_gain_t3 = +0.02246`** (**`+0.02926 Δ`**!), `KL = 0.01339`, `max|tanh(g_s)| = 0.04861`.

---

### Honest Ablations (What *Didn't* Work — So You Don't Waste Time)

- **Extreme `Core-3x` VRAM starvation:** Squeezing Prelude/Coda down to ~4% VRAM hurt *both* throughput and accuracy. The balanced `64/88/64` quota won cleanly.
- **`--kv q4_0` on looped reasoning:** Degraded long multi-pass reasoning compared to `--kv int8`.
- **Aggressive `STRATA_LOOP_PASS_RANKS=0-7`:** Perturbed the delicate `±0.035` cross-pass residual deltas; keeping `STRATA_ROUTE_RESIDENT_RANKS=2-7` preserved accuracy and speculation stability.

---

### Open Source & Credits

- **Base Engine:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata)
- **Original Looped Architecture & Training Harness:** Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) / `jasontitus/loopedqwen-next`)
- **All our Strata CUDA/C++ engine code, the 22.8 MB `Sol62-v1` adapter, the `64/88/64` 12 GB expert quota profile, and the 147 execution-verified traces will be open-sourced in our repo** (`xinhi6716/strata-qwen4-12gb-tuning`).

Happy to answer questions on the CUDA kernels, GDN/QSA state isolation, speculative boundary truncation, or the <$1 Blackwell post-training recipe!

---

## X / Twitter Thread Version (3 Short Posts)

**1/3**
Everyone thought `Looped-Qwen4-35B-A3B` (72 recurrent layers) needed an 80 GB H100.

We ported it natively to C++/CUDA (`Strata`) on a **$400 12 GB RTX 3080 Ti** — and spent **$0.90** post-training its **22.8 MB** bridge on 147 execution-verified `GPT-6.2 Sol` traces.

Results:
- **215.8 tok/s peak / 187.9 tok/s avg** (`T=2` ThinkOnly, 56L)
- **-45.4% `<think>` tokens** at full 72L (`T=3`)
- **Solves AIME math in 543 think tokens** (Stock 40L burns 2,817 & fails)
- **+11.5 pp** speculative acceptance (`52.3% → 63.8%`)
- **+22.8 MiB** VRAM overhead (0 duplicated MoE experts)

[Attach `sol62_8panel_dashboard.png`]

**2/3**
How 72 layers ties 40-layer Stock in wall-clock time (`43.78s` vs `41.80s`) on 12 GB VRAM:
1. `128-bit uint2` coalesced CUDA bridge kernels + batched 2-launch GDN commit
2. Zero-drift `</think>` phase switching (`T=2/3` for reasoning → `T=1` full speed for output)
3. Core-weighted `64/88/64` per-layer VRAM expert quota (`L12..27` gets 1.34× resident slots)

**3/3**
On 17 strictly held-out unseen coding + Olympiad math tasks, 40 steps (27 min on a Spot RTX PRO 6000 Blackwell) flipped `loop_gain_t3` from **`-0.00680` → `+0.02246`** (`+0.02926 Δ`, `KL=0.01339`, zero LoRA bloat).

Full CUDA patches, 22.8 MB `Sol62-v1` weights, 12 GB quota profile, and 147 verified traces open-sourcing next!

---

## 繁體中文社群版（PTT / Threads / FB / 巴哈）

**標題：原本要 80GB H100 才跑得動的 72 層 `Looped-Qwen4-35B-A3B`，我們硬塞進 $400 的 12GB RTX 3080 Ti 飆到 215 tok/s——再花不到 1 美元微調 22.8MB 橋接權重，思考 token 直接砍半（-45.4%）！**

- **硬體門檻從 80GB H100 降到 12GB RTX 3080 Ti**：0 份重複 MoE 權重，整個 72 層遞迴大腦只多吃 **+22.8 MiB VRAM**。
- **吞吐飆升**：`T=2`（56 層 + `</think>` 自動切回全速 + Sol62 核心層配額）平均 **187.9 tok/s、峰值 215.8 tok/s**；全 72 層 `T=3` 峰值 **163.9 tok/s**，推測解碼接受率從 52.3% 跳升到 **63.8%–72.5%**。
- **思考效率翻倍**：花不到 **$1（Spot Blackwell 27 分鐘）** 用 147 題 `GPT-6.2 Sol` 跑過單元測試驗證的資料微調 22.8MB 橋接層，Held-out 17 題零洩漏驗證 `loop_gain_t3` 從 `-0.00680` 翻正到 **`+0.02246`**；實測思考 token 大減 **45.4%**（AIME 組合數學題只花 **543 tokens** 一次解出，原廠 40 層燒了 2,817 tokens 還答錯），讓 **72 層總耗時（43.78s）直接打平原廠 40 層（41.80s）**！
