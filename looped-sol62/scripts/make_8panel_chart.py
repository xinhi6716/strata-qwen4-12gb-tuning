import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

BG = "#070B10"
CARD = "#0F1621"
GRID = "#1D2A3A"
TEXT = "#F0F6FC"
MUTED = "#8B949E"
GREEN = "#00E676"
CYAN = "#00D2FF"
AMBER = "#FFB300"
CORAL = "#FF5252"
PURPLE = "#B388FF"
PINK = "#FF6EC7"

fig, axes = plt.subplots(2, 4, figsize=(22, 11.2), dpi=200)
fig.patch.set_facecolor(BG)

def style_ax(ax, title, xlabel, ylabel):
    ax.set_facecolor(CARD)
    ax.set_title(title, color=TEXT, fontsize=10.8, fontweight="bold", pad=9, loc="left")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=8.5, labelpad=4)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=8.5, labelpad=4)
    ax.grid(True, color=GRID, linestyle=":", linewidth=0.9)
    ax.tick_params(colors=MUTED, labelsize=8.3)
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(1.0)

# --- 1. Held-Out Zero-Leakage NLL Loop Gain ---
ax = axes[0, 0]
style_ax(ax, "1. Held-Out NLL Loop Gain (17 Unseen Tasks)", "Blackwell FP8 SFT Step (27 min Spot < $1)", "Gain vs Stock T=1 (nats)")
steps = [0, 10, 20, 30, 40]
g2 = [-0.00267, 0.00637, 0.01569, 0.02067, 0.02078]
g3 = [-0.00680, 0.00686, 0.01532, 0.01878, 0.02246]
ax.axhline(0, color=MUTED, ls="--", lw=0.9, alpha=0.6)
ax.fill_between(steps, 0, g3, where=[v >= 0 for v in g3], interpolate=True, color=GREEN, alpha=0.12)
ax.plot(steps, g3, color=GREEN, lw=2.6, marker="o", ms=6.5, label="T=3 (72L)")
ax.plot(steps, g2, color=CYAN, lw=2.2, marker="s", ms=5.5, label="T=2 (56L)")
ax.annotate("+0.0225\n(+0.0293 Δ)", (40, 0.02246), xytext=(22, 0.0215), color=GREEN, fontsize=8.3, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
ax.annotate("-0.0068\n(Orig)", (0, -0.0068), xytext=(4, -0.0115), color=CORAL, fontsize=8.0,
            arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))
ax.set_xticks(steps); ax.set_ylim(-0.013, 0.029)
ax.legend(loc="lower right", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0)

# --- 2. Anti-Memorization KL & Recurrence Gate Opening ---
ax = axes[0, 1]
style_ax(ax, "2. Zero-LoRA Gate Opening & KL Lock", "SFT Step (0 LoRAs, d=1 Bitwise Identical)", "max |tanh(g_s)|")
s_k = [1, 10, 20, 30, 40]
gs_max = [0.03559, 0.04004, 0.04496, 0.04769, 0.04861]
kl_val = [0.01304, 0.01191, 0.01477, 0.01826, 0.01339]
ax_r = ax.twinx()
l1 = ax.plot(s_k, gs_max, color=PURPLE, lw=2.6, marker="o", ms=6.5, label="max |tanh(g_s)| (Gate Open)")
l2 = ax_r.plot(s_k, kl_val, color=CYAN, lw=2.2, ls="--", marker="^", ms=6.0, label="KL vs Stock T=1")
ax.annotate("0.0486 (+37%)", (40, 0.04861), xytext=(22, 0.0492), color=PURPLE, fontsize=8.3, fontweight="bold")
ax_r.annotate("KL=0.013 (Locked)", (40, 0.01339), xytext=(17, 0.008), color=CYAN, fontsize=8.2, fontweight="bold",
              arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0))
ax.set_xticks(s_k); ax.set_ylim(0.032, 0.053); ax_r.set_ylim(0.005, 0.026)
ax_r.tick_params(colors=CYAN, labelsize=8.0); ax_r.set_ylabel("KL Divergence", color=CYAN, fontsize=8.2)
for sp in ax_r.spines.values(): sp.set_color(GRID)
ls = l1 + l2
ax.legend(ls, [l.get_label() for l in ls], loc="upper left", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.8)

# --- 3. 12 GB RTX 3080 Ti Decode Throughput Trajectory ---
ax = axes[0, 2]
style_ax(ax, "3. 12 GB RTX 3080 Ti Speed Evolution", "Engine Milestone", "Decode Throughput (tok/s)")
m_lbl = ["Base\nT=1", "Naive\nT=3", "uint2\nT=3", "Sol62\nT=3", "Sol62\nT=2"]
mx = np.arange(len(m_lbl))
avg_s = [66.3, 114.6, 140.5, 142.3, 187.9]
pk_s  = [66.3, 115.7, 152.2, 163.9, 215.8]
ax.fill_between(mx, avg_s, pk_s, color=CYAN, alpha=0.14)
ax.plot(mx, pk_s, color=CYAN, lw=2.0, ls="--", marker="^", ms=6, label="Peak tok/s")
ax.plot(mx, avg_s, color=GREEN, lw=2.8, marker="o", ms=7, label="Avg tok/s")
for xi, (a, p) in enumerate(zip(avg_s, pk_s)):
    ax.annotate(f"{a:.0f}", (xi, a), textcoords="offset points", xytext=(0, -14), ha="center", color=GREEN, fontsize=8.5, fontweight="bold")
    if p - a > 8:
        ax.annotate(f"↑{p:.0f}", (xi, p), textcoords="offset points", xytext=(0, 6), ha="center", color=CYAN, fontsize=8.0)
ax.set_xticks(mx); ax.set_xticklabels(m_lbl, color=TEXT, fontsize=8.0); ax.set_ylim(40, 248)
ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0)

# --- 4. MTP Speculative Acceptance Rate ---
ax = axes[0, 3]
style_ax(ax, "4. MTP Speculative Acceptance Jump", "Configuration (Lossless RANKS=2-7)", "Draft Acceptance (%)")
a_lbl = ["Stock\nT=1", "Orig\nT=3", "Sol62\nT=2 Q", "Sol62-v1\nT=3", "Sol62-v1\nT=2"]
ax_x = np.arange(len(a_lbl))
acc_avg = [52.3, 59.3, 63.1, 63.8, 63.9]
acc_pk  = [55.8, 65.1, 72.5, 67.2, 66.9]
ax.plot(ax_x, acc_pk, color=PINK, lw=2.0, ls="--", marker="^", ms=6, label="Peak Task Acc %")
ax.plot(ax_x, acc_avg, color=AMBER, lw=2.8, marker="o", ms=7, label="4-Task Avg Acc %")
for xi, (av, pk) in enumerate(zip(acc_avg, acc_pk)):
    ax.annotate(f"{av:.1f}%", (xi, av), textcoords="offset points", xytext=(0, -14), ha="center", color=AMBER, fontsize=8.3, fontweight="bold")
    ax.annotate(f"{pk:.1f}%", (xi, pk), textcoords="offset points", xytext=(0, 6), ha="center", color=PINK, fontsize=7.8)
ax.set_xticks(ax_x); ax.set_xticklabels(a_lbl, color=TEXT, fontsize=8.0); ax.set_ylim(45, 79)
ax.legend(loc="lower right", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=8.0)

# --- 5. <think> Token Compression on 4 Hard Tasks ---
ax = axes[1, 0]
style_ax(ax, "5. Total <think> Token Compression", "Model Variant (4 Hard Tasks)", "Total <think> Tokens")
t_lbl = ["Stock\nT=1", "Orig\nT=3", "Sol62\nT=2 Q", "Sol62-v1\nT=2", "Sol62-v1\nT=3"]
tx = np.arange(len(t_lbl))
th_v = [9042, 7328, 7157, 6576, 4933]
ax.fill_between(tx, 4000, th_v, color=AMBER, alpha=0.10)
ax.plot(tx, th_v, color=AMBER, lw=2.8, marker="D", ms=7)
for xi, v in enumerate(th_v):
    pct = 100.0 * (v - 9042) / 9042
    lbl = f"{v:,}" if xi == 0 else f"{v:,}\n({pct:+.0f}%)"
    ax.annotate(lbl, (xi, v), textcoords="offset points", xytext=(0, 8 if xi < 4 else -22), ha="center",
                color=GREEN if xi == 4 else AMBER, fontsize=8.2, fontweight="bold")
ax.set_xticks(tx); ax.set_xticklabels(t_lbl, color=TEXT, fontsize=8.0); ax.set_ylim(3800, 10500)

# --- 6. AIME Olympiad Math (132) Think-to-Solve Efficiency ---
ax = axes[1, 1]
style_ax(ax, "6. AIME Combinatorics (132) Efficiency", "Variant (FAIL -> 5.2x Leaner PASS)", "<think> Tokens to Solve")
am_lbl = ["Stock T=1\n(FAIL)", "Orig T=3\n(PASS)", "Sol62 T=2\n(PASS)", "Sol62-v1 T=2\n(PASS)", "Sol62-v1 T=3\n(PASS)"]
amx = np.arange(len(am_lbl))
am_v = [2817, 1158, 663, 607, 543]
ax.plot(amx, am_v, color=CYAN, lw=2.8, marker="o", ms=7.5)
ax.scatter([0], [2817], color=CORAL, s=85, zorder=6)
ax.scatter(amx[1:], am_v[1:], color=GREEN, s=75, zorder=6)
for xi, v in enumerate(am_v):
    ax.annotate(f"{v:,}", (xi, v), textcoords="offset points", xytext=(0, 8 if xi != 0 else -16),
                ha="center", color=CORAL if xi == 0 else GREEN, fontsize=8.5, fontweight="bold")
ax.annotate("5.2x fewer tokens\n163.9 tok/s PASS!", (4, 543), xytext=(1.8, 1650), color=GREEN, fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#0D261A", edgecolor=GREEN, lw=1.0),
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.2))
ax.set_xticks(amx); ax.set_xticklabels(am_lbl, color=TEXT, fontsize=7.6); ax.set_ylim(200, 3200)

# --- 7. End-to-End Wall-Clock Time-to-Answer (4 Hard Tasks) ---
ax = axes[1, 2]
style_ax(ax, "7. Wall-Clock Time-to-Answer (4 Tasks)", "Configuration (12 GB 3080 Ti)", "Total Decode Time (sec)")
w_lbl = ["Orig\nT=3", "Sol62\nT=2 S7", "Sol62-v1\nT=2 S5", "Sol62-v1\nT=3 S5", "Sol62\nT=2 S5", "Stock\nT=1"]
wx = np.arange(len(w_lbl))
w_sec = [57.26, 51.76, 43.94, 43.78, 43.03, 41.80]
ax.axhline(41.80, color=MUTED, ls="--", lw=1.0, alpha=0.7)
ax.plot(wx, w_sec, color=PURPLE, lw=2.8, marker="s", ms=7)
for xi, v in enumerate(w_sec):
    ax.annotate(f"{v:.1f}s", (xi, v), textcoords="offset points", xytext=(0, 8 if xi < 4 else -15),
                ha="center", color=GREEN if xi in (3, 4) else TEXT, fontsize=8.3, fontweight="bold")
ax.annotate("72L T=3 matches\n40L Stock time!", (3, 43.78), xytext=(1.5, 48.0), color=GREEN, fontsize=8.2, fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1))
ax.set_xticks(wx); ax.set_xticklabels(w_lbl, color=TEXT, fontsize=7.8); ax.set_ylim(36, 63)

# --- 8. Sol 6.2 Per-Layer 12 GB VRAM Quota (L0..L39) ---
ax = axes[1, 3]
style_ax(ax, "8. Sol 6.2 Per-Layer 12 GB VRAM Quota", "Physical Layer Index (L0..L39, 3000 Slots)", "Resident Experts / 256")
ls_idx = np.arange(40)
quota_sol = [90 if (12 <= l < 28 and l % 4 == 3) else (88 if 12 <= l < 28 else (72 if l % 4 == 3 else 64)) for l in ls_idx]
flat_75 = [75] * 40
starve_3x = [170 if (12 <= l < 28) else 11 for l in ls_idx]
ax.axvspan(12, 27, color=GREEN, alpha=0.08, label="Looped Core (L12..27)")
ax.plot(ls_idx, starve_3x, color=CORAL, lw=1.6, ls=":", alpha=0.75, label="Naive Core-3x (Starved -> FAIL)")
ax.plot(ls_idx, flat_75, color=MUTED, lw=1.4, ls="--", alpha=0.7, label="Flat 75/layer")
ax.plot(ls_idx, quota_sol, color=GREEN, lw=2.6, label="Sol 6.2 Quota (64/72 + 88/90)")
ax.set_xlim(0, 39); ax.set_ylim(0, 195)
ax.legend(loc="upper right", facecolor=BG, edgecolor=GRID, labelcolor=TEXT, fontsize=7.4)

fig.suptitle("We Put 80 GB H100 Looped-Qwen4-35B-A3B on a $400 12 GB RTX 3080 Ti — Then Post-Trained It With GPT-6.2 Sol for <$1",
             color=TEXT, fontsize=15.5, fontweight="bold", y=0.975)
fig.text(0.5, 0.012,
         "Strata C++/CUDA Engine (128-bit uint2 BF16 Bridges + 2-Launch GDN Commit + Zero-Drift </think> Phase Switch + Sol 6.2 Quota) | 22.8 MB Zero-LoRA Sidecar | GitHub: xinhi6716/strata-qwen4-12gb-tuning",
         ha="center", color=MUTED, fontsize=9.5)

plt.tight_layout(rect=[0.008, 0.032, 0.992, 0.942])
out1 = "D:/Strata/oss-repo/sol62_8panel_dashboard.png"
out2 = "C:/Users/gppup/.gemini/antigravity/brain/64032ea1-eea6-4edb-b5d3-9103ffbc55ca/sol62_8panel_dashboard.png"
fig.savefig(out1, facecolor=BG, dpi=200)
fig.savefig(out2, facecolor=BG, dpi=200)
print("Saved 8-panel dashboard:", out1)
