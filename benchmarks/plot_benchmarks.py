#!/usr/bin/env python3
"""Generate README and benchmark summary plots from verified RTX 3070 measurements."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent.parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linewidth": 0.8,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "savefig.facecolor": "#FFFFFF",
})

C_GRAY = "#64748B"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_DARK = "#0F172A"
C_PURPLE = "#7C3AED"


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)


def plot_single_seq_and_kernel():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.5), dpi=220)
    fig.subplots_adjust(wspace=0.23, top=0.83, bottom=0.14, left=0.06, right=0.97)

    # Panel 1: Single-sequence latency vs context length (Qwen3-1.7B int4, RTX 3070 8 GB)
    ctxs = ["512", "2K", "6K", "12K", "24K"]
    x = np.arange(len(ctxs))
    llama = [4.03, 4.58, 6.02, 7.87, np.nan]
    fp16 = [3.60, 4.04, 5.28, 7.40, np.nan]
    int8 = [3.59, 3.84, 4.55, 5.52, np.nan]
    int4 = [np.nan, np.nan, 4.37, 5.11, 6.69]

    style_ax(ax1)
    ax1.plot(x[:4], llama[:4], marker="o", lw=2.3, ms=6.5, color=C_GRAY, linestyle="--", label="llama.cpp (Q4_0, F16 KV)", zorder=3)
    ax1.plot(x[:4], fp16[:4], marker="s", lw=2.2, ms=6.0, color=C_BLUE, label="triton-decode FP16 KV", zorder=4)
    ax1.plot(x[:4], int8[:4], marker="^", lw=2.4, ms=6.8, color=C_TEAL, label="triton-decode INT8 KV", zorder=5)
    ax1.plot(x[2:], int4[2:], marker="D", lw=2.6, ms=6.8, color=C_ORANGE, label="triton-decode INT4-g32 KV", zorder=6)

    ax1.annotate("7.87 ms", (3, 7.87), textcoords="offset points", xytext=(-4, 9), ha="center", fontsize=9.2, color=C_GRAY, fontweight="bold")
    ax1.annotate("5.52 ms", (3, 5.52), textcoords="offset points", xytext=(-24, 11), ha="center", fontsize=9.0, color=C_TEAL, fontweight="bold")
    ax1.annotate("5.11 ms\n(1.54x vs llama.cpp)", (3, 5.11), textcoords="offset points", xytext=(-2, -33), ha="center", fontsize=9.0, color=C_ORANGE, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=C_ORANGE, lw=0.9))
    ax1.annotate("6.69 ms (150 tok/s)\n3.85 GB VRAM", (4, 6.69), textcoords="offset points", xytext=(-24, 15), ha="center", fontsize=9.0, color=C_ORANGE, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=C_ORANGE, lw=0.9))
    ax1.annotate("3.59 ms", (0, 3.59), textcoords="offset points", xytext=(8, -15), ha="center", fontsize=8.8, color=C_TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(ctxs)
    ax1.set_xlim(-0.25, 4.32)
    ax1.set_xlabel("Context length (tokens)")
    ax1.set_ylabel("Decode latency (ms / token, lower is better)")
    ax1.set_ylim(2.4, 9.2)
    ax1.set_title("End-to-End Single-Seq Decode (Qwen3-1.7B int4)")
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    # Panel 2: Attention kernel microbenchmark (H=16, KV=8, D=128)
    k_ctxs = ["512", "2K", "6K", "8K", "16K"]
    kx = np.arange(len(k_ctxs))
    k_fp16 = [15.3, 39.8, 76.4, 103.2, 227.1]
    k_int8 = [15.7, 23.1, 49.5, 64.7, 121.1]
    k_int4 = [17.0, 20.6, 43.6, 48.9, 79.7]
    k_paged8 = [13.9, 24.9, 60.9, 79.0, 152.9]

    style_ax(ax2)
    ax2.plot(kx, k_fp16, marker="s", lw=2.3, ms=6.2, color=C_BLUE, label="Causal FP16 (80% HBM peak)")
    ax2.plot(kx, k_paged8, marker="v", lw=2.0, ms=6.2, color=C_PURPLE, linestyle="-.", label="Paged INT8 (block_size=16)")
    ax2.plot(kx, k_int8, marker="^", lw=2.3, ms=6.6, color=C_TEAL, label="INT8 Tensor-Core")
    ax2.plot(kx, k_int4, marker="D", lw=2.6, ms=6.6, color=C_ORANGE, label="INT4-g32 coalesced (3.2x smaller)")

    ax2.annotate("227.1 us", (4, 227.1), textcoords="offset points", xytext=(-10, 9), ha="center", fontsize=9.0, color=C_BLUE, fontweight="bold")
    ax2.annotate("152.9 us", (4, 152.9), textcoords="offset points", xytext=(-12, 9), ha="center", fontsize=8.8, color=C_PURPLE, fontweight="bold")
    ax2.annotate("121.1 us", (4, 121.1), textcoords="offset points", xytext=(0, -17), ha="center", fontsize=9.0, color=C_TEAL, fontweight="bold")
    ax2.annotate("79.7 us\n(2.85x vs FP16)", (4, 79.7), textcoords="offset points", xytext=(-20, -37), ha="center", fontsize=9.0, color=C_ORANGE, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#FFF7ED", ec=C_ORANGE, lw=0.9))
    ax2.annotate("13.9 us", (0, 13.9), textcoords="offset points", xytext=(16, -12), ha="left", fontsize=8.8, color=C_PURPLE, fontweight="bold")

    ax2.set_xticks(kx)
    ax2.set_xticklabels(k_ctxs)
    ax2.set_xlim(-0.22, 4.30)
    ax2.set_xlabel("Context length (tokens)")
    ax2.set_ylabel("Kernel latency (us, lower is better)")
    ax2.set_ylim(0, 260)
    ax2.set_title("Decode Attention Kernel Latency (H=16, KV=8, D=128)")
    ax2.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    fig.suptitle("triton-decode on RTX 3070 8 GB — Single-Sequence Latency & Kernel Scaling",
                 fontsize=13.5, fontweight="bold", color=C_DARK, y=0.95)
    fig.text(0.5, 0.02, "PyTorch 2.14.1 | Triton 3.8.0 | transformers 5.20.2 | torchao 0.18.0 | Whole-step CUDA Graph | Zero HF model code edits",
             ha="center", fontsize=8.8, color=C_GRAY)

    out = OUT_DIR / "single_seq_latency.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_throughput_and_speculative():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4), dpi=220, gridspec_kw={"width_ratios": [1.05, 1.0]})
    fig.subplots_adjust(wspace=0.38, top=0.82, bottom=0.14, left=0.065, right=0.975)

    # Panel 1: Batched Paged Decode Throughput & Peak VRAM
    batches = ["B=1", "B=4", "B=8", "B=16"]
    x = np.arange(len(batches))
    w = 0.37
    tps_fp16 = [249, 782, 1066, 1295]
    tps_int8 = [242, 804, 1201, 1511]
    vram_fp16 = [1.84, 2.19, 2.66, 3.63]
    vram_int8 = [1.79, 1.96, 2.20, 2.68]

    style_ax(ax1)
    b1 = ax1.bar(x - w / 2, tps_fp16, width=w, color=C_BLUE, alpha=0.88, label="Paged FP16 KV", zorder=3)
    b2 = ax1.bar(x + w / 2, tps_int8, width=w, color=C_TEAL, alpha=0.95, label="Paged INT8 KV", zorder=3)

    for idx, (rect, val, vram) in enumerate(zip(b1, tps_fp16, vram_fp16)):
        dx = -0.04 if idx == 0 else 0.0
        ax1.text(rect.get_x() + rect.get_width() / 2 + dx, val + 30, f"{val:,}\n({vram:.2f}G)",
                 ha="center", va="bottom", fontsize=8.2, color=C_BLUE)
    for idx, (rect, val, vram) in enumerate(zip(b2, tps_int8, vram_int8)):
        dx = 0.04 if idx == 0 else 0.0
        ax1.text(rect.get_x() + rect.get_width() / 2 + dx, val + 30, f"{val:,}\n({vram:.2f}G)",
                 ha="center", va="bottom", fontsize=8.3, color=C_TEAL, fontweight="bold")

    ax1.annotate("+16.7% faster\n-944 MB VRAM", xy=(3 + w / 2, 1511),
                 xytext=(1.85, 1690), ha="center", va="center", fontsize=8.8,
                 color=C_TEAL, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2, connectionstyle="arc3,rad=-0.12"),
                 bbox=dict(boxstyle="round,pad=0.30", fc="#F0FDFA", ec=C_TEAL, lw=0.9))

    ax1.set_xticks(x)
    ax1.set_xticklabels(batches)
    ax1.set_xlabel("Batch size (ctx ~1024, block_size=16)")
    ax1.set_ylabel("Aggregate throughput (tok/s, higher is better)")
    ax1.set_ylim(0, 1940)
    ax1.set_title("Batched Paged Decode (Throughput & Peak VRAM)")
    ax1.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    # Panel 2: Speculative Decoding & Continuous Batching
    labels = [
        "Speculative Decode\nCode Edit / RAG\n(N-gram, K=6)",
        "Speculative Decode\nOpen-Ended QA\n(N-gram, K=6)",
        "Continuous Batching\n24 Mixed Requests\n(max_B=8, chunk=256)",
    ]
    y = np.arange(len(labels))
    base_tps = [169.4, 224.0, 159.1]
    opt_tps = [378.9, 246.0, 233.7]
    speedups = ["2.24x\n(160/160 exact)", "1.10x", "1.47x\n(incl. prefill)"]

    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", linestyle="--", alpha=0.85, zorder=0)
    ax2.set_axisbelow(True)

    h = 0.34
    ax2.barh(y + h / 2, base_tps, height=h, color="#94A3B8", label="Baseline single-seq Decoder", zorder=3)
    ax2.barh(y - h / 2, opt_tps, height=h, color=C_ORANGE, label="triton-decode Speculative / Continuous", zorder=3)

    for yi, bv, ov, sp in zip(y, base_tps, opt_tps, speedups):
        ax2.text(bv + 8, yi + h / 2, f"{bv:.1f} tok/s", va="center", ha="left", fontsize=8.6, color=C_GRAY)
        lbl = f"{ov:.1f} tok/s  ({sp})" if "\n" not in sp else f"{ov:.1f} tok/s — {sp}"
        ax2.text(ov + 8, yi - h / 2, lbl, va="center", ha="left", fontsize=8.8, color=C_ORANGE, fontweight="bold")

    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9.1)
    ax2.invert_yaxis()
    ax2.set_xlabel("Throughput (tok/s, higher is better)")
    ax2.set_xlim(0, 560)
    ax2.set_title("Speculative Decoding & Continuous Batching")
    ax2.legend(loc="lower right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.5)

    fig.suptitle("triton-decode on RTX 3070 8 GB — Batched Paged, Speculative & Continuous Serving",
                 fontsize=13.5, fontweight="bold", color=C_DARK, y=0.95)
    fig.text(0.5, 0.02, "Qwen3-1.7B int4 + INT8 KV | 911 unit & end-to-end tests passing | Also verified on TinyLlama-1.1B (1,134 tok/s at B=8)",
             ha="center", fontsize=8.8, color=C_GRAY)

    out = OUT_DIR / "throughput_and_speculative.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    plot_single_seq_and_kernel()
    plot_throughput_and_speculative()
