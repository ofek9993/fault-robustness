"""CPU-only README figures: the banked fault-model mapping and the single-flip
spreading effect of the Hadamard rotation. Synthetic weight matrices only -- no
GPU, no model downloads.

Usage: python plot_fault_model.py   (writes results/plots/fault_model.png and
                                     results/plots/single_flip_spread.png)
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import config
from faults import FaultySRAM
from hadamard import had_rot, rotate2
from quantizers import gauss_decode, gauss_encode, int8_decode, int8_encode

BER, FLICKER = 1e-2, 2e-3  # the harsher grid condition, for visibility
BYTES_PER_ROW = 256        # reshape width used to draw the 48 KB memory as an image


def fig_fault_model(path):
    ch = FaultySRAM(BER, FLICKER, config.N_BANKS, config.BANK_BYTES, config.BITS,
                    config.SEED, device="cpu")
    fig = plt.figure(figsize=(12, 10), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[0.6, 1.6, 1.9])

    # --- (a) tile -> bank round-robin mapping -------------------------------
    ax = fig.add_subplot(gs[0, :])
    n_show = 40
    banks = torch.arange(n_show) % config.N_BANKS
    ax.imshow(banks[None, :], aspect="auto", cmap="tab10", vmin=0, vmax=9,
              extent=(0, n_show, 0, 1), interpolation="nearest")
    for t in range(n_show):
        ax.text(t + 0.5, 0.5, str(int(banks[t])), ha="center", va="center",
                fontsize=8, color="white", fontweight="bold")
    for t in range(0, n_show + 1, config.N_BANKS):
        ax.axvline(t, color="black", lw=1.4)
    ax.set_yticks([])
    ax.set_xlabel("tile index along the weight byte stream  (1 tile = 6 KB, number = bank it lands in)")
    ax.set_title("(a) round-robin mapping: the whole model streams through 8 banks; "
                 "the pattern repeats every 8 tiles = 48 KB")

    # --- (b) the 48 KB of physical memory with its persistent defects -------
    ax = fig.add_subplot(gs[1, :])
    bits = ((ch.masks[:, :, None] >> torch.arange(8)) & 1).sum(-1)  # faulty bits/byte
    rows_per_bank = config.BANK_BYTES // BYTES_PER_ROW
    img = bits.reshape(config.N_BANKS * rows_per_bank, BYTES_PER_ROW)
    im = ax.imshow(img, aspect="auto", cmap="inferno", interpolation="nearest",
                   vmin=0, vmax=2)
    for b in range(1, config.N_BANKS):
        ax.axhline(b * rows_per_bank - 0.5, color="white", lw=0.8)
    ax.set_yticks([b * rows_per_bank + rows_per_bank // 2 for b in range(config.N_BANKS)],
                  [f"bank {b}" for b in range(config.N_BANKS)])
    ax.set_xlabel(f"byte offset within row  (each bank drawn as {rows_per_bank} rows x {BYTES_PER_ROW} bytes)")
    ax.set_title(f"(b) persistent defect masks, one pixel per byte -- {ch.stats()}")
    fig.colorbar(im, ax=ax, fraction=0.025, label="faulty bits in byte")

    # --- (c) transient 'flicker' burst rate per tile visit ------------------
    ax = fig.add_subplot(gs[2, 0])
    g = torch.Generator().manual_seed(config.SEED + 999_999)
    draws = (torch.randn(150, generator=g) * FLICKER).clamp(min=0)
    ax.bar(range(len(draws)), draws, width=1.0, color="#4C72B0")
    ax.axhline(BER, color="#C44E52", ls="--", lw=1.2, label=f"persistent BER = {BER:g}")
    ax.set_xlabel("tile visit")
    ax.set_ylabel("transient bit-flip probability")
    ax.set_title("(c) flicker: p = max(0, N(0, σ²)), σ = BER/5\n"
                 "half the visits draw zero; the rest a half-normal burst")
    ax.legend()

    # --- (d) resulting damage on one stored weight matrix -------------------
    ax = fig.add_subplot(gs[2, 1])
    torch.manual_seed(0)
    W = torch.randn(512, 512)
    q, scale = gauss_encode(W)
    q_clean = q.clone()
    FaultySRAM(BER, FLICKER, config.N_BANKS, config.BANK_BYTES, config.BITS,
               config.SEED, device="cpu").corrupt_(q)
    err = (gauss_decode(q, scale) - gauss_decode(q_clean, scale)).abs()
    im = ax.imshow(torch.log10(err + 1e-12), cmap="inferno", vmin=-5, vmax=0.5,
                   interpolation="nearest")
    period_rows = config.N_BANKS * config.BANK_BYTES // 512  # 48 KB / (512 B per row)
    for r in range(period_rows, 512, period_rows):
        ax.axhline(r - 0.5, color="cyan", ls=":", lw=0.9)
    ax.text(6, period_rows - 8, "48 KB period", color="cyan", fontsize=9)
    ax.set_xlabel("weight column")
    ax.set_ylabel("weight row")
    ax.set_title("(d) |damage| on a 512x512 stored matrix (log10)\n"
                 "the same defect pattern recurs every 96 rows")
    fig.colorbar(im, ax=ax, fraction=0.04, label="log10 |Δ weight|")

    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] {path}")


def fig_single_flip(path):
    """One MSB flip in one stored code: raw int8 storage vs Hadamard-rotated
    storage. Error maps isolate the flip (corrupted decode minus clean decode),
    excluding quantization error."""
    torch.manual_seed(0)
    n = 256
    W = torch.randn(n, n)
    flat_idx = (n // 2) * n + n // 2  # flip the exact same stored position in both

    # raw int8 path
    q, s = int8_encode(W)
    q_flip = q.clone()
    q_flip.view(torch.uint8).reshape(-1)[flat_idx] ^= 0x80
    err_raw = (int8_decode(q_flip, s) - int8_decode(q, s)).abs()

    # rotated path: same W, same flipped stored position
    rL, rR = had_rot(n, "cpu"), had_rot(n, "cpu")
    Wr = rotate2(W, rL, rR)
    q, s = gauss_encode(Wr)
    q_flip = q.clone()
    q_flip.reshape(-1)[flat_idx] ^= 0x80
    d_rot = gauss_decode(q_flip, s) - gauss_decode(q, s)
    err_rot = rotate2(d_rot, rL, rR, back=True).abs()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), constrained_layout=True)
    for ax, err, title in [
        (axes[0], err_raw,
         f"raw int8 storage: the flip hits ONE weight\npeak |Δw| = {err_raw.max():.3g}"),
        (axes[1], err_rot,
         f"Hadamard-rotated storage: the same flip spreads over all {n*n:,} weights\n"
         f"peak |Δw| = {err_rot.max():.3g}  (= δ/√(m·n))"),
    ]:
        im = ax.imshow(torch.log10(err + 1e-12), cmap="inferno", vmin=-6, vmax=1,
                       interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    fig.colorbar(im, ax=axes, fraction=0.03, label="log10 |Δ weight|")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] {path}")


if __name__ == "__main__":
    os.makedirs(config.PLOTS_DIR, exist_ok=True)
    fig_fault_model(os.path.join(config.PLOTS_DIR, "fault_model.png"))
    fig_single_flip(os.path.join(config.PLOTS_DIR, "single_flip_spread.png"))
