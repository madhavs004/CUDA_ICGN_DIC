#!/usr/bin/env python3
"""
analyze_csv.py
==============
Stand-alone analysis tool for multi_channel_results.csv.
Runs WITHOUT needing to re-execute the DIC binary.

Produces:
  - Displacement & strain statistics per frame
  - Convergence check (frame 0 = ref vs ref, should be near-zero)
  - Spatial uniformity plots for a chosen frame
  - Temporal drift plot (how u, v, exx evolve over frames)

Usage:
  cd /home/madhav/Desktop/cuda-dic/Internship
  python3 validation/analyze_csv.py [path_to_csv]  [frame_to_plot]
"""

import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
PLOT_DIR    = os.path.join(SCRIPT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

DEFAULT_CSV   = os.path.join(PROJECT_DIR, "multi_channel_results.csv")
DEFAULT_FRAME = None   # auto-detect first deformed frame


# Clamp threshold — values beyond this are diverged subsets
DIVERGE_U_LIMIT = 1e4   # px
DIVERGE_E_LIMIT = 1.0   # strain (>100% is clearly wrong)

def load_csv(path):
    print(f"[analyze] Reading {path} ...", end="", flush=True)
    df = pd.read_csv(path)
    n_total = len(df)
    # Drop diverged rows
    bad = (
        (df["U"].abs()   > DIVERGE_U_LIMIT) |
        (df["V"].abs()   > DIVERGE_U_LIMIT) |
        (df["EXX"].abs() > DIVERGE_E_LIMIT) |
        (df["EYY"].abs() > DIVERGE_E_LIMIT) |
        (df["EXY"].abs() > DIVERGE_E_LIMIT)
    )
    n_bad = bad.sum()
    df = df[~bad].copy()
    print(f" {n_total:,} rows ({n_bad} diverged dropped), "
          f"{df['Frame'].nunique()} frames, "
          f"{df['ROI_ID'].nunique()} ROI centers")
    if n_bad > 0:
        print(f"  ⚠️  {n_bad} diverged subsets removed before analysis!")
    return df


def check_zero_frame(df):
    """Frame 0 is ref vs ref — all outputs should be ≈ 0."""
    f0 = df[df["Frame"] == 0]
    if f0.empty:
        print("[analyze] Frame 0 not present in CSV — skipping zero-frame check.")
        return
    print("\n── Frame 0 (reference vs reference) — should all be ≈ 0 ──")
    for col in ["U", "V", "EXX", "EYY", "EXY"]:
        m  = f0[col].mean()
        s  = f0[col].std()
        ok = abs(m) < 1e-3 and s < 1e-3
        icon = "✅" if ok else "❌"
        print(f"  {icon} {col:4s}: mean={m:+.5f},  std={s:.5f}")


def per_frame_stats(df):
    """Aggregate statistics per frame."""
    print("\n── Per-Frame Statistics (first 10 frames) ──")
    cols = ["U", "V", "EXX", "EYY", "EXY"]
    stats = df.groupby("Frame")[cols].agg(["mean", "std"])
    stats.columns = [f"{c}_{s}" for c, s in stats.columns]
    print(stats.head(10).to_string())
    return stats


def plot_temporal(df, stats):
    """Plot mean displacement and strain vs frame number."""
    frames = stats.index.values

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Temporal Evolution of DIC Measurements", fontsize=13, fontweight="bold")

    pairs = [
        ("U_mean",   "U_std",   "u displacement (px)",   axes[0, 0]),
        ("V_mean",   "V_std",   "v displacement (px)",   axes[0, 1]),
        ("EXX_mean", "EXX_std", "ε_xx strain",           axes[1, 0]),
        ("EYY_mean", "EYY_std", "ε_yy strain",           axes[1, 1]),
        ("EXY_mean", "EXY_std", "ε_xy strain",           axes[1, 2]),
    ]
    for mean_col, std_col, ylabel, ax in pairs:
        m = stats[mean_col].values
        s = stats[std_col].values
        ax.plot(frames, m, lw=1.5, label="mean")
        ax.fill_between(frames, m - s, m + s, alpha=0.25, label="±1σ")
        ax.axhline(0, color="k", lw=0.8, ls="--")
        ax.set_xlabel("Frame"); ax.set_ylabel(ylabel)
        ax.set_title(ylabel); ax.legend(fontsize=8)
        ax.grid(True, alpha=0.4)

    # Number of ROIs per frame
    nroi = df.groupby("Frame")["ROI_ID"].count()
    axes[0, 2].plot(nroi.index, nroi.values, lw=1.5, color="green")
    axes[0, 2].set_xlabel("Frame"); axes[0, 2].set_ylabel("# Subsets")
    axes[0, 2].set_title("Active Subsets per Frame"); axes[0, 2].grid(True, alpha=0.4)

    plt.tight_layout()
    fname = os.path.join(PLOT_DIR, "temporal_evolution.png")
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"\n[plot] Temporal evolution → {fname}")


def plot_spatial_frame(df, frame_idx):
    """Plot spatial distribution of u, v, exx, eyy, exy for one frame."""
    f = df[df["Frame"] == frame_idx]
    if f.empty:
        print(f"[analyze] Frame {frame_idx} not in CSV.")
        return

    print(f"\n── Spatial maps for Frame {frame_idx} ({len(f)} subsets) ──")

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"Spatial DIC Fields — Frame {frame_idx}", fontsize=13, fontweight="bold")

    plots = [
        ("U",   "u displacement (px)",   "RdBu_r", axes[0, 0]),
        ("V",   "v displacement (px)",   "RdBu_r", axes[0, 1]),
        ("EXX", "ε_xx strain",           "seismic", axes[1, 0]),
        ("EYY", "ε_yy strain",           "seismic", axes[1, 1]),
        ("EXY", "ε_xy strain",           "seismic", axes[1, 2]),
    ]

    for col, title, cmap, ax in plots:
        v = f[col].values
        # Robust colour limits (2nd–98th percentile to suppress outliers)
        vlo, vhi = np.percentile(v, 2), np.percentile(v, 98)
        vlim = max(abs(vlo), abs(vhi), 1e-6)
        sc = ax.scatter(f["X"], f["Y"], c=v, cmap=cmap,
                        vmin=-vlim, vmax=vlim, s=6, marker="s")
        ax.set_title(f"{title}\nmean={v.mean():.4f}, std={v.std():.5f}")
        ax.set_aspect("equal"); ax.invert_yaxis()
        plt.colorbar(sc, ax=ax, shrink=0.8)

    # Histogram panel
    ax = axes[0, 2]
    ax.hist(f["U"].values, bins=40, color="steelblue", alpha=0.7, label="U")
    ax.hist(f["V"].values, bins=40, color="darkorange", alpha=0.7, label="V")
    ax.set_xlabel("px"); ax.set_ylabel("count")
    ax.set_title("Displacement Histogram"); ax.legend()
    ax.grid(True, alpha=0.4)

    plt.tight_layout()
    fname = os.path.join(PLOT_DIR, f"spatial_frame{frame_idx:04d}.png")
    plt.savefig(fname, dpi=120)
    plt.close()
    print(f"[plot] Spatial maps → {fname}")


def strain_compatibility_check(df, frame_idx):
    """
    Saint-Venant compatibility: ∂²exx/∂y² + ∂²eyy/∂x² = 2·∂²exy/(∂x∂y)
    Should be ≈ 0 for a continuous body.
    """
    f = df[df["Frame"] == frame_idx].copy()
    if f.empty:
        return

    # Infer grid step from most common X spacing
    xs = np.sort(f["X"].unique())
    step = int(np.median(np.diff(xs))) if len(xs) > 1 else 10

    try:
        exx_piv = f.pivot(index="Y", columns="X", values="EXX")
        eyy_piv = f.pivot(index="Y", columns="X", values="EYY")
        exy_piv = f.pivot(index="Y", columns="X", values="EXY")

        exx_g = exx_piv.values
        eyy_g = eyy_piv.values
        exy_g = exy_piv.values

        d2exx_dy2 = np.gradient(np.gradient(exx_g, step, axis=0), step, axis=0)
        d2eyy_dx2 = np.gradient(np.gradient(eyy_g, step, axis=1), step, axis=1)
        d2exy_dxdy = np.gradient(np.gradient(exy_g, step, axis=1), step, axis=0)

        compat = d2exx_dy2 + d2eyy_dx2 - 2 * d2exy_dxdy
        # Ignore border (gradient artifacts)
        interior_compat = compat[2:-2, 2:-2]

        print(f"\n── Strain Compatibility Check (Frame {frame_idx}) ──")
        print(f"  ∂²exx/∂y² + ∂²eyy/∂x² − 2·∂²exy/(∂x∂y)  [should ≈ 0]")
        print(f"  mean = {np.nanmean(interior_compat):.2e}")
        print(f"  std  = {np.nanstd(interior_compat):.2e}")
        print(f"  max  = {np.nanmax(np.abs(interior_compat)):.2e}")
    except Exception as e:
        print(f"  [skip] Compatibility check failed (non-uniform grid?): {e}")


def outlier_report(df, frame_idx):
    """Flag subsets with suspiciously large strains or displacements."""
    f = df[df["Frame"] == frame_idx]
    if f.empty:
        return
    print(f"\n── Outlier Report (Frame {frame_idx}) ──")
    bad_u   = f[f["U"].abs()   > 50]
    bad_exx = f[f["EXX"].abs() > 0.1]
    bad_eyy = f[f["EYY"].abs() > 0.1]
    print(f"  |u| > 50 px  : {len(bad_u)} subsets"  +
          (" ← likely diverged!" if len(bad_u) else ""))
    print(f"  |exx| > 0.1  : {len(bad_exx)} subsets" +
          (" ← check speckle quality" if len(bad_exx) else ""))
    print(f"  |eyy| > 0.1  : {len(bad_eyy)} subsets" +
          (" ← check speckle quality" if len(bad_eyy) else ""))


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    csv_path    = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV
    _frame_arg  = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_FRAME

    if not os.path.isfile(csv_path):
        print(f"[ERROR] CSV not found: {csv_path}")
        sys.exit(1)

    df    = load_csv(csv_path)
    stats = per_frame_stats(df)

    # Auto-detect first deformed frame (skip frame 0 = ref vs ref)
    all_frames = sorted(df["Frame"].unique())
    deformed_frames = [f for f in all_frames if f > 0]
    if _frame_arg is not None:
        frame_plot = _frame_arg
    elif deformed_frames:
        frame_plot = deformed_frames[0]
        print(f"\n[analyze] Auto-selected first deformed frame: {frame_plot}")
    else:
        frame_plot = all_frames[0]
        print(f"\n[analyze] Only frame 0 available, using it.")

    check_zero_frame(df)
    outlier_report(df, frame_plot)
    strain_compatibility_check(df, frame_plot)
    plot_temporal(df, stats)
    plot_spatial_frame(df, frame_plot)

    print(f"\n[analyze] All plots saved to {PLOT_DIR}")


if __name__ == "__main__":
    main()
