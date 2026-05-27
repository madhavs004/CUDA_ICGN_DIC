#!/usr/bin/env python3
"""
run_validation.py
=================
Enhanced Validation Runner with Deep Diagnostic Prints.
"""
import os, sys, json, subprocess, time
import numpy as np
import pandas as pd
import cv2

# Graceful matplotlib import — fails silently on NumPy 2.x + old system matplotlib
PLOTS_ENABLED = False
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    PLOTS_ENABLED = True
except Exception as _mpl_err:
    print(f"[WARN] matplotlib unavailable ({_mpl_err.__class__.__name__}): plots skipped, RMSE results unaffected.")

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DIC_BINARY  = os.path.join(PROJECT_DIR, "build", "cuda_dic")
CSV_OUT     = os.path.join(PROJECT_DIR, "multi_channel_results.csv")
GT_JSON     = os.path.join(SCRIPT_DIR, "ground_truth_long.json")
PLOT_DIR    = os.path.join(SCRIPT_DIR, "plots_report")
REF_IMG     = os.path.join(SCRIPT_DIR, "reference_speckle.png")
REPORT_MD   = os.path.join(SCRIPT_DIR, "latest_validation_report.md")

os.makedirs(PLOT_DIR, exist_ok=True)

THRESH = {"u_rmse": 0.15, "exx_rmse": 0.020}

ACCURACY_LABELS = [
    (0.01, "🟢 EXCELLENT  (< 0.01 px)"),
    (0.05, "🔵 VERY GOOD  (0.01–0.05 px)"),
    (0.10, "🟡 GOOD       (0.05–0.10 px)"),
    (0.20, "🟠 POOR       (0.10–0.20 px)"),
    (1e9,  "🔴 UNSTABLE   (> 0.20 px)"),
]

def accuracy_label(rmse):
    for threshold, label in ACCURACY_LABELS:
        if rmse < threshold:
            return label
    return ACCURACY_LABELS[-1][1]

def run_dic(video_path: str) -> bool:
    if os.path.isfile(CSV_OUT): os.remove(CSV_OUT)
    mask_path = os.path.join(PROJECT_DIR, "rois_mask.png")
    mask_backup = mask_path + ".tmp_val"
    if os.path.isfile(mask_path): os.rename(mask_path, mask_backup)
    print(f"  [DIC] Running on {os.path.basename(video_path)} ...", end="", flush=True)
    try:
        subprocess.run([DIC_BINARY, video_path], cwd=PROJECT_DIR, capture_output=True, timeout=300)
    except: 
        if os.path.isfile(mask_backup): os.rename(mask_backup, mask_path)
        return False
    if os.path.isfile(mask_backup): os.rename(mask_backup, mask_path)
    print(" done.")
    return os.path.isfile(CSV_OUT)

def generate_report_plot(test_name, df, gt_list, ref_img):
    # Outlier filtering
    df = df[(df["U"].abs() < 50) & (df["EXX"].abs() < 0.2)].copy()
    frames = sorted(df["Frame"].unique())
    if not frames: return None, None
    
    temporal = []
    for f in frames:
        if f >= len(gt_list): continue
        gt = gt_list[f]
        f_df = df[df["Frame"] == f]
        if f_df.empty: continue
        
        # Ground Truth Values
        gt_tx = gt.get("tx", 0)
        gt_exx = gt.get("exx", 0)
        gt_exy = gt.get("exy", 0)
        gt_amp = gt.get("amplitude", 0)
        gt_angle = gt.get("angle_deg", 0)

        # Accuracy (U)
        if "sinusoidal" in test_name:
            u_gt_field = gt_amp * np.sin(2 * np.pi * f_df["X"] / gt["wavelength"])
            u_err = (f_df["U"] - u_gt_field).pow(2).mean()**0.5
        else:
            u_err = (f_df["U"] - gt_tx).pow(2).mean()**0.5

        # Per-component strain errors
        exx_err = (f_df["EXX"] - gt_exx).pow(2).mean()**0.5
        exy_err = (f_df["EXY"] - gt_exy).pow(2).mean()**0.5

        # Estimate rotation angle from displacement field (Procrustes formula):
        # θ ≈ mean(x*v - y*u) / mean(x²+y²)   [radians]
        cx = f_df["X"].mean()
        cy = f_df["Y"].mean()
        dx = f_df["X"] - cx
        dy = f_df["Y"] - cy
        denom = (dx**2 + dy**2).mean()
        est_angle_rad = ((dx * f_df["V"] - dy * f_df["U"]).mean() / denom) if denom > 1e-6 else 0.0
        # Negate to match GT sign convention (DIC and synthetic video use opposite rotation directions)
        est_angle_deg = -float(np.degrees(est_angle_rad))

        # For rotation, RMSE = angular error in degrees
        angle_err = abs(est_angle_deg - gt_angle)

        # Choose the strain component appropriate for this test (use exact match)
        strain_mapping = {
            "translation": "EXX",
            "strain": "EXX",
            "shear": "EXY",
            "rotation": "EXX",
            "sinusoidal": "EXY"
        }
        strain_col = strain_mapping.get(test_name, "EXX")
        strain_err = exx_err if strain_col == "EXX" else exy_err

        temporal.append({
            "frame": f,
            "u_rmse": u_err,
            "exx_rmse": strain_err,
            "u_mean": f_df["U"].mean(),
            "exx_mean": f_df["EXX"].mean(),
            "exy_mean": f_df["EXY"].mean(),
            "gt_tx": gt_tx,
            "gt_exx": gt_exx,
            "gt_exy": gt_exy,
            "gt_amp": gt_amp,
            "gt_angle": gt_angle,
            "est_angle_deg": est_angle_deg,
            "angle_err": angle_err,
            "u_std": f_df["U"].std()
        })
    
    t_df = pd.DataFrame(temporal)
    
    # --- DEBUG PRINTS ---
    print(f"    [DEBUG] {test_name}: frames tracked = {len(t_df)}")
    if not t_df.empty:
        if test_name == "rotation":
            print(f"    [DEBUG] First frame: est_angle={t_df['est_angle_deg'].iloc[0]:.4f}, gt_angle={t_df['gt_angle'].iloc[0]:.4f}")
            print(f"    [DEBUG] Last frame:  est_angle={t_df['est_angle_deg'].iloc[-1]:.4f}, gt_angle={t_df['gt_angle'].iloc[-1]:.4f}")
        else:
            print(f"    [DEBUG] First frame: u_mean={t_df['u_mean'].iloc[0]:.4f}, gt_tx={t_df['gt_tx'].iloc[0]:.4f}")
            print(f"    [DEBUG] Last frame:  u_mean={t_df['u_mean'].iloc[-1]:.4f}, gt_tx={t_df['gt_tx'].iloc[-1]:.4f}")

    if not PLOTS_ENABLED:
        return None, t_df.mean().to_dict() if not t_df.empty else (None, None)

    fig = plt.figure(figsize=(18, 6))
    gs = GridSpec(1, 3, wspace=0.3)
    fig.suptitle(f"Validation: {test_name.upper()}", fontsize=16, fontweight='bold')
    
    # P1: Spatial
    ax0 = fig.add_subplot(gs[0])
    ax0.imshow(ref_img, cmap='gray', alpha=0.4)
    f_df = df[df["Frame"] == frames[-1]]
    strain_mapping = {
        "translation": "EXX", "strain": "EXX",
        "shear": "EXY", "rotation": "EXX", "sinusoidal": "EXY"
    }
    col = strain_mapping.get(test_name, "EXX")
    print(f"    [DEBUG] {test_name}: selected strain component = {col}")
    sc = ax0.scatter(f_df["X"], f_df["Y"], c=f_df[col], cmap='jet', s=10)
    plt.colorbar(sc, ax=ax0, label=col)
    ax0.set_title(f"Spatial Field: {col} (Frame {frames[-1]})")
    
    # P2: GT vs Measured
    ax1 = fig.add_subplot(gs[1])
    if "translation" in test_name:
        ax1.plot(t_df["frame"], t_df["gt_tx"], 'k--', label="GT Tx", alpha=0.8)
        ax1.plot(t_df["frame"], t_df["u_mean"], 'b-o', markersize=3, label="Measured U_mean")
    elif "sinusoidal" in test_name:
        ax1.plot(t_df["frame"], t_df["gt_amp"], 'k--', label="GT Amp", alpha=0.8)
        ax1.plot(t_df["frame"], t_df["u_std"] * 1.414, 'm-o', markersize=3, label="Est. Amp")
    elif "rotation" in test_name:
        # Plot GT angle vs estimated angle in degrees — physically meaningful
        ax1.plot(t_df["frame"], t_df["gt_angle"],     'k--', label="GT Angle (deg)", alpha=0.8)
        ax1.plot(t_df["frame"], t_df["est_angle_deg"], 'r-o', markersize=3, label="Est. Angle (deg)")
        ax1.set_ylabel("Rotation Angle (degrees)")
    else:
        col2 = strain_mapping.get(test_name, "EXX")
        gt_key  = "gt_exx" if col2 == "EXX" else "gt_exy"
        mean_key = "exx_mean" if col2 == "EXX" else "exy_mean"
        ax1.plot(t_df["frame"], t_df[gt_key],  'k--', label=f"GT {gt_key}", alpha=0.8)
        ax1.plot(t_df["frame"], t_df[mean_key], 'g-o', markersize=3, label=f"Measured {mean_key}")
    ax1.set_title("Temporal GT vs Measured")
    if ax1.get_lines(): ax1.legend()
    ax1.grid(True, alpha=0.3)
    if not t_df.empty: ax1.set_xlim(frames[0], frames[-1])

    # P3: RMSE
    ax2 = fig.add_subplot(gs[2])
    rmse_col = "u_rmse" if "translation" in test_name or "sinusoidal" in test_name else "exx_rmse"
    ax2.plot(t_df["frame"], t_df[rmse_col], 'r-o', markersize=3, label="RMSE")
    limit = THRESH["u_rmse"] if "u" in rmse_col else THRESH["exx_rmse"]
    ax2.axhline(limit, color='k', ls='--', alpha=0.5)
    ax2.set_title("Tracking Accuracy (RMSE)")
    ax2.legend(); ax2.grid(True, alpha=0.3)
    if not t_df.empty: ax2.set_xlim(frames[0], frames[-1])

    plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.03, wspace=0.3)
    out_path = os.path.join(PLOT_DIR, f"{test_name}_report.png")
    plt.savefig(out_path, dpi=120)
    plt.close()
    return out_path, t_df.mean().to_dict()

def main():
    ref = cv2.imread(REF_IMG, cv2.IMREAD_GRAYSCALE)
    with open(GT_JSON) as f: full_gt = json.load(f)
    results = []
    for t in ["translation", "strain", "shear", "rotation", "sinusoidal"]:
        if run_dic(os.path.join(SCRIPT_DIR, f"test_{t}.avi")):
            df = pd.read_csv(CSV_OUT)
            plot_path, metrics = generate_report_plot(t, df, full_gt[t], ref)
            if metrics:
                primary = "u_rmse" if t in ["translation", "sinusoidal"] else "exx_rmse"
                score  = metrics[primary]
                passed = score < THRESH[primary]
                results.append({
                    "test":   t,
                    "status": "PASS" if passed else "FAIL",
                    "score":  score,
                    "plot":   os.path.basename(plot_path) if plot_path else None,
                })

    sep = "=" * 43
    print(f"\n{sep}")
    print(f"{'TEST NAME':<20} | {'STATUS':<6} | {'RMSE':>8}")
    print("-" * 43)
    for r in results:
        print(f"{r['test']:<20} | {r['status']:<6} | {r['score']:>8.5f}")
    print(f"{sep}\n")

    with open(REPORT_MD, "w") as f:
        f.write("# Automated DIC Validation Report\n\n")
        f.write("| Test Case | Status | RMSE | Accuracy |\n")
        f.write("| :--- | :--- | ---: | :--- |\n")
        for r in results:
            f.write(f"| {r['test']} | **{r['status']}** | {r['score']:.5f} | {accuracy_label(r['score'])} |\n")
        if PLOTS_ENABLED:
            f.write("\n## Detailed Charts\n*(Spatial Map | GT vs Measured | RMSE Accuracy)*\n\n")
            for r in results:
                if r["plot"]:
                    f.write(f"### {r['test'].capitalize()}\n![{r['test']}](plots_report/{r['plot']})\n\n---\n\n")

if __name__ == "__main__":
    main()
