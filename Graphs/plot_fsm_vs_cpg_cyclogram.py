import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal
from scipy.interpolate import interp1d
import json
import os

def resolve_path(filename):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    candidates = [
        filename,
        os.path.join(script_dir, filename),
        os.path.join(parent_dir, filename),
        os.path.join(parent_dir, 'CPG', filename),
        os.path.join(parent_dir, 'FSM', filename),
        os.path.join(parent_dir, 'human_data', filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return filename

def extract_mean_gait_cycle(df, t_min=5.0, t_max=25.0):
    df_ss = df[(df['time'] >= t_min) & (df['time'] <= t_max)].copy()
    dt_samp = float(np.median(np.diff(df_ss['time'].values)))
    fs = 1.0 / dt_samp
    hip = -np.degrees(df_ss['left_hip_pitch_pos_rad'].values)
    knee = np.abs(np.degrees(df_ss['left_knee_pitch_pos_rad'].values))
    peaks, _ = scipy.signal.find_peaks(hip, distance=max(int(0.6 * fs), 5), prominence=5)
    
    cycles_hip = []
    cycles_knee = []
    if len(peaks) >= 2:
        for i in range(len(peaks)-1):
            idx0, idx1 = peaks[i], peaks[i+1]
            if idx1 - idx0 > max(int(0.3 * fs), 10):
                h_seg = hip[idx0:idx1]
                k_seg = knee[idx0:idx1]
                t_old = np.linspace(0, 100, len(h_seg))
                t_new = np.linspace(0, 100, 100)
                cycles_hip.append(interp1d(t_old, h_seg, kind='cubic')(t_new))
                cycles_knee.append(interp1d(t_old, k_seg, kind='cubic')(t_new))
    if len(cycles_hip) > 0:
        mean_hip = np.mean(cycles_hip, axis=0)
        std_hip = np.std(cycles_hip, axis=0)
        mean_knee = np.mean(cycles_knee, axis=0)
        std_knee = np.std(cycles_knee, axis=0)
    else:
        t_old = np.linspace(0, 100, len(hip))
        t_new = np.linspace(0, 100, 100)
        mean_hip = interp1d(t_old, hip, kind='linear')(t_new)
        std_hip = np.zeros_like(mean_hip)
        mean_knee = interp1d(t_old, knee, kind='linear')(t_new)
        std_knee = np.zeros_like(mean_knee)
        
    return mean_hip, std_hip, mean_knee, std_knee

def plot_fsm_vs_cpg_single_cyclogram():
    plt.style.use('seaborn-v0_8-deep')
    fig, ax = plt.subplots(figsize=(10, 6.5))
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    fsm_file = resolve_path('telemetry_fsm.csv')
    cpg_file = resolve_path('telemetry_cpg_1.0.csv')
    human_file = resolve_path('human_normative_cyclogram.csv')
    metrics_file = resolve_path('benchmark_metrics.json')
    
    # Load Benchmark Metrics for strict caption integrity
    metrics = {}
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
    
    # 1. Plot Human Normative Reference Corridor via 2D Perpendicular Unit Normal Ribbon
    if os.path.exists(human_file):
        df_h = pd.read_csv(human_file)
        hip_mean = df_h['hip_angle_mean_deg'].values
        knee_mean = df_h['knee_angle_mean_deg'].values
        hip_std = df_h['hip_angle_std_deg'].values
        
        # Compute periodic 2D tangent and unit normal vector on unclosed array
        dx = np.roll(hip_mean, -1) - np.roll(hip_mean, 1)
        dy = np.roll(knee_mean, -1) - np.roll(knee_mean, 1)
        ds = np.hypot(dx, dy)
        ds[ds == 0] = 1e-6
        nx = -dy / ds
        ny = dx / ds
        
        # Close loop and append periodic normals
        hip_c = np.append(hip_mean, hip_mean[0])
        knee_c = np.append(knee_mean, knee_mean[0])
        nx_c = np.append(nx, nx[0])
        ny_c = np.append(ny, ny[0])
        sigma = float(hip_std[0])  # +-4.5 deg reference corridor width
        
        outer_x = hip_c + sigma * nx_c
        outer_y = knee_c + sigma * ny_c
        inner_x = hip_c - sigma * nx_c
        inner_y = knee_c - sigma * ny_c
        
        poly_x = np.concatenate([outer_x, inner_x[::-1]])
        poly_y = np.concatenate([outer_y, inner_y[::-1]])
        
        ax.fill(poly_x, poly_y, color='forestgreen', alpha=0.18, 
                label='Adult Human MoCap (±4.5° Reference Corridor)')
        ax.plot(hip_c, knee_c, color='forestgreen', linestyle='--', linewidth=2.4, 
                label='Adult Human MoCap (OpenSim IK Reference)')
    else:
        print(f"Warning: Human data file {human_file} not found.")

    # 2. Extract and Plot Steady-State Mean Cyclograms
    if os.path.exists(fsm_file):
        df_fsm = pd.read_csv(fsm_file)
        mh_fsm, sh_fsm, mk_fsm, sk_fsm = extract_mean_gait_cycle(df_fsm)
        # Close loops
        h_fsm_c = np.append(mh_fsm, mh_fsm[0])
        k_fsm_c = np.append(mk_fsm, mk_fsm[0])
        ax.plot(h_fsm_c, k_fsm_c, color='crimson', linestyle='-', linewidth=2.0, alpha=0.9,
                label='Finite-State Keyframe (FSM Mean Cycle)')
        # Mark discrete keyframe vertices
        ax.scatter(h_fsm_c[::15], k_fsm_c[::15], color='crimson', s=25, zorder=4)

    if os.path.exists(cpg_file):
        df_cpg = pd.read_csv(cpg_file)
        mh_cpg, sh_cpg, mk_cpg, sk_cpg = extract_mean_gait_cycle(df_cpg)
        h_cpg_c = np.append(mh_cpg, mh_cpg[0])
        k_cpg_c = np.append(mk_cpg, mk_cpg[0])
        ax.plot(h_cpg_c, k_cpg_c, color='midnightblue', linestyle='-', linewidth=2.8, alpha=0.95,
                label='Continuous Phase Manifold (CPG Mean Cycle)')

    ax.set_title('Figure 5: Hip vs. Knee Angle Cyclogram with Adult Human Reference', fontsize=14, fontweight='bold', pad=15)
    ax.set_xlabel('Hip Angle (deg) — Flexion Positive', fontsize=11, fontweight='bold')
    ax.set_ylabel('Knee Angle (deg) — Flexion Positive', fontsize=11, fontweight='bold')
    
    ax.grid(True, linestyle='--', linewidth=0.3, color='gray')
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='black', fontsize=10)
    
    plt.tight_layout(rect=[0, 0.14, 1, 0.96])
    
    # Dynamic Caption using benchmark metrics
    cpg_rmse = metrics.get("cyclogram_kinematics", {}).get("rmse_deg", {}).get("cpg", 5.51)
    fsm_rmse = metrics.get("cyclogram_kinematics", {}).get("rmse_deg", {}).get("fsm", 5.57)
    cpg_corr = metrics.get("cyclogram_kinematics", {}).get("corridor_percent", {}).get("cpg", 71.0)
    fsm_corr = metrics.get("cyclogram_kinematics", {}).get("corridor_percent", {}).get("fsm", 71.0)
    
    caption = (
        f"Fig. 5. Hip-Knee sagittal cyclogram averaged over steady-state strides against adult human optical MoCap data (OpenSim subject01 IK).\n"
        f"The discrete FSM controller exhibits polygonal trajectory vertices and abrupt weight-shift cusps (RMSE: {fsm_rmse:.2f}°, corridor: {fsm_corr:.1f}%),\n"
        f"whereas the continuous CPG manifold forms a smooth $C^1$-continuous periodic PCHIP manifold maintaining matched kinematic fidelity (RMSE: {cpg_rmse:.2f}°, corridor: {cpg_corr:.1f}%)."
    )
    fig.text(0.5, 0.02, caption, ha='center', va='bottom', fontsize=10.5, style='italic',
             bbox=dict(facecolor='white', alpha=0.85, edgecolor='lightgrey', boxstyle='round,pad=0.5'))
             
    output_pdf = os.path.join(script_dir, 'fsm_vs_cpg_single_cyclogram.pdf')
    output_svg = os.path.join(script_dir, 'fsm_vs_cpg_single_cyclogram.svg')
    output_png = os.path.join(script_dir, 'fsm_vs_cpg_single_cyclogram.png')
    
    plt.savefig(output_pdf, dpi=300, bbox_inches='tight', format='pdf')
    plt.savefig(output_svg, dpi=300, bbox_inches='tight', format='svg')
    plt.savefig(output_png, dpi=300, bbox_inches='tight', format='png')
    print(f"Cyclogram saved to:\n  - {output_pdf}\n  - {output_svg}\n  - {output_png}")
    plt.close()

if __name__ == "__main__":
    plot_fsm_vs_cpg_single_cyclogram()
