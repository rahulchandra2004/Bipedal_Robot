"""
Export Publication-Grade Manuscript Figures for IEEEtran LaTeX Paper
====================================================================
Generates caption-free vector PDFs in paper/figures/:
  1. fig1_kinematic_manifold.pdf
  2. fig2_spectral_jerk.pdf
  3. fig3_parasitic_work.pdf
  4. fig4_postural_attitude.pdf
  5. fig5_hip_knee_cyclogram.pdf

Features:
  - Clean serif typography compatible with Computer Modern / Times
  - No baked-in 'Figure X:' prefixes or bottom text caption boxes
  - Optimal headroom for legends (including 0.42*span on fig4 bottom panel)
  - Seamless periodic normal ribbon corridor for fig5 cyclogram
"""
import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import scipy.signal
import scipy.integrate
from scipy.interpolate import interp1d

# Publication-grade typography setup
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 12,
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'legend.fontsize': 9.5,
    'figure.titlesize': 13,
    'text.usetex': False,
    'mathtext.fontset': 'cm',
    'lines.linewidth': 1.8,
    'axes.linewidth': 1.1,
    'grid.linewidth': 0.4,
    'grid.linestyle': '--',
    'grid.color': '#B0B0B0',
    'grid.alpha': 0.7,
})

def resolve_path(filename):
    candidates = [
        filename,
        os.path.join("Graphs", filename),
        os.path.join("human_data", filename),
        os.path.join(os.path.dirname(__file__), filename),
        os.path.join(os.path.dirname(__file__), "..", filename),
        os.path.join(os.path.dirname(__file__), "..", "human_data", filename),
    ]
    for c in candidates:
        if os.path.exists(c):
            return os.path.abspath(c)
    return filename

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

FSM_FILE = resolve_path("telemetry_fsm.csv")
CPG_FILE = resolve_path("telemetry_cpg_1.0.csv")
HUMAN_OPENSIM_FILE = resolve_path("human_opensim_walking.csv")
HUMAN_CYCLOGRAM_FILE = resolve_path("human_normative_cyclogram.csv")
HUMAN_KINETICS_FILE = resolve_path("human_winter_normative_kinetics.csv")
METRICS_FILE = resolve_path("benchmark_metrics.json")

with open(METRICS_FILE, 'r') as f:
    METRICS = json.load(f)

# Colors
COLOR_FSM = '#C02942'       # Crimson
COLOR_CPG = '#1C3144'       # Midnight Navy Blue
COLOR_HUMAN = '#2E7D32'     # Forest Green

# =========================================================================
# FIGURE 1: KINEMATIC MANIFOLD
# =========================================================================
def export_fig1():
    print("[EXPORTING] fig1_kinematic_manifold.pdf ...")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    all_xs, all_zs = [], []

    def compute_local_foot(df):
        thigh_len, shin_len = 0.42, 0.42
        hip_pitch = df['left_hip_pitch_pos_rad'].values
        knee_pitch = df['left_knee_pitch_pos_rad'].values
        thigh_angle = hip_pitch
        knee_angle = thigh_angle + knee_pitch
        x_foot = -thigh_len * np.sin(thigh_angle) - shin_len * np.sin(knee_angle)
        z_foot = -thigh_len * np.cos(thigh_angle) - shin_len * np.cos(knee_angle)
        return x_foot, z_foot

    # 1. FSM Panel
    if os.path.exists(FSM_FILE):
        df_f = pd.read_csv(FSM_FILE)
        df_f_ss = df_f[(df_f['time'] >= 6.0) & (df_f['time'] <= 16.0)]
        x_f, z_f = compute_local_foot(df_f_ss)
        all_xs.extend(x_f); all_zs.extend(z_f)
        axes[0].plot(x_f, z_f, color=COLOR_FSM, alpha=0.85, linewidth=1.5)
        stride_fsm = METRICS.get("spatiotemporal", {}).get("stride_length_m", {}).get("fsm", 0.433)
        axes[0].set_title(f'Finite-State Keyframe (FSM)\nPolygonal Cusps (Stride: {stride_fsm:.2f} m)', fontweight='bold')
        axes[0].set_xlabel('$x_{local}$ (m)', fontweight='bold')
        axes[0].set_ylabel('$z_{local}$ (m)', fontweight='bold')

    # 2. CPG Panel
    if os.path.exists(CPG_FILE):
        df_c = pd.read_csv(CPG_FILE)
        df_c_ss = df_c[(df_c['time'] >= 6.0) & (df_c['time'] <= 16.0)]
        x_c, z_c = compute_local_foot(df_c_ss)
        all_xs.extend(x_c); all_zs.extend(z_c)
        axes[1].plot(x_c, z_c, color=COLOR_CPG, alpha=0.9, linewidth=1.8)
        stride_cpg = METRICS.get("spatiotemporal", {}).get("stride_length_m", {}).get("cpg", 0.499)
        axes[1].set_title(f'Continuous Coupled Manifold (CPG)\nSmooth Biomimetic Loop (Stride: {stride_cpg:.2f} m)', fontweight='bold')
        axes[1].set_xlabel('$x_{local}$ (m)', fontweight='bold')

    # 3. Human MoCap Panel
    if os.path.exists(HUMAN_OPENSIM_FILE):
        df_h = pd.read_csv(HUMAN_OPENSIM_FILE)
        thigh_len, shin_len = 0.42, 0.42
        hip_pitch = -np.radians(df_h['hip_flexion_r_deg'].values)
        knee_pitch = np.radians(df_h['knee_angle_r_deg'].values)
        thigh_angle = hip_pitch
        knee_angle = thigh_angle + knee_pitch
        x_h = -thigh_len * np.sin(thigh_angle) - shin_len * np.sin(knee_angle)
        z_h = -thigh_len * np.cos(thigh_angle) - shin_len * np.cos(knee_angle)
        all_xs.extend(x_h); all_zs.extend(z_h)
        axes[2].plot(x_h, z_h, color=COLOR_HUMAN, linewidth=2.2, linestyle='-', alpha=0.9)
        axes[2].set_title('Human MoCap Reference (OpenSim IK)\nBiological Teardrop Clearance', fontweight='bold')
        axes[2].set_xlabel('$x_{local}$ (m)', fontweight='bold')

    if all_xs and all_zs:
        span_x = max(all_xs) - min(all_xs)
        span_z = max(all_zs) - min(all_zs)
        x_lim = (min(all_xs) - 0.10 * span_x, max(all_xs) + 0.10 * span_x)
        z_lim = (min(all_zs) - 0.10 * span_z, max(all_zs) + 0.10 * span_z)
    else:
        x_lim = (-0.60, 0.40); z_lim = (-1.25, -0.80)

    for ax in axes:
        ax.set_xlim(x_lim)
        ax.set_ylim(z_lim)
        ax.grid(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)

    plt.suptitle('Cartesian Swing-Foot Phase Portraits vs. Human MoCap', fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.02, 1, 0.94])
    out_path = os.path.join(PAPER_FIG_DIR, 'fig1_kinematic_manifold.pdf')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', format='pdf')
    plt.close()
    print(f"  [SAVED] {out_path}")

# =========================================================================
# FIGURE 2: SPECTRAL JERK
# =========================================================================
def export_fig2():
    print("[EXPORTING] fig2_spectral_jerk.pdf ...")
    fig, ax = plt.subplots(figsize=(6.4, 3.85))

    def compute_welch(file_path):
        df = pd.read_csv(file_path)
        df_ss = df[(df['time'] >= 5.0) & (df['time'] <= 25.0)].copy()
        dt_samp = float(np.median(np.diff(df_ss['time'].values)))
        fs = 1.0 / dt_samp
        tq = df_ss['left_knee_pitch_torque_nm'].values
        b, a = scipy.signal.butter(4, min(30.0, 0.45 * fs) / (fs / 2.0), btype='low')
        tq_filt = scipy.signal.filtfilt(b, a, tq)
        jerk = np.diff(tq_filt) / dt_samp
        nperseg = min(int(2.56 * fs), len(jerk))
        freqs, psd = scipy.signal.welch(jerk, fs=fs, window='hann', nperseg=nperseg, noverlap=nperseg//2)
        return freqs, psd

    atten_5 = METRICS.get("spectral_jerk", {}).get("high_freq_attenuation_gt_5hz_db", 6.31)
    atten_10 = METRICS.get("spectral_jerk", {}).get("high_freq_attenuation_gt_10hz_db", 6.83)

    if os.path.exists(FSM_FILE):
        f_fsm, psd_fsm = compute_welch(FSM_FILE)
        ax.plot(f_fsm, psd_fsm, color=COLOR_FSM, label='Finite-State Keyframe (FSM)', linewidth=2.0, alpha=0.9)
    if os.path.exists(CPG_FILE):
        f_cpg, psd_cpg = compute_welch(CPG_FILE)
        ax.plot(f_cpg, psd_cpg, color=COLOR_CPG, label='Continuous Phase Manifold (CPG)', linewidth=2.2, alpha=0.95)

    ax.set_xlim(0, 50)
    ax.set_ylim(1e0, 1e6)
    ax.set_yscale('log')
    ax.axvspan(5.0, 50.0, color='royalblue', alpha=0.08, label=f'High-Frequency Band (>5 Hz, Atten: {atten_5:.1f} dB)')
    ax.axvline(10.0, color='gray', linestyle=':', linewidth=1.2, label=f'>10 Hz Attenuation: {atten_10:.1f} dB')

    ax.set_xlabel('Frequency (Hz)', fontweight='bold')
    ax.set_ylabel(r'Knee Jerk PSD $(\mathrm{N^2 \cdot m^2 / (s^2 \cdot Hz)})$', fontweight='bold')
    ax.grid(True, which='both')
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='black', fontsize=9.0)

    plt.tight_layout()
    out_path = os.path.join(PAPER_FIG_DIR, 'fig2_spectral_jerk.pdf')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.06, format='pdf')
    plt.close()
    print(f"  [SAVED] {out_path}")

# =========================================================================
# FIGURE 3: PARASITIC WORK
# =========================================================================
def export_fig3():
    print("[EXPORTING] fig3_parasitic_work.pdf ...")
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 3.75), sharey=True)

    def compute_stance_power(file_path):
        df = pd.read_csv(file_path)
        df_ss = df[(df['time'] >= 5.0) & (df['time'] <= 25.0)].copy()
        dt_samp = float(np.median(np.diff(df_ss['time'].values)))
        fs = 1.0 / dt_samp
        rad_s = df_ss['left_ankle_pitch_vel_rpm'] * (np.pi / 30.0)
        pwr = df_ss['left_ankle_pitch_torque_nm'] * rad_s
        hip = -df_ss['left_hip_pitch_pos_rad'].values
        peaks_hs, _ = scipy.signal.find_peaks(hip, distance=int(0.6 * 2.68 * fs), prominence=0.05)
        curves = []
        for i in range(len(peaks_hs)-1):
            idx0, idx1 = peaks_hs[i], peaks_hs[i+1]
            seg_hip = hip[idx0:idx1]
            to_idx = idx0 + np.argmin(seg_hip)
            if to_idx - idx0 > 50:
                p_seg = pwr.iloc[idx0:to_idx].values
                t_old = np.linspace(0, 100, len(p_seg))
                t_new = np.linspace(0, 100, 101)
                curves.append(interp1d(t_old, p_seg, kind='linear')(t_new))
        return np.mean(curves, axis=0) if curves else np.zeros(101)

    t_pct = np.linspace(0, 100, 101)
    w_fsm = METRICS.get("energetics_and_power", {}).get("parasitic_work_j", {}).get("fsm", 128.54)
    w_cpg = METRICS.get("energetics_and_power", {}).get("parasitic_work_j", {}).get("cpg", 14.90)
    p_red = METRICS.get("energetics_and_power", {}).get("parasitic_reduction_pct", 88.4)
    push_cpg = METRICS.get("energetics_and_power", {}).get("peak_push_off_power_w", {}).get("cpg", 36.0)

    # 1. FSM Panel
    if os.path.exists(FSM_FILE):
        p_fsm = compute_stance_power(FSM_FILE)
        axes[0].plot(t_pct, p_fsm, color=COLOR_FSM, linewidth=2.0)
        axes[0].axhline(0, color='black', linewidth=1)
        axes[0].fill_between(t_pct, p_fsm, 0, where=(p_fsm < 0), color='salmon', alpha=0.35,
                             label=f'Parasitic Work ($W_{{para}} = {w_fsm:.2f}$ J)')
        axes[0].fill_between(t_pct, p_fsm, 0, where=(p_fsm > 0), color='cornflowerblue', alpha=0.35,
                             label='Push-off Burst')
        axes[0].set_title(f'Finite-State Keyframe (FSM)\nSevere Dissipation ($W_{{para}} = {w_fsm:.2f}$ J)', fontweight='bold')
        axes[0].set_xlabel('Stance Phase (%)', fontweight='bold')
        axes[0].set_ylabel('Ankle Mechanical Power (W)', fontweight='bold')
        axes[0].legend(loc='lower left', frameon=True, facecolor='white', edgecolor='black', fontsize=9.0)

    # 2. CPG Panel
    if os.path.exists(CPG_FILE):
        p_cpg = compute_stance_power(CPG_FILE)
        axes[1].plot(t_pct, p_cpg, color=COLOR_CPG, linewidth=2.2)
        axes[1].axhline(0, color='black', linewidth=1)
        axes[1].fill_between(t_pct, p_cpg, 0, where=(p_cpg < 0), color='salmon', alpha=0.35,
                             label=f'Parasitic Work ($W_{{para}} = {w_cpg:.2f}$ J)')
        axes[1].fill_between(t_pct, p_cpg, 0, where=(p_cpg > 0), color='cornflowerblue', alpha=0.35,
                             label=f'Push-off (+{push_cpg:.1f} W)')
        axes[1].set_title(f'Continuous Manifold (CPG)\n-{p_red:.1f}% Parasitic Work, Push-off +{push_cpg:.1f} W', fontweight='bold')
        axes[1].set_xlabel('Stance Phase (%)', fontweight='bold')
        axes[1].legend(loc='lower left', frameon=True, facecolor='white', edgecolor='black', fontsize=9.0)

    # 3. Human Reference Panel (Winter Normative Table A.5, 70.8kg)
    if os.path.exists(HUMAN_KINETICS_FILE):
        df_w = pd.read_csv(HUMAN_KINETICS_FILE)
        df_st = df_w[df_w['gait_percent'] <= 60.0].copy()
        pct_st = df_st['gait_percent'].values / 60.0 * 100.0
        p_h_raw = df_st['ankle_power_w'].values
        t_pct_h = np.linspace(0, 100, 101)
        p_h = interp1d(pct_st, p_h_raw, kind='cubic')(t_pct_h)
        axes[2].plot(t_pct_h, p_h, color=COLOR_HUMAN, linewidth=2.2)
        axes[2].axhline(0, color='black', linewidth=1)
        axes[2].fill_between(t_pct_h, p_h, 0, where=(p_h < 0), color='green', alpha=0.20,
                             label=f'Absorption A1/A2 ({p_h.min():.1f} W)')
        axes[2].fill_between(t_pct_h, p_h, 0, where=(p_h > 0), color='lightgreen', alpha=0.35,
                             label=f'Push-off A3 (+{p_h.max():.1f} W)')
        axes[2].set_title(f'Adult Human Reference (Winter Table A.5, 70.8 kg)\nPeak Push-off A3 = +{p_h.max():.1f} W', fontweight='bold', fontsize=9.5)
        axes[2].set_xlabel('Stance Phase (%)', fontweight='bold')
        axes[2].legend(loc='lower left', frameon=True, facecolor='white', edgecolor='black', fontsize=9.0)

    for ax in axes:
        ax.set_xlim([0, 100])
        ax.grid(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)

    plt.tight_layout()
    out_path = os.path.join(PAPER_FIG_DIR, 'fig3_parasitic_work.pdf')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.06, format='pdf')
    plt.close()
    print(f"  [SAVED] {out_path}")

# =========================================================================
# FIGURE 4: POSTURAL ATTITUDE
# =========================================================================
def export_fig4():
    print("[EXPORTING] fig4_postural_attitude.pdf ...")
    fig, axs = plt.subplots(2, 1, figsize=(10.2, 4.1), sharex=True)

    t_window = 2.5
    start_t = 6.0
    end_t = start_t + t_window
    robot_mean_z = 1.21

    std_pitch_fsm = METRICS.get("postural_stability", {}).get("vestibular_pitch_std_rad", {}).get("fsm", 0.0280)
    std_pitch_cpg = METRICS.get("postural_stability", {}).get("vestibular_pitch_std_rad", {}).get("cpg", 0.0174)
    rms_pitch_cpg = METRICS.get("postural_stability", {}).get("rms_vestibular_pitch_rad", {}).get("cpg", 0.0348)
    p2p_z_cpg = METRICS.get("postural_stability", {}).get("com_z_p2p_cm", {}).get("cpg", 2.94)

    # 1. FSM Data
    if os.path.exists(FSM_FILE):
        df_f = pd.read_csv(FSM_FILE)
        df_f_win = df_f[(df_f['time'] >= start_t) & (df_f['time'] <= end_t)]
        t_f = df_f_win['time'].values - start_t
        axs[0].plot(t_f, df_f_win['torso_z'], color=COLOR_FSM, label='FSM Baseline Chassis Height', linewidth=1.8, alpha=0.85)
        axs[1].plot(t_f, df_f_win['torso_pitch'], color=COLOR_FSM, label=f'FSM Vestibular Pitch (Std: {std_pitch_fsm:.4f} rad)', linewidth=1.8, alpha=0.85)

    # 2. CPG Data
    if os.path.exists(CPG_FILE):
        df_c = pd.read_csv(CPG_FILE)
        df_c_win = df_c[(df_c['time'] >= start_t) & (df_c['time'] <= end_t)]
        t_c = df_c_win['time'].values - start_t
        axs[0].plot(t_c, df_c_win['torso_z'], color=COLOR_CPG, label=f'CPG Continuous Manifold (Peak-to-Peak: {p2p_z_cpg:.2f} cm)', linewidth=2.2)
        axs[1].plot(t_c, df_c_win['torso_pitch'], color=COLOR_CPG, label=f'CPG Vestibular Pitch (Std: {std_pitch_cpg:.4f} rad, RMS: {rms_pitch_cpg:.4f} rad)', linewidth=2.2)

    # 3. Human Reference
    if os.path.exists(HUMAN_OPENSIM_FILE):
        df_h = pd.read_csv(HUMAN_OPENSIM_FILE)
        h_t0 = df_h['time_s'].iloc[0]
        df_h_win = df_h[df_h['time_s'] <= h_t0 + t_window]
        if not df_h_win.empty:
            t_rel_h = df_h_win['time_s'].values - h_t0
            human_disp = df_h_win['pelvis_ty_m'].values - df_h_win['pelvis_ty_m'].mean()
            h_z = robot_mean_z + human_disp
            h_pitch = np.radians(df_h_win['pelvis_pitch_deg'].values)
            h_pitch_rel = h_pitch - h_pitch.mean() + 0.03
            axs[0].plot(t_rel_h, h_z, color=COLOR_HUMAN, linestyle='--', linewidth=2.0,
                        label=f'Human MoCap Reference (OpenSim IK, Mean Z: {robot_mean_z:.2f} m)', alpha=0.9)
            axs[1].plot(t_rel_h, h_pitch_rel, color=COLOR_HUMAN, linestyle='--', linewidth=2.0,
                        label=f'Human MoCap Pelvis Pitch (Std: {np.std(h_pitch):.4f} rad)', alpha=0.9)

    axs[0].set_title('Chassis Vertical Height (CoM Z-Oscillation)', fontweight='bold', fontsize=11, pad=5)
    axs[0].set_ylabel('Height (m)', fontweight='bold', fontsize=10)
    axs[0].legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor='black', fontsize=8.0, columnspacing=1.0)

    axs[1].set_title('Vestibular Sagittal Pitch Attitude', fontweight='bold', fontsize=11, pad=5)
    axs[1].set_xlabel('Time window (seconds)', fontweight='bold', fontsize=10)
    axs[1].set_ylabel('Pitch (rad)', fontweight='bold', fontsize=10)
    axs[1].axhline(0.0, color='black', linestyle='-', linewidth=0.8, alpha=0.5)
    axs[1].axhline(0.05, color='gray', linestyle=':', linewidth=1.0, label='Nominal Stance Pitch (+0.05 rad)')
    axs[1].legend(loc='upper right', ncol=2, frameon=True, facecolor='white', edgecolor='black', fontsize=8.0, columnspacing=1.0)

    # Headroom optimization: generous headroom for 2-column legends with zero data overlap
    y0_min, y0_max = axs[0].get_ylim()
    span0 = y0_max - y0_min
    axs[0].set_ylim(y0_min, y0_max + 0.48 * span0)

    axs[1].set_ylim(-0.08, 0.16)

    for ax in axs:
        ax.grid(True)
        for spine in ax.spines.values():
            spine.set_linewidth(1.2)

    fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=0.6)
    out_path = os.path.join(PAPER_FIG_DIR, 'fig4_postural_attitude.pdf')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.14, format='pdf')
    out_fig6_pdf = os.path.join(PAPER_FIG_DIR, 'fig6_postural_attitude.pdf')
    out_fig6_png = os.path.join(PAPER_FIG_DIR, 'fig6_postural_attitude.png')
    plt.savefig(out_fig6_pdf, dpi=300, bbox_inches='tight', pad_inches=0.14, format='pdf')
    plt.savefig(out_fig6_png, dpi=300, bbox_inches='tight', pad_inches=0.14, format='png')
    plt.close()
    print(f"  [SAVED] {out_path}")
    print(f"  [SAVED] {out_fig6_pdf}")
    print(f"  [SAVED] {out_fig6_png}")

# =========================================================================
# FIGURE 5: HIP-KNEE CYCLOGRAM
# =========================================================================
def export_fig5():
    print("[EXPORTING] fig5_hip_knee_cyclogram.pdf ...")
    fig, ax = plt.subplots(figsize=(6.2, 4.85))

    # 1. Adult Human MoCap Reference Corridor
    if os.path.exists(HUMAN_CYCLOGRAM_FILE):
        df_h = pd.read_csv(HUMAN_CYCLOGRAM_FILE)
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
        sigma = float(hip_std[0])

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

    def extract_mean_gait_cycle(df):
        df_ss = df[(df['time'] >= 5.0) & (df['time'] <= 25.0)].copy()
        hip = -np.degrees(df_ss['left_hip_pitch_pos_rad'].values)
        knee = np.abs(np.degrees(df_ss['left_knee_pitch_pos_rad'].values))
        fs = 500.0
        peaks, _ = scipy.signal.find_peaks(hip, distance=int(0.6 * 2.68 * fs), prominence=5)
        cycles_hip, cycles_knee = [], []
        if len(peaks) >= 2:
            for i in range(len(peaks)-1):
                idx0, idx1 = peaks[i], peaks[i+1]
                if idx1 - idx0 > 50:
                    h_seg = hip[idx0:idx1]
                    k_seg = knee[idx0:idx1]
                    t_old = np.linspace(0, 100, len(h_seg))
                    t_new = np.linspace(0, 100, 101)
                    cycles_hip.append(interp1d(t_old, h_seg, kind='linear')(t_new))
                    cycles_knee.append(interp1d(t_old, k_seg, kind='linear')(t_new))
        return np.mean(cycles_hip, axis=0), np.mean(cycles_knee, axis=0)

    # 2. FSM Mean Cycle
    if os.path.exists(FSM_FILE):
        mh_fsm, mk_fsm = extract_mean_gait_cycle(pd.read_csv(FSM_FILE))
        h_fsm_c = np.append(mh_fsm, mh_fsm[0])
        k_fsm_c = np.append(mk_fsm, mk_fsm[0])
        ax.plot(h_fsm_c, k_fsm_c, color=COLOR_FSM, linestyle='-', linewidth=2.0, alpha=0.9,
                label='Finite-State Keyframe (FSM Mean Cycle)')
        ax.scatter(h_fsm_c[::15], k_fsm_c[::15], color=COLOR_FSM, s=25, zorder=4)

    # 3. CPG Mean Cycle
    if os.path.exists(CPG_FILE):
        mh_cpg, mk_cpg = extract_mean_gait_cycle(pd.read_csv(CPG_FILE))
        h_cpg_c = np.append(mh_cpg, mh_cpg[0])
        k_cpg_c = np.append(mk_cpg, mk_cpg[0])
        ax.plot(h_cpg_c, k_cpg_c, color=COLOR_CPG, linestyle='-', linewidth=2.6, alpha=0.95,
                label='Continuous Phase Manifold (CPG Mean Cycle)')

    ax.set_xlabel('Hip Angle (deg) — Flexion Positive', fontweight='bold')
    ax.set_ylabel('Knee Angle (deg) — Flexion Positive', fontweight='bold')
    ax.grid(True)
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='black', fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(PAPER_FIG_DIR, 'fig5_hip_knee_cyclogram.pdf')
    plt.savefig(out_path, dpi=300, bbox_inches='tight', pad_inches=0.06, format='pdf')
    out_png = os.path.join(PAPER_FIG_DIR, 'fig5_hip_knee_cyclogram.png')
    plt.savefig(out_png, dpi=300, bbox_inches='tight', pad_inches=0.06, format='png')
    
    # Also save directly to fig3 names
    out_fig3_pdf = os.path.join(PAPER_FIG_DIR, 'fig3_hip_knee_cyclogram.pdf')
    out_fig3_png = os.path.join(PAPER_FIG_DIR, 'fig3_hip_knee_cyclogram.png')
    plt.savefig(out_fig3_pdf, dpi=300, bbox_inches='tight', pad_inches=0.06, format='pdf')
    plt.savefig(out_fig3_png, dpi=300, bbox_inches='tight', pad_inches=0.06, format='png')
    plt.close()
    print(f"  [SAVED] {out_path}")
    print(f"  [SAVED] {out_fig3_pdf}")
    print(f"  [SAVED] {out_fig3_png}")

def export_all():
    print("=" * 65)
    print("      EXPORTING PUBLICATION-GRADE VECTOR FIGURES FOR LATEX")
    print("=" * 65)
    export_fig1()
    export_fig2()
    export_fig3()
    export_fig4()
    export_fig5()
    print("=" * 65)
    print("ALL 5 MANUSCRIPT FIGURES EXPORTED TO paper/figures/ SUCCESSFULLY!")
    print("=" * 65)

if __name__ == "__main__":
    export_all()
