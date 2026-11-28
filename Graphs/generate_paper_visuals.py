"""
Publication-Grade Figure Suite Generator for IEEE Manuscript
============================================================
Generates:
  1. fig1_model_and_architecture.pdf (and .png)
     - Panel (a): 12-DOF Anthropomorphic Biped Kinematic & Mass Model (MuJoCo render + vector overlay, transparent cutout)
     - Panel (b): Closed-Loop CPG Control Block Diagram (Vector signal flow with clean non-crossing elbow routing)
  2. fig2_gait_sequence.pdf (and .png)
     - Row (a): 6-frame MuJoCo side-view filmstrip (steady-state CPG walking, bright skybox/ground, upright robot)
     - Row (b): 2D sagittal stick-figure kinematics (guaranteed upright)
     - Row (c): Dedicated non-overlapping telemetry readouts
  3. Copies & renumbers remaining benchmark figures:
     - fig3_hip_knee_cyclogram.pdf
     - fig4_parasitic_work.pdf
     - fig5_spectral_jerk.pdf
     - fig6_postural_attitude.pdf
  4. Saves paper/figures/gait_sequence_angles.json
"""

import os
import shutil
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
from matplotlib.gridspec import GridSpec
import mujoco

# Matplotlib IEEE styling
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'cm'
plt.rcParams['font.size'] = 9.5
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['axes.titlesize'] = 10.5
plt.rcParams['legend.fontsize'] = 8.5
plt.rcParams['xtick.labelsize'] = 8.5
plt.rcParams['ytick.labelsize'] = 8.5
plt.rcParams['figure.autolayout'] = False

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PAPER_FIG_DIR = os.path.join(PROJECT_ROOT, "paper", "figures")
os.makedirs(PAPER_FIG_DIR, exist_ok=True)

# -------------------------------------------------------------
# HELPERS
# -------------------------------------------------------------
def euler_to_quat(roll, pitch, yaw):
    """
    Standard ZYX Euler to MuJoCo [w, x, y, z] quaternion convention.
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    """
    cr, cp, cy = np.cos([roll * 0.5, pitch * 0.5, yaw * 0.5])
    sr, sp, sy = np.sin([roll * 0.5, pitch * 0.5, yaw * 0.5])
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return [w, x, y, z]

assert np.allclose(euler_to_quat(0, 0, 0), [1.0, 0.0, 0.0, 0.0]), "Quaternion identity check failed!"

def crop_robot(img, mask, pad_y=20, pad_x=20):
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return img
    y1, y2 = max(0, ys.min() - pad_y), min(img.shape[0], ys.max() + pad_y)
    x1, x2 = max(0, xs.min() - pad_x), min(img.shape[1], xs.max() + pad_x)
    return img[y1:y2, x1:x2]

# =============================================================
# FIGURE 1: MODEL & ARCHITECTURE
# =============================================================
def generate_figure_1():
    print("[1/3] Generating Figure 1: Model & Architecture...")
    xml_path = os.path.join(PROJECT_ROOT, "biped.xml")
    with open(xml_path, "r") as f:
        xml_str = f.read()

    # High-resolution framebuffer
    xml_str_hires = xml_str.replace("</mujoco>", "<visual><global offwidth='1280' offheight='1280'/></visual></mujoco>")
    model = mujoco.MjModel.from_xml_string(xml_str_hires)
    data = mujoco.MjData(model)

    stand = {
        "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -0.15, "left_knee_pitch": 0.3, "left_ankle_pitch": -0.15, "left_ankle_roll": 0.0,
        "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -0.15, "right_knee_pitch": 0.3, "right_ankle_pitch": -0.15, "right_ankle_roll": 0.0
    }
    data.qpos[0] = 0.0
    data.qpos[1] = 0.0
    data.qpos[2] = 1.231
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    for jn, val in stand.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=900, width=550)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat = [0.0, 0.0, 0.65]
    cam.distance = 2.25
    cam.elevation = -3

    # Side view
    cam.azimuth = 90
    renderer.update_scene(data, camera=cam)
    rgb_side = renderer.render()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam)
    seg_side = renderer.render()
    renderer.disable_segmentation_rendering()
    mask_side = seg_side[:, :, 0] > 0
    rgba_side = np.zeros((rgb_side.shape[0], rgb_side.shape[1], 4), dtype=np.uint8)
    rgba_side[mask_side, :3] = rgb_side[mask_side]
    rgba_side[mask_side, 3] = 255
    crop_side = crop_robot(rgba_side, mask_side, pad_y=15, pad_x=15)

    # Front view
    cam.azimuth = 0
    renderer.update_scene(data, camera=cam)
    rgb_front = renderer.render()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam)
    seg_front = renderer.render()
    renderer.disable_segmentation_rendering()
    mask_front = seg_front[:, :, 0] > 0
    rgba_front = np.zeros((rgb_front.shape[0], rgb_front.shape[1], 4), dtype=np.uint8)
    rgba_front[mask_front, :3] = rgb_front[mask_front]
    rgba_front[mask_front, 3] = 255
    crop_front = crop_robot(rgba_front, mask_front, pad_y=15, pad_x=20)

    # ---------------------------------------------------------
    # Canvas Layout
    # ---------------------------------------------------------
    fig = plt.figure(figsize=(14.2, 4.85), dpi=300)
    gs = GridSpec(1, 2, width_ratios=[1.15, 1.48], wspace=0.12, left=0.025, right=0.985, top=0.92, bottom=0.04)

    # =========================================================
    # PANEL (a): Kinematic & Mass Model
    # =========================================================
    ax_a = fig.add_subplot(gs[0, 0])
    ax_a.set_axis_off()
    ax_a.set_xlim(0, 100)
    ax_a.set_ylim(0, 100)
    ax_a.set_title("(a) 12-DOF Anthropomorphic Biped Kinematic & Mass Model", loc="left", fontsize=11, fontweight="bold", pad=8)

    # Boundary box for Panel (a)
    rect_a = patches.FancyBboxPatch((0.5, 0.5), 99, 97, boxstyle="round,pad=0.2,rounding_size=1.5",
                                    facecolor="#FBFBFC", edgecolor="#D0D5DD", lw=1.2, zorder=0)
    ax_a.add_patch(rect_a)

    # Embed transparent renders
    ax_side = ax_a.inset_axes([0.08, 0.08, 0.38, 0.84])
    ax_side.imshow(crop_side)
    ax_side.set_axis_off()

    ax_front = ax_a.inset_axes([0.54, 0.08, 0.38, 0.84])
    ax_front.imshow(crop_front)
    ax_front.set_axis_off()

    # Sub-captions (No LaTeX text macros)
    ax_a.text(27, 4, "Sagittal View ($X-Z$)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1D2939")
    ax_a.text(73, 4, "Coronal View ($Y-Z$)", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#1D2939")

    # Annotations on Side View
    ax_a.scatter([26], [78], marker="*", s=160, color="#D9381E", edgecolors="black", linewidth=1.0, zorder=10)
    ax_a.text(26, 84, "IMU site (0, 0, 1.23 m)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#B42318",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="#FEF3F2", edgecolor="#FECDCA", lw=0.8), zorder=11)
    ax_a.text(2, 76, "$m_{\\mathrm{torso}} = 20.0$ kg", ha="left", va="center", fontsize=8.0, color="#344054")
    ax_a.text(2, 68, "$m_{\\mathrm{pelvis}} = 15.0$ kg", ha="left", va="center", fontsize=8.0, color="#344054")

    # Joint labels and segment lengths
    ax_a.annotate("$l_{\\mathrm{thigh}} = 0.40$ m\n($m = 8.0$ kg)",
                  xy=(25, 52), xytext=(2, 52), ha="left", va="center", fontsize=8.0, color="#344054",
                  arrowprops=dict(arrowstyle="->", color="#475467", lw=1.0))
    ax_a.annotate("$l_{\\mathrm{shin}} = 0.40$ m\n($m = 6.0$ kg)",
                  xy=(26, 31), xytext=(2, 31), ha="left", va="center", fontsize=8.0, color="#344054",
                  arrowprops=dict(arrowstyle="->", color="#475467", lw=1.0))
    ax_a.text(1.5, 13, "Foot ($L \\times W \\times H$):\n$0.26 \\times 0.11 \\times 0.05$ m\n($m_{\\mathrm{foot}} = 1.5$ kg)",
              ha="left", va="center", fontsize=7.4, color="#344054",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="#F8F9FA", edgecolor="#E4E7EC", lw=0.8))

    # Joint pitch indicators on side view
    ax_a.text(39, 60, "$\\theta_{\\mathrm{hip}}$", fontsize=8.5, fontweight="bold", color="#155EEF")
    ax_a.text(38, 40, "$\\theta_{\\mathrm{knee}}$", fontsize=8.5, fontweight="bold", color="#155EEF")
    ax_a.text(38, 20, "$\\theta_{\\mathrm{ank}}$", fontsize=8.5, fontweight="bold", color="#155EEF")
    ax_a.text(36, 75, "$\\theta_{\\mathrm{pitch}}$", fontsize=8.5, fontweight="bold", color="#B42318")

    # Coordinate frame side
    ax_a.annotate("", xy=(48, 18), xytext=(42, 18), arrowprops=dict(arrowstyle="->", lw=1.5, color="#027A48"))
    ax_a.text(49, 18, "$+X$", va="center", fontsize=8.5, color="#027A48", fontweight="bold")
    ax_a.annotate("", xy=(42, 24), xytext=(42, 18), arrowprops=dict(arrowstyle="->", lw=1.5, color="#027A48"))
    ax_a.text(42, 26, "$+Z$", ha="center", fontsize=8.5, color="#027A48", fontweight="bold")

    # Annotations on Front View
    ax_a.text(98, 86, "Total Mass:\n$M = 70.8$ kg", ha="right", va="top", fontsize=8.2, fontweight="bold", color="#1D2939",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="#F0F9FF", edgecolor="#B9E6FE", lw=0.8))
    ax_a.text(73, 54, "$\\longleftrightarrow$\n$w_{\\mathrm{pelvis}} = 0.30$ m", ha="center", va="center", fontsize=7.6, color="#344054", fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), zorder=11)
    ax_a.text(88, 62, "$\\phi_{\\mathrm{roll}}$", fontsize=8.5, fontweight="bold", color="#155EEF")
    # Coordinate frame front (placed cleanly away from ankle roll label)
    ax_a.text(85.5, 22, "$\\phi_{\\mathrm{ar}}$", ha="right", fontsize=8.5, fontweight="bold", color="#155EEF")
    ax_a.annotate("", xy=(96.5, 16), xytext=(90.5, 16), arrowprops=dict(arrowstyle="->", lw=1.5, color="#027A48"))
    ax_a.text(97.2, 16, "$+Y$", va="center", fontsize=8.5, color="#027A48", fontweight="bold")
    ax_a.annotate("", xy=(90.5, 23), xytext=(90.5, 16), arrowprops=dict(arrowstyle="->", lw=1.5, color="#027A48"))
    ax_a.text(90.5, 25, "$+Z$", ha="center", fontsize=8.5, color="#027A48", fontweight="bold")

    # =========================================================
    # PANEL (b): Control Architecture Block Diagram
    # =========================================================
    ax_b = fig.add_subplot(gs[0, 1])
    ax_b.set_axis_off()
    ax_b.set_xlim(0, 100)
    ax_b.set_ylim(0, 100)
    ax_b.set_title("(b) Closed-Loop Coupled Phase-Manifold CPG Control Architecture", loc="left", fontsize=11, fontweight="bold", pad=8)

    # Boundary box for Panel (b)
    rect_b = patches.FancyBboxPatch((0.5, 0.5), 99, 97, boxstyle="round,pad=0.2,rounding_size=1.5",
                                    facecolor="#FFFFFF", edgecolor="#D0D5DD", lw=1.2, zorder=0)
    ax_b.add_patch(rect_b)

    def draw_box(x, y, w, h, title, text, bg, border, title_color="#101828", text_color="#344054", rad=1.5, text_fs=7.0):
        box = patches.FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.2,rounding_size={rad}",
                                     facecolor=bg, edgecolor=border, lw=1.3, zorder=2)
        ax_b.add_patch(box)
        ax_b.text(x + w/2, y + h - 2.6, title, ha="center", va="top", fontsize=8.0, fontweight="bold", color=title_color, zorder=3)
        ax_b.text(x + w/2, y + (h - 2.6)/2, text, ha="center", va="center", fontsize=text_fs, color=text_color, zorder=3)

    # 1. Coupled Kuramoto Oscillators
    draw_box(2.5, 65, 29.0, 27,
             "Coupled Kuramoto Oscillators",
             "$\\dot{\\phi}_L = s(t)[2\\pi f_0 + \\kappa \\sin(\\phi_R - \\phi_L - \\pi)] + k_{\\mathrm{com}} e_y$\n"
             "$\\dot{\\phi}_R = s(t)[2\\pi f_0 + \\kappa \\sin(\\phi_L - \\phi_R - \\pi)] - k_{\\mathrm{com}} e_y$\n"
             "$\\kappa = 6.0,\\; k_{\\mathrm{com}} = 0.05,\\; f_0 = 0.373$ Hz",
             "#EFF8FF", "#175CD3", title_color="#175CD3", text_fs=6.4)

    # 2. Biomimetic C1 PCHIP Manifold & Stance Weight
    draw_box(36.0, 65, 29.5, 27,
             "Biomimetic $C^1$ PCHIP Manifold",
             "$\\mathbf{q}_{\\mathrm{man}}(\\phi_k) = \\mathrm{PCHIP}(\\boldsymbol{\\phi}_{\\mathrm{nodes}}, \\mathbf{q}_{\\mathrm{nodes}})$\n"
             "Monotonic Hermite Spline Manifold\n"
             "4-Piece Raised-Cosine Weight: $w(\\phi_k)$",
             "#ECFDF3", "#027A48", title_color="#027A48", text_fs=6.6)

    # Summation node
    circle_sum = patches.Circle((73.8, 78.5), 2.8, facecolor="#F8F9FA", edgecolor="#344054", lw=1.4, zorder=4)
    ax_b.add_patch(circle_sum)
    ax_b.text(73.8, 78.5, "$+$", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#1D2939", zorder=5)

    # 3. Continuous PD Impedance
    draw_box(81.5, 65, 16.0, 27,
             "Continuous PD\nImpedance",
             "$\\tau = K_p(w)e - K_d(w)\\dot{q}$\n"
             "$K_p \\in [400, 1800]$\n"
             "$K_d \\in [35, 200]$",
             "#FEF6EE", "#B54708", title_color="#B54708")

    # 4. Soft Saturation Box
    draw_box(69, 13, 28.5, 27,
             "Soft Power Saturation",
             "$\\tau_P = P_{\\max}/\\sqrt{\\dot{q}^2 + \\epsilon^2}, \\; P_{\\max} = 500$ W\n"
             "$\\tau_{\\mathrm{eff}} = \\tau_{\\max}\\tau_P / \\sqrt{\\tau_{\\max}^2 + \\tau_P^2}$\n"
             "$\\tau_{\\mathrm{cmd}} = \\tau_{\\mathrm{eff}} \\tanh(\\tau_{\\mathrm{raw}} / \\tau_{\\mathrm{eff}})$",
             "#FEF3F2", "#B42318", title_color="#B42318")

    # 5. Plant Box
    draw_box(33, 13, 31, 27,
             "12-DOF Biped Plant (biped.xml)",
             "$(\\mathbf{M} + \\mathbf{I}_a)\\ddot{\\mathbf{q}} + \\mathbf{C}\\dot{\\mathbf{q}} + \\mathbf{g} + \\mathbf{B}\\dot{\\mathbf{q}} = \\mathbf{S}^\\top\\boldsymbol{\\tau} + \\mathbf{J}_c^\\top\\boldsymbol{\\lambda}_c$\n"
             "Semi-Implicit Euler / Newton (1 ms)\n"
             "Viscoelastic Contacts ($\\mu = [1.2, 0.10, 0.005]$)",
             "#F9F5FF", "#6941C6", title_color="#6941C6")

    # 6. Vestibular & CoM Feedback Box
    draw_box(2.5, 13, 25.5, 36,
             "Vestibular & CoM Feedback",
             "Torso Attitude Corrections:\n"
             "$\\Delta q_{\\mathrm{pitch}} = 0.50\\tilde{\\theta} + 0.16\\dot{\\theta}$\n"
             "$\\Delta q_{\\mathrm{roll}} = -0.30\\phi_{\\mathrm{r}} - 0.06\\dot{\\phi}_{\\mathrm{r}}$\n"
             "$\\Delta q_{\\mathrm{yaw}} = +0.50\\psi + 0.05\\dot{\\psi}$\n"
             "Sigmoid CoM speed scaling:\n"
             "$s(t) \\in [0.20, 1.0]$",
             "#F8F9FA", "#475467", title_color="#344054")

    # ---------------------------------------------------------
    # Connecting Arrows
    # ---------------------------------------------------------
    def arrow(x1, y1, x2, y2, color="#475467", lw=1.3):
        ax_b.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops=dict(arrowstyle="-|>", lw=lw, color=color, mutation_scale=11), zorder=6)

    # Kuramoto -> PCHIP
    arrow(31.5, 78.5, 36.0, 78.5)
    ax_b.text(33.75, 80.8, "$\\phi_L, \\phi_R$", ha="center", va="bottom", fontsize=7.5, color="#175CD3")

    # PCHIP -> Sum
    arrow(65.5, 78.5, 71.0, 78.5)
    ax_b.text(68.25, 80.8, "$\\mathbf{q}_{\\mathrm{man}}, w$", ha="center", va="bottom", fontsize=7.3, color="#027A48")

    # Sum -> PD Impedance
    arrow(76.6, 78.5, 81.5, 78.5)
    ax_b.text(79.05, 80.8, "$\\mathbf{q}^*$", ha="center", va="bottom", fontsize=7.8, color="#B54708")

    # PD Impedance -> Soft Saturation
    ax_b.plot([89.5, 89.5], [65, 46], color="#475467", lw=1.3, zorder=6)
    arrow(89.5, 46, 89.5, 40)
    ax_b.text(91.0, 52, "$\\tau_{\\mathrm{raw}}$", ha="left", va="center", fontsize=7.8, color="#B42318")

    # Soft Saturation -> Plant
    arrow(69, 26.5, 64, 26.5)
    ax_b.text(66.5, 28.5, "$\\boldsymbol{\\tau}_{\\mathrm{cmd}}$", ha="center", va="bottom", fontsize=8.0, color="#B42318", fontweight="bold")

    # Plant -> Feedback
    arrow(33, 26.5, 28, 26.5)
    ax_b.text(30.5, 28.5, "$\\mathbf{q}, \\dot{\\mathbf{q}}$", ha="center", va="bottom", fontsize=7.8, color="#475467")

    # Feedback -> Kuramoto (CoM speed modulation s(t))
    ax_b.plot([15.25, 15.25], [49, 57], color="#475467", lw=1.3, zorder=6)
    arrow(15.25, 57, 15.25, 65)
    ax_b.text(16.8, 61.0, "$s(t), e_y$", ha="left", va="center", fontsize=7.6, color="#175CD3")

    # Feedback -> Sum (Vestibular Posture Adjustments)
    ax_b.plot([20, 20], [49, 55.8], color="#475467", lw=1.3, zorder=6)
    ax_b.plot([20, 73.8], [55.8, 55.8], color="#475467", lw=1.3, zorder=6)
    arrow(73.8, 55.8, 73.8, 75.7)
    ax_b.text(47.0, 57.3, "$\\Delta q_{\\mathrm{pitch}}, \\Delta q_{\\mathrm{roll}}, \\Delta q_{\\mathrm{yaw}}, \\Delta q_{\\mathrm{step}}$",
              ha="center", va="bottom", fontsize=7.5, color="#344054", fontweight="bold")

    out_pdf = os.path.join(PAPER_FIG_DIR, "fig1_model_and_architecture.pdf")
    out_png = os.path.join(PAPER_FIG_DIR, "fig1_model_and_architecture.png")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"  [SAVED] {out_pdf}")
    print(f"  [SAVED] {out_png}")

# =============================================================
# FIGURE 2: GAIT SEQUENCE & STICK-FIGURE KINEMATICS
# =============================================================
def generate_figure_2():
    print("[2/3] Generating Figure 2: MuJoCo Gait Sequence & Synchronized Stick-Figures...")
    xml_path = os.path.join(PROJECT_ROOT, "biped.xml")
    with open(xml_path, "r") as f:
        xml_str = f.read()

    # Bright skybox and ground checkerboard for clean offscreen rendering
    skybox_tag = '<texture type="skybox" builtin="gradient" rgb1="0.94 0.96 0.99" rgb2="0.84 0.87 0.92" width="512" height="512"/>'
    xml_bright = xml_str.replace('<asset>', f'<asset>\n        {skybox_tag}')
    xml_bright = xml_bright.replace('rgb1=".1 .2 .3" rgb2=".2 .3 .4"', 'rgb1="0.85 0.88 0.92" rgb2="0.72 0.76 0.82"')
    xml_bright = xml_bright.replace("</mujoco>", "<visual><global offwidth='1280' offheight='1280'/></visual></mujoco>")

    model = mujoco.MjModel.from_xml_string(xml_bright)
    model.vis.headlight.ambient[:] = [0.65, 0.65, 0.65]
    model.vis.headlight.diffuse[:] = [0.75, 0.75, 0.75]
    data = mujoco.MjData(model)

    csv_path = os.path.join(PROJECT_ROOT, "telemetry_cpg_1.0.csv")
    df = pd.read_csv(csv_path)

    # 6 True physical gait events across complete steady-state stride cycle (T_stride ≈ 3.31 s)
    events_meta = [
        {"target_t": 11.374, "title": "Left Heel Strike\nDouble Support", "psi_label": "ψ = 0.00"},
        {"target_t": 12.586, "title": "Right Swing Lift\nPeak Clearance", "psi_label": "ψ = 0.37"},
        {"target_t": 12.866, "title": "Right Terminal Swing\nForward Reach", "psi_label": "ψ = 0.45"},
        {"target_t": 13.030, "title": "Right Heel Strike\nDouble Support", "psi_label": "ψ = 0.50"},
        {"target_t": 14.236, "title": "Left Swing Lift\nPeak Clearance", "psi_label": "ψ = 0.87"},
        {"target_t": 14.528, "title": "Left Terminal Swing\nForward Reach", "psi_label": "ψ = 0.95"}
    ]

    joint_names = ["left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee_pitch", "left_ankle_pitch", "left_ankle_roll",
                   "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll"]

    torso_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso")
    lf_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
    rf_geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")

    renderer = mujoco.Renderer(model, height=640, width=480)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 2.55
    cam.elevation = -6

    snapshots = []
    stick_data = []
    angle_records = []

    for ev in events_meta:
        target_t = ev["target_t"]
        idx = (df["time"] - target_t).abs().argmin()
        row = df.iloc[idx]
        actual_t = float(row["time"])

        data.qpos[0] = row["torso_x"]
        data.qpos[1] = row["torso_y"]
        data.qpos[2] = row["torso_z"]
        data.qpos[3:7] = euler_to_quat(row["torso_roll"], row["torso_pitch"], row["torso_yaw"])
        for jn in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            data.qpos[model.jnt_qposadr[jid]] = row[f"{jn}_pos_rad"]
        mujoco.mj_forward(model, data)

        # STRICT VERIFICATION ASSERTIONS: Upright robot posture and foot height
        assert data.xpos[torso_id, 2] > 1.15, f"Torso height {data.xpos[torso_id, 2]} too low!"
        assert 0.0 <= data.geom_xpos[lf_geom, 2] <= 0.20, f"Left foot height {data.geom_xpos[lf_geom, 2]} out of bounds!"
        assert 0.0 <= data.geom_xpos[rf_geom, 2] <= 0.20, f"Right foot height {data.geom_xpos[rf_geom, 2]} out of bounds!"

        # Camera centered strictly perpendicular to robot heading
        cam.azimuth = 90 + np.degrees(row["torso_yaw"])
        cam.lookat = [row["torso_x"], row["torso_y"], 0.72]
        renderer.update_scene(data, camera=cam)
        img = renderer.render()
        snapshots.append(img)

        # Compute skeleton points in hip-centered frame
        def get_pt(bname, offset=[0, 0, 0]):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            pos = data.xpos[bid]
            mat = data.xmat[bid].reshape(3, 3)
            return pos + mat @ np.array(offset)

        l_hip = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_thigh_link")]
        r_hip = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_thigh_link")]
        hip_mid = 0.5 * (l_hip + r_hip)

        torso_top = get_pt("torso", [0, 0, 0.22]) - hip_mid
        torso_bot = get_pt("torso", [0, 0, -0.22]) - hip_mid
        l_hip_rel = l_hip - hip_mid
        r_hip_rel = r_hip - hip_mid
        l_knee = get_pt("left_shin_link") - hip_mid
        r_knee = get_pt("right_shin_link") - hip_mid
        l_ank = get_pt("left_ankle_pitch_link") - hip_mid
        r_ank = get_pt("right_ankle_pitch_link") - hip_mid

        l_heel = get_pt("left_foot_link", [-0.07, 0, -0.05]) - hip_mid
        l_toe = get_pt("left_foot_link", [0.19, 0, -0.05]) - hip_mid
        r_heel = get_pt("right_foot_link", [-0.07, 0, -0.05]) - hip_mid
        r_toe = get_pt("right_foot_link", [0.19, 0, -0.05]) - hip_mid

        ground_z = -hip_mid[2]

        # ASSERTION: Guaranteed upright stick-figure kinematics
        assert torso_top[2] > 0.0 > l_knee[2] > l_ank[2], "Left leg kinematics inverted!"
        assert torso_top[2] > 0.0 > r_knee[2] > r_ank[2], "Right leg kinematics inverted!"

        stick_data.append({
            "torso_top": torso_top, "torso_bot": torso_bot,
            "l_hip": l_hip_rel, "l_knee": l_knee, "l_ank": l_ank, "l_heel": l_heel, "l_toe": l_toe,
            "r_hip": r_hip_rel, "r_knee": r_knee, "r_ank": r_ank, "r_heel": r_heel, "r_toe": r_toe,
            "ground_z": ground_z
        })

        l_hp_deg = -np.rad2deg(row["left_hip_pitch_pos_rad"])
        l_kp_deg = np.rad2deg(row["left_knee_pitch_pos_rad"])
        l_ap_deg = np.rad2deg(row["left_ankle_pitch_pos_rad"])
        r_hp_deg = -np.rad2deg(row["right_hip_pitch_pos_rad"])
        r_kp_deg = np.rad2deg(row["right_knee_pitch_pos_rad"])
        r_ap_deg = np.rad2deg(row["right_ankle_pitch_pos_rad"])
        t_pitch_deg = np.rad2deg(row["torso_pitch"])

        lf_clearance = float(data.geom_xpos[lf_geom, 2])
        rf_clearance = float(data.geom_xpos[rf_geom, 2])

        angle_records.append({
            "event": ev["title"].replace("\n", " "),
            "psi_label": ev["psi_label"],
            "time_s": round(actual_t, 2),
            "left": {"hip": round(l_hp_deg, 1), "knee": round(l_kp_deg, 1), "ank": round(l_ap_deg, 1), "clearance_m": round(lf_clearance, 3)},
            "right": {"hip": round(r_hp_deg, 1), "knee": round(r_kp_deg, 1), "ank": round(r_ap_deg, 1), "clearance_m": round(rf_clearance, 3)},
            "pitch": round(t_pitch_deg, 1)
        })

    # Save angles to json
    angles_json_path = os.path.join(PAPER_FIG_DIR, "gait_sequence_angles.json")
    with open(angles_json_path, "w") as f:
        json.dump(angle_records, f, indent=2)
    print(f"  [SAVED] {angles_json_path}")

    # ---------------------------------------------------------
    # Render Figure 2: 3 rows x 6 columns (Sleek 6-page height with clear unclipped header)
    # ---------------------------------------------------------
    fig = plt.figure(figsize=(15.2, 5.85), dpi=300)
    gs = GridSpec(3, 6, height_ratios=[0.95, 1.0, 0.36], hspace=0.35, wspace=0.08,
                  left=0.03, right=0.98, top=0.83, bottom=0.03)

    # Row headers (Clean strings, unclipped top margin)
    fig.text(0.03, 0.945, "(a) Offscreen MuJoCo Sagittal Filmstrip: Complete Coupled CPG Stride Cycle ($T_{\\mathrm{stride}} \\approx 3.31$ s)",
             fontsize=10.5, fontweight="bold", color="#1D2939")
    fig.text(0.03, 0.515, "(b) Synchronized 2D Sagittal Stick Kinematics (Hip-Centered Frame, Upright Plant)",
             fontsize=10.5, fontweight="bold", color="#1D2939")

    for col in range(6):
        # -----------------------------------------------------
        # Row (a): MuJoCo snapshot
        # -----------------------------------------------------
        ax_top = fig.add_subplot(gs[0, col])
        ax_top.imshow(snapshots[col])
        ax_top.set_axis_off()

        ev = events_meta[col]
        rec = angle_records[col]
        time_str = f"t = {rec['time_s']:.2f} s"
        ax_top.set_title(f"{ev['psi_label']}: {ev['title']}\n{time_str}", fontsize=8.2, fontweight="bold", pad=4, color="#1D2939")

        border_col = "#155EEF" if col == 0 or col == 3 else "#D0D5DD"
        border_lw = 1.4 if col == 0 or col == 3 else 0.8
        for spine in ax_top.spines.values():
            spine.set_visible(True)
            spine.set_color(border_col)
            spine.set_linewidth(border_lw)

        # -----------------------------------------------------
        # Row (b): Upright Stick-Figure Skeleton
        # -----------------------------------------------------
        ax_bot = fig.add_subplot(gs[1, col])
        s = stick_data[col]

        # Draw ground plane
        ax_bot.axhline(s["ground_z"], color="#98A2B3", linestyle="--", linewidth=1.2, zorder=1)
        ax_bot.fill_between([-0.6, 0.6], [s["ground_z"] - 0.25, s["ground_z"] - 0.25], [s["ground_z"], s["ground_z"]],
                            color="#F2F4F7", zorder=0)

        # Draw Torso
        ax_bot.plot([s["torso_top"][0], s["torso_bot"][0]], [s["torso_top"][2], s["torso_bot"][2]],
                    color="#1D2939", linewidth=4.5, solid_capstyle="round", zorder=4)
        ax_bot.scatter([s["torso_top"][0]], [s["torso_top"][2]], color="#1D2939", s=40, zorder=5)

        # Z-order: swing leg in front
        is_left_swing = (col == 4 or col == 5)
        z_left = 6 if is_left_swing else 3
        z_right = 3 if is_left_swing else 6

        # Draw Left Leg (Solid Midnight Blue)
        ax_bot.plot([0, s["l_knee"][0], s["l_ank"][0]], [0, s["l_knee"][2], s["l_ank"][2]],
                    "o-", color="#104A7D", linewidth=2.6, markersize=4, zorder=z_left)
        ax_bot.plot([s["l_heel"][0], s["l_toe"][0], s["l_ank"][0], s["l_heel"][0]],
                    [s["l_heel"][2], s["l_toe"][2], s["l_ank"][2], s["l_heel"][2]],
                    "-", color="#104A7D", linewidth=2.2, zorder=z_left)

        # Draw Right Leg (Crimson Red, Dashed)
        ax_bot.plot([0, s["r_knee"][0], s["r_ank"][0]], [0, s["r_knee"][2], s["r_ank"][2]],
                    "o--", color="#D9381E", linewidth=2.4, markersize=3.8, dashes=(4, 2), zorder=z_right)
        ax_bot.plot([s["r_heel"][0], s["r_toe"][0], s["r_ank"][0], s["r_heel"][0]],
                    [s["r_heel"][2], s["r_toe"][2], s["r_ank"][2], s["r_heel"][2]],
                    "--", color="#D9381E", linewidth=2.0, dashes=(4, 2), zorder=z_right)

        # Hip joint marker
        ax_bot.scatter([0], [0], color="#F79009", edgecolors="black", linewidth=1.0, s=35, zorder=8)

        # Coordinates & styling
        ax_bot.set_xlim(-0.40, 0.44)
        ax_bot.set_ylim(-1.12, 0.38)
        ax_bot.set_aspect("equal")
        ax_bot.grid(True, linestyle=":", alpha=0.35, color="#D0D5DD")

        if col == 0:
            ax_bot.set_ylabel("Vertical $Z_{\\mathrm{local}}$ (m)", fontsize=8.5, labelpad=2)
            leg_line_l = mlines.Line2D([], [], color="#104A7D", lw=2.2, label="Left Leg")
            leg_line_r = mlines.Line2D([], [], color="#D9381E", lw=2.0, ls="--", label="Right Leg")
            ax_bot.legend(handles=[leg_line_l, leg_line_r], loc="upper left", frameon=True,
                          facecolor="white", edgecolor="#D0D5DD", fontsize=7.2, borderpad=0.2, handlelength=1.4)
        else:
            ax_bot.set_yticklabels([])

        ax_bot.set_xlabel("$X_{\\mathrm{local}}$ (m)", fontsize=8.5, labelpad=1)

        # -----------------------------------------------------
        # Row (c): Dedicated Clean Telemetry Readout Strip
        # -----------------------------------------------------
        ax_txt = fig.add_subplot(gs[2, col])
        ax_txt.set_axis_off()
        ax_txt.set_xlim(0, 100)
        ax_txt.set_ylim(0, 100)

        box_color = "#EFF8FF" if (col == 0 or col == 3) else "#F8F9FA"
        edge_color = "#B2DDFF" if (col == 0 or col == 3) else "#E4E7EC"

        rect_txt = patches.FancyBboxPatch((2, 5), 96, 90, boxstyle="round,pad=0.2,rounding_size=3.0",
                                          facecolor=box_color, edgecolor=edge_color, lw=1.0)
        ax_txt.add_patch(rect_txt)

        readout_str = (
            f"Left: $\\theta_h = {rec['left']['hip']:+.1f}^\\circ, \\; \\theta_k = {rec['left']['knee']:.1f}^\\circ, \\; \\theta_a = {rec['left']['ank']:+.1f}^\\circ$\n"
            f"Right: $\\theta_h = {rec['right']['hip']:+.1f}^\\circ, \\; \\theta_k = {rec['right']['knee']:.1f}^\\circ, \\; \\theta_a = {rec['right']['ank']:+.1f}^\\circ$\n"
            f"Torso Pitch: $\\theta = {rec['pitch']:+.1f}^\\circ$"
        )
        ax_txt.text(50, 50, readout_str, ha="center", va="center", fontsize=7.6, color="#1D2939", linespacing=1.4)

    out_pdf = os.path.join(PAPER_FIG_DIR, "fig2_gait_sequence.pdf")
    out_png = os.path.join(PAPER_FIG_DIR, "fig2_gait_sequence.png")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  [SAVED] {out_pdf}")
    print(f"  [SAVED] {out_png}")

# =============================================================
# REORGANIZE & RENUMBER REMAINING FIGURES
# =============================================================
def renumber_figures():
    print("[3/3] Renumbering and copying existing verified figures to 6-figure suite...")
    mappings = [
        ("fig5_hip_knee_cyclogram", "fig3_hip_knee_cyclogram"),
        ("fig3_parasitic_work", "fig4_parasitic_work"),
        ("fig2_spectral_jerk", "fig5_spectral_jerk"),
        ("fig4_postural_attitude", "fig6_postural_attitude"),
    ]
    for src_stem, dst_stem in mappings:
        for ext in [".pdf", ".png"]:
            src = os.path.join(PAPER_FIG_DIR, src_stem + ext)
            dst = os.path.join(PAPER_FIG_DIR, dst_stem + ext)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                print(f"  [COPIED] {src} -> {dst}")

if __name__ == "__main__":
    generate_figure_1()
    generate_figure_2()
    renumber_figures()
    print("ALL 6 FIGURES SUCCESSFULLY CREATED IN paper/figures/!")
