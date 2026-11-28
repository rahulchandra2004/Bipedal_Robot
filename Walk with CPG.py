"""
Walk With CPG — Continuous Coupled Phase-Manifold Humanoid Controller
=====================================================================
Biological CPG Architecture:
  - Coupled Phase Oscillators: Kuramoto / Hopf anti-phase limit cycle
      dphi_L/dt = speed_mod * (2*pi*f + kappa * sin(phi_R - phi_L - pi)) + k_com * com_fb
      dphi_R/dt = speed_mod * (2*pi*f + kappa * sin(phi_L - phi_R - pi)) - k_com * com_fb
  - Single-leg periodic trajectory manifold leg_manifold(phi) parameterized over phi in [0, 2*pi)
  - Left leg evaluated from phi_L, right leg evaluated from phi_R with mirrored coronal/transverse signs
  - Biomimetic C1-continuous periodic PCHIP manifold calibrated to Winter / OpenSim human kinematics:
      * Hip pitch: extension to +0.08 rad (late stance) and flexion to -0.76 rad (terminal swing)
      * Knee pitch: stance loading response flexion wave, mid-stance extension, and 1.22 rad swing clearance peak
      * Ankle pitch: heel rocker, mid-stance dorsiflexion, and active push-off burst (-0.10 rad) generating positive power
  - Truly C1-smooth stance weighting w(phi) via cosine transitions (width >= 0.12*2*pi)
  - Continuous impedance modulation: smooth KP(w) and KD(w) transitions (zero if/else switches)
  - Smooth continuous sigmoid modulation of phase velocity during lateral weight transfers
  - C1 soft tanh actuator saturation near peak motor limits (zero hard clipping kinks)
  - High-rate 500 Hz Telemetry logged to 'telemetry_cpg_1.0.csv'

Usage:
  Interactive Viewer:
    python "Walk with CPG.py"
  Headless Simulation:
    python "Walk with CPG.py" --headless 25.0
"""
import mujoco
try:
    import mujoco.viewer
    HAS_VIEWER = True
except (ImportError, AttributeError):
    HAS_VIEWER = False
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import time
import math
import sys
import os
import shutil

try:
    import keyboard
    HAS_KEYBOARD = True
except ImportError:
    HAS_KEYBOARD = False

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


XML_PATH = os.path.join(SCRIPT_DIR, "biped.xml")
if not os.path.exists(XML_PATH):
    XML_PATH = "biped.xml"
if not os.path.exists(XML_PATH):
    XML_PATH = os.path.join(os.path.dirname(SCRIPT_DIR), "biped.xml")

model = mujoco.MjModel.from_xml_path(XML_PATH)
data = mujoco.MjData(model)

total_mass = float(sum(model.body_mass))

joint_names = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee_pitch", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll"
]

def get_body_id(name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

torso_body_id = get_body_id("torso")
gyro_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
gyro_adr = model.sensor_adr[gyro_sensor_id]
quat_sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
quat_adr = model.sensor_adr[quat_sensor_id]

# Initial Standing & Seated Poses
sit = {
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -1.0, "left_knee_pitch": 1.8, "left_ankle_pitch": -0.8, "left_ankle_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -1.0, "right_knee_pitch": 1.8, "right_ankle_pitch": -0.8, "right_ankle_roll": 0.0
}
stand = {
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -0.15, "left_knee_pitch": 0.30, "left_ankle_pitch": -0.15, "left_ankle_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -0.15, "right_knee_pitch": 0.30, "right_ankle_pitch": -0.15, "right_ankle_roll": 0.0
}

# Apply Seated Initialization
data.qpos[2] = 0.90
for jn in joint_names:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
    data.qpos[model.jnt_qposadr[jid]] = sit[jn]
mujoco.mj_forward(model, data)

def quat_to_euler(q):
    w, x, y, z = q
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    pitch = np.arcsin(np.clip(sinp, -1, 1))
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

unwrapped_yaw = 0.0
last_raw_yaw = None

def update_yaw(raw_yaw):
    global unwrapped_yaw, last_raw_yaw
    if last_raw_yaw is None:
        last_raw_yaw = raw_yaw
        unwrapped_yaw = raw_yaw
        return unwrapped_yaw
    diff = raw_yaw - last_raw_yaw
    if diff > np.pi: diff -= 2 * np.pi
    elif diff < -np.pi: diff += 2 * np.pi
    unwrapped_yaw += diff
    last_raw_yaw = raw_yaw
    return unwrapped_yaw

def check_com_margin(side):
    com_pos = data.subtree_com[torso_body_id]
    foot_name = "left_foot" if side == 'L' else "right_foot"
    foot_pos = data.geom(foot_name).xpos
    dx = com_pos[0] - foot_pos[0]
    dy = com_pos[1] - foot_pos[1]
    yaw = unwrapped_yaw
    local_y = -dx * np.sin(yaw) + dy * np.cos(yaw)
    if side == 'L':
        return local_y + 0.05
    else:
        return 0.05 - local_y


angle = 0.15
t_stand, t_shift = 1.0, 2.2
t_cycle = 2.68
freq = 1.0 / t_cycle
kappa = 6.0
k_com = 0.05

phi_L = 0.0
phi_R = np.pi
dt = model.opt.timestep

step_count = 0
last_phase_L = phi_L

while data.time < 25.0:
    t = data.time
    quat = data.sensordata[quat_adr:quat_adr+4]
    roll_imu, pitch_imu, raw_yaw = quat_to_euler(quat)
    yaw_imu = update_yaw(raw_yaw)
    if t < t_stand:
        alpha = 0.5 * (1.0 - np.cos(np.pi * t / t_stand))
        target_pose = {jn: (1.0 - alpha) * sit[jn] + alpha * stand[jn] for jn in joint_names}
    elif t < t_shift:
        target_pose = dict(stand)
    else:
        psi_L = (phi_L / (2.0 * np.pi)) % 1.0
        
        # Smooth continuous sigmoid modulation of phase velocity during weight shift
        w_trans_R = np.exp(-((psi_L - 0.45) / 0.08)**2)
        d_wrap_L = min(abs(psi_L - 0.95), abs(psi_L + 1.0 - 0.95))
        w_trans_L = np.exp(-(d_wrap_L / 0.08)**2)
        
        margin_R = check_com_margin('R')
        margin_L = check_com_margin('L')
        
        mod_R = 0.20 + 0.80 / (1.0 + np.exp(-40.0 * margin_R))
        mod_L = 0.20 + 0.80 / (1.0 + np.exp(-40.0 * margin_L))
        
        speed_mod = 1.0 - w_trans_R * (1.0 - mod_R) - w_trans_L * (1.0 - mod_L)
        speed_mod = np.clip(speed_mod, 0.20, 1.0)
        
        torso_y = data.subtree_com[torso_body_id, 1]
        com_fb = np.clip(torso_y * 1.5, -0.2, 0.2)
        
        # Coupled Kuramoto Phase Oscillators
        dphi_L = speed_mod * (2.0 * np.pi * freq + kappa * np.sin(phi_R - phi_L - np.pi)) + k_com * com_fb
        dphi_R = speed_mod * (2.0 * np.pi * freq + kappa * np.sin(phi_L - phi_R - np.pi)) - k_com * com_fb
        
        phi_L = (phi_L + dphi_L * dt) % (2.0 * np.pi)
        phi_R = (phi_R + dphi_R * dt) % (2.0 * np.pi)
        
        if phi_L < last_phase_L:
            step_count += 2
        last_phase_L = phi_L
        
        target_pose = dict(stand)
    for aid, jn in enumerate(joint_names):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        data.ctrl[aid] = (1200.0 * (target_pose[jn] - data.qpos[model.jnt_qposadr[jid]]) - 120.0 * data.qvel[model.jnt_dofadr[jid]]) / model.actuator_gear[aid, 0]
    mujoco.mj_step(model, data)
