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

# Parse CLI arguments
HEADLESS = False
DURATION = 25.0
OUTPUT_CSV = "telemetry_cpg_1.0.csv"

args = sys.argv[1:]
i = 0
while i < len(args):
    if args[i] == "--headless":
        HEADLESS = True
        if i + 1 < len(args) and not args[i+1].startswith("--"):
            DURATION = float(args[i+1])
            i += 1
    elif args[i] == "--duration":
        DURATION = float(args[i+1])
        i += 1
    elif args[i] == "--output":
        OUTPUT_CSV = args[i+1]
        i += 1
    i += 1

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

# ==========================================================
# BIOMIMETIC SINGLE-LEG MANIFOLD (Shape-Preserving PCHIP)
# ==========================================================
# Parameterized over phase phi in [0, 2*pi)
# Calibrated to human normative kinematic corridor (Winter / OpenSim)
# PCHIP strictly eliminates cubic spline ringing/overshoot while maintaining C1 continuity.
angle = 0.15

psi_nodes = np.array([0.0, 0.11, 0.19, 0.32, 0.44, 0.52, 0.62, 0.72, 0.85, 1.0])
phi_nodes = psi_nodes * 2.0 * np.pi

# Calibrated human-normative joint angle trajectory nodes (Winter / OpenSim)
# Hip pitch: mild late-stance extension (+0.08 rad / -4.6 deg) to swing peak flexion (-0.76 rad / +43.5 deg)
hip_nodes = np.array([-0.15, -0.15, -0.12, 0.04, 0.08, 0.08, -0.76, -0.58, -0.35, -0.15])
# Knee pitch: loading response flexion (0.32 rad / 18.3 deg), mid-stance extension (0.14 rad / 8.0 deg), swing peak (1.22 rad / 69.6 deg)
knee_nodes = np.array([0.28, 0.32, 0.28, 0.18, 0.14, 0.14, 1.22, 0.28, 0.26, 0.28])
# Ankle pitch: mid-stance dorsiflexion (-0.24 rad), active late-stance push-off burst (-0.10 rad), swing clearance (-0.28 rad)
ankle_nodes = np.array([-0.15, -0.15, -0.18, -0.24, -0.10, -0.28, -0.20, 0.10, 0.00, -0.15])

# Periodic padding ensures exact C1 continuity (theta(0)=theta(2*pi), theta_dot(0)=theta_dot(2*pi))
# strictly eliminating wrap-boundary derivative jumps and sagittal trajectory cusps/figure-8 crossovers
phi_ext = np.concatenate([phi_nodes[:-1] - 2.0 * np.pi, phi_nodes, phi_nodes[1:] + 2.0 * np.pi])
hip_ext = np.concatenate([hip_nodes[:-1], hip_nodes, hip_nodes[1:]])
knee_ext = np.concatenate([knee_nodes[:-1], knee_nodes, knee_nodes[1:]])
ankle_ext = np.concatenate([ankle_nodes[:-1], ankle_nodes, ankle_nodes[1:]])

pchip_hip = PchipInterpolator(phi_ext, hip_ext)
pchip_knee = PchipInterpolator(phi_ext, knee_ext)
pchip_ankle = PchipInterpolator(phi_ext, ankle_ext)

def smooth_roll(phi):
    psi = (phi / (2.0 * np.pi)) % 1.0
    if psi < 0.25:
        return -angle
    elif psi < 0.50:
        u = (psi - 0.25) / 0.25
        return -angle * np.cos(np.pi * u)
    elif psi < 0.75:
        return angle
    else:
        u = (psi - 0.75) / 0.25
        return angle * np.cos(np.pi * u)

def leg_manifold(phi):
    phi_wrap = phi % (2.0 * np.pi)
    roll = smooth_roll(phi_wrap)
    ankle_roll = -roll
    return {
        'hip_pitch': float(pchip_hip(phi_wrap)),
        'knee_pitch': float(pchip_knee(phi_wrap)),
        'ankle_pitch': float(pchip_ankle(phi_wrap)),
        'hip_roll': roll,
        'ankle_roll': ankle_roll,
        'hip_yaw': 0.0
    }

# Truly C1 smooth stance weighting function w(phi) in [0, 1]
def stance_weight(phi):
    psi = (phi / (2.0 * np.pi)) % 1.0
    if psi >= 0.0 and psi <= 0.45:
        return 1.0
    elif psi > 0.45 and psi < 0.58:
        u = (psi - 0.45) / 0.13
        return 0.5 * (1.0 + np.cos(np.pi * u))
    elif psi >= 0.58 and psi <= 0.88:
        return 0.0
    else:
        u = (psi - 0.88) / 0.12
        return 0.5 * (1.0 - np.cos(np.pi * u))

# Soft C1 power & torque saturation
PEAK_POWER = 500.0
EPS = 0.05

def compute_soft_torque(desired_torque, cur_vel, gear):
    omega = np.sqrt(cur_vel**2 + EPS**2)
    pwr_torque_limit = PEAK_POWER / omega
    max_tq = (gear * pwr_torque_limit) / np.sqrt(gear**2 + pwr_torque_limit**2)
    return max_tq * np.tanh(desired_torque / max_tq)

# Headless & Interactive Viewer Contexts
class HeadlessViewer:
    def __init__(self, m, d):
        self.m, self.d = m, d
        self.cam = type('Cam', (), {'lookat': [0,0,0], 'distance': 3.0, 'elevation': -15})()
    def is_running(self):
        return self.d.time < DURATION
    def sync(self):
        pass

class HeadlessContext:
    def __init__(self, m, d):
        self.v = HeadlessViewer(m, d)
    def __enter__(self):
        return self.v
    def __exit__(self, *args):
        pass

if HEADLESS or not HAS_VIEWER:
    viewer_context = HeadlessContext(model, data)
    HEADLESS = True
else:
    try:
        viewer_context = mujoco.viewer.launch_passive(model, data)
    except Exception as e:
        print(f"[WARNING] Could not launch passive viewer ({e}). Falling back to headless simulation.")
        HEADLESS = True
        viewer_context = HeadlessContext(model, data)

# ==========================================================
# CPG SIMULATION EXECUTION
# ==========================================================
t_stand = 1.0
t_shift = 2.2
t_walk = 2.2

# Gait Timing (Matched with FSM baseline)
t_cycle = 2.68
freq = 1.0 / t_cycle
kappa = 6.0
k_com = 0.05

phi_L = 0.0
phi_R = np.pi
dt = model.opt.timestep

step_count = 0
last_phase_L = phi_L
fallen = False
telemetry_data = []

telemetry_headers = [
    "time", "state", "mode", "torso_x", "torso_y", "torso_z", 
    "torso_vx", "torso_vy", "torso_vz",
    "torso_roll", "torso_pitch", "torso_yaw",
    "torso_wx", "torso_wy", "torso_wz", "total_mech_power_w"
]
for jn in joint_names:
    telemetry_headers.extend([f"{jn}_pos_rad", f"{jn}_vel_rpm", f"{jn}_torque_nm", f"{jn}_power_w"])

step_counter = 0
max_rpm_observed = 0.0
max_torque_observed = 0.0
max_power_observed = 0.0
last_print = 0.0

print(f"[INFO] Continuous CPG Locomotion Controller Initialized.")
print(f"  Total Body Mass: {total_mass:.1f} kg (Realistic adult humanoid)")
print(f"  Gait Cycle Period: {t_cycle:.2f}s (Frequency: {freq:.2f} Hz)")
print(f"  Telemetry will be automatically saved to: {OUTPUT_CSV}")
print("=" * 65)

try:
    with viewer_context as viewer:
        if not HEADLESS:
            viewer.cam.lookat[:] = [0, 0, 0.8]
            viewer.cam.distance = 3.0
            viewer.cam.elevation = -15
            
        while viewer.is_running():
            step_start = time.time()
            t = data.time
            
            quat = data.sensordata[quat_adr:quat_adr+4]
            roll_imu, pitch_imu, raw_yaw = quat_to_euler(quat)
            roll_rate = data.sensordata[gyro_adr]
            pitch_rate = data.sensordata[gyro_adr + 1]
            yaw_rate = data.sensordata[gyro_adr + 2]
            yaw_imu = update_yaw(raw_yaw)
            
            if (abs(roll_imu) > 0.8 or abs(pitch_imu) > 0.8) and t > 1.2:
                print(f"*** FALLEN at t={t:.2f}s! roll={roll_imu:.3f}, pitch={pitch_imu:.3f} ***")
                fallen = True
                break
                
            # Phase 1: Sit to Stand
            if t < t_stand:
                alpha = 0.5 * (1.0 - np.cos(np.pi * t / t_stand))
                target_pose = {jn: (1.0 - alpha) * sit[jn] + alpha * stand[jn] for jn in joint_names}
                w_L, w_R = 1.0, 1.0
                
            # Phase 2: Smooth Initial Lateral Weight Shift onto Left Foot
            elif t < t_shift:
                u = (t - t_stand) / (t_shift - t_stand)
                alpha = 0.5 * (1.0 - np.cos(np.pi * u))
                target_pose = {}
                for jn in joint_names:
                    target_pose[jn] = stand[jn]
                target_pose["left_hip_roll"] = -angle * alpha
                target_pose["right_hip_roll"] = -angle * alpha
                target_pose["left_ankle_roll"] = angle * alpha
                target_pose["right_ankle_roll"] = angle * alpha
                w_L, w_R = 1.0, 0.5
                
            # Phase 3: Continuous Bio-Inspired Coupled CPG Walking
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
                
                # Single-leg manifold evaluations
                L_eval = leg_manifold(phi_L)
                R_eval = leg_manifold(phi_R)
                
                # Bilateral symmetry with mirrored coronal roll & transverse yaw
                target_pose = {
                    "left_hip_yaw": L_eval["hip_yaw"],
                    "left_hip_roll": L_eval["hip_roll"],
                    "left_hip_pitch": L_eval["hip_pitch"],
                    "left_knee_pitch": L_eval["knee_pitch"],
                    "left_ankle_pitch": L_eval["ankle_pitch"],
                    "left_ankle_roll": L_eval["ankle_roll"],
                    
                    "right_hip_yaw": -R_eval["hip_yaw"],
                    "right_hip_roll": -R_eval["hip_roll"],
                    "right_hip_pitch": R_eval["hip_pitch"],
                    "right_knee_pitch": R_eval["knee_pitch"],
                    "right_ankle_pitch": R_eval["ankle_pitch"],
                    "right_ankle_roll": -R_eval["ankle_roll"],
                }
                
                # Truly C1 smooth stance weighting (no if/else switches)
                w_L = stance_weight(phi_L)
                w_R = stance_weight(phi_R)
                
                # Postural Balance Feedback (High-damping vestibular equilibrium)
                target_pitch = 0.048
                pitch_err = pitch_imu - target_pitch
                pitch_corr = np.clip(0.50 * pitch_err + 0.16 * pitch_rate, -0.10, 0.10)
                roll_corr = np.clip(-0.30 * roll_imu - 0.06 * roll_rate, -0.06, 0.06)
                
                vx = data.qvel[0]
                pitch_step_adj = np.clip(-0.06 * (vx - 0.30), -0.05, 0.05)
                yaw_corr = np.clip(+0.5 * yaw_imu + 0.05 * yaw_rate, -0.08, 0.08)
                
                # Scale posture balance continuously by stance/swing weight
                target_pose["left_ankle_pitch"] += w_L * pitch_corr
                target_pose["left_hip_pitch"] += w_L * (0.40 * pitch_corr) + (1.0 - w_L) * pitch_step_adj
                target_pose["left_hip_yaw"] += w_L * yaw_corr
                target_pose["left_hip_roll"] += roll_corr
                
                target_pose["right_ankle_pitch"] += w_R * pitch_corr
                target_pose["right_hip_pitch"] += w_R * (0.40 * pitch_corr) + (1.0 - w_R) * pitch_step_adj
                target_pose["right_hip_yaw"] += w_R * yaw_corr
                target_pose["right_hip_roll"] += roll_corr

            # Impedance control & soft torque saturation
            step_joint_rpms = []
            step_joint_torques = []
            step_joint_powers = []
            total_step_mech_power = 0.0
            
            for aid, jn in enumerate(joint_names):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                cur_pos = data.qpos[model.jnt_qposadr[jid]]
                cur_vel = data.qvel[model.jnt_dofadr[jid]]
                tar_pos = target_pose[jn]
                gear = model.actuator_gear[aid, 0]
                
                w_st = w_L if "left" in jn else w_R
                
                if "yaw" in jn: kp, kd = 600.0, 40.0
                elif "hip_roll" in jn: kp, kd = 2800.0 * (0.8 + 0.4 * w_st), 380.0
                elif "hip_pitch" in jn: kp, kd = 2400.0 * (0.8 + 0.4 * w_st), 220.0
                elif "knee" in jn: kp, kd = 3000.0 * (0.8 + 0.4 * w_st), 260.0
                elif "ankle_pitch" in jn:
                    kp = 400.0 + 1400.0 * w_st
                    kd = 35.0 + 165.0 * w_st
                elif "ankle_roll" in jn: kp, kd = 1800.0, 200.0
                else: kp, kd = 100.0, 10.0
                
                desired_torque = kp * (tar_pos - cur_pos) - kd * cur_vel
                torque = compute_soft_torque(desired_torque, cur_vel, gear)
                data.ctrl[aid] = torque / gear
                
                rpm = cur_vel * 60.0 / (2.0 * math.pi)
                actual_torque = data.ctrl[aid] * gear
                power_w = actual_torque * cur_vel
                total_step_mech_power += abs(power_w)
                
                step_joint_rpms.append(rpm)
                step_joint_torques.append(actual_torque)
                step_joint_powers.append(power_w)
                
                if abs(rpm) > max_rpm_observed: max_rpm_observed = abs(rpm)
                if abs(actual_torque) > max_torque_observed: max_torque_observed = abs(actual_torque)
                if abs(power_w) > max_power_observed: max_power_observed = abs(power_w)
                
            mujoco.mj_step(model, data)
            
            # High-rate 500 Hz Telemetry logging (every 2 simulation steps)
            if step_counter % 2 == 0:
                vx, vy, vz = data.qvel[0:3]
                wx, wy, wz = data.qvel[3:6]
                mode_str = "forward" if t >= t_walk else "idle"
                state_val = 1 if t >= t_walk else 0
                row = [
                    t, state_val, mode_str,
                    data.xpos[torso_body_id, 0], data.xpos[torso_body_id, 1], data.xpos[torso_body_id, 2],
                    vx, vy, vz,
                    roll_imu, pitch_imu, yaw_imu,
                    wx, wy, wz,
                    total_step_mech_power
                ]
                for aid, jn in enumerate(joint_names):
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
                    pos = data.qpos[model.jnt_qposadr[jid]]
                    rpm = step_joint_rpms[aid]
                    act_tq = step_joint_torques[aid]
                    pwr = step_joint_powers[aid]
                    row.extend([pos, rpm, act_tq, pwr])
                telemetry_data.append(row)
                
            step_counter += 1
            
            if not HEADLESS:
                torso_pos = data.xpos[torso_body_id]
                viewer.cam.lookat[0] = torso_pos[0]
                viewer.cam.lookat[1] = torso_pos[1]
                viewer.cam.lookat[2] = torso_pos[2] - 0.2
                viewer.sync()
                remaining = (model.opt.timestep / 1.0) - (time.time() - step_start)
                if remaining > 0:
                    time.sleep(remaining)
                    
            if t - last_print >= 2.0:
                torso_x = data.xpos[torso_body_id, 0]
                print(f"  t={t:.1f}s  torso_x={torso_x:.2f}m  steps={step_count}  roll={roll_imu:.3f}  pitch={pitch_imu:.3f}")
                last_print = t

except KeyboardInterrupt:
    print("\n[INFO] Simulation interrupted by user (Ctrl+C). Saving telemetry...")

finally:
    print("=" * 65)
    if telemetry_data:
        df_cpg = pd.DataFrame(telemetry_data, columns=telemetry_headers)
        df_cpg.to_csv(OUTPUT_CSV, index=False)
        print(f"Successfully saved {len(telemetry_data)} telemetry records to {OUTPUT_CSV}.")
        if "CPG" not in OUTPUT_CSV and os.path.exists("CPG"):
            try:
                shutil.copy(OUTPUT_CSV, os.path.join("CPG", os.path.basename(OUTPUT_CSV)))
            except Exception:
                pass
    else:
        print("No telemetry data recorded to save.")
        
    print(f"Summary Statistics:")
    print(f"  - Robot Mass:           {total_mass:.1f} kg (Realistic Human)")
    print(f"  - Peak Joint RPM:       {max_rpm_observed:.1f} RPM (Limit: ~60 RPM)")
    print(f"  - Peak Joint Torque:    {max_torque_observed:.1f} Nm (Limit: 240 Nm)")
    print(f"  - Peak Actuator Power:  {max_power_observed:.1f} W (Limit: 500 W)")
    print(f"  - Total Steps Walked:   {step_count}")
    print(f"  - Forward Displacement: {data.xpos[torso_body_id, 0]:.2f} m")
    print(f"  - Fallen:               {fallen}")
    print("=" * 65)
