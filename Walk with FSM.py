"""
Walk With FSM — Realistic Humanoid Dynamics & State-Machine Walking Controller
==============================================================================
Realistic Parameters:
  - Total Mass: 70.8 kg (matches average adult human / full-size biped)
  - Standing Height: ~1.72 m (torso top ~1.45 m + head ~0.27 m)
  - Realistic Actuators: Peak torques (80-240 Nm), back-EMF / power curves (P_max = 500W/joint)
  - Joint Speeds: Realistic human gait RPM (20-45 RPM, bounded by motor limits)
  - Real-world Damping: 2.0 N*s/rad (not artificial 20 N*s/rad)
  - Full Mechanical Power Tracking: Instantaneous power per joint & total power (Watts)
  - Active Balance: Gyro-based active ankle stabilization
  - Momentum Transfer: Smooth lateral weight shift tuned for 70.8 kg mass
  - Robust CSV Telemetry: Guaranteed save on window close or Ctrl+C to 'telemetry_fsm.csv'

Keyboard Controls:
  - UP ARROW: Walk forward (or auto-walk if keyboard library is unavailable)
  - Release : Stand still / idle (smooth settling into balanced double-support stance)
"""
import mujoco
import os
try:
    import mujoco.viewer
    HAS_VIEWER = True
except (ImportError, AttributeError):
    HAS_VIEWER = False
import numpy as np
import time
import csv
import math
import collections
import sys

try:
    import keyboard
    HAS_KEYBOARD = True
except ImportError:
    HAS_KEYBOARD = False

# ==========================================================
# CONFIGURATION & OUTPUT
# ==========================================================
PLAYBACK_SPEED = 1.0

HEADLESS = False
DURATION = 25.0
OUTPUT_CSV = "telemetry_fsm.csv"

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
    elif not args[i].startswith("--"):
        OUTPUT_CSV = args[i]
    i += 1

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


# ==========================================================
# LOAD MODEL
# ==========================================================
xml_candidates = ["biped.xml", os.path.join(os.path.dirname(os.path.abspath(__file__)), "biped.xml"), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "biped.xml")]
xml_path = "biped.xml"
for c in xml_candidates:
    if os.path.exists(c):
        xml_path = c
        break
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

total_mass = float(sum(model.body_mass))

joint_names = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee_pitch", "left_ankle_pitch", "left_ankle_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee_pitch", "right_ankle_pitch", "right_ankle_roll"
]

def get_body_id(name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)

def get_torso_height():
    return float(data.xpos[get_body_id("torso"), 2])

def get_com_y():
    return float(data.subtree_com[get_body_id("torso"), 1])

def get_foot_y(side):
    name = "left_foot_link" if side == 'L' else "right_foot_link"
    return float(data.xpos[get_body_id(name), 1])

# ==========================================================
# GAIT PARAMETERS & KEYFRAMES
# ==========================================================
angle = 0.15

sit = {
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -1.0, "left_knee_pitch": 1.8, "left_ankle_pitch": -0.8, "left_ankle_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -1.0, "right_knee_pitch": 1.8, "right_ankle_pitch": -0.8, "right_ankle_roll": 0.0
}

stand = {
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -0.15, "left_knee_pitch": 0.3, "left_ankle_pitch": -0.15, "left_ankle_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -0.15, "right_knee_pitch": 0.3, "right_ankle_pitch": -0.15, "right_ankle_roll": 0.0
}

lean_L_initial = {
    "left_hip_yaw": 0.0, "left_hip_roll": -angle, "left_hip_pitch": -0.15, "left_knee_pitch": 0.3, "left_ankle_pitch": -0.15, "left_ankle_roll": angle,
    "right_hip_yaw": 0.0, "right_hip_roll": -angle, "right_hip_pitch": -0.15, "right_knee_pitch": 0.3, "right_ankle_pitch": -0.15, "right_ankle_roll": angle
}

lift_R = {
    "left_hip_yaw": 0.0, "left_hip_roll": -angle, "left_hip_pitch": -0.15, "left_knee_pitch": 0.3, "left_ankle_pitch": -0.15, "left_ankle_roll": angle,
    "right_hip_yaw": 0.0, "right_hip_roll": -angle, "right_hip_pitch": -0.8, "right_knee_pitch": 1.2, "right_ankle_pitch": -0.4, "right_ankle_roll": angle
}

plant_R = {
    "left_hip_yaw": 0.0, "left_hip_roll": -angle, "left_hip_pitch": -0.15, "left_knee_pitch": 0.3, "left_ankle_pitch": -0.15, "left_ankle_roll": angle,
    "right_hip_yaw": 0.0, "right_hip_roll": -angle, "right_hip_pitch": -0.5, "right_knee_pitch": 0.3, "right_ankle_pitch": 0.2, "right_ankle_roll": angle
}

center_R = {
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": 0.025, "left_knee_pitch": 0.15, "left_ankle_pitch": -0.175, "left_ankle_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -0.325, "right_knee_pitch": 0.3, "right_ankle_pitch": 0.025, "right_ankle_roll": 0.0
}

lean_R = {
    "left_hip_yaw": 0.0, "left_hip_roll": angle, "left_hip_pitch": 0.20, "left_knee_pitch": 0.0, "left_ankle_pitch": -0.20, "left_ankle_roll": -angle,
    "right_hip_yaw": 0.0, "right_hip_roll": angle, "right_hip_pitch": -0.15, "right_knee_pitch": 0.3, "right_ankle_pitch": -0.15, "right_ankle_roll": -angle
}

lift_L = {
    "left_hip_yaw": 0.0, "left_hip_roll": angle, "left_hip_pitch": -0.8, "left_knee_pitch": 1.2, "left_ankle_pitch": -0.4, "left_ankle_roll": -angle,
    "right_hip_yaw": 0.0, "right_hip_roll": angle, "right_hip_pitch": -0.15, "right_knee_pitch": 0.3, "right_ankle_pitch": -0.15, "right_ankle_roll": -angle
}

plant_L = {
    "left_hip_yaw": 0.0, "left_hip_roll": angle, "left_hip_pitch": -0.5, "left_knee_pitch": 0.3, "left_ankle_pitch": 0.2, "left_ankle_roll": -angle,
    "right_hip_yaw": 0.0, "right_hip_roll": angle, "right_hip_pitch": -0.15, "right_knee_pitch": 0.3, "right_ankle_pitch": -0.15, "right_ankle_roll": -angle
}

center_L = {
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -0.325, "left_knee_pitch": 0.3, "left_ankle_pitch": 0.025, "left_ankle_roll": 0.0,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": 0.025, "right_knee_pitch": 0.15, "right_ankle_pitch": -0.175, "right_ankle_roll": 0.0
}

lean_L = {
    "left_hip_yaw": 0.0, "left_hip_roll": -angle, "left_hip_pitch": -0.15, "left_knee_pitch": 0.3, "left_ankle_pitch": -0.15, "left_ankle_roll": angle,
    "right_hip_yaw": 0.0, "right_hip_roll": -angle, "right_hip_pitch": 0.20, "right_knee_pitch": 0.0, "right_ankle_pitch": -0.20, "right_ankle_roll": angle
}

# ==========================================
# STATE MACHINE TIMING
# ==========================================
state = 0
state_start = 0.0
step_count = 0
walk_mode = "idle"

MIN_DURATIONS = {
    0: 0.5,
    1: 1.0,     # stand up
    10: 999,    # idle (wait for key input)
    2: 1.2,     # initial shift
    3: 0.30,    # lift right
    4: 0.20,    # plant right
    50: 0.42,   # smooth momentum transfer to center
    51: 0.42,   # smooth shift over right foot
    6: 0.30,    # lift left
    7: 0.20,    # plant left
    80: 0.42,   # smooth momentum transfer to center
    81: 0.42,   # smooth shift over left foot
    90: 1.0,    # settle from right lean
    91: 1.0,    # settle from left lean
    99: 999,    # fallen
}

# ==========================================
# KEYBOARD INPUT
# ==========================================
key_up = False

def update_keys():
    global key_up
    if HEADLESS or not HAS_KEYBOARD:
        key_up = True
        return
    try:
        key_up = keyboard.is_pressed('up')
    except Exception:
        pass

# ==========================================
# HELPERS
# ==========================================
def quat_to_euler(q):
    w, x, y, z = q
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw

def get_imu_data():
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_quat")
    adr = model.sensor_adr[sensor_id]
    quat = data.sensordata[adr:adr+4]
    return quat_to_euler(quat)

unwrapped_yaw = 0.0
last_raw_yaw = None

def update_yaw():
    global unwrapped_yaw, last_raw_yaw
    _, _, raw_yaw = get_imu_data()
    if last_raw_yaw is None:
        last_raw_yaw = raw_yaw
        unwrapped_yaw = raw_yaw
        return
    diff = raw_yaw - last_raw_yaw
    if diff > np.pi: diff -= 2*np.pi
    elif diff < -np.pi: diff += 2*np.pi
    unwrapped_yaw += diff
    last_raw_yaw = raw_yaw

def check_com_over_foot(side, threshold=0.05):
    torso_id = get_body_id("torso")
    com_pos = data.subtree_com[torso_id]
    if side == 'L':
        foot_pos = data.geom("left_foot").xpos
    else:
        foot_pos = data.geom("right_foot").xpos
        
    dx = com_pos[0] - foot_pos[0]
    dy = com_pos[1] - foot_pos[1]
    
    yaw = unwrapped_yaw
    local_y = -dx * np.sin(yaw) + dy * np.cos(yaw)

    if side == 'L':
        return local_y > -threshold
    else:
        return local_y < threshold

def is_fallen():
    roll, pitch, _ = get_imu_data()
    return abs(roll) > 0.8 or abs(pitch) > 0.8

# ==========================================
# POSE LOOKUP
# ==========================================
def get_forward_poses(st):
    if st == 2: return stand, lean_L_initial
    if st == 3: return (lean_L_initial if step_count == 0 else lean_L), lift_R
    if st == 4: return lift_R, plant_R
    if st == 50: return plant_R, center_R
    if st == 51: return center_R, lean_R
    if st == 6: return lean_R, lift_L
    if st == 7: return lift_L, plant_L
    if st == 80: return plant_L, center_L
    if st == 81: return center_L, lean_L
    if st == 90: return lean_R, stand
    if st == 91: return lean_L, stand
    return stand, stand

def get_poses_for_state(st):
    if st == 0: return sit, sit
    if st == 1: return sit, stand
    if st == 10: return stand, stand
    return get_forward_poses(st)

# ==========================================
# INITIAL SITTING POSE
# ==========================================
def apply_sitting_pose():
    data.qpos[2] = 0.90
    for jn in joint_names:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        data.qpos[model.jnt_qposadr[jid]] = sit[jn]
    mujoco.mj_forward(model, data)

apply_sitting_pose()

# ==========================================
# PD GAINS (Tuned for 70.8 kg Humanoid Dynamics)
# ==========================================
KP = {"yaw": 1000, "roll": 2800, "hip": 2400, "knee": 3000, "ankle_pitch": 1800, "ankle_roll": 1800}
KD = {"yaw": 60, "roll": 380, "hip": 220, "knee": 260, "ankle_pitch": 200, "ankle_roll": 200}

def get_gains(name):
    if "yaw" in name: return 50.0, 5.0
    if "hip_roll" in name: return KP["roll"], KD["roll"]
    if "hip_pitch" in name: return KP["hip"], KD["hip"]
    if "knee" in name: return KP["knee"], KD["knee"]
    if "ankle_pitch" in name:
        if walk_mode == "forward":
            if "left" in name and state in [50, 51, 6]:
                return 400, 35
            if "right" in name and state in [80, 81, 3]:
                return 400, 35
        return KP["ankle_pitch"], KD["ankle_pitch"]
    if "ankle_roll" in name: return KP["ankle_roll"], KD["ankle_roll"]
    return 100, 10

PEAK_POWER_LIMIT = 500.0  # Max mechanical power envelope per joint (Watts)

# ==========================================
# SIMULATION INITIALIZATION
# ==========================================
print(f"[INFO] Realistic FSM Walking Controller Initialized.")
print(f"  Total Body Mass: {total_mass:.1f} kg (Real-world adult humanoid)")
print(f"  Shift Duration: {MIN_DURATIONS[50]:.2f}s, Actuator Power Limit: {PEAK_POWER_LIMIT} W/joint")
print(f"  Telemetry will be automatically saved to: {OUTPUT_CSV}")
print("=" * 65)
if HAS_KEYBOARD:
    print("  KEYBOARD CONTROLS: Hold [UP ARROW] to walk forward, release to stop.")
else:
    print("  Auto-walking forward continuously (keyboard module not detected).")
print("=" * 65)

telemetry_data = []
telemetry_headers = [
    "time", "state", "mode", "torso_x", "torso_y", "torso_z", 
    "torso_vx", "torso_vy", "torso_vz",
    "torso_roll", "torso_pitch", "torso_yaw",
    "torso_wx", "torso_wy", "torso_wz", "total_mech_power_w"
]
for jn in joint_names:
    telemetry_headers.extend([f"{jn}_pos_rad", f"{jn}_vel_rpm", f"{jn}_torque_nm", f"{jn}_power_w"])

start_time_sim = data.time
last_sim_time = data.time
last_print = 0.0

step_counter = 0
max_rpm_observed = 0.0
max_torque_observed = 0.0
max_power_observed = 0.0

try:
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

    with viewer_context as viewer:
        viewer.cam.lookat[:] = [0, 0, 0.8]
        viewer.cam.distance = 3.0
        viewer.cam.elevation = -15

        current_p1 = sit
        current_p2 = sit
        old_state = -1

        while viewer.is_running():
            step_start = time.time()
            update_yaw()

            # Reset detection
            if data.time < last_sim_time:
                print("Reset detected")
                apply_sitting_pose()
                start_time_sim = data.time
                state = 0
                state_start = 0.0
                step_count = 0
                walk_mode = "idle"
                current_p1 = sit
                current_p2 = sit
                old_state = -1
            last_sim_time = data.time

            elapsed = data.time - start_time_sim
            state_elapsed = elapsed - state_start
            min_dur = MIN_DURATIONS.get(state, 1.0)

            # Update keyboard every 10ms
            if step_counter % 10 == 0:
                update_keys()

            # Fall detection
            if state >= 2 and state not in [90, 91, 99] and is_fallen():
                print(f"  *** FALLEN at t={elapsed:.1f}s in state {state} mode={walk_mode} ***")
                state = 99

            # IDLE state handling
            if state == 10:
                if key_up:
                    walk_mode = "forward"
                    state = 2
                elif not HAS_KEYBOARD:
                    if state_elapsed > 1.0:
                        walk_mode = "forward"
                        state = 2

            # State transitions
            can_transition = state_elapsed >= min_dur
            com_threshold = 0.05
            
            if state == 2 and can_transition:
                if not check_com_over_foot('L', com_threshold):
                    can_transition = False
                    if state_elapsed > min_dur + 3.0: can_transition = True
            elif state == 51 and can_transition:
                if not check_com_over_foot('R', com_threshold):
                    can_transition = False
                    if state_elapsed > min_dur + 3.0: can_transition = True
            elif state == 81 and can_transition:
                if not check_com_over_foot('L', com_threshold):
                    can_transition = False
                    if state_elapsed > min_dur + 3.0: can_transition = True

            if can_transition and state not in [10, 99]:
                if state == 0: state = 1
                elif state == 1:
                    state = 10
                    walk_mode = "idle"
                elif state == 2: state = 3
                elif state == 3: state = 4
                elif state == 4:
                    state = 50
                    step_count += 1
                elif state == 50: state = 51
                elif state == 51:
                    state = 6 if (walk_mode == "forward" and key_up) else 90
                elif state == 6: state = 7
                elif state == 7:
                    state = 80
                    step_count += 1
                elif state == 80: state = 81
                elif state == 81:
                    state = 3 if (walk_mode == "forward" and key_up) else 91
                elif state in [90, 91]:
                    state = 10
                    walk_mode = "idle"
                    step_count = 0

            if state != old_state:
                state_start = elapsed
                if old_state != -1 and state not in [10, 90, 91]:
                    if state == 2:
                        print(f"  t={elapsed:.1f}s  IDLE->WALK_{walk_mode.upper()}")
                    else:
                        print(f"  t={elapsed:.1f}s  {old_state}->{state}  mode={walk_mode}  steps={step_count}")
                elif state in [90, 91]:
                    print(f"  t={elapsed:.1f}s  SETTLING")
                elif state == 10 and old_state != -1 and old_state != 1:
                    print(f"  t={elapsed:.1f}s  IDLE (stopped walking)")
                    
                current_p1 = current_p2
                if state != 99:
                    _, current_p2 = get_poses_for_state(state)
                old_state = state

            # Compute target pose
            if state == 99:
                p1, p2 = stand, stand
                alpha = 1.0
            else:
                p1 = current_p1
                p2 = current_p2
                alpha = float(np.clip(state_elapsed / min_dur, 0.0, 1.0))
                alpha = 3 * alpha**2 - 2 * alpha**3

            target_pose = {}
            for jn in joint_names:
                target_pose[jn] = (1.0 - alpha) * p1[jn] + alpha * p2[jn]

            # Active Balance & Step Regulation
            vx, vy = data.qvel[0], data.qvel[1]
            roll_imu, pitch_imu, _ = get_imu_data()
            gyro_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_gyro")
            gyro_adr = model.sensor_adr[gyro_id]
            pitch_rate = data.sensordata[gyro_adr + 1]
            roll_rate = data.sensordata[gyro_adr]
            yaw_rate = data.sensordata[gyro_adr + 2]
            
            # Forward pitch regulation targeting +0.055 rad (steady forward lean)
            target_pitch = 0.055
            pitch_err = pitch_imu - target_pitch
            pitch_corr = 0.30 * pitch_err + 0.045 * pitch_rate
            pitch_corr = np.clip(pitch_corr, -0.10, 0.10)
            
            # Active coronal roll PD stabilization on both hips
            roll_corr = -0.30 * roll_imu - 0.06 * roll_rate
            roll_corr = np.clip(roll_corr, -0.06, 0.06)
            
            # Forward step adjustment based on forward velocity
            pitch_step_adj = np.clip(-0.06 * (vx - 0.30), -0.05, 0.05)
            
            # Active yaw heading correction
            yaw_corr = np.clip(+0.5 * unwrapped_yaw + 0.05 * yaw_rate, -0.08, 0.08)
            
            if state in [3, 4, 50, 51]:
                target_pose["left_ankle_pitch"] += pitch_corr
                target_pose["left_hip_pitch"] += 0.40 * pitch_corr
                target_pose["left_hip_roll"] += roll_corr
                target_pose["left_hip_yaw"] += yaw_corr
                if state in [3, 4]:
                    target_pose["right_hip_pitch"] += pitch_step_adj
                elif state in [50, 51]:
                    target_pose["right_hip_roll"] += roll_corr
            elif state in [6, 7, 80, 81]:
                target_pose["right_ankle_pitch"] += pitch_corr
                target_pose["right_hip_pitch"] += 0.40 * pitch_corr
                target_pose["right_hip_roll"] += roll_corr
                target_pose["right_hip_yaw"] += yaw_corr
                if state in [6, 7]:
                    target_pose["left_hip_pitch"] += pitch_step_adj
                elif state in [80, 81]:
                    target_pose["left_hip_roll"] += roll_corr

            # Control loop with real-world power & torque envelope
            step_joint_rpms = []
            step_joint_torques = []
            step_joint_powers = []
            total_step_mech_power = 0.0

            for actuator_id, joint_name in enumerate(joint_names):
                jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
                qpos_addr = model.jnt_qposadr[jid]
                qvel_addr = model.jnt_dofadr[jid]

                current_pos = data.qpos[qpos_addr]
                current_vel = data.qvel[qvel_addr]
                target_pos = target_pose[joint_name]

                kp, kd = get_gains(joint_name)
                desired_torque = kp * (target_pos - current_pos) - kd * current_vel
                gear = model.actuator_gear[actuator_id, 0]

                # 1. Gearbox peak torque rating limit
                torque = np.clip(desired_torque, -gear, gear)

                # 2. Electric Motor Torque-Speed Power Curve: P = tau * omega <= P_max
                omega = abs(current_vel)
                if omega > 0.1:
                    max_torque_from_power = PEAK_POWER_LIMIT / omega
                    torque = np.clip(torque, -max_torque_from_power, max_torque_from_power)

                data.ctrl[actuator_id] = torque / gear

                rpm = current_vel * 60.0 / (2 * math.pi)
                actual_torque = data.ctrl[actuator_id] * gear
                power_w = actual_torque * current_vel
                total_step_mech_power += abs(power_w)

                step_joint_rpms.append(rpm)
                step_joint_torques.append(actual_torque)
                step_joint_powers.append(power_w)

                if abs(rpm) > max_rpm_observed: max_rpm_observed = abs(rpm)
                if abs(actual_torque) > max_torque_observed: max_torque_observed = abs(actual_torque)
                if abs(power_w) > max_power_observed: max_power_observed = abs(power_w)

            mujoco.mj_step(model, data)
            if not HEADLESS:
                viewer.sync()

            # Diagnostics (1Hz)
            if elapsed - last_print > 1.0 and state >= 2 and state not in [10, 99]:
                roll, pitch, _ = get_imu_data()
                print(f"    [diag] t={elapsed:.1f}s st={state} mode={walk_mode} roll={roll:.3f} pitch={pitch:.3f}")
                last_print = elapsed

            # Telemetry (500Hz)
            if step_counter % 2 == 0:
                roll, pitch, yaw = get_imu_data()
                torso_id = get_body_id("torso")
                vx, vy, vz = data.qvel[0:3]
                wx, wy, wz = data.qvel[3:6]
                row = [
                    elapsed, state, walk_mode,
                    data.xpos[torso_id, 0], data.xpos[torso_id, 1], data.xpos[torso_id, 2],
                    vx, vy, vz,
                    roll, pitch, yaw,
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
                remaining = (model.opt.timestep / PLAYBACK_SPEED) - (time.time() - step_start)
                if remaining > 0:
                    time.sleep(remaining)

except KeyboardInterrupt:
    print("\n[INFO] Simulation interrupted by user (Ctrl+C). Saving telemetry...")

finally:
    print("=" * 65)
    if telemetry_data:
        print(f"Writing telemetry file to: {OUTPUT_CSV}")
        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(telemetry_headers)
            writer.writerows(telemetry_data)
        print(f"  Successfully saved {len(telemetry_data)} telemetry records to {OUTPUT_CSV}.")
    else:
        print("  No telemetry data recorded to save.")

    print(f"  Summary Statistics:")
    print(f"    - Robot Mass:           {total_mass:.1f} kg (Realistic Human)")
    print(f"    - Peak Joint RPM:       {max_rpm_observed:.1f} RPM (Limit: ~60 RPM)")
    print(f"    - Peak Joint Torque:    {max_torque_observed:.1f} Nm (Limit: 240 Nm)")
    print(f"    - Peak Actuator Power:  {max_power_observed:.1f} W (Limit: 500 W)")
    print(f"    - Total Steps Walked:   {step_count}")
    print("=" * 65)

if "FSM" in OUTPUT_CSV and os.path.exists(".."):
    try:
        import shutil
        shutil.copy(OUTPUT_CSV, os.path.join("..", os.path.basename(OUTPUT_CSV)))
    except Exception:
        pass
if "FSM" not in OUTPUT_CSV and os.path.exists("FSM"):
    try:
        import shutil
        shutil.copy(OUTPUT_CSV, os.path.join("FSM", os.path.basename(OUTPUT_CSV)))
    except Exception:
        pass
