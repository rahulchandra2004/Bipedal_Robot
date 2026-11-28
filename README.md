# Bipedal Robot: Coupled Phase-Manifold Control vs. Finite-State Keyframe Interpolation

Controlled MuJoCo physics benchmark comparing a **15-state keyframe finite-state machine (FSM)** baseline against a **continuous coupled Kuramoto–PCHIP central pattern generator (CPG)** on an identical **70.8 kg, 12-DOF anthropomorphic humanoid**.

---

## Architecture Overview

### Shared 12-DOF Anthropomorphic Plant (`biped.xml`)
- **Total Body Mass:** 70.8 kg (torso 20.0 kg, pelvis 15.0 kg, thighs 2 x 8.0 kg, shins 2 x 6.0 kg, feet 2 x 1.5 kg, 12 actuator housings x 0.4 kg)
- **Geometry:** 0.40 m thigh, 0.40 m shin, 0.26 x 0.11 x 0.05 m flat feet, IMU sensor suite on the torso (`imu_site`)
- **Physics & Actuators:** Semi-implicit Euler + Newton solver (`dt = 0.001 s`), rotor armature `0.06 kg*m^2`, joint damping `2.0 N*s/rad`, viscoelastic contact compliance (`solref="0.015 1"`, `solimp="0.9 0.95 0.001 0.5 2"`, friction `[1.2, 0.10, 0.005]`), peak gear ratings `[80, 160, 220, 240, 160, 120] Nm`, and `500 W` per-joint mechanical power envelope

### Control Architectures
1. **Discrete FSM Baseline (`Walk with FSM.py`)**
   - Sequences 11 static keyframes across a 15-state sequential automaton (`0, 1, 10, 2, 90, 91, 99` plus 8 cyclic walking states) with CoM-over-foot projection gating (`+/- 0.05 m`) and cubic Hermite blending.
   - Step-switches ankle pitch PD gains between `(1800, 200)` in stance and `(400, 35)` in swing with hard torque/power clipping.
2. **Continuous Coupled CPG (`Walk with CPG.py`)**
   - **Coupled Kuramoto Oscillators:** Anti-phase limb phase synchronization (`kappa = 6.0 rad/s`, `k_com = 0.05 rad/s`, nominal period `T_cycle = 2.68 s`) modulated by a dual-Gaussian CoM-margin sigmoid `s(t)` in `[0.20, 1.0]`.
   - **Periodic C1 Kinematic Manifold:** 10-node periodically padded Fritsch-Carlson monotonic `PchipInterpolator` splines calibrated to OpenSim adult walking kinematics plus dwell-cosine coronal weight transfer.
   - **Smooth Impedance & Soft Saturation:** 4-piece raised-cosine stance weighting `w(phi)` interpolating ankle and proximal joint stiffness continuously, paired with C1 hyperbolic-tangent torque-speed power limiting and vestibular PD posture regulation.

---

## Steady-State Benchmark Results (`t in [5.0, 25.0] s`, 500 Hz)

| Metric | FSM Baseline | Continuous CPG | Change |
| :--- | :---: | :---: | :---: |
| Forward Walking Velocity (`v_x`) | `0.152 m/s` | `0.150 m/s` | `-1.3%` |
| Walking Cadence | `42.0 steps/min` | `36.0 steps/min` | `-14.3%` |
| Mean Stride Length | `0.433 m` | `0.499 m` | `+15.2%` |
| Cyclogram 2D RMSE vs. OpenSim IK | `5.61 deg` | `5.73 deg` | `+2.1%` |
| MoCap Corridor Coverage (`+/- 4.5 deg`) | `72.0%` | `72.0%` | `0.0%` |
| Peak Swing Knee Flexion | `58.4 deg` | `57.3 deg` | `-1.9%` |
| Stance Parasitic Ankle Work (`W_para`) | `128.54 J` | `14.90 J` | **`-88.4%`** |
| Late-Stance Push-Off Peak Power (`P_push`) | `+1.8 W` | `+36.0 W` | **`20.0x`** |
| Mechanical Cost of Transport (`CoT`) | `2.97` | `1.62` | **`-45.5%`** |
| Vestibular Pitch Std. Dev. (`sigma_theta`) | `0.0280 rad` | `0.0174 rad` | **`-37.9%`** |
| Vestibular Pitch RMS (`theta_RMS`) | `0.0289 rad` | `0.0348 rad` | `+20.4%` |
| CoM Vertical Excursion (`Z_p2p`) | `1.61 cm` | `2.94 cm` | `+82.6%` |
| Knee Torque Jerk PSD Attenuation (`> 5 Hz`) | `0.00 dB` (Ref.) | **`6.31 dB`** | `-` |
| Knee Torque Jerk PSD Attenuation (`> 10 Hz`) | `0.00 dB` (Ref.) | **`6.83 dB`** | `-` |

---

## Repository Structure

```text
.
├── biped.xml                        # Shared 12-DOF, 70.8 kg MuJoCo humanoid plant
├── Walk with FSM.py                 # 15-state keyframe FSM baseline controller
├── Walk with CPG.py                 # Continuous Kuramoto-PCHIP CPG controller
├── compute_benchmark_metrics.py     # Quantitative spatiotemporal, energetic, and Welch PSD evaluator
├── grf_helper.py                    # Vertical ground reaction force helper
├── benchmark_metrics.json           # Aggregated steady-state FSM vs. CPG metrics
├── requirements.txt                 # Python dependencies
├── human_data/
│   └── download_human_gait_data.py  # Downloads OpenSim/Winter human walking reference datasets
└── Graphs/
    ├── generate_all_graphs.py       # Runs benchmark computation and plotting scripts
    ├── generate_paper_visuals.py    # Renders 12-DOF plant diagram and MuJoCo gait filmstrip
    ├── export_paper_figures.py      # Exports cyclogram, ankle power, Welch PSD, and pitch plots
    └── plot_*.py                    # Standalone plotting scripts for individual analyses
```

---

## Quick Start

### 1. Environment Setup
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Controllers
Run interactively with the MuJoCo passive viewer (hold `UP ARROW` for FSM, automatic gait initiation for CPG) or headlessly for 25-second benchmark trials:

```bash
# Headless 25 s simulations (writes telemetry logs locally; ignored by git)
python "Walk with FSM.py" --headless 25.0
python "Walk with CPG.py" --headless 25.0

# Interactive 3D viewer
python "Walk with FSM.py"
python "Walk with CPG.py"
```

### 3. Evaluate Metrics & Generate Plots
```bash
# Download OpenSim subject01 & Winter normative human reference datasets
python human_data/download_human_gait_data.py

# Compute quantitative metrics (updates benchmark_metrics.json)
python compute_benchmark_metrics.py

# Generate analysis visualizations
python Graphs/generate_all_graphs.py
```
