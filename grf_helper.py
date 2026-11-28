import mujoco
import numpy as np

def get_foot_grf(model, data):
    lf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot")
    rf_gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot")
    
    fz_L = 0.0
    fz_R = 0.0
    for c in range(data.ncon):
        con = data.contact[c]
        c_force = np.zeros(6)
        mujoco.mj_contactForce(model, data, c, c_force)
        # c_force[0] is contact normal force
        if con.geom1 == lf_gid or con.geom2 == lf_gid:
            fz_L += c_force[0]
        elif con.geom1 == rf_gid or con.geom2 == rf_gid:
            fz_R += c_force[0]
    return fz_L, fz_R
