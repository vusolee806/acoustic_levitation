# scripts/verify_straight_line_control.py

import os
import sys
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mujoco
import mujoco.viewer
from PIL import Image

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HemisAcoustic.physics.acoustic_force_hemi import HemisphereAcousticSolver


def generate_straight_line_trajectory(
    start_pos, target_pos, speed=0.03, dt_ctrl=0.005, hold_start=0.15, hold_end=0.25
):
    """
    Traditional straight-line planner:
    1. Hold trap at start_pos so the ball settles at vertical equilibrium.
    2. Move linearly at constant velocity along the exact straight line to target_pos.
    3. Hold trap at target_pos to confirm stable levitation.
    """
    start_pos = np.asarray(start_pos, dtype=np.float64)
    target_pos = np.asarray(target_pos, dtype=np.float64)

    dist = np.linalg.norm(target_pos - start_pos)
    n_hold_start = int(round(hold_start / dt_ctrl))
    n_move = max(2, int(np.ceil((dist / speed) / dt_ctrl)))
    n_hold_end = int(round(hold_end / dt_ctrl))

    alphas = np.linspace(0.0, 1.0, n_move)
    move_pts = start_pos[None, :] + alphas[:, None] * (target_pos - start_pos)[None, :]

    path = np.vstack([
        np.repeat(start_pos[None, :], n_hold_start, axis=0),
        move_pts,
        np.repeat(target_pos[None, :], n_hold_end, axis=0),
    ])
    times = np.arange(len(path)) * dt_ctrl
    return path, times


def compute_moving_slices(solver, x_act, trap_pos, half_span=0.018, res=35):
    """
    Computes local moving windows centered on trap_pos:
      - XY slice of Acoustic Pressure |p| at z = trap_pos[2]
      - XZ slice of Gor'kov Potential U  at y = trap_pos[1]
    """
    xs = np.linspace(trap_pos[0] - half_span, trap_pos[0] + half_span, res)
    ys = np.linspace(trap_pos[1] - half_span, trap_pos[1] + half_span, res)
    zs = np.linspace(trap_pos[2] - half_span, trap_pos[2] + half_span, res)

    # XY grid for Pressure |p|
    X_xy, Y_xy = np.meshgrid(xs, ys)
    Z_xy = np.full_like(X_xy, trap_pos[2])
    pts_xy = torch.tensor(
        np.stack([X_xy.ravel(), Y_xy.ravel(), Z_xy.ravel()], axis=-1), dtype=torch.float32
    )
    P_xy = solver.compute_pressure(pts_xy, x_act).reshape(res, res).numpy()

    # XZ grid for Gor'kov U
    X_xz, Z_xz = np.meshgrid(xs, zs)
    Y_xz = np.full_like(X_xz, trap_pos[1])
    pts_xz = torch.tensor(
        np.stack([X_xz.ravel(), Y_xz.ravel(), Z_xz.ravel()], axis=-1), dtype=torch.float32
    )
    U_xz = solver.compute_gorkov_potential(pts_xz, x_act).reshape(res, res).numpy()

    return (X_xy * 1000, Y_xy * 1000, P_xy), (X_xz * 1000, Z_xz * 1000, U_xz)


# =============================================================================
# MUJOCO 3D VIEWER OVERLAY HELPERS
# =============================================================================

def _add_sphere(scn, pos, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def _add_capsule(scn, p1, p2, radius, rgba):
    if scn.ngeom >= scn.maxgeom:
        return
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    if np.linalg.norm(p2 - p1) < 1e-7:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_CAPSULE, float(radius), p1, p2)
    scn.ngeom += 1


def configure_viewer_camera(viewer, start_pos, target_pos):
    """Centers the MuJoCo camera nicely on the hemispherical bowl and trajectory."""
    mid = 0.5 * (np.asarray(start_pos) + np.asarray(target_pos))
    viewer.cam.lookat[:] = [mid[0], mid[1], min(mid[2], 0.0) - 0.015]
    viewer.cam.distance = 0.24
    viewer.cam.elevation = -20.0
    viewer.cam.azimuth = 130.0


def update_mujoco_overlays(viewer, start_pos, target_pos, trap_pos, real_path, dropped):
    """Draws setup line, start/target/trap markers, and real ball trail inside MuJoCo 3D."""
    scn = viewer.user_scn
    scn.ngeom = 0

    # 1. Setup straight line (blue)
    _add_capsule(scn, start_pos, target_pos, radius=0.00045, rgba=[0.15, 0.55, 1.0, 0.85])

    # 2. Start marker (green translucent) & Target marker (gold translucent)
    _add_sphere(scn, start_pos, radius=0.0020, rgba=[0.1, 0.85, 0.2, 0.35])
    _add_sphere(scn, target_pos, radius=0.0024, rgba=[1.0, 0.85, 0.0, 0.55])

    # 3. Moving acoustic trap center (bright lime if trapped, orange if dropped)
    trap_rgba = [1.0, 0.4, 0.0, 0.55] if dropped else [0.2, 1.0, 0.3, 0.45]
    _add_sphere(scn, trap_pos, radius=0.0026, rgba=trap_rgba)

    # 4. Real ball trajectory trail (red segments, downsampled to keep render fast)
    n_pts = len(real_path)
    if n_pts >= 2:
        stride = max(1, n_pts // 80)
        pts = real_path[::stride]
        if not np.allclose(pts[-1], real_path[-1]):
            pts = pts + [real_path[-1]]
        for k in range(len(pts) - 1):
            _add_capsule(scn, pts[k], pts[k + 1], radius=0.0005, rgba=[1.0, 0.15, 0.15, 0.9])


# =============================================================================
# SIMULATION RUNNER
# =============================================================================

def run_case(
    case_name,
    start_pos,
    target_pos,
    p0=4.5,
    speed=0.03,
    dt_ctrl=0.005,
    render_mujoco=True,
    playback_speed=0.5,
    end_pause_sec=1.5,
    live_heatmap=False,
    animation_name=None,
):
    """
    Simulates a straight-line move in MuJoCo using Naive Twin-Trap radiation forces.
      - render_mujoco=True : launches interactive 3D MuJoCo viewer with live trajectory overlays
      - playback_speed     : 1.0 = real time, 0.5 = 2x slow-motion for clearer observation
      - live_heatmap=True  : also plots moving 2D XY/XZ acoustic heatmaps (slower on CPU)
    """
    xml_path = os.path.join(PROJECT_ROOT, "HemisAcoustic", "assets", "mujoco_levitator.xml")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)
    solver = HemisphereAcousticSolver(mj_model, p0=p0)

    start_pos = np.asarray(start_pos, dtype=np.float64)
    target_pos = np.asarray(target_pos, dtype=np.float64)

    start_sf = solver.estimate_max_upward_force(start_pos) / solver.mg
    target_sf = solver.estimate_max_upward_force(target_pos) / solver.mg
    print(f"\n==================== {case_name} ====================")
    print(f"  Start : {start_pos*1000} mm  (Fz_max / mg = {start_sf:.2f}x)")
    print(f"  Target: {target_pos*1000} mm  (Fz_max / mg = {target_sf:.2f}x)")

    # Locate test_ball in MuJoCo
    ball_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "test_ball")
    ball_jnt_id = mj_model.body_jntadr[ball_body_id]
    qpos_adr = mj_model.jnt_qposadr[ball_jnt_id]
    qvel_adr = mj_model.jnt_dofadr[ball_jnt_id]

    mj_data.qpos[qpos_adr : qpos_adr + 3] = start_pos
    mj_data.qvel[qvel_adr : qvel_adr + 6] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    setup_path, times = generate_straight_line_trajectory(
        start_pos, target_pos, speed=speed, dt_ctrl=dt_ctrl
    )

    substeps = max(1, int(round(dt_ctrl / mj_model.opt.timestep)))
    c_damp = 1.5e-5

    real_path = []
    fz_log = []
    dropped = False
    drop_idx = None

    viewer = None
    if render_mujoco:
        viewer = mujoco.viewer.launch_passive(mj_model, mj_data)
        configure_viewer_camera(viewer, start_pos, target_pos)
        with viewer.lock():
            update_mujoco_overlays(viewer, start_pos, target_pos, start_pos, [start_pos], False)
        viewer.sync()
        time.sleep(0.5)  # Brief pause so you see the initial setup clearly

    if live_heatmap:
        frames = []
        plt.ion()
        fig, (ax_xy, ax_xz) = plt.subplots(1, 2, figsize=(13.5, 5.5))
        fig.suptitle(f"{case_name} — Live Moving Acoustic Field (Naive Twin-Trap)", fontsize=12)

    try:
        for step_idx, trap_pos in enumerate(setup_path):
            if viewer is not None and not viewer.is_running():
                print("  [i] MuJoCo viewer closed by user.")
                break

            t_wall_start = time.perf_counter()

            # Solve Naive + Twin-Trap phases ONCE per control step
            x_act = solver.solve_phases_naive(trap_pos, twin_trap=True)

            # Advance MuJoCo by exact dt_ctrl
            last_F = np.zeros(3)
            if viewer is not None:
                with viewer.lock():
                    for _ in range(substeps):
                        ball_pos = mj_data.qpos[qpos_adr : qpos_adr + 3].copy()
                        ball_vel = mj_data.qvel[qvel_adr : qvel_adr + 3].copy()
                        F_rad = solver.compute_radiation_force_from_phases(ball_pos, x_act)
                        F_damp = -c_damp * ball_vel
                        mj_data.xfrc_applied[ball_body_id, :3] = F_rad + F_damp
                        mj_data.xfrc_applied[ball_body_id, 3:] = 0.0
                        mujoco.mj_step(mj_model, mj_data)
                        last_F = F_rad
                    ball_pos = mj_data.qpos[qpos_adr : qpos_adr + 3].copy()
            else:
                for _ in range(substeps):
                    ball_pos = mj_data.qpos[qpos_adr : qpos_adr + 3].copy()
                    ball_vel = mj_data.qvel[qvel_adr : qvel_adr + 3].copy()
                    F_rad = solver.compute_radiation_force_from_phases(ball_pos, x_act)
                    F_damp = -c_damp * ball_vel
                    mj_data.xfrc_applied[ball_body_id, :3] = F_rad + F_damp
                    mj_data.xfrc_applied[ball_body_id, 3:] = 0.0
                    mujoco.mj_step(mj_model, mj_data)
                    last_F = F_rad
                ball_pos = mj_data.qpos[qpos_adr : qpos_adr + 3].copy()

            real_path.append(ball_pos)
            fz_log.append(last_F[2])

            # Detect drop
            if (not dropped) and (
                (trap_pos[2] - ball_pos[2] > 0.012) or (np.linalg.norm(ball_pos - trap_pos) > 0.015)
            ):
                dropped = True
                drop_idx = step_idx
                print(
                    f"  [!] DROP DETECTED at step {step_idx} (t={times[step_idx]:.2f}s), "
                    f"trap={trap_pos*1000} mm, ball={ball_pos*1000} mm"
                )

            # Sync MuJoCo 3D viewer and pace playback speed
            if viewer is not None:
                with viewer.lock():
                    update_mujoco_overlays(viewer, start_pos, target_pos, trap_pos, real_path, dropped)
                viewer.sync()
                if playback_speed > 0 and not live_heatmap:
                    target_dt = dt_ctrl / playback_speed
                    remain = target_dt - (time.perf_counter() - t_wall_start)
                    if remain > 0:
                        time.sleep(remain)

            # Update live moving 2D heatmap every 5 control steps
            if live_heatmap and (step_idx % 5 == 0 or step_idx == len(setup_path) - 1 or step_idx == drop_idx):
                (X_xy, Y_xy, P_xy), (X_xz, Z_xz, U_xz) = compute_moving_slices(
                    solver, x_act, trap_pos, half_span=0.018, res=33
                )
                hist = np.array(real_path) * 1000.0
                setup_mm = setup_path * 1000.0
                tp_mm = trap_pos * 1000.0
                bp_mm = ball_pos * 1000.0

                ax_xy.clear()
                ax_xz.clear()

                # Left: Moving XY Pressure Heatmap (square world frame)
                ax_xy.contourf(X_xy, Y_xy, P_xy, levels=22, cmap="inferno")
                ax_xy.plot(setup_mm[:, 0], setup_mm[:, 1], "w--", lw=1.4, label="Setup Straight Line")
                ax_xy.plot(hist[:, 0], hist[:, 1], "c-", lw=2.0, label="Real Ball Path")
                ax_xy.scatter(tp_mm[0], tp_mm[1], color="lime", marker="+", s=130, lw=2, label="Trap Center")
                ax_xy.scatter(bp_mm[0], bp_mm[1], color="cyan", edgecolors="black", s=85, label="Ball (MuJoCo)")
                ax_xy.scatter(*setup_mm[-1, :2], marker="*", color="gold", s=100, label="Target")

                cx = 0.5 * (setup_mm[:, 0].min() + setup_mm[:, 0].max())
                cy = 0.5 * (setup_mm[:, 1].min() + setup_mm[:, 1].max())
                half_box = 0.5 * max(
                    setup_mm[:, 0].max() - setup_mm[:, 0].min(),
                    setup_mm[:, 1].max() - setup_mm[:, 1].min(),
                ) + 18.0
                ax_xy.set_xlim(cx - half_box, cx + half_box)
                ax_xy.set_ylim(cy - half_box, cy + half_box)
                ax_xy.set_aspect("equal", adjustable="box")

                lag_xy_mm = np.linalg.norm(bp_mm[:2] - tp_mm[:2])
                ax_xy.set_title(
                    f"XY pressure and trajectory (t={mj_data.time:.3f} s)\n"
                    f"XY tracking error {lag_xy_mm:.2f} mm | Status: {'DROPPED' if dropped else 'TRAPPED'}"
                )
                ax_xy.set_xlabel("X (mm)")
                ax_xy.set_ylabel("Y (mm)")
                ax_xy.legend(loc="upper right", fontsize=8)

                # Right: Moving XZ Gor'kov Potential Heatmap
                ax_xz.contourf(X_xz, Z_xz, U_xz * 1e6, levels=22, cmap="viridis")
                ax_xz.plot(setup_mm[:, 0], setup_mm[:, 2], "w--", lw=1.4, label="Setup Straight Line")
                ax_xz.plot(hist[:, 0], hist[:, 2], "r-", lw=2.0, label="Real Ball Path")
                ax_xz.scatter(tp_mm[0], tp_mm[2], color="lime", marker="+", s=130, lw=2, label="Trap Center")
                ax_xz.scatter(bp_mm[0], bp_mm[2], color="red", edgecolors="white", s=85, label="Ball (MuJoCo)")
                ax_xz.set_xlim(tp_mm[0] - 18, tp_mm[0] + 18)
                ax_xz.set_ylim(tp_mm[2] - 18, tp_mm[2] + 18)
                ax_xz.set_title(f"XZ Gor'kov U (µJ) | Fz={last_F[2]*1e6:5.1f} µN vs mg={solver.mg*1e6:4.1f} µN")
                ax_xz.set_xlabel("X (mm)")
                ax_xz.set_ylabel("Z (mm)")
                ax_xz.legend(loc="upper right", fontsize=8)

                if animation_name:
                    fig.canvas.draw()
                    frame = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
                    frames.append(
                        frame.convert("RGB").resize((945, 385)).convert("P", palette=Image.Palette.ADAPTIVE)
                    )
                plt.pause(0.01)

            if dropped and ball_pos[2] < -0.10:
                break

        # Keep MuJoCo window visible briefly at the end of the run
        if viewer is not None and viewer.is_running() and end_pause_sec > 0:
            t_end = time.perf_counter() + end_pause_sec
            while time.perf_counter() < t_end and viewer.is_running():
                viewer.sync()
                time.sleep(0.03)
    finally:
        if viewer is not None:
            viewer.close()

    if live_heatmap:
        if animation_name and frames:
            output_dir = os.path.join(PROJECT_ROOT, "logs", "plots")
            os.makedirs(output_dir, exist_ok=True)
            frames[0].save(
                os.path.join(output_dir, animation_name),
                save_all=True,
                append_images=frames[1:],
                duration=100,
                loop=0,
            )
        plt.ioff()
        plt.close(fig)

    real_path = np.array(real_path)
    n = len(real_path)
    setup_trim = setup_path[:n]
    times_trim = times[:n]
    fz_log = np.array(fz_log)

    final_err_mm = np.linalg.norm(real_path[-1] - target_pos) * 1000.0
    final_xy_mm = np.linalg.norm(real_path[-1, :2] - target_pos[:2]) * 1000.0
    final_z_sag_mm = (real_path[-1, 2] - target_pos[2]) * 1000.0
    mean_track_mm = np.mean(np.linalg.norm(real_path - setup_trim, axis=1)) * 1000.0

    print(
        f"  Result: {'FAILED (DROPPED)' if dropped else 'SUCCESS'} | "
        f"Mean Track Err: {mean_track_mm:.2f} mm | "
        f"Final 3D: {final_err_mm:.2f} mm (XY: {final_xy_mm:.2f} mm, Z sag: {final_z_sag_mm:+.2f} mm)"
    )

    return {
        "name": case_name,
        "setup": setup_trim,
        "real": real_path,
        "times": times_trim,
        "fz": fz_log,
        "mg": solver.mg,
        "target": target_pos,
        "dropped": dropped,
        "drop_idx": drop_idx,
    }


def plot_tracking_summary(res_good, res_fail):
    """Side-by-side tracking verification with large 3D views and clean 2D subplots."""
    fig = plt.figure(figsize=(16, 11.5))
    gs = GridSpec(
        3, 2, figure=fig, height_ratios=[2.4, 1.0, 1.0],
        top=0.92, bottom=0.06, left=0.06, right=0.94, hspace=0.38, wspace=0.24
    )

    for col, res in enumerate([res_good, res_fail]):
        setup_mm = res["setup"] * 1000.0
        real_mm = res["real"] * 1000.0
        tgt_mm = res["target"] * 1000.0
        t = res["times"]

        # Row 1: LARGE 3D Trajectory Comparison
        ax3d = fig.add_subplot(gs[0, col], projection="3d")
        ax3d.plot(setup_mm[:, 0], setup_mm[:, 1], setup_mm[:, 2], "b--", lw=2.2, label="Setup Straight Line")
        ax3d.plot(real_mm[:, 0], real_mm[:, 1], real_mm[:, 2], "r-", lw=2.4, label="Real Ball (MuJoCo)")
        ax3d.scatter(*setup_mm[0], color="green", s=70, depthshade=False, label="Start")
        ax3d.scatter(*tgt_mm, color="black", marker="*", s=160, depthshade=False, label="Target")
        if res["drop_idx"] is not None:
            di = res["drop_idx"]
            ax3d.scatter(*real_mm[di], color="orange", edgecolors="black", s=95, depthshade=False, label="Drop Point")

        all_pts = np.vstack([setup_mm, real_mm, tgt_mm[None, :]])
        mins = all_pts.min(axis=0)
        maxs = all_pts.max(axis=0)
        spans = np.maximum(maxs - mins, 8.0)
        centers = 0.5 * (mins + maxs)
        ax3d.set_xlim(centers[0] - 0.6 * spans[0], centers[0] + 0.6 * spans[0])
        ax3d.set_ylim(centers[1] - 0.6 * spans[1], centers[1] + 0.6 * spans[1])
        ax3d.set_zlim(centers[2] - 0.6 * spans[2], centers[2] + 0.6 * spans[2])
        ax3d.set_box_aspect((1.15, 1.0, 0.85))
        ax3d.view_init(elev=22, azim=-58)

        ax3d.set_title(f"{res['name']}\n3D Real vs. Setup Trajectory", fontsize=11, pad=22)
        ax3d.set_xlabel("X (mm)", labelpad=8)
        ax3d.set_ylabel("Y (mm)", labelpad=8)
        ax3d.set_zlabel("Z (mm)", labelpad=8)
        ax3d.legend(loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, fontsize=8, frameon=True)

        # Row 2: X(t) and Z(t) Tracking Over Time
        ax_xz = fig.add_subplot(gs[1, col])
        ax_xz.plot(t, setup_mm[:, 0], "b--", lw=1.6, label="Setup X")
        ax_xz.plot(t, real_mm[:, 0], "b-", lw=1.8, label="Real X")
        ax_xz.plot(t, setup_mm[:, 2], "r--", lw=1.6, label="Setup Z")
        ax_xz.plot(t, real_mm[:, 2], "r-", lw=1.8, label="Real Z")
        if res["drop_idx"] is not None:
            ax_xz.axvline(t[res["drop_idx"]], color="orange", ls=":", lw=2, label="Drop Time")
        ax_xz.set_title("Position Tracking Over Time (X & Z)", fontsize=10)
        ax_xz.set_xlabel("Time (s)")
        ax_xz.set_ylabel("Position (mm)")
        ax_xz.grid(True, alpha=0.3)
        ax_xz.legend(fontsize=8, ncol=3, loc="best")

        # Row 3: XY Error, Z Sag & Vertical Lifting Force vs Gravity
        ax_err = fig.add_subplot(gs[2, col])
        xy_err_mm = np.linalg.norm(real_mm[:, :2] - setup_mm[:, :2], axis=1)
        z_sag_mm = np.abs(real_mm[:, 2] - setup_mm[:, 2])
        ax_err.plot(t, xy_err_mm, color="tab:blue", lw=1.8, label="XY Error (mm)")
        ax_err.plot(t, z_sag_mm, color="purple", lw=1.8, label="|Z Sag| (mm)")
        ax_err.set_xlabel("Time (s)")
        ax_err.set_ylabel("Error / Sag (mm)", color="purple")
        ax_err.grid(True, alpha=0.3)

        ax_f = ax_err.twinx()
        ax_f.plot(t, res["fz"] * 1e6, "g-", alpha=0.75, lw=1.5, label="Acoustic Fz (µN)")
        ax_f.axhline(res["mg"] * 1e6, color="red", ls="--", lw=1.5, label=f"Gravity mg ({res['mg']*1e6:.1f} µN)")
        ax_f.set_ylabel("Vertical Force (µN)", color="green")
        ax_err.set_title("XY Error vs. Z Sag & Lifting Force", fontsize=10)

        h1, l1 = ax_err.get_legend_handles_labels()
        h2, l2 = ax_f.get_legend_handles_labels()
        ax_err.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8, ncol=2)

    plt.show()


def main():
    P0 = 4.25
    SPEED = 0.03  # 30 mm/s straight-line motion

    # Mặc định bật MuJoCo 3D viewer và tắt live_heatmap 2D để chuyển động 3D mượt trên Windows.
    # Đổi live_heatmap=True nếu muốn mở đồng thời cửa sổ heatmap XY/XZ và xuất GIF.
    RENDER_MUJOCO = True
    LIVE_HEATMAP = False
    PLAYBACK_SPEED = 0.5  # 0.5 = slow-motion 2x để dễ quan sát bóng bay và rơi

    res_good = run_case(
        case_name="GOOD CASE (Strong Acoustic Zone)",
        start_pos=[0.0, 0.0, 0.0],
        target_pos=[0.016, 0.012, 0.0],
        p0=P0,
        speed=SPEED,
        render_mujoco=RENDER_MUJOCO,
        playback_speed=PLAYBACK_SPEED,
        live_heatmap=LIVE_HEATMAP,
        animation_name="straight_line_xy_tracking.gif" if LIVE_HEATMAP else None,
    )

    res_fail = run_case(
        case_name="FAIL CASE (Moves Into Weak Zone & Drops)",
        start_pos=[0.0, 0.0, 0.0],
        target_pos=[0.060, 0.0, 0.045],
        p0=P0,
        speed=SPEED,
        render_mujoco=RENDER_MUJOCO,
        playback_speed=PLAYBACK_SPEED,
        live_heatmap=LIVE_HEATMAP,
        animation_name="straight_line_xy_drop.gif" if LIVE_HEATMAP else None,
    )

    plot_tracking_summary(res_good, res_fail)


if __name__ == "__main__":
    main()
