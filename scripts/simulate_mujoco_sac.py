# scripts/simulate_mujoco_sac.py

import os
import sys
import csv
import time
import yaml
import numpy as np
import matplotlib.pyplot as plt
import mujoco
import mujoco.viewer
from scipy.interpolate import interp1d
from stable_baselines3 import SAC

# Cho phép chạy từ thư mục gốc (python -m scripts.simulate_mujoco_sac) hoặc trực tiếp
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HemisAcoustic.envs.train_env_single import TrainEnvSingle
from HemisAcoustic.envs.sac_wrapper import SACAcousticWrapper
from HemisAcoustic.physics.acoustic_force_hemi import HemisphereAcousticSolver

P0_UNIFIED = 4.80  # Pa*m (thống nhất toàn Chương 4)


def generate_sac_trajectory(config, model_version="_v4", custom_target=None):
    """Roll out the trained SB3 SAC model using SACAcousticWrapper."""
    base_env = TrainEnvSingle(config)
    env = SACAcousticWrapper(base_env, train_reward_shaping=False)

    save_path = config["train"]["save_path"]
    if not os.path.isabs(save_path):
        save_path = os.path.join(PROJECT_ROOT, save_path)
    model_path = save_path + model_version
    print(f"Loading SAC model: {model_path}.zip")
    model = SAC.load(model_path + ".zip", device="cpu")

    obs, _ = env.reset()

    # Override random target with user-specified target if provided
    if custom_target is not None:
        cx = float(custom_target[0])
        cy = float(custom_target[1])
        cz = float(custom_target[2]) - config["env"]["z_center"]
        ellipsoid_val = (
            (cx ** 2 / config["env"]["radius"] ** 2)
            + (cy ** 2 / config["env"]["radius"] ** 2)
            + (cz ** 2 / config["env"]["z_radius"] ** 2)
        )
        if ellipsoid_val >= 1.0:
            print(
                f"[WARNING] CUSTOM_TARGET {custom_target} is OUTSIDE workspace "
                f"(ellipsoid={ellipsoid_val:.3f} >= 1.0)!"
            )

        base_env.target.x = float(custom_target[0])
        base_env.target.y = float(custom_target[1])
        base_env.target.z = float(custom_target[2])
        base_env.particle.last_timestep_dist = np.linalg.norm(
            np.array([base_env.particle.x, base_env.particle.y, base_env.particle.z]) - np.array(custom_target)
        )
        obs = env._scale_obs(base_env._get_obs())

    target_pos = np.array([base_env.target.x, base_env.target.y, base_env.target.z], dtype=np.float64)
    waypoints = [np.array([base_env.particle.x, base_env.particle.y, base_env.particle.z], dtype=np.float64)]

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            waypoints.append(np.asarray(info["particle_pos"], dtype=np.float64))
            break
        else:
            waypoints.append(np.array([base_env.particle.x, base_env.particle.y, base_env.particle.z], dtype=np.float64))

    return np.array(waypoints), target_pos


def smooth_and_interpolate_path(waypoints, dt_rl=0.02, dt_sim=0.005):
    """Upsample coarse SAC waypoints to fine acoustic trap control steps (always including endpoint)."""
    diffs = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    valid_mask = np.insert(diffs > 1e-6, 0, True)
    waypoints = waypoints[valid_mask]

    n_pts = len(waypoints)
    if n_pts < 2:
        return waypoints

    t_coarse = np.linspace(0.0, (n_pts - 1) * dt_rl, n_pts)
    t_fine = np.arange(0.0, t_coarse[-1], dt_sim)
    if len(t_fine) == 0 or (t_coarse[-1] - t_fine[-1]) > 1e-9:
        t_fine = np.append(t_fine, t_coarse[-1])

    kind = "cubic" if n_pts > 3 else "linear"
    interpolator = interp1d(t_coarse, waypoints, axis=0, kind=kind)
    return interpolator(t_fine)


def add_visual_sphere(scn, pos, radius, rgba):
    """Draw a visual marker in the MuJoCo viewer."""
    if scn.ngeom >= scn.maxgeom:
        return
    mujoco.mjv_initGeom(
        scn.geoms[scn.ngeom],
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[radius, 0, 0],
        pos=np.asarray(pos, dtype=np.float64),
        mat=np.eye(3).flatten(),
        rgba=np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def plot_comparison(res, show_plot=True):
    """Khôi phục cửa sổ xem trực tiếp: 3D Path + Tracking Error + Signed Vertical Offset (đủ 3 giai đoạn)."""
    waypoints_mm = res["waypoints_mm"]
    trap_mm = res["trap_mm"]
    ball_mm = res["ball_mm"]
    target_mm = res["target_mm"]
    t = res["time_s"]

    fig = plt.figure(figsize=(15, 6.5))

    # 1. 3D Trajectory Comparison
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.plot(
        waypoints_mm[:, 0], waypoints_mm[:, 1], waypoints_mm[:, 2],
        "b--o", markersize=4, alpha=0.7, label="SAC Planned Waypoints",
    )
    ax1.plot(
        trap_mm[:, 0], trap_mm[:, 1], trap_mm[:, 2],
        "g-", linewidth=1.6, alpha=0.8, label="Interpolated Trap Path",
    )
    ax1.plot(
        ball_mm[:, 0], ball_mm[:, 1], ball_mm[:, 2],
        "r-", linewidth=2.0, label="Actual MuJoCo Ball Path",
    )
    ax1.scatter(*waypoints_mm[0], color="green", s=100, label="Start (0,0,0)")
    ax1.scatter(*target_mm, color="red", s=130, marker="*", label="Target")

    ax1.set_title(f"3D Path Comparison ({res['tag']}): SAC Plan vs. MuJoCo Physics")
    ax1.set_xlabel("X (mm)")
    ax1.set_ylabel("Y (mm)")
    ax1.set_zlabel("Z (mm)")
    ax1.legend(fontsize=8)

    # 2. Tracking Error & Target Distance over MuJoCo Time
    ax2 = fig.add_subplot(222)
    ax2.plot(t, res["track_err_mm"], label="Trap-to-Ball Error (mm)", color="orange", lw=1.8)
    ax2.plot(t, res["dist_target_mm"], label="Ball Distance to Target (mm)", color="purple", lw=1.8)
    ax2.axvline(res["t_move_start"], color="gray", ls="--", lw=1.2, label="Motion Start / End")
    ax2.axvline(res["t_move_end"], color="gray", ls="--", lw=1.2)
    ax2.set_title(
        f"Tracking Performance (Peak Motion Err: {res['metrics']['peak_motion_error_mm']:.2f} mm | "
        f"Final Hold Err: {res['metrics']['final_hold_error_mm']:.2f} mm)"
    )
    ax2.set_ylabel("Error / Distance (mm)")
    ax2.grid(True, alpha=0.35)
    ax2.legend(fontsize=8)

    # 3. Signed Vertical Offset Δz over MuJoCo Time
    ax3 = fig.add_subplot(224, sharex=ax2)
    ax3.plot(t, res["dz_mm"], label=r"Signed Vertical Offset $\Delta z = z_p - z_{trap}$ (mm)", color="tab:blue", lw=1.8)
    ax3.axhline(0.0, color="black", ls=":", lw=1.0)
    ax3.axvline(res["t_move_start"], color="gray", ls="--", lw=1.2)
    ax3.axvline(res["t_move_end"], color="gray", ls="--", lw=1.2)
    ax3.set_xlabel("MuJoCo Simulation Time (s)")
    ax3.set_ylabel(r"$\Delta z$ (mm)")
    ax3.grid(True, alpha=0.35)
    ax3.legend(fontsize=8)

    plt.tight_layout()
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def save_figure_4_2(results_pair, out_path):
    """Xuất ảnh sạch 300 DPI cho Figure 4.2 (không có tiêu đề thừa trên cùng)."""
    fig = plt.figure(figsize=(11.5, 5.2))
    for i, res in enumerate(results_pair):
        ax = fig.add_subplot(1, len(results_pair), i + 1, projection="3d")
        wp = res["waypoints_mm"]
        trap = res["trap_mm"]
        ball = res["ball_mm"]
        tgt = res["target_mm"]

        ax.plot(trap[:, 0], trap[:, 1], trap[:, 2], "b--", lw=1.8, label="Commanded trap path")
        ax.plot(ball[:, 0], ball[:, 1], ball[:, 2], "r-", lw=2.0, label="Simulated particle path")
        ax.scatter(wp[0, 0], wp[0, 1], wp[0, 2], color="green", s=65, depthshade=False, label="Start (0, 0, 0)")
        ax.scatter(tgt[0], tgt[1], tgt[2], color="black", marker="*", s=135, depthshade=False, label="Target")

        ax.set_xlabel("X (mm)", labelpad=6)
        ax.set_ylabel("Y (mm)", labelpad=6)
        ax.set_zlabel("Z (mm)", labelpad=6)
        ax.set_title(f"({chr(97 + i)}) Target {res['metrics']['target_mm']} mm", fontsize=10)
        ax.legend(fontsize=8, loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_figure_4_3(res, out_path):
    """Xuất ảnh sạch 300 DPI cho Figure 4.3 (đủ 3 pha: initial hold -> motion -> final hold)."""
    t = res["time_s"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 6.2), sharex=True)

    ax1.plot(
        t, res["track_err_mm"], color="tab:orange", lw=1.8,
        label=r"$e_{\mathrm{track}}(t) = \|\mathbf{r}_{\mathrm{p}} - \mathbf{r}_{\mathrm{trap}}\|_2$",
    )
    ax1.plot(
        t, res["dist_target_mm"], color="tab:purple", lw=1.8,
        label=r"$\|\mathbf{r}_{\mathrm{p}}(t) - \mathbf{g}\|_2$",
    )
    ax1.axvline(res["t_move_start"], color="gray", ls="--", lw=1.2, label="Motion start / end")
    ax1.axvline(res["t_move_end"], color="gray", ls="--", lw=1.2)
    ax1.set_ylabel("Distance / Error (mm)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=9, loc="upper right")

    ax2.plot(
        t, res["dz_mm"], color="tab:blue", lw=1.8,
        label=r"$\Delta z(t) = z_{\mathrm{p}}(t) - z_{\mathrm{trap}}(t)$",
    )
    ax2.axhline(0.0, color="black", ls=":", lw=1.0)
    ax2.axvline(res["t_move_start"], color="gray", ls="--", lw=1.2)
    ax2.axvline(res["t_move_end"], color="gray", ls="--", lw=1.2)
    ax2.set_xlabel("MuJoCo Simulation Time (s)")
    ax2.set_ylabel(r"Vertical Offset $\Delta z$ (mm)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=9, loc="best")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_single_simulation(
    config,
    model_version,
    custom_target,
    case_tag="custom",
    render_viewer=True,
    playback_delay=0.015,
    hold_start_steps=100,
    hold_end_steps=150,
    substeps_per_trap_update=10,
):
    print(f"\n=== 1. GENERATE PATH FROM SB3 SAC MODEL [{case_tag}] ===")
    waypoints, target_pos = generate_sac_trajectory(
        config, model_version=model_version, custom_target=custom_target
    )
    print(f"SAC generated {len(waypoints)} waypoints.")
    print(f"Start: {waypoints[0].round(4)} m -> Target: {target_pos.round(4)} m")

    fine_trap_path = smooth_and_interpolate_path(
        waypoints, dt_rl=config["env"]["delta_time"], dt_sim=0.005
    )

    print("=== 2. INITIALIZE MUJOCO & ACOUSTIC SOLVER ===")
    xml_path = os.path.join(PROJECT_ROOT, "HemisAcoustic", "assets", "mujoco_levitator.xml")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    mj_data = mujoco.MjData(mj_model)

    acoustic_solver = HemisphereAcousticSolver(mj_model, p0=P0_UNIFIED)

    ball_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "test_ball")
    ball_jnt_id = mj_model.body_jntadr[ball_body_id]
    qpos_adr = mj_model.jnt_qposadr[ball_jnt_id]
    qvel_adr = mj_model.jnt_dofadr[ball_jnt_id]

    mj_data.qpos[qpos_adr:qpos_adr + 3] = waypoints[0]
    mj_data.qvel[qvel_adr:qvel_adr + 6] = 0.0
    mujoco.mj_forward(mj_model, mj_data)

    n_move = len(fine_trap_path)
    total_steps = hold_start_steps + n_move + hold_end_steps

    # Lưu đầy đủ 3 giai đoạn (initial hold + motion + final hold)
    sim_times = []
    trap_log = []
    ball_log = []
    visual_trail = []

    if render_viewer:
        print("=== 3. LAUNCH MUJOCO 3D SIMULATION ===")
        print("  - RED Sphere    : Target Position")
        print("  - GREEN Sphere  : Moving Acoustic Trap (Gor'kov Minimum)")
        print("  - BLUE Dots     : SAC Planned Trajectory")
        print("  - YELLOW Trail  : Actual MuJoCo Ball Path")

    def step_physics(trap_pos):
        for _ in range(substeps_per_trap_update):
            ball_pos = mj_data.qpos[qpos_adr:qpos_adr + 3].copy()
            F_rad = acoustic_solver.compute_radiation_force(ball_pos, trap_pos)

            # Chỉ áp dụng lực bức xạ âm; lực cản dùng hoàn toàn từ động lực học mặc định của MuJoCo
            mj_data.xfrc_applied[ball_body_id, :3] = F_rad
            mj_data.xfrc_applied[ball_body_id, 3:] = 0.0

            mujoco.mj_step(mj_model, mj_data)

    if render_viewer:
        with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
            viewer.cam.lookat[:] = [0.0, 0.0, -0.01]
            viewer.cam.distance = 0.22
            viewer.cam.elevation = -25
            viewer.cam.azimuth = 45

            for step_idx in range(total_steps):
                if not viewer.is_running():
                    print("  [i] MuJoCo viewer closed early by user.")
                    break

                step_start = time.time()

                if step_idx < hold_start_steps:
                    trap_pos = fine_trap_path[0]
                elif step_idx < hold_start_steps + n_move:
                    trap_pos = fine_trap_path[step_idx - hold_start_steps]
                else:
                    trap_pos = fine_trap_path[-1]

                with viewer.lock():
                    step_physics(trap_pos)
                    current_ball_pos = mj_data.qpos[qpos_adr:qpos_adr + 3].copy()
                    current_time = float(mj_data.time)

                    if hold_start_steps <= step_idx < hold_start_steps + n_move and step_idx % 5 == 0:
                        visual_trail.append(current_ball_pos)

                    viewer.user_scn.ngeom = 0
                    add_visual_sphere(viewer.user_scn, target_pos, 0.0025, [1, 0, 0, 0.8])
                    add_visual_sphere(viewer.user_scn, trap_pos, 0.003, [0, 1, 0, 0.35])
                    for wp in waypoints:
                        add_visual_sphere(viewer.user_scn, wp, 0.0008, [0.1, 0.4, 1.0, 0.7])
                    for tp in visual_trail:
                        add_visual_sphere(viewer.user_scn, tp, 0.0007, [1.0, 0.9, 0.0, 0.9])

                sim_times.append(current_time)
                trap_log.append(trap_pos.copy())
                ball_log.append(current_ball_pos)

                viewer.sync()

                elapsed = time.time() - step_start
                if elapsed < playback_delay:
                    time.sleep(playback_delay - elapsed)
    else:
        for step_idx in range(total_steps):
            if step_idx < hold_start_steps:
                trap_pos = fine_trap_path[0]
            elif step_idx < hold_start_steps + n_move:
                trap_pos = fine_trap_path[step_idx - hold_start_steps]
            else:
                trap_pos = fine_trap_path[-1]

            step_physics(trap_pos)
            sim_times.append(float(mj_data.time))
            trap_log.append(trap_pos.copy())
            ball_log.append(mj_data.qpos[qpos_adr:qpos_adr + 3].copy())

    sim_times = np.array(sim_times)
    trap_log = np.array(trap_log)
    ball_log = np.array(ball_log)
    n_done = len(sim_times)

    if n_done == 0:
        return None

    # Tính các chỉ số đánh giá (mm)
    kin_err_mm = float(np.linalg.norm(waypoints[-1] - target_pos) * 1000.0)
    track_err_mm = np.linalg.norm(ball_log - trap_log, axis=1) * 1000.0
    dist_target_mm = np.linalg.norm(ball_log - target_pos, axis=1) * 1000.0
    dz_mm = (ball_log[:, 2] - trap_log[:, 2]) * 1000.0

    motion_start_idx = min(hold_start_steps, n_done - 1)
    motion_end_idx = min(hold_start_steps + n_move - 1, n_done - 1)
    motion_slice = slice(motion_start_idx, motion_end_idx + 1)

    peak_motion_err_mm = float(np.max(track_err_mm[motion_slice]))
    final_hold_err_mm = float(dist_target_mm[-1])
    dz_init_hold_mm = float(dz_mm[max(0, motion_start_idx - 1)])
    dz_final_hold_mm = float(dz_mm[-1])

    print(
        f"  [METRICS - {case_tag}] Target=({target_pos[0]*1000:.1f}, {target_pos[1]*1000:.1f}, {target_pos[2]*1000:.1f}) mm | "
        f"KinErr={kin_err_mm:.3f} mm | PeakMotionErr={peak_motion_err_mm:.3f} mm | "
        f"FinalHoldErr={final_hold_err_mm:.3f} mm | "
        f"dz_init={dz_init_hold_mm:+.3f} mm | dz_final={dz_final_hold_mm:+.3f} mm"
    )

    return {
        "tag": case_tag,
        "target_mm": target_pos * 1000.0,
        "waypoints_mm": waypoints * 1000.0,
        "trap_mm": trap_log * 1000.0,
        "ball_mm": ball_log * 1000.0,
        "time_s": sim_times,
        "track_err_mm": track_err_mm,
        "dist_target_mm": dist_target_mm,
        "dz_mm": dz_mm,
        "t_move_start": float(sim_times[motion_start_idx]),
        "t_move_end": float(sim_times[motion_end_idx]),
        "metrics": {
            "case": case_tag,
            "target_mm": f"({target_pos[0]*1000:.1f}, {target_pos[1]*1000:.1f}, {target_pos[2]*1000:.1f})",
            "final_kinematic_error_mm": round(kin_err_mm, 3),
            "peak_motion_error_mm": round(peak_motion_err_mm, 3),
            "final_hold_error_mm": round(final_hold_err_mm, 3),
            "dz_initial_hold_mm": round(dz_init_hold_mm, 3),
            "dz_final_hold_mm": round(dz_final_hold_mm, 3),
            "sim_duration_s": round(float(sim_times[-1]), 4),
        },
    }


def main():
    # =========================================================================
    # USER SETTINGS
    # - RUN_CHAPTER4_BENCHMARK = True  : Chạy đủ 4 target Chương 4, lưu Table 4.2 + Fig 4.2/4.3
    # - RUN_CHAPTER4_BENCHMARK = False : Chạy 1 target đơn lẻ theo CUSTOM_TARGET như bản gốc
    # - RENDER_VIEWER          = True  : Mở cửa sổ MuJoCo 3D với đầy đủ bóng đỏ/xanh/vàng
    # - SHOW_PLOTS             = True  : Hiện cửa sổ matplotlib so sánh ngay sau khi mô phỏng
    # =========================================================================
    RUN_CHAPTER4_BENCHMARK = True
    RENDER_VIEWER = True
    SHOW_PLOTS = True

    CUSTOM_TARGET = [0.009, -0.012, 0.009]  # Chỉ dùng khi RUN_CHAPTER4_BENCHMARK = False
    PLAYBACK_DELAY = 0.015

    config_path = os.path.join(PROJECT_ROOT, "configs", "train_sac_single.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_version = config["train"].get("model_version", "_v4")
    out_dir = os.path.join(PROJECT_ROOT, "logs", "chapter4")
    os.makedirs(out_dir, exist_ok=True)

    if not RUN_CHAPTER4_BENCHMARK:
        res = run_single_simulation(
            config=config,
            model_version=model_version,
            custom_target=CUSTOM_TARGET,
            case_tag="custom",
            render_viewer=RENDER_VIEWER,
            playback_delay=PLAYBACK_DELAY,
        )
        if res is not None:
            print("=== 4. PLOTTING ACTUAL vs PLANNED PATH COMPARISON ===")
            plot_comparison(res, show_plot=SHOW_PLOTS)
        return

    # 4 target chuẩn cho Table 4.2 (đơn vị: m)
    test_cases = [
        ("horizontal", [0.015, 0.0, 0.0]),
        ("diagonal",   [0.016, 0.012, 0.0]),
        ("vertical",   [0.0, 0.0, 0.010]),
        ("combined3d", [0.020, -0.010, 0.008]),
    ]

    results = {}
    metric_rows = []
    for tag, target_m in test_cases:
        res = run_single_simulation(
            config=config,
            model_version=model_version,
            custom_target=target_m,
            case_tag=tag,
            render_viewer=RENDER_VIEWER,
            playback_delay=PLAYBACK_DELAY,
        )
        if res is None:
            continue
        results[tag] = res
        metric_rows.append(res["metrics"])
        save_figure_4_3(res, os.path.join(out_dir, f"fig4_3_time_{tag}.png"))

    if metric_rows:
        csv_path = os.path.join(out_dir, "table4_2_mujoco_tracking.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=metric_rows[0].keys())
            writer.writeheader()
            writer.writerows(metric_rows)
        print(f"\nSaved Table 4.2 CSV to: {csv_path}")

    if "diagonal" in results and "combined3d" in results:
        fig42_path = os.path.join(out_dir, "fig4_2_3d_trajectories.png")
        save_figure_4_2([results["diagonal"], results["combined3d"]], fig42_path)
        print(f"Saved Figure 4.2 to: {fig42_path}")

    if SHOW_PLOTS and "combined3d" in results:
        print("=== 4. PLOTTING INTERACTIVE COMPARISON (combined3d) ===")
        plot_comparison(results["combined3d"], show_plot=True)


if __name__ == "__main__":
    main()
