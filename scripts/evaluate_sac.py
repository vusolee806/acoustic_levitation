# scripts/evaluate_sac.py
import os
import csv
import yaml
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
from stable_baselines3 import SAC

from HemisAcoustic.envs.train_env_single import TrainEnvSingle
from HemisAcoustic.envs.sac_wrapper import SACAcousticWrapper


def smooth_and_interpolate_path(waypoints, dt_rl=0.02, dt_sim=0.005):
    """Nội suy chuỗi waypoint rời rạc thành đường dẫn bẫy âm mượt (m)."""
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


def eval_seed_set(model, base_env, env, seeds, label):
    """Đánh giá model trên tập seed cố định và trả về bảng chỉ số + quỹ đạo mẫu."""
    successes = 0
    success_steps = []
    final_dists_mm = []

    last_traj, last_target = None, None
    last_succ_traj, last_succ_target = None, None

    for seed in seeds:
        np.random.seed(seed)
        obs, _ = env.reset(seed=seed)
        target_pos = np.array([base_env.target.x, base_env.target.y, base_env.target.z], dtype=np.float64)
        traj = [np.array([base_env.particle.x, base_env.particle.y, base_env.particle.z], dtype=np.float64)]

        steps = 0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(action)
            steps += 1
            if terminated or truncated:
                final_pos = np.asarray(info["particle_pos"], dtype=np.float64)
                traj.append(final_pos)
                final_dist_mm = float(np.linalg.norm(final_pos - target_pos) * 1000.0)
                final_dists_mm.append(final_dist_mm)
                if info.get("is_success", False):
                    successes += 1
                    success_steps.append(steps)
                    last_succ_traj = np.array(traj)
                    last_succ_target = target_pos
                break
            else:
                traj.append(np.array([base_env.particle.x, base_env.particle.y, base_env.particle.z], dtype=np.float64))

        last_traj = np.array(traj)
        last_target = target_pos

    n_total = len(seeds)
    sr = 100.0 * successes / n_total
    mean_steps = float(np.mean(success_steps)) if success_steps else np.nan
    mean_dist = float(np.mean(final_dists_mm))
    max_dist = float(np.max(final_dists_mm))

    print(
        f"[{label}] N={n_total} | Success: {successes}/{n_total} ({sr:.1f}%) | "
        f"Mean Steps (succ): {mean_steps:.2f} | "
        f"Mean Final Dist: {mean_dist:.3f} mm | Max Final Dist: {max_dist:.3f} mm"
    )

    metrics = {
        "set": label,
        "N": n_total,
        "successes": successes,
        "success_rate_pct": round(sr, 2),
        "mean_steps_success": round(mean_steps, 2) if np.isfinite(mean_steps) else "N/A",
        "mean_final_dist_mm": round(mean_dist, 3),
        "max_final_dist_mm": round(max_dist, 3),
    }

    # Ưu tiên lấy episode thành công gần nhất để vẽ minh họa; nếu không có thì lấy episode cuối
    vis_traj = last_succ_traj if last_succ_traj is not None else last_traj
    vis_target = last_succ_target if last_succ_target is not None else last_target
    return metrics, vis_traj, vis_target


def plot_3d_trajectory(config, traj_m, target_m, save_path=None, show_plot=True):
    """Vẽ 3D quỹ đạo SAC waypoints và đường nội suy trong biên ellipsoid (đơn vị mm)."""
    interp_m = smooth_and_interpolate_path(
        traj_m, dt_rl=config["env"]["delta_time"], dt_sim=0.005
    )

    traj_mm = traj_m * 1000.0
    interp_mm = interp_m * 1000.0
    target_mm = target_m * 1000.0

    r_xy_mm = config["env"]["radius"] * 1000.0
    r_z_mm = config["env"]["z_radius"] * 1000.0
    z_c_mm = config["env"]["z_center"] * 1000.0

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    # Biên không gian làm việc ellipsoid
    u = np.linspace(0, 2 * np.pi, 48)
    v = np.linspace(0, np.pi, 32)
    x_ell = r_xy_mm * np.outer(np.cos(u), np.sin(v))
    y_ell = r_xy_mm * np.outer(np.sin(u), np.sin(v))
    z_ell = z_c_mm + r_z_mm * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_wireframe(x_ell, y_ell, z_ell, color="gray", alpha=0.14, linewidth=0.7)

    # Waypoint rời rạc của SAC và đường nội suy mượt
    ax.plot(
        traj_mm[:, 0], traj_mm[:, 1], traj_mm[:, 2],
        color="tab:blue", linestyle="none", marker="o", markersize=4.5,
        label="Discrete SAC waypoints",
    )
    ax.plot(
        interp_mm[:, 0], interp_mm[:, 1], interp_mm[:, 2],
        color="tab:orange", linewidth=2.0,
        label="Interpolated trap path",
    )
    ax.scatter(
        traj_mm[0, 0], traj_mm[0, 1], traj_mm[0, 2],
        color="green", s=85, depthshade=False, label="Start (0, 0, 0)",
    )
    ax.scatter(
        target_mm[0], target_mm[1], target_mm[2],
        color="red", marker="*", s=140, depthshade=False, label="Target",
    )

    ax.set_xlim(-r_xy_mm, r_xy_mm)
    ax.set_ylim(-r_xy_mm, r_xy_mm)
    ax.set_zlim(z_c_mm - r_z_mm, z_c_mm + r_z_mm)
    ax.set_box_aspect((1.0, 1.0, r_z_mm / r_xy_mm))

    ax.set_xlabel("X (mm)", labelpad=8)
    ax.set_ylabel("Y (mm)", labelpad=8)
    ax.set_zlabel("Z (mm)", labelpad=8)
    ax.legend(loc="upper right", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved 3D trajectory plot to: {save_path}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    config_path = os.path.join(project_root, "configs", "train_sac_single.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    model_version = config["train"].get("model_version", "_v4")
    save_path = config["train"]["save_path"]
    if not os.path.isabs(save_path):
        save_path = os.path.join(project_root, save_path)
    model_path = save_path + model_version + ".zip"
    print(f"Loading SAC checkpoint: {model_path}")

    base_env = TrainEnvSingle(config)
    env = SACAcousticWrapper(base_env, train_reward_shaping=False)
    model = SAC.load(model_path, device="cpu")

    # 1. Đánh giá 2 tập target cho Table 4.1
    val_metrics, _, _ = eval_seed_set(model, base_env, env, range(1000, 1030), "Fixed validation set")
    test_metrics, vis_traj, vis_target = eval_seed_set(model, base_env, env, range(2000, 2100), "Fresh unseen test set")
    rows = [val_metrics, test_metrics]

    out_dir = os.path.join(project_root, "logs", "chapter4")
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "table4_1_kinematic_eval.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved Table 4.1 data to: {csv_path}")

    # 2. Vẽ và lưu minh họa 3D quỹ đạo trong biên ellipsoid (dùng cho Figure 3.3)
    fig_path = os.path.join(out_dir, "fig3_3_sac_waypoints_3d.png")
    plot_3d_trajectory(config, vis_traj, vis_target, save_path=fig_path, show_plot=True)


if __name__ == "__main__":
    main()
