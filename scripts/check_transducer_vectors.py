# scripts/check_transducer_vectors.py

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mujoco

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HemisAcoustic.physics.acoustic_force_hemi import HemisphereAcousticSolver


def extract_old_body_quat(mj_model):
    """Exact extraction logic from original acoustic_force_hemi.py (body_pos + body_quat)."""
    positions, normals = [], []
    for i in range(1, 80):
        body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"sensor_{i}")
        pos = mj_model.body_pos[body_id].copy()
        quat = mj_model.body_quat[body_id]
        mat = np.zeros(9)
        mujoco.mju_quat2Mat(mat, quat)
        zaxis = mat.reshape(3, 3)[:, 2].copy()
        positions.append(pos)
        normals.append(zaxis)
    return np.array(positions), np.array(normals)


def extract_new_site_xmat(mj_model):
    """Modified extraction logic (site_xpos + site_xmat from site_sensor_i)."""
    mj_data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, mj_data)

    positions, normals = [], []
    for i in range(1, 80):
        site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"site_sensor_{i}")
        pos = mj_data.site_xpos[site_id].copy()
        zaxis = mj_data.site_xmat[site_id].reshape(3, 3)[:, 2].copy()
        positions.append(pos)
        normals.append(zaxis)
    return np.array(positions), np.array(normals)


def angle_to_origin_deg(positions, normals):
    """Angle (deg) between each transducer normal and the ideal inward vector pointing to (0,0,0)."""
    ideal_inward = -positions / (np.linalg.norm(positions, axis=1, keepdims=True) + 1e-12)
    unit_normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    dots = np.clip(np.sum(unit_normals * ideal_inward, axis=1), -1.0, 1.0)
    return np.rad2deg(np.arccos(dots))


def add_hemisphere_wireframe(ax, radius_mm=86.0):
    """Draws a faint hemispherical reference shell so the 3D curvature reads clearly."""
    theta = np.linspace(0.0, 2.0 * np.pi, 36)
    phi = np.linspace(0.0, 0.5 * np.pi, 14)
    T, P = np.meshgrid(theta, phi)
    X = radius_mm * np.sin(P) * np.cos(T)
    Y = radius_mm * np.sin(P) * np.sin(T)
    Z = -radius_mm * np.cos(P)
    ax.plot_wireframe(X, Y, Z, rstride=2, cstride=3, color="#607d8b", alpha=0.14, linewidth=0.6)


def add_transducer_cylinders(
    ax,
    positions_mm,
    normals,
    radius_mm=5.0,
    height_mm=6.0,
    n_sides=10,
    body_color="#b0bec5",
    face_color="#4da6ff",
    edge_color="#263238",
    body_alpha=0.22,
    face_alpha=0.40,
    edge_alpha=0.45,
):
    """
    Draws translucent, shaded 3D cylindrical transducers inside ONE Poly3DCollection
    so Matplotlib depth-sorts all faces properly without front/back overlap illusions.
    """
    unit_normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
    angles = np.linspace(0.0, 2.0 * np.pi, n_sides, endpoint=False)
    mid_angles = angles + (np.pi / n_sides)
    cos_t, sin_t = np.cos(angles), np.sin(angles)
    cos_m, sin_m = np.cos(mid_angles), np.sin(mid_angles)

    # Fixed directional light to give clear 3D cylindrical shading
    light_dir = np.array([0.45, -0.50, 0.74])
    light_dir /= np.linalg.norm(light_dir)

    body_rgb = np.array(to_rgb(body_color))
    face_rgb = np.array(to_rgb(face_color))
    edge_rgba = (*to_rgb(edge_color), edge_alpha)

    all_faces = []
    all_facecolors = []
    all_edgecolors = []

    def shaded_rgba(base_rgb, face_normal, alpha_val):
        shade = 0.62 + 0.38 * max(0.0, float(np.dot(face_normal, light_dir)))
        rgb = np.clip(base_rgb * shade, 0.0, 1.0)
        return (rgb[0], rgb[1], rgb[2], alpha_val)

    for pos, n in zip(positions_mm, unit_normals):
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = np.cross(n, ref)
        u /= np.linalg.norm(u)
        v = np.cross(n, u)

        ring = radius_mm * (np.outer(cos_t, u) + np.outer(sin_t, v))
        top_ring = pos + (0.5 * height_mm) * n + ring  # Emitting face (+Z)
        bot_ring = pos - (0.5 * height_mm) * n + ring  # Back cap (-Z)

        # 1. Back cap
        all_faces.append(bot_ring)
        all_facecolors.append(shaded_rgba(body_rgb, -n, body_alpha))
        all_edgecolors.append(edge_rgba)

        # 2. Side walls
        for k in range(n_sides):
            k_next = (k + 1) % n_sides
            side_n = cos_m[k] * u + sin_m[k] * v
            all_faces.append(
                np.array([bot_ring[k], bot_ring[k_next], top_ring[k_next], top_ring[k]])
            )
            all_facecolors.append(shaded_rgba(body_rgb, side_n, body_alpha))
            all_edgecolors.append((*to_rgb(edge_color), edge_alpha * 0.65))

        # 3. Front emitting face (slightly more visible than body)
        all_faces.append(top_ring)
        all_facecolors.append(shaded_rgba(face_rgb, n, face_alpha))
        all_edgecolors.append(edge_rgba)

    collection = Poly3DCollection(
        all_faces,
        facecolors=all_facecolors,
        edgecolors=all_edgecolors,
        linewidths=0.45,
        zsort="average",
    )
    ax.add_collection3d(collection)


def main():
    xml_path = os.path.join(PROJECT_ROOT, "HemisAcoustic", "assets", "mujoco_levitator.xml")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)

    old_pos, old_norm = extract_old_body_quat(mj_model)
    new_pos, new_norm = extract_new_site_xmat(mj_model)

    solver = HemisphereAcousticSolver(mj_model)
    live_pos = solver.trans_pos.detach().cpu().numpy()
    live_norm = solver.trans_norm.detach().cpu().numpy()

    old_err = angle_to_origin_deg(old_pos, old_norm)
    new_err = angle_to_origin_deg(new_pos, new_norm)
    live_err = angle_to_origin_deg(live_pos, live_norm)

    # 1. Print full 79-transducer table
    header = (
        f"{'ID':>3} | {'Position (x, y, z) [m]':^29} | "
        f"{'OLD Normal (body_quat)':^26} | {'Err°':>5} | "
        f"{'NEW Normal (site_xmat)':^26} | {'Err°':>5}"
    )
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for i in range(79):
        p = new_pos[i]
        no = old_norm[i]
        nn = new_norm[i]
        print(
            f"{i+1:3d} | ({p[0]:+8.5f}, {p[1]:+8.5f}, {p[2]:+8.5f}) | "
            f"({no[0]:+7.4f}, {no[1]:+7.4f}, {no[2]:+7.4f}) | {old_err[i]:5.2f} | "
            f"({nn[0]:+7.4f}, {nn[1]:+7.4f}, {nn[2]:+7.4f}) | {new_err[i]:5.2f}"
        )
    print("=" * len(header))

    # 2. Print summary
    print("\n=== SUMMARY ===")
    print(f"Position max diff (OLD vs NEW) : {np.max(np.abs(old_pos - new_pos)):.2e} m")
    print(
        f"OLD (body_quat) angle to (0,0,0): min={old_err.min():5.2f}°, "
        f"mean={old_err.mean():5.2f}°, max={old_err.max():5.2f}°"
    )
    print(
        f"NEW (site_xmat) angle to (0,0,0): min={new_err.min():5.2f}°, "
        f"mean={new_err.mean():5.2f}°, max={new_err.max():5.2f}°"
    )
    print(
        f"LIVE solver     angle to (0,0,0): min={live_err.min():5.2f}°, "
        f"mean={live_err.mean():5.2f}°, max={live_err.max():5.2f}°"
    )

    # 3. Side-by-side translucent 3D visualization
    TRANSDUCER_RADIUS_MM = 5.0
    TRANSDUCER_HEIGHT_MM = 6.0

    fig = plt.figure(figsize=(14, 6.5))
    panels = [
        ("LIVE Solver (HemisphereAcousticSolver)", live_pos * 1000.0, live_norm, "red", "#ff8a65"),
        ("DESIRED Direction (site_xmat)", new_pos * 1000.0, new_norm, "dodgerblue", "#4da6ff"),
    ]

    for idx, (title, pos_mm, norm, arrow_color, face_color) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 2, idx, projection="3d")
        unit_norm = norm / (np.linalg.norm(norm, axis=1, keepdims=True) + 1e-12)

        # Subtle hemispherical reference bowl
        add_hemisphere_wireframe(ax, radius_mm=86.0)

        # Translucent, depth-sorted cylindrical transducers
        add_transducer_cylinders(
            ax,
            pos_mm,
            unit_norm,
            radius_mm=TRANSDUCER_RADIUS_MM,
            height_mm=TRANSDUCER_HEIGHT_MM,
            n_sides=10,
            face_color=face_color,
            body_alpha=0.20,
            face_alpha=0.38,
            edge_alpha=0.45,
        )

        # Emission arrows starting from the front emitting face
        arrow_start = pos_mm + (0.5 * TRANSDUCER_HEIGHT_MM) * unit_norm
        ax.quiver(
            arrow_start[:, 0], arrow_start[:, 1], arrow_start[:, 2],
            unit_norm[:, 0], unit_norm[:, 1], unit_norm[:, 2],
            length=16.0, normalize=True, color=arrow_color,
            arrow_length_ratio=0.25, linewidth=1.2,
            label="Emission Normal (+Z)",
        )
        ax.scatter(
            [0], [0], [0], c="lime", edgecolors="black", s=95, marker="*",
            zorder=10, label="Focal Origin (0,0,0)",
        )

        ax.set_title(title)
        ax.set_xlabel("X (mm)")
        ax.set_ylabel("Y (mm)")
        ax.set_zlabel("Z (mm)")
        ax.set_xlim(-98, 98)
        ax.set_ylim(-98, 98)
        ax.set_zlim(-98, 45)
        ax.set_box_aspect([196, 196, 143])
        ax.view_init(elev=22, azim=40)

        handles, _ = ax.get_legend_handles_labels()
        transducer_patch = Patch(
            facecolor=(*to_rgb(face_color), 0.45),
            edgecolor="#263238",
            label="79 Transducers",
        )
        ax.legend(handles=[transducer_patch] + handles, loc="upper right", fontsize=8)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
