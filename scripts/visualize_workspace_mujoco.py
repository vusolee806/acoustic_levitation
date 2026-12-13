# scripts/visualize_workspace_mujoco.py

import os
import time
import yaml
import numpy as np
import mujoco
import mujoco.viewer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if os.path.exists(os.path.join(SCRIPT_DIR, "configs", "train_sac_single.yaml")):
    PROJECT_ROOT = SCRIPT_DIR
else:
    PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))


def add_ellipsoid(scn, center, radii, rgba):
    """Add a translucent 3D ellipsoid geometry to a MuJoCo scene."""
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_ELLIPSOID,
        np.asarray(radii, dtype=np.float64),
        np.asarray(center, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def add_sphere(scn, pos, radius, rgba):
    """Add a sphere marker to a MuJoCo scene."""
    if scn.ngeom >= scn.maxgeom:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([float(radius), 0.0, 0.0], dtype=np.float64),
        np.asarray(pos, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    scn.ngeom += 1


def add_connector(scn, geom_type, p1, p2, radius, rgba):
    """Add a capsule or arrow connecting p1 -> p2 in a MuJoCo scene."""
    if scn.ngeom >= scn.maxgeom:
        return
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    if np.linalg.norm(p2 - p1) < 1e-8:
        return
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(
        g,
        geom_type,
        np.zeros(3, dtype=np.float64),
        np.zeros(3, dtype=np.float64),
        np.eye(3, dtype=np.float64).ravel(),
        np.asarray(rgba, dtype=np.float32),
    )
    mujoco.mjv_connector(g, geom_type, float(radius), p1, p2)
    scn.ngeom += 1


def add_ring(scn, points, line_radius, rgba):
    """Draw a closed 3D loop made of capsule segments."""
    n = len(points)
    for k in range(n):
        add_connector(
            scn,
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            points[k],
            points[(k + 1) % n],
            line_radius,
            rgba,
        )


def sample_points_in_ellipsoid(n_pts, rx, ry, rz, z_center, seed=42):
    """Uniformly sample valid target points inside the ellipsoidal safe space."""
    rng = np.random.default_rng(seed)
    pts = []
    while len(pts) < n_pts:
        cand = rng.uniform([-rx, -ry, -rz], [rx, ry, rz])
        val = (cand[0] / rx) ** 2 + (cand[1] / ry) ** 2 + (cand[2] / rz) ** 2
        if val <= 0.98:
            cand[2] += z_center
            pts.append(cand)
    return np.array(pts, dtype=np.float64)


def populate_workspace_scene(
    scn,
    rx,
    ry,
    rz,
    z_center,
    target_radius=0.001,
    sample_targets=None,
    show_axes=True,
    show_wireframe=True,
    shell_rgba=(0.10, 0.80, 0.45, 0.22),
    ring_rgba=(0.05, 0.55, 0.30, 0.85),
):
    """
    Append the SAC ellipsoidal planning workspace (wireframe + translucent shell
    + semi-axes + optional sample targets) to a MuJoCo MjvScene.
    """
    center = np.array([0.0, 0.0, z_center], dtype=np.float64)

    # Adapt ring resolution so we never exceed scn.maxgeom
    avail = scn.maxgeom - scn.ngeom
    n_seg = 36 if avail >= 160 else 24

    # 1. Semi-axis arrows (X=red, Y=green, Z=blue) from workspace center to boundary
    if show_axes:
        axis_r = 0.00055
        add_connector(
            scn, mujoco.mjtGeom.mjGEOM_ARROW,
            center, center + np.array([rx, 0.0, 0.0]), axis_r, [0.95, 0.20, 0.20, 0.90]
        )
        add_connector(
            scn, mujoco.mjtGeom.mjGEOM_ARROW,
            center, center + np.array([0.0, ry, 0.0]), axis_r, [0.15, 0.78, 0.25, 0.90]
        )
        add_connector(
            scn, mujoco.mjtGeom.mjGEOM_ARROW,
            center, center + np.array([0.0, 0.0, rz]), axis_r, [0.15, 0.45, 0.95, 0.90]
        )

    # 2. Principal wireframe ellipses (XY equator, XZ meridian, YZ meridian)
    if show_wireframe:
        theta = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
        c, s = np.cos(theta), np.sin(theta)
        wire_r = 0.00038

        # XY Equator (z = z_center)
        xy_pts = np.column_stack([rx * c, ry * s, np.full_like(c, z_center)])
        add_ring(scn, xy_pts, wire_r, ring_rgba)

        # XZ Meridian (y = 0)
        xz_pts = np.column_stack([rx * c, np.zeros_like(c), z_center + rz * s])
        add_ring(scn, xz_pts, wire_r, ring_rgba)

        # YZ Meridian (x = 0)
        yz_pts = np.column_stack([np.zeros_like(c), ry * c, z_center + rz * s])
        add_ring(scn, yz_pts, wire_r, ring_rgba)

    # 3. Optional sample targets inside the safe space (scaled to target_radius)
    if sample_targets is not None:
        for pt in sample_targets:
            add_sphere(scn, pt, max(target_radius, 0.0012), [1.0, 0.25, 0.20, 0.85])

    # 4. Translucent ellipsoidal workspace volume (added last for clean alpha blending)
    add_ellipsoid(scn, center, [rx, ry, rz], shell_rgba)


def save_offscreen_screenshot(
    mj_model,
    mj_data,
    out_path,
    rx,
    ry,
    rz,
    z_center,
    target_radius,
    sample_targets,
    width=1280,
    height=960,
):
    """Render and save a high-resolution PNG of the MuJoCo levitator + safe workspace."""
    from PIL import Image

    mj_model.vis.global_.offwidth = max(mj_model.vis.global_.offwidth, width)
    mj_model.vis.global_.offheight = max(mj_model.vis.global_.offheight, height)

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, z_center - 0.02]
    cam.distance = 0.24
    cam.elevation = -22.0
    cam.azimuth = 45.0

    with mujoco.Renderer(mj_model, height=height, width=width) as renderer:
        renderer.update_scene(mj_data, camera=cam)
        populate_workspace_scene(
            renderer.scene,
            rx=rx,
            ry=ry,
            rz=rz,
            z_center=z_center,
            target_radius=target_radius,
            sample_targets=sample_targets,
        )
        rgb = renderer.render()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(rgb).save(out_path)
    print(f"Saved screenshot to: {out_path}")


def main():
    # =========================================================================
    # USER SETTINGS
    # =========================================================================
    CONFIG_PATH = os.path.join(PROJECT_ROOT, "configs", "train_sac_single.yaml")
    XML_PATH = os.path.join(PROJECT_ROOT, "HemisAcoustic", "assets", "mujoco_levitator.xml")

    SHOW_SAMPLE_TARGETS = False   # Set True to draw random valid targets inside the ellipsoid
    N_SAMPLE_TARGETS = 12
    SAVE_SCREENSHOT = False       # Set True to export PNG to logs/plots/mujoco_sac_workspace.png

    # 1. Load ellipsoidal safe workspace parameters directly from SAC YAML
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    env_cfg = config["env"]
    rx = float(env_cfg["radius"])
    ry = float(env_cfg["radius"])
    rz = float(env_cfg["z_radius"])
    z_center = float(env_cfg["z_center"])
    target_radius = float(env_cfg.get("target_radius", 0.001))

    print("=== SAC ELLIPSOIDAL PLANNING WORKSPACE (SAFE SPACE) ===")
    print(f"  Config file : {CONFIG_PATH}")
    print(f"  Semi-axes   : rx = {rx * 1000:.1f} mm, ry = {ry * 1000:.1f} mm, rz = {rz * 1000:.1f} mm")
    print(f"  Center      : (0.0, 0.0, {z_center * 1000:.1f}) mm")
    print(f"  Bounds      : X, Y in [{-rx * 1000:.1f}, +{rx * 1000:.1f}] mm | "
          f"Z in [{(z_center - rz) * 1000:.1f}, {(z_center + rz) * 1000:.1f}] mm")
    print(f"  Target tol. : {target_radius * 1000:.2f} mm")
    print("  Legend      : Green Shell/Wireframe = Safe Ellipsoid | "
          "Gold Ball = Start (0,0,z_c) | RGB Arrows = +X/+Y/+Z Semi-Axes")

    # 2. Load MuJoCo model and place test_ball at the start origin (0, 0, z_center)
    mj_model = mujoco.MjModel.from_xml_path(XML_PATH)
    mj_data = mujoco.MjData(mj_model)

    ball_body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "test_ball")
    if ball_body_id >= 0:
        ball_jnt_id = mj_model.body_jntadr[ball_body_id]
        qpos_adr = mj_model.jnt_qposadr[ball_jnt_id]
        qvel_adr = mj_model.jnt_dofadr[ball_jnt_id]
        mj_data.qpos[qpos_adr : qpos_adr + 3] = [0.0, 0.0, z_center]
        mj_data.qvel[qvel_adr : qvel_adr + 6] = 0.0

    mujoco.mj_forward(mj_model, mj_data)

    sample_targets = (
        sample_points_in_ellipsoid(N_SAMPLE_TARGETS, rx, ry, rz, z_center)
        if SHOW_SAMPLE_TARGETS
        else None
    )

    # 3. Optional high-resolution offscreen screenshot
    if SAVE_SCREENSHOT:
        out_path = os.path.join(PROJECT_ROOT, "logs", "plots", "mujoco_sac_workspace.png")
        save_offscreen_screenshot(
            mj_model, mj_data, out_path, rx, ry, rz, z_center, target_radius, sample_targets
        )

    # 4. Launch interactive MuJoCo 3D viewer (close window to exit)
    with mujoco.viewer.launch_passive(mj_model, mj_data) as viewer:
        viewer.cam.lookat[:] = [0.0, 0.0, z_center - 0.02]
        viewer.cam.distance = 0.24
        viewer.cam.elevation = -22.0
        viewer.cam.azimuth = 45.0

        with viewer.lock():
            viewer.user_scn.ngeom = 0
            populate_workspace_scene(
                viewer.user_scn,
                rx=rx,
                ry=ry,
                rz=rz,
                z_center=z_center,
                target_radius=target_radius,
                sample_targets=sample_targets,
            )
        viewer.sync()

        while viewer.is_running():
            viewer.sync()
            time.sleep(0.03)


if __name__ == "__main__":
    main()
