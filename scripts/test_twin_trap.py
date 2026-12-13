# scripts/test_twin_trap.py

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import mujoco

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HemisAcoustic.physics.acoustic_force_hemi import HemisphereAcousticSolver


def compute_pressure_slice(solver, x_act, trap_pos, plane="xz", half_span=0.018, res=101):
    """Computes a 2D slice of acoustic pressure magnitude |p| (Pa) centered on trap_pos."""
    u_vals = np.linspace(trap_pos[0] - half_span, trap_pos[0] + half_span, res)

    if plane == "xz":
        v_vals = np.linspace(trap_pos[2] - half_span, trap_pos[2] + half_span, res)
        U_mesh, V_mesh = np.meshgrid(u_vals, v_vals)
        W_mesh = np.full_like(U_mesh, trap_pos[1])
        pts = np.stack([U_mesh.ravel(), W_mesh.ravel(), V_mesh.ravel()], axis=-1)
    elif plane == "xy":
        v_vals = np.linspace(trap_pos[1] - half_span, trap_pos[1] + half_span, res)
        U_mesh, V_mesh = np.meshgrid(u_vals, v_vals)
        W_mesh = np.full_like(U_mesh, trap_pos[2])
        pts = np.stack([U_mesh.ravel(), V_mesh.ravel(), W_mesh.ravel()], axis=-1)
    else:
        raise ValueError("plane must be 'xz' or 'xy'")

    pts_t = torch.tensor(pts, dtype=solver.dtype, device=solver.device)
    p_grid = solver.compute_pressure(pts_t, x_act).reshape(res, res).cpu().numpy()
    return U_mesh * 1000.0, V_mesh * 1000.0, p_grid


def compute_pressure_line_x(solver, x_act, trap_pos, half_span=0.018, n_pts=201):
    """Computes 1D acoustic pressure |p|(x) passing through trap_pos along the X-axis."""
    xs = np.linspace(trap_pos[0] - half_span, trap_pos[0] + half_span, n_pts)
    pts = np.repeat(trap_pos[None, :], n_pts, axis=0)
    pts[:, 0] = xs
    pts_t = torch.tensor(pts, dtype=solver.dtype, device=solver.device)
    p_line = solver.compute_pressure(pts_t, x_act).cpu().numpy()
    return xs * 1000.0, p_line


def main():
    # =========================================================================
    # USER SETTINGS
    # =========================================================================
    TRAP_POS = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    P0 = 4.25
    PLANE = "xz"          # "xz" matches the side-view bowl diagram; "xy" for top-down
    HALF_SPAN = 0.018     # +/- 18 mm window around focal point r_f
    GRID_RES = 101
    SAVE_FIG = False      # Set True to export high-res PNG to logs/plots/

    xml_path = os.path.join(PROJECT_ROOT, "HemisAcoustic", "assets", "mujoco_levitator.xml")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    solver = HemisphereAcousticSolver(mj_model, p0=P0)

    # 1. Solve transducer phases for BOTH cases
    x_focus = solver.solve_phases_naive(TRAP_POS, twin_trap=False)  # Left: Single Focus
    x_twin = solver.solve_phases_naive(TRAP_POS, twin_trap=True)    # Right: Twin-Trap (0 / pi)

    # 2. Compute 2D pressure slices and 1D X-axis pressure profiles
    U_f, V_f, P_focus = compute_pressure_slice(solver, x_focus, TRAP_POS, PLANE, HALF_SPAN, GRID_RES)
    U_t, V_t, P_twin = compute_pressure_slice(solver, x_twin, TRAP_POS, PLANE, HALF_SPAN, GRID_RES)

    x_mm, p_line_focus = compute_pressure_line_x(solver, x_focus, TRAP_POS, HALF_SPAN)
    _, p_line_twin = compute_pressure_line_x(solver, x_twin, TRAP_POS, HALF_SPAN)

    # Exact pressure right at focal point r_f
    rf_tensor = torch.tensor(TRAP_POS[None, :], dtype=solver.dtype, device=solver.device)
    p_rf_focus = solver.compute_pressure(rf_tensor, x_focus).item()
    p_rf_twin = solver.compute_pressure(rf_tensor, x_twin).item()

    print("=== PRESSURE COMPARISON AT FOCAL POINT r_f ===")
    print(f"  Phase Conjugation (No Split) : |p(r_f)| = {p_rf_focus:7.1f} Pa (Antinode / Max)")
    print(f"  Twin-Trap (Phase 0 / pi)     : |p(r_f)| = {p_rf_twin:7.1f} Pa (Node / Min)")
    print(f"  Twin-Trap Peak Lobe Pressure : |p|_max  = {p_line_twin.max():7.1f} Pa")

    # 3. Plot side-by-side comparison matching your diagram
    tp_mm = TRAP_POS * 1000.0
    v_label = "Z (mm)" if PLANE == "xz" else "Y (mm)"
    v_center = tp_mm[2] if PLANE == "xz" else tp_mm[1]

    # Shared scales so both cases are directly comparable
    p_vmax = max(P_focus.max(), P_twin.max())
    y_max = max(p_line_focus.max(), p_line_twin.max()) * 1.18

    fig = plt.figure(figsize=(13.5, 8.2))
    gs = GridSpec(2, 2, figure=fig, height_ratios=[1.75, 1.0], hspace=0.32, wspace=0.22)
    fig.suptitle(
        f"Acoustic Pressure Comparison ({PLANE.upper()} Plane) | "
        f"r_f = ({tp_mm[0]:.1f}, {tp_mm[1]:.1f}, {tp_mm[2]:.1f}) mm",
        fontsize=13,
        fontweight="bold",
    )

    # --- TOP LEFT: 2D Pressure (Phase Conjugation / Single Focus) ---
    ax_tl = fig.add_subplot(gs[0, 0])
    im1 = ax_tl.contourf(U_f, V_f, P_focus, levels=32, cmap="inferno", vmin=0.0, vmax=p_vmax)
    ax_tl.scatter(tp_mm[0], v_center, color="cyan", marker="+", s=130, lw=2, label="Focus $r_f$")
    ax_tl.axhline(v_center, color="white", ls=":", lw=1.0, alpha=0.7)
    ax_tl.set_title("Phase Conjugation (Single Focus)\nPressure Maximum at $r_f$ (Unstable)")
    ax_tl.set_xlabel("X (mm)")
    ax_tl.set_ylabel(v_label)
    ax_tl.set_aspect("equal", adjustable="box")
    ax_tl.legend(loc="upper right", fontsize=8)
    fig.colorbar(im1, ax=ax_tl, fraction=0.046, pad=0.04, label="|p| (Pa)")

    # --- TOP RIGHT: 2D Pressure (Twin-Trap 0 / pi) ---
    ax_tr = fig.add_subplot(gs[0, 1])
    im2 = ax_tr.contourf(U_t, V_t, P_twin, levels=32, cmap="inferno", vmin=0.0, vmax=p_vmax)
    ax_tr.scatter(tp_mm[0], v_center, color="lime", marker="+", s=130, lw=2, label="Trap $r_f$")
    ax_tr.axvline(tp_mm[0], color="white", ls="--", lw=1.1, alpha=0.7, label="0 / $\\pi$ Split")
    ax_tr.axhline(v_center, color="white", ls=":", lw=1.0, alpha=0.7)
    ax_tr.set_title("Twin-Trap (Phase 0 / Phase $\\pi$)\nPressure Minimum Between Two Lobes (Stable)")
    ax_tr.set_xlabel("X (mm)")
    ax_tr.set_ylabel(v_label)
    ax_tr.set_aspect("equal", adjustable="box")
    ax_tr.legend(loc="upper right", fontsize=8)
    fig.colorbar(im2, ax=ax_tr, fraction=0.046, pad=0.04, label="|p| (Pa)")

    # --- BOTTOM LEFT: 1D Pressure Profile (Single Focus) ---
    ax_bl = fig.add_subplot(gs[1, 0])
    ax_bl.plot(x_mm, p_line_focus, color="#3b6ea5", lw=2.2)
    ax_bl.fill_between(x_mm, p_line_focus, color="#8ab4e8", alpha=0.35)
    ax_bl.axvline(tp_mm[0], color="gray", ls="--", lw=1.0)
    ax_bl.annotate(
        f"$P_{{max}}$ = {p_rf_focus:.0f} Pa",
        xy=(tp_mm[0], p_rf_focus),
        xytext=(tp_mm[0] + 4.0, p_rf_focus * 0.92),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
        fontsize=9,
        fontweight="bold",
    )
    ax_bl.set_title("1D Pressure Profile Along X (Single Focus)")
    ax_bl.set_xlabel("X Position (mm)")
    ax_bl.set_ylabel("Acoustic Pressure |p| (Pa)")
    ax_bl.set_xlim(x_mm[0], x_mm[-1])
    ax_bl.set_ylim(0.0, y_max)
    ax_bl.grid(True, alpha=0.3)

    # --- BOTTOM RIGHT: 1D Pressure Profile (Twin-Trap) ---
    ax_br = fig.add_subplot(gs[1, 1])
    left_mask = x_mm <= tp_mm[0]
    right_mask = x_mm >= tp_mm[0]
    ax_br.plot(x_mm[left_mask], p_line_twin[left_mask], color="#3b6ea5", lw=2.2, label="Phase 0 side")
    ax_br.fill_between(x_mm[left_mask], p_line_twin[left_mask], color="#8ab4e8", alpha=0.35)
    ax_br.plot(x_mm[right_mask], p_line_twin[right_mask], color="#8e44ad", lw=2.2, label="Phase $\\pi$ side")
    ax_br.fill_between(x_mm[right_mask], p_line_twin[right_mask], color="#c39bd3", alpha=0.35)
    ax_br.axvline(tp_mm[0], color="gray", ls="--", lw=1.0)
    ax_br.annotate(
        f"$P \\approx 0$ ({p_rf_twin:.1f} Pa)",
        xy=(tp_mm[0], p_rf_twin),
        xytext=(tp_mm[0] + 3.5, y_max * 0.45),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.2),
        fontsize=9,
        fontweight="bold",
    )
    ax_br.set_title("1D Pressure Profile Along X (Twin-Trap)")
    ax_br.set_xlabel("X Position (mm)")
    ax_br.set_ylabel("Acoustic Pressure |p| (Pa)")
    ax_br.set_xlim(x_mm[0], x_mm[-1])
    ax_br.set_ylim(0.0, y_max)
    ax_br.grid(True, alpha=0.3)
    ax_br.legend(loc="upper right", fontsize=8)

    if SAVE_FIG:
        out_dir = os.path.join(PROJECT_ROOT, "logs", "plots")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, f"pressure_comparison_{PLANE}.png")
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        print(f"Saved figure to: {out_path}")

    plt.show()


if __name__ == "__main__":
    main()
