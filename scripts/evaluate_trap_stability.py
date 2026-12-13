# scripts/evaluate_trap_stability.py
import os
import sys
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
import mujoco

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from HemisAcoustic.physics.acoustic_force_hemi import HemisphereAcousticSolver

P0_UNIFIED = 4.80  # Pa*m


def compute_local_xz_slice(solver, x_act, trap_pos, half_span=0.010, res=81, q_res=13):
    """Cắt mặt phẳng x-z đi qua đúng y = trap_pos[1] với cửa sổ cục bộ quanh trap_pos."""
    dx = np.linspace(-half_span, half_span, res)
    dz = np.linspace(-half_span, half_span, res)
    DX, DZ = np.meshgrid(dx, dz)

    X = trap_pos[0] + DX
    Y = np.full_like(X, trap_pos[1])
    Z = trap_pos[2] + DZ

    pts = torch.tensor(np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1), dtype=torch.float32)
    U_uJ = solver.compute_gorkov_potential(pts, x_act).reshape(res, res).numpy() * 1e6

    qdx = np.linspace(-half_span * 0.8, half_span * 0.8, q_res)
    qdz = np.linspace(-half_span * 0.8, half_span * 0.8, q_res)
    QDX, QDZ = np.meshgrid(qdx, qdz)
    Fx = np.zeros_like(QDX)
    Fz = np.zeros_like(QDZ)

    for r in range(q_res):
        for c in range(q_res):
            pos = np.array([trap_pos[0] + QDX[r, c], trap_pos[1], trap_pos[2] + QDZ[r, c]])
            F = solver.compute_radiation_force_from_phases(pos, x_act)
            Fx[r, c], Fz[r, c] = F[0], F[2]

    return DX * 1000.0, DZ * 1000.0, U_uJ, QDX * 1000.0, QDZ * 1000.0, Fx, Fz


def analyze_vertical_stability(solver, x_act, trap_pos, dz_lim=0.004, n_pts=321):
    """Quét F_ARF,z dọc trục z quanh trap_pos, tìm cân bằng ổn định Fz = mg (dFz/dz < 0)."""
    dz_arr = np.linspace(-dz_lim, dz_lim, n_pts)
    fz_arr = np.zeros(n_pts)

    for i, dz in enumerate(dz_arr):
        pos = np.array([trap_pos[0], trap_pos[1], trap_pos[2] + dz])
        fz_arr[i] = solver.compute_radiation_force_from_phases(pos, x_act)[2]

    mg = float(solver.mg)
    fz_max = float(np.max(fz_arr))
    margin = fz_max / mg

    # Tìm tất cả các giao điểm ổn định (Fz cắt mg từ dương sang âm) và chọn điểm gần z_trap nhất
    diff = fz_arr - mg
    candidates = []
    for i in range(n_pts - 1):
        if diff[i] >= 0.0 and diff[i + 1] < 0.0:
            frac = diff[i] / (diff[i] - diff[i + 1])
            dz_eq = dz_arr[i] + frac * (dz_arr[i + 1] - dz_arr[i])
            kz = -(fz_arr[i + 1] - fz_arr[i]) / (dz_arr[i + 1] - dz_arr[i])  # N/m
            candidates.append((abs(dz_eq), dz_eq, kz))

    if candidates:
        candidates.sort(key=lambda item: item[0])
        _, dz_eq_m, kz_nm = candidates[0]
    else:
        dz_eq_m, kz_nm = np.nan, np.nan

    return {
        "dz_mm": dz_arr * 1000.0,
        "fz_uN": fz_arr * 1e6,
        "mg_uN": mg * 1e6,
        "fz_max_uN": fz_max * 1e6,
        "margin": margin,
        "dz_eq_mm": dz_eq_m * 1000.0 if np.isfinite(dz_eq_m) else np.nan,
        "kz_N_per_m": kz_nm,
    }


def main():
    xml_path = os.path.join(PROJECT_ROOT, "HemisAcoustic", "assets", "mujoco_levitator.xml")
    mj_model = mujoco.MjModel.from_xml_path(xml_path)
    solver = HemisphereAcousticSolver(mj_model, p0=P0_UNIFIED)

    out_dir = os.path.join(PROJECT_ROOT, "logs", "chapter4")
    os.makedirs(out_dir, exist_ok=True)

    locations = [
        ("Workspace center (0, 0, 0) mm", np.array([0.0, 0.0, 0.0])),
        ("Off-center target (20, -10, 8) mm", np.array([0.020, -0.010, 0.008])),
    ]

    slices = []
    v_profiles = []
    summary_rows = []

    for label, pos in locations:
        x_act = solver.solve_phases_naive(pos, twin_trap=True)
        sl = compute_local_xz_slice(solver, x_act, pos, half_span=0.010, res=81, q_res=13)
        vp = analyze_vertical_stability(solver, x_act, pos, dz_lim=0.004, n_pts=321)
        slices.append((label, pos, sl))
        v_profiles.append((label, vp))

        print(
            f"[{label}] mg={vp['mg_uN']:.2f} uN | Fz_max={vp['fz_max_uN']:.2f} uN "
            f"({vp['margin']:.2f}x mg) | z_eq - z_trap = {vp['dz_eq_mm']:+.3f} mm | "
            f"k_z = {vp['kz_N_per_m']:.4f} N/m"
        )
        summary_rows.append({
            "location": label,
            "p0_Pa_m": P0_UNIFIED,
            "mg_uN": round(vp["mg_uN"], 3),
            "fz_max_uN": round(vp["fz_max_uN"], 3),
            "fz_max_over_mg": round(vp["margin"], 3),
            "z_eq_offset_mm": round(vp["dz_eq_mm"], 3),
            "stiffness_kz_N_per_m": round(vp["kz_N_per_m"], 5),
        })

    # --- Figure 4.4: Side-by-side XZ Gor'kov potential + ARF vectors (shared color scale) ---
    vmin = min(sl[2].min() for _, _, sl in slices)
    vmax = max(sl[2].max() for _, _, sl in slices)
    levels = np.linspace(vmin, vmax, 32)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), constrained_layout=True)
    for i, (label, pos, (DX, DZ, U_uJ, QDX, QDZ, Fx, Fz)) in enumerate(slices):
        ax = axes[i]
        cf = ax.contourf(DX, DZ, U_uJ, levels=levels, cmap="viridis", vmin=vmin, vmax=vmax)
        ax.quiver(QDX, QDZ, Fx, Fz, color="white", alpha=0.85, scale_units="xy")
        ax.scatter(0.0, 0.0, color="red", marker="+", s=90, lw=1.8, label="Trap center")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel(r"$x - x_{\mathrm{trap}}$ (mm)")
        ax.set_ylabel(r"$z - z_{\mathrm{trap}}$ (mm)")
        ax.set_title(f"({chr(97 + i)}) {label}", fontsize=10)
        ax.legend(loc="upper right", fontsize=8)

    fig.colorbar(cf, ax=axes, label=r"Gor'kov Potential $U$ ($\mu$J)", shrink=0.92)
    plt.savefig(os.path.join(out_dir, "fig4_4_gorkov_comparison.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4.5: Vertical force F_ARF,z vs. z - z_trap ---
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    colors = ["tab:blue", "tab:orange"]
    for (label, vp), col in zip(v_profiles, colors):
        ax.plot(vp["dz_mm"], vp["fz_uN"], color=col, lw=2.0, label=label)
        if np.isfinite(vp["dz_eq_mm"]):
            ax.scatter(vp["dz_eq_mm"], vp["mg_uN"], color=col, edgecolors="black", s=65, zorder=5)

    mg_uN = v_profiles[0][1]["mg_uN"]
    ax.axhline(mg_uN, color="red", ls="--", lw=1.6, label=rf"Particle weight $mg = {mg_uN:.2f}\,\mu\mathrm{{N}}$")
    ax.axvline(0.0, color="gray", ls=":", lw=1.1)
    ax.set_xlabel(r"Vertical Offset $z - z_{\mathrm{trap}}$ (mm)")
    ax.set_ylabel(r"Vertical Radiation Force $F_{\mathrm{ARF},z}$ ($\mu$N)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig4_5_vertical_stability.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    csv_path = os.path.join(out_dir, "section4_3_stability_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"\nSaved Figures 4.4/4.5 & stability CSV to: {out_dir}")


if __name__ == "__main__":
    main()
