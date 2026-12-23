"""Run from the repository root with python -m scripts.digital_twin."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from HemisAcoustic.digital_twin import DigitalTwin, compare_frames, rows, timestamps, vector


def demo():
    from scripts.verify_straight_line_control import generate_straight_line_trajectory

    path, times = generate_straight_line_trajectory(
        np.zeros(3), np.array([0.003, 0.002, 0]), speed=0.03, dt_ctrl=0.005
    )
    return np.rint(times * 1e6).astype(int), path * 1000, round((times[-1] + 0.005) * 1e6)


def components(ax, time_ms, values):
    ax.plot(time_ms, values, label=list("XYZ"))
    ax.plot(time_ms, np.linalg.norm(values, axis=1), "k--", label="3D")
    ax.grid(alpha=0.2)
    ax.legend(ncol=4, fontsize=8)


def diagnostics(twin, samples, out, camera=None):
    ms = samples[:, 0] / 1000
    trap, ball = samples[:, 1:4], samples[:, 4:7]
    delta = ball - trap
    error = np.linalg.norm(delta, axis=1)
    losses = np.flatnonzero((delta[:, 2] < -12) | (error > 15))
    drop = int(losses[0]) if len(losses) else None
    fig = plt.figure(figsize=(12, 5), layout="constrained")
    ax = fig.add_subplot(121)
    components(ax, ms, delta)
    ax.axhline(1, color="gray", ls=":", label="1 mm target radius")
    ax.set(xlabel="Time (ms)", ylabel="Ball − trap (mm)", title="Tracking error")
    if drop is not None:
        ax.axvline(ms[drop], color="red", label="Simulated loss")
    ax.legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    ax = fig.add_subplot(122, projection="3d")
    ax.plot(*trap.T, "--", label="Trap")
    ax.plot(*ball.T, label="Ball")
    for point, label, marker in [(ball[0], "Start", "o"), (trap[-1], "Target", "*"),
                                 (ball[-1], "Final", "X")]:
        ax.scatter(*point, marker=marker, s=65, label=label)
    if drop is not None:
        ax.scatter(*ball[drop], color="red", label="Loss")
    points = np.vstack([trap, ball])
    span = np.maximum(np.ptp(points, axis=0), 0.1)
    center = (points.min(axis=0) + points.max(axis=0)) / 2
    for setter, mid, width in zip([ax.set_xlim, ax.set_ylim, ax.set_zlim], center, span):
        setter(mid - width * 0.55, mid + width * 0.55)
    ax.set_box_aspect(span, zoom=0.84)
    ax.set(xlabel="X (mm)", ylabel="Y (mm)", zlabel="Z (mm)")
    ax.legend(fontsize=8)
    fig.savefig(out / "tracking.png", dpi=140)
    plt.close(fig)

    acoustic, drag, fluid = np.split(samples[:-1, 7:], 3, axis=1)
    gravity = np.broadcast_to(twin.gravity_n, acoustic.shape)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9), layout="constrained", sharex=True)
    for ax, name, force in zip(axes.flat,
            ["Acoustic", "Extra linear drag", "Applied (acoustic + extra drag)",
             "MuJoCo passive", "Gravity", "Sum before contacts"],
            [acoustic, drag, acoustic + drag, fluid, gravity, acoustic + drag + fluid + gravity]):
        components(ax, ms[:-1], force * 1e6)
        ax.set(title=name, ylabel="Force (µN)", xlabel="Time (ms)")
    fig.suptitle("Every physics step, sampled before integration (≤ 0.1 ms)")
    fig.savefig(out / "forces.png", dpi=130)
    plt.close(fig)

    last = drop if drop is not None else len(ms) - 1
    changes = np.flatnonzero(np.any(np.diff(trap[:last + 1], axis=0), axis=1)) + 1
    middle = changes[len(changes) // 2] if len(changes) else last // 2
    potential(twin, trap, ball, ms, [0, middle, last], out)
    return dict(duration_ms=ms[-1], steps=len(ms) - 1, peak_mm=error.max(),
                rms_mm=np.sqrt(np.average(error[:-1] ** 2, weights=np.diff(ms))),
                final_mm=error[-1], within_1mm=bool(error[-1] <= 1),
                first_loss_ms=None if drop is None else ms[drop], camera=camera)


def potential(twin, trap, ball, ms, indices, out):
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), layout="constrained")
    span = max(5, np.max(np.abs(ball[indices] - trap[indices])) * 1.1)
    u, v = np.meshgrid(*[np.linspace(-span, span, 51)] * 2)
    images = []
    for row, i in zip(axes, indices):
        x = twin.activation(trap[i])
        for ax, (a, b, c) in zip(row, [(0, 1, 2), (0, 2, 1), (1, 2, 0)]):
            pts = np.tile(trap[i], (u.size, 1))
            pts[:, a] += u.ravel()
            pts[:, b] += v.ravel()
            energy = twin.solver.compute_gorkov_potential(torch.from_numpy(pts * 1e-3), x)
            images.append(ax.pcolormesh(u + trap[i, a], v + trap[i, b],
                                        energy.numpy().reshape(u.shape) * 1e9, shading="auto"))
            ax.plot(trap[i, a], trap[i, b], "w+", ms=12)
            ax.plot(ball[i, a], ball[i, b], "ro", ms=4)
            ax.set(aspect="equal", xlabel="XYZ"[a] + " (mm)", ylabel="XYZ"[b] + " (mm)",
                   title=f"{ms[i]:.2f} ms, {'XYZ'[c]} = {trap[i,c]:.2f} mm")
    low = min(im.get_clim()[0] for im in images)
    high = max(im.get_clim()[1] for im in images)
    for im in images:
        im.set_clim(low, high)
    fig.colorbar(images[0], ax=axes, label="Gor’kov U (nJ)")
    fig.suptitle("White +  trap       Red dot  projected ball")
    fig.savefig(out / "potential.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", action="store_true")
    mode.add_argument("--commands", type=Path)
    mode.add_argument("--fit-static", type=Path)
    parser.add_argument("--camera", type=Path)
    parser.add_argument("--channels", type=Path)
    parser.add_argument("--duration-us", type=int, help="Time from first applied command")
    parser.add_argument("--initial-mm", nargs=3, type=float)
    parser.add_argument("--p0", type=float, default=4.8, help="Pa m")
    parser.add_argument("--drag", type=float, default=0, help="Additional N s/m")
    parser.add_argument("--out", type=Path, default=Path("logs/digital_twin"))
    args = parser.parse_args()
    if not args.commands and (args.camera or args.duration_us is not None):
        parser.error("--camera and --duration-us require --commands")
    torch.set_num_threads(1)
    twin = DigitalTwin(args.p0, args.drag, args.channels)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if args.fit_static:
        result = twin.fit_static(rows(args.fit_static))
        filename = "fit.json"
    else:
        frames = rows(args.camera) if args.camera else None
        if args.demo:
            times, traps, end = demo()
            run_id, origin = "synthetic", 0
        else:
            commands = rows(args.commands)
            run_id = commands[0]["run_id"]
            times = timestamps(commands, "t_apply_us", run_id)
            origin = int(times[0])
            times -= origin
            traps = np.array([vector(row, "trap_") for row in commands])
            end = args.duration_us
            if end is None:
                if not frames:
                    parser.error("Provide --duration-us or --camera")
                end = int(frames[-1]["t_capture_us"]) - origin
        initial = np.array(args.initial_mm) if args.initial_mm else traps[0]
        if not np.isfinite(initial).all():
            parser.error("Expected finite initial position")
        samples = twin.replay(times, traps, end, initial)
        camera = None
        if frames:
            errors, camera = compare_frames(frames, run_id, origin, samples)
            np.savetxt(out / "camera_minus_sim.csv", errors, delimiter=",",
                       header="elapsed_us,dx_mm,dy_mm,dz_mm", comments="")
        columns = ["elapsed_us"] + [f"{name}_{axis}_{unit}" for name, unit in
                   [("trap", "mm"), ("ball", "mm"), ("acoustic", "N"),
                    ("extra_drag", "N"), ("passive", "N")] for axis in "xyz"]
        np.savetxt(out / "trace.csv", samples, delimiter=",", header=",".join(columns), comments="")
        result = diagnostics(twin, samples, out, camera)
        result.update(run_id=run_id, origin_us=origin, p0_pa_m=args.p0, extra_drag_ns_m=args.drag,
                      initial_mm=initial.tolist(), channels=str(args.channels) if args.channels else None)
        filename = "summary.json"
    report = json.dumps(result, indent=2, allow_nan=False)
    (out / filename).write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
