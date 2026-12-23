"""Offline single-ball twin. Coordinates use the XML world frame, XYZ in mm at I/O."""
import csv
from pathlib import Path

import mujoco
import numpy as np
import torch

from HemisAcoustic.physics.acoustic_force_hemi import HemisphereAcousticSolver


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        data = list(csv.DictReader(stream))
    if not data:
        raise ValueError(f"Empty CSV: {path}")
    return data


def vector(row, prefix=""):
    xyz = np.array([float(row[f"{prefix}{axis}_mm"]) for axis in "xyz"])
    if not np.isfinite(xyz).all():
        raise ValueError("Expected finite XYZ in mm")
    return xyz


def timestamps(data, key, run_id):
    times = np.array([int(row[key]) for row in data], dtype=np.int64)
    if not run_id or any(row["run_id"] != run_id for row in data):
        raise ValueError("Expected a single matching run_id")
    if np.any(np.diff(times) <= 0):
        raise ValueError(f"{key} must increase strictly")
    return times


def channel_weights(path):
    # Complex residual response in site_sensor_1 ... site_sensor_79 order.
    weights = np.full(79, np.nan, dtype=complex)
    for row in rows(path):
        i = int(row["site_id"]) - 1
        gain = float(row["gain"])
        phase = float(row["phase_deg"])
        if not 0 <= i < 79 or not np.isnan(weights[i]) or gain < 0 or not np.isfinite([gain, phase]).all():
            raise ValueError("Expected unique sites 1..79, nonnegative gain and finite phase")
        weights[i] = gain * np.exp(1j * np.deg2rad(phase))
    if not np.isfinite(weights).all():
        raise ValueError("Missing channel response")
    return torch.from_numpy(weights[:, None])


class DigitalTwin:
    def __init__(self, p0=4.8, drag=0.0, channels=None):
        if not np.isfinite([p0, drag]).all() or p0 <= 0 or drag < 0:
            raise ValueError("Require p0 > 0 and extra drag >= 0")
        xml = Path(__file__).parent / "assets" / "mujoco_levitator.xml"
        self.model = mujoco.MjModel.from_xml_path(str(xml))
        self.solver = HemisphereAcousticSolver(self.model, p0=p0)
        self.drag = drag
        self.weights = channel_weights(channels) if channels else 1.0
        self.ball = self.model.body("test_ball").id
        self.gravity_n = self.model.body_mass[self.ball] * self.model.opt.gravity
        if not np.isclose(self.model.body_mass[self.ball], self.solver.mass, atol=0, rtol=1e-9):
            raise ValueError("XML and solver mass disagree")

    def activation(self, trap_mm: np.ndarray) -> torch.Tensor:
        return self.solver.solve_phases_twin_trap(trap_mm * 1e-3) * self.weights

    def fit_static(self, observations):
        """Fit one positive pressure scale from settled positions, F_acoustic ∝ p0²."""
        forces = np.array([
            self.solver.compute_radiation_force_from_phases(
                vector(row) * 1e-3, self.activation(vector(row, "trap_"))
            ) for row in observations
        ])
        numerator = -forces.sum(axis=0) @ self.gravity_n
        if numerator <= 0:
            raise ValueError("No positive lift scale fits these observations")
        scale = numerator / np.sum(forces ** 2)
        residual_n = scale * forces + self.gravity_n
        return {
            "p0_pa_m": self.solver.p0 * np.sqrt(scale),
            "force_rms_uN": 1e6 * np.sqrt(np.mean(np.sum(residual_n ** 2, axis=1))),
            "points": len(forces),
        }

    def replay(self, times_us, traps_mm, end_us, initial_mm):
        """Hold each command until the next. Shorten the final substep at each edge."""
        model = self.model
        data = mujoco.MjData(model)
        joint = model.body_jntadr[self.ball]
        q = model.jnt_qposadr[joint]
        v = model.jnt_dofadr[joint]
        pos = data.qpos[q:q + 3]
        vel = data.qvel[v:v + 3]
        pos[:] = initial_mm * 1e-3
        mujoco.mj_forward(model, data)
        dt = model.opt.timestep
        step_us = round(dt * 1e6)
        if times_us[0] != 0 or np.any(np.diff(times_us) <= 0) or end_us <= times_us[-1]:
            raise ValueError("Commands must start at zero and end before replay finishes")
        samples = []
        try:
            for start, stop, trap in zip(times_us, [*times_us[1:], end_us], traps_mm, strict=True):
                x = self.activation(trap)
                for t in range(start, stop, step_us):
                    model.opt.timestep = min(step_us, stop - t) * 1e-6
                    radiation = self.solver.compute_radiation_force_from_phases(pos, x)
                    damping = -self.drag * vel
                    data.xfrc_applied[self.ball, :3] = radiation + damping
                    ball_mm = pos * 1000
                    mujoco.mj_step(model, data)
                    # qfrc_passive is evaluated at the start of this Euler step.
                    samples.append((t, *trap, *ball_mm, *radiation, *damping, *data.qfrc_passive[v:v + 3]))
        finally:
            model.opt.timestep = dt
        if abs(data.time - end_us * 1e-6) > 1e-8:
            raise RuntimeError("Unexpected MuJoCo elapsed time")
        samples.append((end_us, *traps_mm[-1], *(pos * 1000), *([np.nan] * 9)))
        return np.asarray(samples)


def compare_frames(frames, run_id, origin_us, samples):
    times = timestamps(frames, "t_capture_us", run_id) - origin_us
    predictions = np.column_stack([
        np.interp(times, samples[:, 0], axis) for axis in samples[:, 4:7].T
    ])
    errors = []
    drops = []
    invalid = outside = 0
    for t, row, sim_mm in zip(times, frames, predictions):
        if row["valid"] not in ("0", "1") or row["drop_confirmed"] not in ("0", "1"):
            raise ValueError("Camera flags must be 0 or 1")
        if t < 0 or t > samples[-1, 0]:
            outside += 1
            continue
        if row["drop_confirmed"] == "1":
            drops.append(int(t))
        if row["valid"] == "0":
            invalid += 1
            continue
        errors.append([t, *(vector(row) - sim_mm)])
    if not errors:
        raise ValueError("No valid camera frames within replay")
    delta = np.array(errors)[:, 1:]
    return errors, dict(valid=len(errors), invalid=invalid, outside=outside,
                        drop_frames_us=drops, bias_mm=delta.mean(axis=0).tolist(),
                        rmse_xyz_mm=np.sqrt(np.mean(delta ** 2, axis=0)).tolist(),
                        rmse_3d_mm=np.sqrt(np.mean(np.sum(delta ** 2, axis=1))))
