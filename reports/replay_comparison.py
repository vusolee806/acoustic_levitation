"""Replay the saved PPO commands and isolate the effect of the acoustic field."""
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.simulate_mujoco_ppo import generate_ppo_trajectory, smooth_and_interpolate_path
from HemisAcoustic.physics.acoustic_force_hemi import HemisphereAcousticSolver

torch.set_num_threads(1)
config = yaml.safe_load((ROOT / "configs/train_single.yaml").read_text(encoding="utf8"))
target = np.array([.025, -.015, .005])
waypoints, _ = generate_ppo_trajectory(config, "_v7", target)
path = smooth_and_interpolate_path(waypoints, config["env"]["delta_time"], .005)
straight = np.linspace(path[0], path[-1], len(path))
model = mujoco.MjModel.from_xml_path(str(ROOT / "HemisAcoustic/assets/mujoco_levitator.xml"))
body = model.body("test_ball").id
joint = model.body_jntadr[body]
pos = slice(model.jnt_qposadr[joint], model.jnt_qposadr[joint]+3)
vel = slice(model.jnt_dofadr[joint], model.jnt_dofadr[joint]+3)
fig, axes = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
print("path endpoint distance mm", 1000*np.linalg.norm(path[-1]-target))
for label, commands, amplitude in [
    ("PPO 40", path, 40), ("PPO 2.8", path, 2.8),
    ("PPO off", path, 0), ("Line 40", straight, 40), ("Line 2.8", straight, 2.8)
]:
    data = mujoco.MjData(model)
    data.qpos[pos] = commands[0]
    mujoco.mj_forward(model, data)
    solver = HemisphereAcousticSolver(model, p0=amplitude)
    history = []
    full = np.vstack(([commands[0]]*100, commands, [commands[-1]]*150))
    for command in full:
        phases = solver.solve_phases_twin_trap(command)
        for _ in range(10):
            force = solver.compute_radiation_force_from_phases(data.qpos[pos], phases)
            data.xfrc_applied[body,:3] = force - .00015*data.qvel[vel]
            mujoco.mj_step(model, data)
        history.append(data.qpos[pos].copy())
    ball = np.array(history)
    distance = 1000*np.linalg.norm(ball-target,axis=1)
    lag = 1000*np.linalg.norm(ball-full,axis=1)
    t = (np.arange(len(ball))+1)*.001
    axes[0].plot(t, distance, label=label)
    axes[1].plot(t, 1000*ball[:,2], label=label)
    print(label, "move end, hold end, RMS lag, peak lag (mm)",distance[-151],distance[-1],np.sqrt(np.mean(lag**2)),lag.max())
axes[0].axhline(1,ls=":",color="black")
axes[0].set(yscale="log",ylabel="Distance to target (mm)")
axes[1].set(xlabel="MuJoCo time (s)",ylabel="Ball z (mm)")
axes[0].legend()
fig.savefig(ROOT/"reports/ppo-line-comparison.png")
