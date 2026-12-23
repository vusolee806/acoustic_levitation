# HemisAcoustic

HemisAcoustic simulates a single particle in a hemispherical acoustic levitator. PPO, SAC and DDPG plan particle paths. MuJoCo simulates how the ball follows a moving acoustic trap.

## Installation

Install Miniconda or Anaconda. Open Anaconda Prompt in the project folder and run:

```bat
conda env create -f environment.yml
conda activate hemisacoustic
python -m pip install -e .
```

## Run verification

Run each script from the project folder.

```bat
python scripts/verify_piston_and_field.py
python scripts/verify_straight_line_control.py
```

The first checks the transducers and acoustic field. The second shows the ball tracking a straight-line path in MuJoCo.

## Run a trained policy in MuJoCo

Choose one simulation. Each loads its checkpoint from `logs/checkpoints/`. PPO also needs the matching `_vecnormalize.pkl` file.

```bat
python scripts/simulate_mujoco_ppo.py
python scripts/simulate_mujoco_sac.py
python scripts/simulate_mujoco_ddpg.py
```

If the checkpoint is missing, train the corresponding policy first.

| Policy | Train | Evaluate |
| --- | --- | --- |
| PPO | `python scripts/train_single.py` | `python scripts/evaluate_single.py` |
| SAC | `python scripts/train_sac.py` | `python scripts/evaluate_sac.py` |
| DDPG | `python scripts/train_ddpg.py` | `python scripts/evaluate_ddpg.py` |

## Core components

- [MuJoCo model](HemisAcoustic/assets/mujoco_levitator.xml) defines the bowl, transducers and ball.
- [Acoustic solver](HemisAcoustic/physics/acoustic_force_hemi.py) computes pressure, Gor’kov potential and radiation force.
- [Planning environment](HemisAcoustic/envs/train_env_single.py) defines particle motion, observations and rewards.
- [Configuration files](configs/) set workspace dimensions, training parameters and checkpoint paths.

## Optional offline digital twin

Run `python -m scripts.digital_twin --demo` from the project root (Python 3.11).
See [replay, calibration and checks](reports/digital_twin.md) and the
[hardware data request](hardware_twin/README.md). Training and policy replay remain independent.
