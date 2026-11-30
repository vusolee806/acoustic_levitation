# Editable recheck examples

## Code style example

Keep units visible when a value crosses from the config to a display. Here the displacement is along one axis for an action component of `+1`.

```python
# Original
step = env_config["max_velocity"] * env_config["delta_time"] * 1000
```

```python
# Revised
max_velocity_m_s = env_config["max_velocity"]
control_interval_s = env_config["delta_time"]
axis_step_m = max_velocity_m_s * control_interval_s
axis_step_mm = axis_step_m * 1000.0
```

## Copyable report template

Copy this outline to `reports/<task-name>.md` and replace the bracketed text. Keep earlier results when they explain a fix or follow-up.

````markdown
# [Task name]

## Goal and acceptance criteria

[Requested outcome and the observations that would satisfy it.]

## Changes or findings

- [File and symbol, what changed or what you found, and why it matters.]
- [Assumptions or decisions that affect the result.]

## Reproduce

Run from the project root with [relevant interpreter and dependency versions].
Inputs are [config, overrides, seed, checkpoint or measurement setup as applicable].

```powershell
# [Exact command or sequence actually run]
```

## Results

| Check | Expected result or tolerance | Observed result | Verdict |
| --- | --- | --- | --- |
| [Check name or scenario] | [Threshold, units and basis] | [Measurement, output or reason unavailable] | [Passed / Failed / Unverified] |

## Remaining checks

[Open criterion, why it remains open, and how to verify it. Link any logs or plots cited above.]
````

## Worked report example

### Goal and acceptance criteria

Review the DDPG configuration comment for displacement per control step. The comment should agree with the distance along one axis for an action component of `+1`.

### Finding

The DDPG config sets `env.max_velocity` to `0.02 m/s` and `env.delta_time` to `0.02 s`. `TrainEnvSingle.step` scales each action component by the configured velocity and advances position by velocity times the control interval. For action `[1, 0, 0]`, the expected x displacement is `0.02 m/s × 0.02 s = 0.0004 m = 0.4 mm`. The config comment says `1 mm/step`. [DDPG config](../../../configs/train_ddpg_single.yaml) · [TrainEnvSingle](../../../HemisAcoustic/envs/train_env_single.py)

### Reproduce

Run from the project root using PowerShell, Python 3.13.9 and PyYAML 6.0.3. The check uses the DDPG config as written, with no overrides or random inputs.

```powershell
@'
from math import isclose
from pathlib import Path

import yaml

config_path = Path("configs/train_ddpg_single.yaml")
env = yaml.safe_load(config_path.read_text(encoding="utf-8"))["env"]
expected_step_mm = 0.4
tolerance_mm = 1e-9
step_mm = env["max_velocity"] * env["delta_time"] * 1000.0

print(f"Configured full-action step: {step_mm:.9f} mm")
assert isclose(step_mm, expected_step_mm, rel_tol=0.0, abs_tol=tolerance_mm)
'@ | python -
```

### Results

| Check | Expected result or tolerance | Observed result | Verdict |
| --- | --- | --- | --- |
| Configured one-axis displacement | `0.4 mm ± 1e-9 mm`, allowing rounding in the unit conversion | `0.400000000 mm`, exit code `0` | Passed |
| Comment agrees with calculated displacement | `0.4 mm/step` for a unit action component | `1 mm/step` | Failed |

### Remaining checks

This example covers a read-only configuration review. If the comment is corrected, rerun the calculation and compare the comment with `0.4 mm/step`.
