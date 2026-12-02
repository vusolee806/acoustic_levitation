# Python coding style review

The goal was to identify recurring conventions in active project code and preserve them as editable defaults. The new Python coding style section in the project skill covers naming, code organization, annotations and comments.

| Source and symbol | Observation |
| --- | --- |
| HemisAcoustic/physics/acoustic_force_hemi.py, HemisphereAcousticSolver.compute_radiation_force | Named solver class, snake_case method, array annotations and conventional physical symbols |
| HemisAcoustic/envs/train_env_single.py, TrainEnvSingle.step | Stateful environment with Vietnamese comments describing the update stages |
| scripts/train_sac.py, SaveBestSACCallback and main | Stateful callback and script-level orchestration with a main guard |
| scripts/verify_straight_line_control.py, run_case and plot_tracking_summary | Named workflow stages, English comments and lightly annotated script functions |

Run from the project root in PowerShell.

```powershell
rg -n '^class |^def |^    def |^if __name__|^ *#' HemisAcoustic/physics/acoustic_force_hemi.py HemisAcoustic/envs/train_env_single.py scripts/train_sac.py scripts/verify_straight_line_control.py
python "$env:USERPROFILE/.codex/skills/.system/skill-creator/scripts/quick_validate.py" project-skills/verify-hemisacoustic
rg -n '^## Python coding style' project-skills/verify-hemisacoustic/SKILL.md
```

The source inspection supports these defaults across the sampled files. The skill validator returned “Skill is valid!” and the heading lookup located the new section. Both checks passed. This review sampled four active modules. Individual files can have additional local conventions.

