# Required visualization for particle motion

## Goal and changes

Make saved verification plots mandatory for tasks involving particle motion. The [skill's new section](../project-skills/verify-hemisacoustic/SKILL.md#required-visual-evidence-for-particle-motion) requires tracking error over time and a 3D trajectory comparison for motion runs, plus applied force for physics runs and XY, XZ and YZ Gor’kov potential slices for acoustic runs.

The skill requires plots from the verification run, numerical checks, and report links with regeneration commands. A kinematic-only run provides trajectory and tracking evidence. A physical tracking claim requires the diagnostic data from MuJoCo replay.

## Skill validation

Run from the project root in PowerShell.

```powershell
python "$env:USERPROFILE/.codex/skills/.system/skill-creator/scripts/quick_validate.py" project-skills/verify-hemisacoustic
rg -n -A 12 '^## Required visual evidence' project-skills/verify-hemisacoustic/SKILL.md
```

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Skill structure | Validator returns exit code `0` | `Skill is valid!`, exit code `0` | Passed |
| Instruction coverage | Four diagnostic types, scope by model, saved artifacts and report requirements | All present in the new section | Passed |

## Remaining verification

This is a skill update. Generation of the figures remains unverified until a particle-motion task runs with the updated workflow. The next straight-line verification can exercise the requirements by saving all four diagnostic types and checking them against the run's numerical results.
