# HemisAcoustic skill and recheck examples

## Goal and acceptance criteria

Give project tasks a consistent coding and verification workflow. The existing `AGENTS.md` path should resolve to a valid skill. The skill should explain scoped editing, unit conventions and checks for physics, replay and RL. A reader should be able to copy a report template and reproduce the worked example from the project root.

## Changes and decisions

- [`SKILL.md`](../project-skills/verify-hemisacoustic/SKILL.md) now gives more specific coding, verification and reporting guidance.
- [`recheck-examples.md`](../project-skills/verify-hemisacoustic/references/recheck-examples.md) adds a Python before-and-after example, a copyable report template and a worked DDPG config review.
- Extended the existing skill because `AGENTS.md` already directs agents to it. Used a read-only review for the worked example and kept the DDPG comment correction outside this task.

## Skill and link checks

Run from the project root in PowerShell. The validator uses the installed skill-creator script and Python 3.13.9.

```powershell
python "$env:USERPROFILE/.codex/skills/.system/skill-creator/scripts/quick_validate.py" project-skills/verify-hemisacoustic
$skillPath = [regex]::Match((Get-Content AGENTS.md -Raw), 'read and apply (\S+\.md)').Groups[1].Value
$skill = Get-Content -LiteralPath $skillPath -Raw
$examplePath = Join-Path (Split-Path $skillPath) 'references/recheck-examples.md'
$example = Get-Content -LiteralPath $examplePath -Raw
$skill -match 'references/recheck-examples\.md#code-style-example'
$example -match '(?m)^## Code style example\r?$'
foreach ($link in [regex]::Matches($example, '\]\((\.\./[^)]+)\)')) {
    Test-Path -LiteralPath (Join-Path (Split-Path $examplePath) $link.Groups[1].Value) -PathType Leaf
}
```

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Skill validation | Exit code `0` | `Skill is valid!`, exit code `0` | Passed |
| Project routing and references | Readable skill and examples, code style anchor present, both source links resolve | All resolved | Passed |

## Worked example check

Run the PowerShell block under **Worked report example** in [the examples](../project-skills/verify-hemisacoustic/references/recheck-examples.md), then run `rg -n 'delta_time:' configs/train_ddpg_single.yaml`. The example uses Python 3.13.9 and PyYAML 6.0.3.

| Check | Expected | Observed | Verdict |
| --- | --- | --- | --- |
| Example calculation | `0.4 mm ± 1e-9 mm` for a unit action component on one axis | `0.400000000 mm`, exit code `0` | Passed |
| Worked report matches the source comment | Example records the existing `1 mm/step` comment as a mismatch | `rg` returned `1 mm/step` on line 8 | Passed |

## Remaining checks

Fresh-chat behavior is unverified. To check it, open a new chat in this workspace, request a small project task and check whether the response follows the skill and includes reproducible evidence. The worked example verifies a config calculation and source finding.
