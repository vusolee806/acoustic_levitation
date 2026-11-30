# Project skill setup verification

The goal was to give every HemisAcoustic task a consistent coding and verification workflow. AGENTS.md points to project-skills/verify-hemisacoustic/SKILL.md. Its agents/openai.yaml provides the display metadata.

Run these PowerShell checks from the project root.

| Check | Command | Expected | Observed |
|---|---|---|---|
| Skill structure | `python "$env:USERPROFILE/.codex/skills/.system/skill-creator/scripts/quick_validate.py" project-skills/verify-hemisacoustic` | Validator passes | Skill is valid! |
| Project instruction resolves | `Test-Path ((Get-Content AGENTS.md -Raw) -split "read and apply ")[1].Split(" ")[0].TrimEnd(".")` | True | True |

Manual inspection confirmed coverage of task scope, code style, physics and replay checks, acceptance criteria, reproduction commands, measured outcomes and unresolved checks. This verifies file structure and content. Automatic use in a fresh conversation still needs a fresh-session check. Project files were written locally. Staging failed because the project Git index denied write access.
