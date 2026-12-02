---
name: verify-hemisacoustic
description: Use for every HemisAcoustic project task, including implementation, debugging, simulation, experiments, reviews and technical explanations. Produce evidence the user can reproduce.
---

# Work on HemisAcoustic

1. Define what the user should be able to observe when the task is complete. Read the relevant parts of `PROJECT_CONTEXT.md` and inspect the current entry point, its callers, its configuration and the working diff. Resolve disagreements against the active code and settings. Keep edits scoped and preserve user changes.
2. Match nearby Python formatting and comment language. Reuse established APIs, use descriptive names and keep each function focused. Make units explicit where values cross config, simulation or observation boundaries. State tensor shape and axis order, coordinate frame or sign convention where a reader needs them to use the code correctly. Keep units visible in new local names where helpful, such as `displacement_m` or `tracking_error_mm`. Preserve existing interfaces and config keys unless the task changes them. See the [editable examples](references/recheck-examples.md#code-style-example).
3. Verify the requested behavior with a focused check, then exercise the normal entry point when it establishes the result. For a bug, reproduce it before editing when practical and rerun with the same inputs after editing. For a review, cite the affected files and symbols. For an explanation, show the derivation or source and a checkable example where useful. Review the final diff for unrelated changes and for consistency between code, config and documentation touched by the task.
4. Choose checks that can disprove the claim. Derive expected results independently of the code under test when practical. Set numerical tolerances from the requirement, precision or reference before judging the output. Record each verdict as **Passed**, **Failed** or **Unverified**. Give the missing dependency, measurement or other blocker for an unverified check, and keep any narrower evidence tied to the claim it supports.

## Python coding style

Use these observed conventions as defaults for new code. Follow the surrounding module when extending an existing interface.

- Use four-space indentation, snake_case for functions and ordinary variables, and PascalCase for classes. Keep established physics symbols such as c0 and rho_p where they make an equation easier to follow.
- Keep simulation state in solver or environment classes. In executable scripts, use named functions for stages such as trajectory generation, case execution and plotting, with a main() function and a Python main guard to run the workflow.
- Match the local use of type hints. In solver APIs, annotate NumPy arrays and PyTorch tensors so callers can see the boundary. The training and verification scripts use lighter annotations.
- Use short comments to explain the physical purpose or sequence of a calculation. Match the language of the file being edited. The training environment uses Vietnamese comments and the straight-line verifier uses English.

## Choose evidence for the task

- Acoustic field or force: trace geometry and site normals from XML, units, pressure convention, phase split, frequency, material constants and particle size relative to wavelength. Check against an independent formula or implementation with matched parameters. For force, hold phases fixed while differentiating potential. Check sign, magnitude and finite-difference convergence at an off-center point.
- Levitation and replay: distinguish commanded trap, gravitational equilibrium and simulated ball. Test net force balance and restoring stiffness in three dimensions. Check particle mass, gravity, damping, control interval and elapsed physics time. Use verify_piston_and_field.py for field diagnostics and verify_straight_line_control.py for moving-trap behavior when relevant. Record tracking error, target tolerance and drops. A plot or preset case label alone cannot establish success.
- RL: distinguish kinematic rollout success from MuJoCo tracking. For comparisons, use matched targets, seeds, time budgets and physical settings. Record checkpoint, evaluation count and success definition. Identify hardware calibration separately from agreement between simulations.

## Required visual evidence for particle motion

For every task that implements, applies, changes or evaluates an algorithm or controller for particle motion, generate and save plots from the verification run. Cover a representative run and include any failing case used to evaluate the change. Reuse existing diagnostics where they provide the required evidence.

- **Tracking error over time.** Plot the signed x, y and z errors and the 3D error magnitude versus elapsed simulation time, using a stated sign convention and units. Identify the reference path or commanded trap, show the applicable tolerance, and mark drop or loss-of-tracking events when they occur. Report peak and RMS tracking error and final distance to the target.
- **3D position and trajectory.** Overlay the particle path with the reference path or commanded trap. Mark the start, target, final particle position and any drop location. Label all axes with units and use equal spatial scaling so that tracking offsets are visible.
- **Force on the ball.** For physics runs, plot the x, y and z components of the force actually applied to the ball and its magnitude over time. Show the acoustic and damping contributions when modeled and show gravity separately when MuJoCo applies it. State the sampling interval and any reduction of substep data.
- **Gor’kov potential.** For acoustic runs, save XY, XZ and YZ slices using the phase settings from the same run and sample. Use slices through the commanded trap by default, label the fixed coordinate and potential units, and mark the ball location or its projection. Include the start, a point during travel and the end or drop, with elapsed time and a consistent color scale when comparing snapshots.

For a kinematic-only task, use the same error and 3D path plots and record which physical quantities the model does not compute. When the task claims physical tracking, run the MuJoCo replay to obtain the force and potential evidence. If required data or runtime is unavailable, record the affected check as **Unverified** and state how to obtain it.

Link the saved figures in the task report and give the command, scenario and parameters needed to regenerate them. Reuse the same time coordinates across diagnostics where possible. Pair plots with numerical acceptance checks and explain which result each plot supports.

## Write the recheck report

For implementation, debugging, experiments and reviews, save a Markdown report under `reports/` with a descriptive task filename. Update the same report for follow-up work on that task and link it in the final answer. For a short question, give the evidence directly in chat unless a file is requested. Use the [report template and worked example](references/recheck-examples.md) when drafting a report and adapt the sections to the task.

Record the goal, acceptance criteria, affected files and symbols, and why the changes or findings follow from the evidence. Include assumptions and any decisions that affect the result. Give copyable commands from the project root and record the inputs, relevant versions, config overrides, seed or checkpoint as applicable. For each check, give the expectation, the observed result with units where relevant, and the verdict. Link plots or logs actually produced. For any open acceptance criterion, give the specific check needed to resolve it. Keep the report proportional to the work.
