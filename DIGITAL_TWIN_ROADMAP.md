# PROJECT: Physics-Based Digital Twin for Acoustic Levitation

## 1. ROLE AND OBJECTIVE

Act as a research software engineer specializing in computational
acoustics, acoustic levitation, system identification, numerical
optimization, reinforcement learning, and physics-based simulation.

Your objective is to extend my existing acoustic levitation project
into a physics-based Digital Twin that can accurately predict the
behavior of a real acoustic levitation system and eventually support
sim-to-real reinforcement learning.

Prioritize physical correctness, experimental validation,
reproducibility, and modular implementation.

Do not unnecessarily rewrite the existing project.

---

## 2. UNDERSTAND THE EXISTING PROJECT FIRST

Before implementing anything, inspect the entire relevant project,
especially:

- PROJECT_CONTEXT.md
- AGENTS.md
- README.md
- HemisAcoustic/physics/
- HemisAcoustic/envs/
- HemisAcoustic/assets/
- configs/
- scripts/
- tests/
- reports/
- realData/
- insitu_optimization/

Inspect the existing Git working tree and preserve user changes.

Understand the relationships between:

1. Acoustic pressure calculation.
2. Transducer geometry and directivity.
3. Phase generation.
4. Gor'kov potential.
5. Acoustic radiation force.
6. MuJoCo particle dynamics.
7. SAC trajectory planning.
8. Physical trajectory replay.
9. Experimental hardware measurements.

Treat the active source code and configuration as the source of
truth when documentation and implementation disagree.

Identify existing functions that can be reused before creating new
implementations.

---

## 3. EXISTING SYSTEM DESCRIPTION

The current system consists of:

- A hemispherical acoustic levitator.
- 79 ultrasonic transducers.
- Five concentric transducer rings.
- Nominal array radius of 86 mm.
- Nominal operating frequency of 40 kHz.
- Camera-based particle tracking.
- FPGA-based transducer control.
- A single levitated particle.
- A PyTorch-based acoustic physics solver.
- MuJoCo for particle dynamics simulation.
- Soft Actor-Critic (SAC) for trajectory planning.

Current nominal simulation parameters include:

- Speed of sound: 343 m/s.
- Air density: 1.225 kg/m³.
- Particle radius: 1.8 mm.
- Particle density: 40 kg/m³.
- Particle sound speed: 1150 m/s.
- Transducer radius: 5 mm.
- Acoustic source coefficient used in SAC replay: 4.80 Pa·m.

Verify all values against the current source code.

These parameters are currently simulation assumptions and must
remain configurable until experimentally confirmed.

The existing pipeline separates:

Stage 1:
SAC generates a sequence of 3D waypoints in a kinematic environment.

Stage 2:
The trajectory is replayed using the acoustic solver and MuJoCo,
where acoustic radiation forces physically move the particle.

Preserve this existing baseline for future comparison.

---

## 4. REFERENCE RESEARCH PAPER

Use the following paper as the main methodological reference:

Fushimi et al. (2024)
"A digital twin approach for experimental acoustic hologram
optimization"

DOI:
https://doi.org/10.1038/s44172-024-00160-0

The original research repository has already been downloaded into:

insitu_optimization/

Study its implementation, especially:

- common_parameters.py
- eq_common_parameters.py
- eq_functions4experiments.py
- step_2_numerical_optimize.py
- step_4_experimental_optimize2match.py
- step_6_calculating_equilibirum.m
- step_7_fit_equilibrium.m
- step_10_experimental_eq_nooptimization.py
- step_11_experimental_eq_optimization.py
- step_12_send_optimized_trajectory.py

Understand how the authors:

1. Calculate numerical equilibrium positions.
2. Fit a surrogate equilibrium model.
3. Obtain experimental particle positions.
4. Combine experimental measurements with numerical gradients.
5. Optimize focal positions.
6. Generate corrected trajectories.

The reference implementation uses a different array geometry,
hardware configuration, and software framework.

Adapt the methodology to our 79-transducer hemispherical system.

Implement our own compatible modules using PyTorch, NumPy,
SciPy, and the existing project architecture.

Respect the original repository's license and attribution
requirements.

Do not modify the reference repository.
Do not copy hardware-specific code directly into the main project.
Do not commit or upload the reference repository.

---

## 5. MAIN RESEARCH OBJECTIVES

The Digital Twin should eventually answer the following questions:

1. How accurately does the current acoustic physics model predict
   the real particle equilibrium position?

2. How does trap stiffness vary throughout the workspace?

3. Why does the particle exhibit vertical displacement and
   oscillation during movement?

4. Can experimental measurements reduce the simulation-to-reality
   gap?

5. Can a differentiable surrogate model efficiently compensate
   for experimental positioning errors?

6. Can a calibrated Digital Twin improve SAC performance and
   sim-to-real transfer?

Distinguish between:

- Physical model calibration.
- Static equilibrium prediction.
- Dynamic trajectory prediction.
- Experimental position optimization.
- Closed-loop particle control.
- Reinforcement learning.

These are separate research problems and must be evaluated
independently.

---

## 6. PROPOSED SYSTEM ARCHITECTURE

Develop the Digital Twin in three progressively more advanced
levels.

### Level 1: Static Digital Twin

Input:
    Commanded trap position.

Output:
    Predicted particle equilibrium position.

Include:

- Acoustic radiation force.
- Gravity.
- Numerical equilibrium calculation.
- Trap stiffness.
- Stability classification.
- Polynomial surrogate model.
- Experimental position calibration.

### Level 2: Dynamic Digital Twin

Input:
    Time-dependent trap trajectory or phase commands.

Output:
    Time-dependent particle position and velocity.

Include:

- Acoustic radiation force.
- Gravity.
- Particle inertia.
- Aerodynamic damping.
- Camera observation characteristics.
- FPGA command timing.
- Hardware latency.
- Experimentally calibrated parameters.

### Level 3: Learning-Based Digital Twin

Include:

- Residual dynamics modeling.
- Domain randomization.
- Online parameter estimation.
- Residual reinforcement learning.
- Closed-loop particle tracking.

Complete and verify each level before introducing unnecessary
complexity.

---

## 7. PHASE 1 — AUDIT AND CONSISTENCY CHECK

Inspect the current physics implementation.

Verify:

- Coordinate systems.
- SI units.
- Transducer positions.
- Transducer normal vectors.
- Phase convention.
- Twin-trap phase distribution.
- Piston directivity model.
- Pressure superposition.
- Gor'kov potential.
- Acoustic radiation force.
- Particle mass.
- Gravity.
- Air density and viscosity.
- Damping behavior.
- Simulation timestep.
- Trap update interval.
- SAC waypoint timing.

Investigate the previously observed timing mismatch:

- Trajectory interpolation interval: 0.005 seconds.
- MuJoCo timestep: 0.0001 seconds.
- Default substeps per trap update: 10.

This currently implies 0.001 seconds of physics per trap update.

Verify whether the timing difference is intentional.

Provide an explicit and configurable relationship:

control_interval = physics_timestep × substeps

Preserve the original timing configuration as a reproducible
legacy baseline if the behavior changes.

Do not assume the real FPGA update rate until confirmed.

Check whether aerodynamic damping is already applied by MuJoCo
before introducing any additional damping model.

Avoid double-counting physical forces.

---

## 8. PHASE 2 — NUMERICAL EQUILIBRIUM SOLVER

Develop a numerical equilibrium solver using the existing
acoustic physics implementation.

For a commanded trap position r_t, find the particle equilibrium
position r_eq satisfying:

F_net(r_eq, r_t) = F_ARF(r_eq, r_t) + F_gravity = 0

Use an appropriate numerical root-finding method such as:

- scipy.optimize.root
- scipy.optimize.least_squares
- Newton-based optimization

Use the existing acoustic solver wherever possible.

The acoustic phase distribution must remain fixed when calculating
forces and spatial derivatives for a given trap command.

Calculate:

- Equilibrium position.
- Signed equilibrium displacement.
- Vertical sag.
- Acoustic radiation force.
- Net force residual.
- Local force Jacobian.
- Trap stiffness matrix.
- Stiffness eigenvalues.
- Solver convergence.
- Stability classification.

Define:

K = -dF_net/dr

Evaluate three-dimensional restoring stability.

For a conservative force field, verify that the potential Hessian
is positive definite at the equilibrium point.

Do not classify a solution as stable merely because a numerical
root was found.

Handle:

- Multiple equilibrium points.
- Unstable equilibrium solutions.
- Non-convergence.
- Weak confinement.
- Invalid workspace positions.
- Numerical differentiation errors.

Use physically meaningful tolerances and document their selection.

Suggested file:

HemisAcoustic/physics/equilibrium_solver.py

Suggested API:

    find_equilibrium(trap_pos)
    compute_force_jacobian(particle_pos, phases)
    compute_stiffness_matrix(particle_pos, phases)
    evaluate_stability(equilibrium_pos, phases)

Use SI units internally.

---

## 9. PHASE 3 — GENERATE AN EQUILIBRIUM DATASET

Generate a numerical dataset throughout the existing valid
workspace.

Support:

- Regular grid sampling.
- Random sampling.
- Reproducible sampling with a fixed seed.
- Configurable workspace resolution.
- Incremental saving and resuming.

Include representative trap positions such as:

(0, 0, 0) mm
(5, 0, 0) mm
(10, 0, 0) mm
(15, 0, 0) mm
(0, 10, 0) mm
(0, 0, 5) mm
(0, 0, 10) mm
(10, 10, 5) mm
(16, 12, 0) mm
(20, -10, 8) mm

Verify that each point belongs to the configured workspace.

The dataset should include:

- sample_id
- trap_x_mm
- trap_y_mm
- trap_z_mm
- equilibrium_x_mm
- equilibrium_y_mm
- equilibrium_z_mm
- error_x_mm
- error_y_mm
- error_z_mm
- error_3d_mm
- force_residual_N
- stiffness matrix components
- stiffness eigenvalues
- minimum_stiffness_N_per_m
- converged
- stable
- failure_reason

Preserve failed cases for analysis.

Do not silently remove unstable or non-converged samples.

Start with a small verification dataset before generating a large
dataset.

Suggested script:

scripts/generate_equilibrium_dataset.py

---

## 10. PHASE 4 — DIFFERENTIABLE SURROGATE MODEL

Following the methodology of the reference paper, develop a fast
surrogate model that predicts the equilibrium position from the
commanded trap position.

Start with multivariate polynomial regression.

For a three-dimensional second-order polynomial, use:

features = [
    1,
    x, y, z,
    x², y², z²,
    xy, xz, yz
]

Represent the model as:

r_eq = W × features

where W has shape (3, 10).

Normalize inputs and outputs appropriately.

Implement the model in PyTorch so that gradients with respect to
trap position are available through automatic differentiation.

Support:

- Model fitting.
- Prediction.
- Jacobian calculation.
- Saving and loading parameters.
- Batch prediction.
- Workspace validity checks.
- Numerical gradient verification.

Compare the following models when scientifically justified:

1. Linear regression.
2. Second-order polynomial regression.
3. Third-order polynomial regression.
4. RBF interpolation.
5. Small multilayer perceptron.

Start with the simplest model.

Use independent spatial validation and test sets.

Prevent data leakage between training and evaluation.

Evaluate:

- MAE per axis.
- RMSE per axis.
- 3D RMSE.
- Maximum prediction error.
- Jacobian approximation error.
- Inference time.
- Generalization near workspace boundaries.

Do not use model fitting accuracy alone as evidence of physical
accuracy.

Suggested files:

HemisAcoustic/digital_twin/surrogate_model.py
scripts/fit_surrogate_model.py

---

## 11. PHASE 5 — EXPERIMENTAL DATA CALIBRATION

Inspect the local directory:

realData/

Existing experimental figures include:

- Initial phase offsets of 79 transducers.
- Phase compensation versus duty cycle.
- Transducer amplitude at 50% duty cycle.
- Static positioning along X, Y, and Z.
- Cross-axis positioning errors.
- Vertical displacement during horizontal movement.
- Roll and yaw measurements.

The previously reviewed experimental figures reported:

Initial phase:
    Approximately -44.01 ± 10.73 degrees.

Measured voltage amplitude:
    Approximately 24.97 ± 2.30 Vpp.

Static positioning RMSE:

X command:
    X = 0.5892 mm
    Y = 0.1566 mm
    Z = 1.6275 mm

Y command:
    X = 0.2168 mm
    Y = 0.3199 mm
    Z = 1.6561 mm

Z command:
    X = 0.1485 mm
    Y = 0.6257 mm
    Z = 1.8803 mm

Verify these values against available files.

There is a previously observed discrepancy between two figures
reporting Z error during Y-axis motion.

Investigate and document this discrepancy when raw measurements
become available.

Currently, experimental figures may be available without their
original numerical datasets.

Do not fabricate missing experimental measurements.

Do not treat values extracted from figures as exact raw data.

Clearly distinguish:

- Measured experimental data.
- Digitized approximate data.
- Synthetic data.
- Simulation-generated data.

Prepare a data loading and calibration interface even if the
experimental dataset is incomplete.

Support CSV, MAT, NPY, and NPZ formats when appropriate.

---

## 12. TRANSDUCER CALIBRATION MODEL

Extend the existing acoustic model to optionally support:

- Per-transducer amplitude correction.
- Per-transducer phase offset.
- Transducer position uncertainty.
- Transducer orientation uncertainty.
- FPGA phase quantization.
- Duty-cycle-dependent compensation.

The generalized pressure model should support:

p(r) = sum_n [
    A0 × alpha_n / d_n
    × D(theta_n)
    × exp(j × (k × d_n + Q(phi_n) + delta_phi_n))
]

Adapt the expression to the existing pressure convention.

Maintain compatibility with the original solver.

Default correction settings should reproduce the original
unmodified simulation.

Important:

- Do not assume Vpp is equivalent to acoustic pressure.
- Do not apply phase compensation twice.
- Confirm whether the FPGA already compensates initial offsets.
- Remove unidentifiable common phase offsets when appropriate.
- Do not optimize hundreds of parameters from insufficient
  experimental measurements.

Use progressive calibration:

Level 1:
    Global source amplitude.

Level 2:
    Five ring-dependent amplitude coefficients.

Level 3:
    Ring-dependent amplitude and phase coefficients.

Level 4:
    Individual transducer calibration when sufficient
    measurements are available.

Use regularization and parameter identifiability analysis.

---

## 13. STATIC RESIDUAL CALIBRATION

When raw experimental position data becomes available, construct
a residual calibration model.

Define:

r_sim = f_sim(r_trap)

delta_r = r_real - r_sim

r_DT = f_sim(r_trap) + f_correction(r_trap)

Estimate correction parameters by minimizing:

L_static = mean(||r_DT - r_real||²)

Calibrate the physical model before introducing an unnecessarily
complex residual model.

Investigate whether experimental measurements are sufficient to
identify cross-axis interaction terms.

Measurements collected exclusively along individual coordinate
axes cannot determine all xy, xz, and yz interaction coefficients.

Generate a list of additional experimental positions required for
proper calibration and independent validation.

---

## 14. PHASE 6 — GRADIENT-BASED DIGITAL TWIN OPTIMIZATION

Implement the experimental gradient replacement method inspired
by Step 11 of the reference repository.

Use PyTorch:

    predicted_pos = surrogate_model(trap_pos)

    corrected_pos = (
        predicted_pos
        + (measured_pos - predicted_pos).detach()
    )

    loss = torch.sum(
        (corrected_pos - target_pos) ** 2
    )

The forward pass must use the measured particle position.

The backward pass must use the surrogate model's predicted
position Jacobian.

The objective is to optimize the commanded trap position to
reduce actual particle positioning error.

Start with three-dimensional trap position optimization.

Do not immediately optimize all 79 independent phase values.

Support:

- Adam optimization.
- Gradient descent.
- Damped least-squares optimization where appropriate.
- Configurable maximum displacement per update.
- Workspace constraints.
- Convergence tolerance.
- Maximum iteration count.
- Invalid measurement handling.
- Tracking loss handling.
- Rollback to the last valid command.

Always clone previous control values before optimization updates.

Avoid reference aliasing when calculating changes in command.

First implement a virtual experimental backend where:

- The calibrated or perturbed physics solver represents the
  experimental system.
- The surrogate model represents the Digital Twin.

Introduce controlled discrepancies between the two models to
evaluate robustness.

Clearly label these experiments as simulated validation.

Real hardware execution must remain disabled by default.

Suggested file:

HemisAcoustic/digital_twin/equilibrium_optimizer.py

---

## 15. PHASE 7 — DYNAMIC DIGITAL TWIN

Extend the static model with physical particle dynamics:

m × r_ddot =
    F_acoustic
    + F_gravity
    + F_aerodynamic

Use the existing MuJoCo implementation.

Develop an experimental system identification workflow based on
step response measurements.

Required experimental information includes:

- Trap command timestamps.
- FPGA application timestamps.
- Camera capture timestamps.
- Camera measurement timestamps.
- Measured XYZ positions.
- Particle properties.
- Actual phase commands.
- Tracking validity.
- Drop events.

Estimate and validate:

- Natural frequency.
- Damping ratio.
- Effective trap stiffness.
- Effective damping coefficient.
- Overshoot.
- Settling time.
- Response latency.
- Cross-axis coupling.

Use small-displacement step response experiments around stable
equilibrium positions.

For preliminary local analysis, use:

m × x_ddot + c × x_dot + k × x = 0

where x is displacement from equilibrium.

Account for limitations of the linear approximation.

Do not estimate reliable dynamic parameters from static
positioning figures alone.

Avoid double-counting damping already included in MuJoCo.

---

## 16. PHASE 8 — HARDWARE EMULATION

Prepare modular interfaces for:

- FPGA emulator.
- Camera emulator.
- Experimental data replay.
- Hardware communication.

The FPGA emulator should support:

- Phase resolution.
- Phase quantization.
- Command update frequency.
- Communication delay.
- Timing jitter.
- Channel mapping.
- Duty cycle.
- Phase offsets.

The camera emulator should support:

- Measurement frequency.
- Measurement noise.
- Coordinate transformation.
- Processing latency.
- Frame loss.
- Position quantization.

All hardware parameters must be configurable.

Separate confirmed hardware specifications from hypothetical
test parameters.

Never assume undocumented hardware specifications are correct.

Do not send commands to physical hardware during development
without explicit instructions.

---

## 17. PHASE 9 — FUTURE SAC INTEGRATION

After the Digital Twin has been validated, prepare for residual
reinforcement learning.

Preserve the existing SAC trajectory planner.

Develop a future residual controller whose action is:

a_t = [delta_x, delta_y, delta_z]

The commanded trap position becomes:

r_command = r_nominal + delta_r_RL

Possible observations include:

- Particle position.
- Estimated particle velocity.
- Nominal trap position.
- Target position.
- Particle tracking error.
- Previous action.

The reward should consider:

- Target distance.
- Tracking error.
- Velocity tracking.
- Action smoothness.
- Particle stability.
- Successful arrival.
- Particle loss.

Do not introduce new RL training before validating the static
and dynamic physics models.

Only introduce domain randomization using experimentally
justified uncertainty ranges or explicitly labeled sensitivity
experiments.

---

## 18. PROPOSED PROJECT STRUCTURE

Reuse existing directories and adapt this structure where
appropriate.

HemisAcoustic/
    physics/
        acoustic_force_hemi.py
        equilibrium_solver.py
        calibrated_acoustic.py

    digital_twin/
        __init__.py
        surrogate_model.py
        static_calibration.py
        dynamic_calibration.py
        equilibrium_optimizer.py
        data_loader.py

    hardware/
        fpga_emulator.py
        camera_emulator.py
        hardware_interface.py

    envs/
        train_env_single.py
        digital_twin_env.py

configs/
    digital_twin.yaml

scripts/
    generate_equilibrium_dataset.py
    fit_surrogate_model.py
    verify_equilibrium.py
    verify_digital_twin.py
    calibrate_digital_twin.py
    evaluate_digital_twin.py

tests/
    test_equilibrium_solver.py
    test_surrogate_model.py
    test_digital_twin_optimizer.py

reports/
    digital_twin/

logs/
    digital_twin/

Do not create unnecessary empty files or placeholder modules.

Implement modules only when required by the current phase.

---

## 19. SCIENTIFIC VALIDATION

Compare progressively improved models:

M0:
    Original acoustic physics simulation.

M1:
    Timing-consistent physics simulation.

M2:
    Calibrated acoustic simulation.

M3:
    Calibrated dynamic simulation.

M4:
    Physics-based simulation with learned residual correction.

Use identical evaluation scenarios, target positions,
initial conditions, phase commands, and time budgets whenever
comparing models.

Report relevant metrics:

- Static equilibrium error.
- Signed XYZ positioning error.
- 3D RMSE.
- Maximum tracking error.
- Final target error.
- Vertical sag.
- Trap stiffness.
- Natural frequency error.
- Damping ratio error.
- Settling time error.
- Particle drop rate.
- Computational cost.
- Surrogate inference time.

Calculate relative improvement where appropriate:

Improvement (%) =
    (baseline_error - calibrated_error)
    / baseline_error × 100

Do not claim improvement without supporting measurements.

Separate simulation verification from experimental validation.

---

## 20. REQUIRED VISUALIZATIONS

Generate relevant scientific plots for each implemented phase.

Static equilibrium:

- Commanded versus equilibrium position.
- XYZ equilibrium error.
- Vertical sag versus commanded X and Y.
- Three-dimensional equilibrium positions.
- Workspace stability heatmap.
- Stiffness distribution.
- Gor'kov potential in XY, XZ, and YZ planes.
- Acoustic force vectors near equilibrium.

Surrogate model:

- Predicted versus numerical equilibrium.
- Error distribution.
- Spatial error heatmap.
- Model complexity versus accuracy.
- Inference time comparison.

Dynamic simulation:

- Position versus time.
- Velocity versus time.
- Signed XYZ tracking error.
- 3D tracking error magnitude.
- 3D particle trajectory.
- Applied acoustic force versus time.
- Gravity and aerodynamic force contributions.
- Step response.
- Oscillation decay.

Experimental validation:

- Real versus simulated trajectories.
- Before and after calibration.
- Residual error distribution.
- Static and dynamic RMSE comparisons.

Use clear axis labels, physical units, legends, consistent
color scales, and publication-quality formatting.

Save numerical data used to produce each figure.

---

## 21. CODE QUALITY REQUIREMENTS

- Follow the existing project coding style.
- Use descriptive variable and function names.
- Use SI units internally.
- Include units in configuration keys and output columns.
- Use four-space Python indentation.
- Keep functions focused and modular.
- Use configuration files instead of unnecessary hardcoded values.
- Preserve existing public APIs.
- Add meaningful comments explaining physical reasoning.
- Use reproducible random seeds.
- Avoid unnecessary dependencies.
- Do not introduce TensorFlow solely to reproduce the paper.
- Preserve existing SAC checkpoints and training logs.
- Do not change the original SAC baseline without justification.
- Avoid duplicated physics implementations.
- Support headless simulation and automated validation.

For differentiable functions, preserve the PyTorch computational
graph.

Avoid premature conversion to NumPy, .item(), detach(), or
torch.no_grad() inside differentiable computational paths unless
explicitly required by the gradient replacement algorithm.

---

## 22. GIT AND DATA MANAGEMENT

The following directories are local resources:

- insitu_optimization/
- realData/
- logs/

Do not modify or commit them.

Respect existing .gitignore rules.

Do not upload:

- Third-party research source repositories.
- Experimental raw datasets.
- Generated simulation datasets.
- Training logs.
- Model checkpoints.
- Python cache files.
- Temporary verification outputs.
- Private hardware information.

Keep reproducible scripts, configuration templates,
documentation, and source code under version control.

Do not run Git commit, push, reset, clean, or destructive
operations without explicit instructions.

Inspect git diff and git status after implementation.

---

## 23. REQUIRED REPORT AFTER EVERY PHASE

After each implementation phase, create or update a Markdown
report under:

reports/digital_twin/

The report must include:

1. Objective.
2. Existing implementation analysis.
3. Physical and mathematical background.
4. Assumptions.
5. Files created and modified.
6. Explanation of important functions.
7. Implementation details.
8. Commands to reproduce the experiment.
9. Numerical results.
10. Generated plots.
11. Expected versus observed behavior.
12. Limitations.
13. Missing experimental information.
14. Recommended next steps.

Classify each verification result as:

- PASSED
- FAILED
- UNVERIFIED

Never fabricate experimental values, successful tests, numerical
results, or physical validation.

If a test cannot be completed, explain the exact missing
dependency or experimental requirement.

Explain the final results in Vietnamese, while keeping source
code identifiers and technical terminology in English.

---

## 24. CURRENT EXECUTION SCOPE

Treat the previous sections as the long-term project roadmap.

For the current task, implement only:

1. Phase 1 — Existing physics and timing audit.
2. Phase 2 — Numerical equilibrium solver.
3. Phase 3 — Initial equilibrium dataset generation.
4. Basic scientific verification and visualization.

Read the reference repository and explain how its methodology
can be adapted to the current system.

Reuse existing project functions whenever possible.

Verify the equilibrium solver at the workspace center and at
representative off-center positions.

Compare equilibrium predictions against sufficiently settled
MuJoCo simulations using matched physical parameters.

Investigate discrepancies instead of hiding unsuccessful cases.

Create a detailed verification report.

Do not begin surrogate model training, experimental calibration,
hardware communication, or new SAC training during this initial
task.

At the end, summarize:

- What has been implemented.
- What has been verified.
- What remains uncertain.
- What experimental data is still required.
- Whether the project is ready for the surrogate modeling phase.
