# HemisAcoustic | Editorial review and citation guide

**Source** — Accoustic_manipulation_report.docx, 22 extracted pages, 12 December 2026. Page references below count the cover as page 1. The companion HemisAcoustic_Revision.docx is a reconstructed English working draft. Original Word layout, diagrams and equation objects were unavailable for direct transfer. Equations were rebuilt against the implementation. Restore any required university cover, signature fields and approved submission date before submission.

## Editorial assessment

The strongest idea in the original appears near the end of Chapter 2. The planner chooses waypoints and the simulator tests whether a particle follows. Put that distinction in the abstract. It immediately explains why the reader needs both reinforcement learning and acoustic theory.

The project is relevant to a medical goal as a study of how to command and measure motion. Its present evidence concerns an airborne millimetre-scale sphere. Avoid claims about drug delivery, clinical safety or transfer of the same hardware into tissue. For the next study, define a particular particle, medium, target depth, flow range, imaging method and endpoint accuracy. The present report can motivate those choices without predicting their values.

| Original pages | Finding and revision |
|---|---|
| 1–2 | The date reads 6/2018. Verify it. Keep the supervisor’s Vietnamese spelling consistent. The acknowledgements imply hardware success while the abstract calls it future work. Credit the team for drivers and tracking, then report hardware results only when measured. |
| 2 | The abstract equates force with potential, claims a stability reward and announces success against an unspecified threshold. Replace with the actual objective and the limits of current evidence. |
| 3–5 | Remove the unrelated pie-chart, equipment-cost and other template entries. Use two heading levels. Regenerate figure and table lists from actual captions only if required by the school. The revision uses linked headings. |
| 6–8 | The list of applications and three paragraphs promoting AI delay the research question. Keep one in vivo example, introduce tracking lag, then justify a straight-line comparison. Remove PPO and DDPG from the objectives unless results compare them. |
| 9–14 | Keep the progression from pressure through phase selection to force and equilibrium. Define peak pressure and hold phases fixed. Explain SAC once, then reserve the observation vector and numerical reward for Chapter 3. Remove Figure X/Y placeholders. |
| 14–18 | Use the same symbols for waypoint, command, goal and simulated position across chapters. Report the action limit per axis. A magnitude penalty cannot establish smoothness. Use changes in velocity or acceleration if making a smoothness claim. |
| 18–19 | The three original evaluation questions are useful. Preserve them, precede them with the timing audit and replace the proposed tests with measured results when available. Do not call checkpoint selection a generalization test. |
| 20–22 | Replace the Vietnamese conclusion instructions. Delete the power-system and Word-help references, duplicate [1] and empty appendix. A useful appendix would contain actual target coordinates, checkpoint identifiers and per-trial data. |

## Where to cite by hand

C1–C7 are location markers, not final numbering. Use one consistent numerical scheme in order of first appearance. Reuse a number when repeating the same source. Check the original equation conventions before citing. Bold claims about a particular experiment require its primary paper immediately after the claim.

| Marker and location | What the reference supports | Suggested source |
|---|---|---|
| C1 · §1.1, sentence 2 | Manipulation of microparticles in a living model organism. Specify zebrafish embryos. | [In vivo acoustic manipulation of microparticles in zebrafish embryos](https://pubmed.ncbi.nlm.nih.gov/35333569/). This one example is sufficient. |
| C2 · §§1.2 and 2.2 | Phased-array control and the twin-trap phase signature. | [Marzo et al., Holographic acoustic elements for manipulation of levitated objects](https://pmc.ncbi.nlm.nih.gov/articles/PMC4627579/). Cite the mechanism only. The moving split plane is your implementation detail. |
| C3 · §2.1, before the pressure equation | Circular piston directivity, distance dependence and phase. | [Circular-piston model in the theory section](https://pmc.ncbi.nlm.nih.gov/articles/PMC11339360/). Use only the emitter equation or substitute a standard acoustics text deriving it. Check the factor of two and source normalization. |
| C4 · §§2.3 and 3.1 | Gor’kov potential, force gradient and small-sphere assumption. | Henrik Bruus, *Acoustofluidics 7. The acoustic radiation force on small particles*, Lab on a Chip (2012). Check peak versus time-averaged fields. The numerical size ratio is your calculation. |
| C5 · §2.4 and §3.3 | Maximum-entropy objective, actor and critics, automatic temperature adjustment. | [Haarnoja et al., SAC (2018)](https://proceedings.mlr.press/v80/haarnoja18b) and [Soft Actor-Critic Algorithms and Applications](https://arxiv.org/abs/1812.05905) for automatic tuning. |
| C6 · §3.3 | Software implementation. | Use the Gymnasium and Stable-Baselines3 recommended citations at first mention. Include versions from the environment used for the reported run. |
| C7 · §3.4 | Simulation engine. | Cite Todorov, Erez and Tassa, *MuJoCo: A physics engine for model-based control* (2012). Source your timestep and fluid settings to the project XML. |

**Optional related work.** One sentence at the end of §1.2 can situate the method. “Prior work has explored actor–critic correction of trajectories for levitation displays. Here, the policy plans for one target and acoustic tracking is evaluated after planning.” Cite [AAC](https://hcirxiv.org/2026.chi.1584/) after the first sentence only. Do not imply that the two methods share a reward or feedback loop.

**What to leave out.** GS-PAT, OpenMPD, multiple-trap optimization, nanocarrier clusters and MARL need no survey for this scope. Keep AcousTools only if a documented calculation used it. The active SAC replay calls the local solver. If retaining the original mouse-brain example, locate its own primary study. The zebrafish citation does not cover it. Cite a medium-specific study in §5.2 if adding factual claims about attenuation, dose, heating limits or efficacy. Proposed experiments, your own reward coefficients and measured results need traceable methods and data.

## Evidence required for a final Chapter 4

- **4.2** Show validation success, return and successful episode length versus transitions. Identify the chosen checkpoint and a separate held-out set. Include counts, seeds and run-to-run variation.
- **4.3** Compare SAC and straight-line replay on matched targets and times. Include signed error, magnitude, RMS, peak, final settled distance, retention and drops. Plot both paths at equal scale.
- **4.4** Show force components and three potential slices for matched times in a representative run and a failure if observed. Check equilibrium and stiffness. A minimum in one slice cannot establish confinement along all axes.

## Reproducible checks

Scope was document review against the working tree at 88aa988. Existing changes in the training script, replay script, wrapper and training YAML were retained. No controller was run or modified. The following commands run from the project root in PowerShell.

~~~powershell
git diff --stat
Get-Content configs/train_sac_single.yaml
Select-String -Path HemisAcoustic/envs/sac_wrapper.py -Pattern 'progress =|penalty =|reward [+-]='
Select-String -Path scripts/train_sac.py -Pattern '1000|shaping=False|success_rate|mean_success_steps'
Select-String -Path scripts/simulate_mujoco_sac.py -Pattern 'dt_sim|t_fine|substeps_per|F_drag|hold_|actual_ball_path.append|p0='
Select-String -Path HemisAcoustic/assets/mujoco_levitator.xml -Pattern 'timestep|sphere.*0.0018'
Select-String -Path HemisAcoustic/physics/acoustic_force_hemi.py -Pattern 'freq=|c0=|r_p=|split_x|self.k1|self.k2'
Get-ChildItem logs/checkpoints/sac_single_particle_v4*.zip
python -c "import math; print(10*0.0001, 0.005/(10*0.0001), 2*math.pi*0.0018*40000/343)"
python -c "import zipfile,xml.etree.ElementTree as E; z=zipfile.ZipFile('reports/HemisAcoustic_Revision.docx'); s=E.fromstring(z.read('word/document.xml')); print(z.testzip(),len(s.findall('.//{*}oMath')),len(s.findall('.//{*}tbl')),len(s.findall('.//{*}hyperlink')))"
~~~

| Check | Verdict and evidence |
|---|---|
| Training objective | **Failed** in the original abstract. SACAcousticWrapper.step uses 200 times distance reduction in metres, −0.05, −0.01 times action norm and terminal +6 or −10. No potential term. Corrected in §3.3. |
| Timing and damping | **Failed** for intended replay timing. smooth_and_interpolate_path samples at 5 ms, main advances 10 × 0.1 ms. F_drag is zero. Confirm corrected timing with logged simulation timestamps and endpoint samples before interpreting any prior plot. |
| Small-particle condition | **Failed** for a strict Rayleigh assumption. kR = 1.319. Force accuracy remains unverified until compared with a suitable finite-size model or calibrated experiment. |
| Document structure | **Passed**. 12 indexed pages, 24 resolved contents links, 53 Word math objects and two tables. Visual fidelity to the original template is **Unverified** because rendered page images were unavailable. |
| Outcomes | **Unverified**. The selected and final v4 archives exist. The manuscript supplies no matched evaluation series, calibrated hardware measurements or biological data. The proposed metrics must be populated before submission. |

