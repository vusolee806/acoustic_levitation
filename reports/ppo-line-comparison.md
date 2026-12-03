# PPO versus straight-line MuJoCo replay

Reproduce from the project root with PowerShell:

```powershell
$env:PYTHONPATH='D:/python/envs/myenv/Lib/site-packages;D:/python/envs/acoustoRL/Lib/site-packages'
D:/python/envs/myenv/python reports/replay_comparison.py
```

The audit imports the production deterministic v7 planner and interpolator, then reproduces the replay headlessly with the same XML, initial state, per-substep acoustic force, damping, and 10 physics steps per command. Phases are cached during each constant command. The line comparison joins the same command endpoints in the same number of updates. Both paths include the same start and end holds. The configured endpoint tolerance is 1 mm.

| Command and amplitude | Movement-end target distance (mm) | Hold-end target distance (mm) | Whole-run RMS trap lag (mm) |
|---|---:|---:|---:|
| PPO 40 | 1.387 | 1.483 | 0.550 |
| Line 40 | 1.390 | 1.483 | 0.527 |
| PPO 2.8 | 29.609 | 35.261 | 23.406 |
| Line 2.8 | 26.606 | 30.976 | 20.082 |
| PPO zero | 33.753 | 39.401 | 26.552 |

Passed the force-dependence check. Both high-amplitude runs failed the 1 mm final target criterion despite close path tracking. The final interpolated command itself misses the requested target by 1.279 mm. The production overlay excludes both holds and its target sphere has 2.5 mm radius. The production PPO and straight-line scripts additionally differ in damping (10-fold), simulated time per update (1 vs 5 ms), targets and trajectory timing. Only amplitude and path shape were varied in the controlled experiment. Absolute hardware performance is unverified.

[Target error and height against simulation time](ppo-line-comparison.png)
