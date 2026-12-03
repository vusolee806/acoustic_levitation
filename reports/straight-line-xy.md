# XY trajectory verification

The live pressure panel already tracks the ball. The new plot_xy_trajectories function in scripts/verify_straight_line_control.py adds a saved overhead view of both completed runs, including the first detected drop. Coordinates are projected onto world X and Y in millimetres with equal axis scales.

## Reproduce from the project root

```powershell
$env:MPLBACKEND='Agg'
D:/python/envs/acoustoRL/python scripts/verify_straight_line_control.py
```

With MuJoCo 3.2.3 and the default cases, the verifier exited successfully and saved the [XY trajectory figure](../logs/plots/straight_line_xy.png). Both commands move along Y = 0. A separate numerical check used a ball sample at (0.003, -0.004, 0.080) m and verified that both the curve and first-drop marker appeared at exactly (3, -4) mm.

| Case | Mean 3D tracking error | Final 3D target distance | Drop |
| --- | --- | --- | --- |
| Strong zone | 3.40 mm | 4.82 mm | None detected |
| Weak zone | 17.69 mm | 154.61 mm | 0.83 s |

The saved visualization and numerical projection checks passed. Vertical separation must be read from the existing 3D or XZ view.

## Correction to the XY visualization

The static summary was replaced by animated run_case output. The XY pressure slice follows the trap height and moves across a fixed world-coordinate view. The ball trail uses MuJoCo positions. The displayed XY error is the Euclidean distance between the projected ball and commanded trap. The first target is now (16, 12, 0) mm to exercise lateral motion in both axes.

Recheck using the PowerShell command above. The headless run exited successfully and saved the [diagonal tracking animation](../logs/plots/straight_line_xy_tracking.gif) with 44 frames and the [drop animation](../logs/plots/straight_line_xy_drop.gif) with 45 frames. The diagonal case had 2.70 mm mean 3D tracking error and ended 3.26 mm from target. The weak-zone run detected a drop at 0.83 s. GIF playback is slowed for inspection. Frame titles give simulation time. Interactive window playback was not exercised in the headless check.
