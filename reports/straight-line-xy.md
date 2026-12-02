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
