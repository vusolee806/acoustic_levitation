import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import root

from HemisAcoustic.digital_twin import DigitalTwin, channel_weights, compare_frames, timestamps
from scripts.digital_twin import demo
from scripts.verify_straight_line_control import run_case


class TestTwin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_camera(self):
        samples = np.zeros((2, 7))
        samples[1, [0, 4]] = [100, 2]
        frames = [dict(run_id="A", t_capture_us=t, valid="1", drop_confirmed="0",
                       x_mm=2, y_mm=-2, z_mm=2) for t in [999, 1050, 1080, 1200]]
        frames[2].update(valid="0", x_mm="", drop_confirmed="1")
        errors, result = compare_frames(frames, "A", 1000, samples)
        self.assertEqual(errors, [[50, 1, -2, 2]])
        self.assertEqual(result["rmse_3d_mm"], 3)
        self.assertEqual(result["drop_frames_us"], [80])
        self.assertEqual((result["invalid"], result["outside"]), (1, 2))
        with self.assertRaises(ValueError):
            timestamps(frames, "t_capture_us", "B")
        with self.assertRaises(ValueError):
            timestamps(frames[::-1], "t_capture_us", "A")

    def test_channels(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "channels.csv"
            lines = ["site_id,gain,phase_deg"] + [f"{i},1,0" for i in range(79, 1, -1)]
            path.write_text("\n".join(lines))
            with self.assertRaises(ValueError):
                channel_weights(path)
            path.write_text("\n".join(lines + ["1,0.5,90"]))
            np.testing.assert_allclose(channel_weights(path).numpy().ravel(),
                                       [0.5j] + [1] * 78, atol=1e-15)

    def test_timing(self):
        twin = DigitalTwin()
        trace = twin.replay([0, 155], np.array([[0, 0, 0], [1, 0, 0]]), 300, np.zeros(3))
        np.testing.assert_array_equal(trace[:, 0], [0, 100, 155, 255, 300])
        np.testing.assert_array_equal(trace[:, 1], [0, 0, 1, 1, 1])
        self.assertAlmostEqual(twin.model.opt.timestep, 0.0001)

    def test_equilibrium_and_fit(self):
        twin = DigitalTwin()
        x = twin.activation(np.zeros(3))

        def net(pos):
            return twin.solver.compute_radiation_force_from_phases(pos, x) + twin.gravity_n

        solution = root(net, [0, 0, -0.001])
        self.assertTrue(solution.success)
        eq = solution.x
        self.assertLess(np.linalg.norm(net(eq)), 1e-12)
        h = 1e-6
        stiffness = np.column_stack([(net(eq - d) - net(eq + d)) / (2*h) for d in np.eye(3)*h])
        eigenvalues = np.linalg.eigvalsh((stiffness + stiffness.T)/2)
        print("equilibrium mm", eq*1000, "net N", np.linalg.norm(net(eq)), "N/m", eigenvalues)
        self.assertGreater(eigenvalues.min(), 0)
        row = dict(zip(["x_mm", "y_mm", "z_mm"], eq*1000), trap_x_mm=0, trap_y_mm=0, trap_z_mm=0)
        fit = DigitalTwin(p0=3).fit_static([row])
        print("synthetic fit", fit)
        self.assertAlmostEqual(fit["p0_pa_m"], 4.8, places=6)

    def test_fixed_phase_force(self):
        twin = DigitalTwin()
        solver = twin.solver
        x = twin.activation(np.zeros(3))
        pos = np.array([0.0004, 0.0003, -0.0007])
        force = solver.compute_radiation_force_from_phases(pos, x)
        estimates = []
        for h in solver.delta / np.array([2, 4, 8]):
            offsets = torch.from_numpy(np.eye(3)*h)
            p = torch.from_numpy(pos)
            estimates.append(((solver.compute_gorkov_potential(p-offsets, x)
                               - solver.compute_gorkov_potential(p+offsets, x))/(2*h)).numpy())
        print("force uN", force*1e6, "refined uN", np.array(estimates)*1e6)
        self.assertLess(np.linalg.norm(estimates[2]-estimates[1]),
                        np.linalg.norm(estimates[1]-estimates[0])/3)
        np.testing.assert_allclose(force, estimates[-1], rtol=0.02, atol=1e-10)

    def test_straight_line_parity(self):
        times, traps, end = demo()
        twin = DigitalTwin(drag=1.5e-5)
        trace = twin.replay(times, traps, end, traps[0])
        reference = run_case("Parity", [0, 0, 0], [0.003, 0.002, 0], render_mujoco=False)
        diff = trace[50::50, 4:7] - reference["real"]*1000
        print("peak difference mm", np.abs(diff).max())
        np.testing.assert_allclose(diff, 0, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
