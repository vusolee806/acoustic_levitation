# HemisAcoustic/physics/acoustic_force_hemi.py

import math
import torch
import numpy as np
import mujoco


class HemisphereAcousticSolver:
    """
    Computes 79-transducer phases, Gor'kov Potential (U), and 3D Radiation Force (F = -grad U)
    directly from the transducer site positions and normal vectors in mujoco_levitator.xml.
    """
    def __init__(
        self,
        mj_model,
        freq=40000.0,
        c0=343.0,
        rho0=1.225,
        rho_p=40.0,
        c_p=1150.0,
        r_p=0.0018,
        p0=25.0,
        transducer_radius=0.005,
        use_exact_bessel=True,
    ):
        self.device = torch.device("cpu")
        # [UPGRADE 1] Dùng float64/complex128 để khử nhiễu triệt tiêu chữ số ở sai phân bậc 2
        self.dtype = torch.float64
        self.cdtype = torch.complex128

        self.l = c0 / freq
        self.k = 2.0 * math.pi / self.l
        self.w = 2.0 * math.pi * freq
        self.a = transducer_radius
        self.p0 = p0
        self.delta = self.l / 64.0
        self.use_exact_bessel = use_exact_bessel

        # Gor'kov constants k1 (>0) and k2 (<0 for rho_p > rho0)
        vol = (4.0 / 3.0) * math.pi * (r_p ** 3)
        self.mass = rho_p * vol
        self.mg = self.mass * 9.81
        self.k1 = (vol / 4.0) * (1.0 / (rho0 * c0**2) - 1.0 / (rho_p * c_p**2))
        self.k2 = (3.0 * vol / 4.0) * (rho0 - rho_p) / ((self.w**2) * rho0 * (2.0 * rho_p + rho0))

        # Extract 79 transducer positions and normals from site_sensor_i
        tmp_data = mujoco.MjData(mj_model)
        mujoco.mj_forward(mj_model, tmp_data)

        trans_pos = []
        trans_norm = []
        for i in range(1, 80):
            site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, f"site_sensor_{i}")
            pos = tmp_data.site_xpos[site_id].copy()
            zaxis = tmp_data.site_xmat[site_id].reshape(3, 3)[:, 2].copy()
            zaxis /= (np.linalg.norm(zaxis) + 1e-12)  # Bảo đảm vector pháp tuyến có độ dài đơn vị

            trans_pos.append(pos)
            trans_norm.append(zaxis)

        self.trans_pos = torch.tensor(np.array(trans_pos), dtype=self.dtype, device=self.device)    # (79, 3)
        self.trans_norm = torch.tensor(np.array(trans_norm), dtype=self.dtype, device=self.device)  # (79, 3)

        # [UPGRADE 2] Khởi tạo sẵn stencil offsets 1 lần duy nhất thay vì tạo mới mỗi bước
        d = self.delta
        self._gorkov_offsets = torch.tensor([
            [0.0, 0.0, 0.0],
            [-d, 0.0, 0.0], [d, 0.0, 0.0],
            [0.0, -d, 0.0], [0.0, d, 0.0],
            [0.0, 0.0, -d], [0.0, 0.0, d],
        ], dtype=self.dtype, device=self.device)  # (7, 3)

        self._force_offsets = self._gorkov_offsets[1:]  # (6, 3)

    @torch.no_grad()
    def piston_model_hemi(self, points: torch.Tensor) -> torch.Tensor:
        """
        Directed Piston Model for 3D Hemisphere Array.
        points: (M, 3) tensor -> returns Transmission Matrix H of shape (M, 79) complex128
        """
        pts = points.to(dtype=self.dtype, device=self.device)
        diff = pts.unsqueeze(1) - self.trans_pos.unsqueeze(0)          # (M, 79, 3)
        dist = torch.norm(diff, dim=-1).clamp(min=1e-9)                # (M, 79)

        cos_theta = torch.sum(diff * self.trans_norm.unsqueeze(0), dim=-1) / dist
        cos_theta = torch.clamp(cos_theta, -1.0, 1.0)
        sin_theta = torch.sqrt(torch.clamp(1.0 - cos_theta**2, min=0.0))

        bessel_arg = self.k * self.a * sin_theta
        if self.use_exact_bessel:
            # [UPGRADE 3] Bessel J1(v)/v chính xác tuyệt đối, xử lý giới hạn v -> 0 bằng 0.5
            safe_arg = torch.where(bessel_arg > 1e-6, bessel_arg, torch.ones_like(bessel_arg))
            directivity = torch.where(
                bessel_arg > 1e-6,
                torch.special.bessel_j1(safe_arg) / safe_arg,
                torch.full_like(bessel_arg, 0.5),
            )
        else:
            directivity = (
                0.5 - bessel_arg**2 / 16.0 + bessel_arg**4 / 384.0
                - bessel_arg**6 / 18432.0 + bessel_arg**8 / 1474560.0
            )

        # Baffled piston only radiates into the forward hemisphere (cos_theta > 0)
        directivity = torch.where(cos_theta > 0.0, directivity, torch.zeros_like(directivity))

        phase = torch.exp(1j * self.k * dist)
        H = 2.0 * self.p0 * (phase / dist) * directivity
        return H.to(self.cdtype)

    @torch.no_grad()
    def solve_phases_twin_trap(self, trap_pos: np.ndarray, center_split: bool = True) -> torch.Tensor:
        """
        Computes 79 transducer complex activations x (79, 1) to focus at trap_pos
        with a Twin-Trap phase mask.
        center_split=True shifts the +pi split plane to trap_pos[0] to keep both halves balanced off-center.
        """
        pt = torch.as_tensor(trap_pos, dtype=self.dtype, device=self.device).reshape(1, 3)
        H = self.piston_model_hemi(pt)  # (1, 79)

        # Conjugate phase retrieval (Naive / 1-step WGS)
        x = torch.conj(H).T
        mag = torch.abs(x)
        x = torch.where(mag > 1e-12, x / mag, torch.zeros_like(x))

        # [UPGRADE 4] Mặt nạ pha Twin-Trap bám theo tâm bẫy (hoặc cố định tại X=0 nếu center_split=False)
        split_x = pt[0, 0] if center_split else 0.0
        signature = torch.where(self.trans_pos[:, 0:1] >= split_x, 0.0, math.pi)
        x = x * torch.exp(1j * signature).to(self.cdtype)
        return x

    @torch.no_grad()
    def compute_gorkov_potential(self, query_pts: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Calculates Gor'kov potential U at query_pts (M, 3) given activations x (79, 1)."""
        pts = query_pts.to(dtype=self.dtype, device=self.device)
        x = x.to(dtype=self.cdtype, device=self.device)
        d = self.delta

        stencil = (pts.unsqueeze(1) + self._gorkov_offsets.unsqueeze(0)).reshape(-1, 3)
        H_all = self.piston_model_hemi(stencil)
        p_all = torch.matmul(H_all, x).reshape(-1, 7)

        p = p_all[:, 0]
        px = (p_all[:, 2] - p_all[:, 1]) / (2.0 * d)
        py = (p_all[:, 4] - p_all[:, 3]) / (2.0 * d)
        pz = (p_all[:, 6] - p_all[:, 5]) / (2.0 * d)

        U = self.k1 * torch.abs(p)**2 + self.k2 * (torch.abs(px)**2 + torch.abs(py)**2 + torch.abs(pz)**2)
        return U

    @torch.no_grad()
    def compute_radiation_force_from_phases(self, particle_pos: np.ndarray, x: torch.Tensor) -> np.ndarray:
        """Computes F_rad = -grad(U) at particle_pos using precomputed phases x (79, 1)."""
        p0 = torch.as_tensor(particle_pos, dtype=self.dtype, device=self.device)
        grad_pts = p0.unsqueeze(0) + self._force_offsets  # (6, 3)

        U = self.compute_gorkov_potential(grad_pts, x)
        inv_2d = 1.0 / (2.0 * self.delta)
        Fx = -(U[1] - U[0]) * inv_2d
        Fy = -(U[3] - U[2]) * inv_2d
        Fz = -(U[5] - U[4]) * inv_2d
        return np.array([Fx.item(), Fy.item(), Fz.item()], dtype=np.float64)

    def compute_radiation_force(self, particle_pos: np.ndarray, trap_pos: np.ndarray) -> np.ndarray:
        """Computes F_rad = -grad(U) at particle_pos when the trap is focused at trap_pos."""
        x = self.solve_phases_twin_trap(trap_pos)
        return self.compute_radiation_force_from_phases(particle_pos, x)

    # =========================================================================
    # VERIFICATION HELPERS
    # =========================================================================

    def solve_phases_naive(self, trap_pos: np.ndarray, twin_trap: bool = True) -> torch.Tensor:
        """Naive phase conjugation with optional Twin-Trap +pi split."""
        if twin_trap:
            return self.solve_phases_twin_trap(trap_pos)
        pt = torch.as_tensor(trap_pos, dtype=self.dtype, device=self.device).reshape(1, 3)
        H = self.piston_model_hemi(pt)
        x = torch.conj(H).T
        mag = torch.abs(x)
        return torch.where(mag > 1e-12, x / mag, torch.zeros_like(x)).to(self.cdtype)

    @torch.no_grad()
    def compute_pressure(self, query_pts: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Returns acoustic pressure magnitude |p| (Pa) at query_pts (M, 3)."""
        H = self.piston_model_hemi(query_pts)
        return torch.abs(torch.matmul(H, x.to(self.cdtype))).squeeze(-1)

    def estimate_max_upward_force(self, trap_pos: np.ndarray, z_span: float = 0.004, n_pts: int = 25) -> float:
        """Probes F_z below trap_pos to estimate peak upward lifting force (N)."""
        x = self.solve_phases_twin_trap(trap_pos)
        z_offsets = np.linspace(-z_span, 0.001, n_pts)
        fz_vals = [
            self.compute_radiation_force_from_phases(
                np.array([trap_pos[0], trap_pos[1], trap_pos[2] + dz], dtype=np.float64), x
            )[2]
            for dz in z_offsets
        ]
        return float(np.max(fz_vals))
