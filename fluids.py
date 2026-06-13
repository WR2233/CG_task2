"""2次元流体ソルバ共通モジュール(numpy スクラッチ実装).

- SPHSim: 粒子法 (Weakly Compressible SPH)
- MACSim: 格子法 (MAC 法)

初期の水領域は (MASK_N x MASK_N) のブールマスク(mask[i, j], i が x 方向、
j が y 方向で下から上)で与える。省略時はダムブレイク(左下の水柱)。
"""

import numpy as np
from scipy.spatial import cKDTree

# ---------------- 共通パラメータ ----------------
L = 1.0  # 水槽の幅 [m]
WX, WY = 0.4, 0.6  # 既定の水柱の幅・高さ [m]
RHO0 = 1000.0  # 基準密度 [kg/m^3]
G = 9.81
MASK_N = 48  # 水領域マスクの分割数

# マウス(外力)操作
MOUSE_R = 0.10  # 作用半径 [m]
MOUSE_RATE = 25.0  # 速度の追従率 [1/s]
MOUSE_VMAX = 3.0  # マウス速度の上限 [m/s]


def dam_mask():
    """既定のダムブレイク水柱マスク."""
    m = np.zeros((MASK_N, MASK_N), dtype=bool)
    m[: int(round(WX / L * MASK_N)), : int(round(WY / L * MASK_N))] = True
    return m


def in_mask(mask, x, y):
    """座標 (x, y) がマスクの水セル内かどうか."""
    i = np.clip((np.asarray(x) / L * MASK_N).astype(int), 0, MASK_N - 1)
    j = np.clip((np.asarray(y) / L * MASK_N).astype(int), 0, MASK_N - 1)
    return mask[i, j]


# ================ 粒子法: WCSPH ================
GAMMA = 7.0
ALPHA = 0.08  # 人工粘性係数


class SPHSim:
    def __init__(self, dx, c0_factor=10.0, mask=None):
        self.dx = dx
        self.h = 1.3 * dx
        self.c0 = c0_factor * np.sqrt(2 * G * L)  # 数値音速(最大落下高さ基準)
        self.B = self.c0**2 * RHO0 / GAMMA  # Tait 式の係数
        self.mass = RHO0 * dx * dx  # 粒子質量(単位奥行き)
        self.dt = 0.25 * self.h / self.c0  # 音速 CFL 条件
        self.sig = 10.0 / (7.0 * np.pi * self.h**2)  # 3次スプラインの2D正規化
        self.mask = dam_mask() if mask is None else mask
        self.reset()

    def reset(self):
        dx = self.dx
        # 流体: マスクの水セル内の格子点に等間隔配置
        ax = np.arange(0.5 * dx, L, dx)
        gx, gy = np.meshgrid(ax, ax, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        fluid = pts[in_mask(self.mask, pts[:, 0], pts[:, 1])]

        # 壁: 底面と左右に3層の固定粒子(上面は開放)
        wall = []
        xs = np.arange(0.5 * dx - 3 * dx, L + 3 * dx, dx)
        ys = np.arange(0.5 * dx, 1.5 * L, dx)
        for k in np.arange(1, 4) * dx:
            for x in xs:
                wall.append((x, 0.5 * dx - k))
            for y in ys:
                wall.append((0.5 * dx - k, y))
                wall.append((L - 0.5 * dx + k, y))
        wall = np.array(wall)

        self.n_fluid = len(fluid)
        self.pos = np.vstack([fluid, wall])
        self.vel = np.zeros_like(self.pos)
        self.t = 0.0

    def kernel(self, r):
        """3次スプラインカーネル W(r)(サポート半径 2h)."""
        q = r / self.h
        w = np.where(
            q < 1.0,
            1.0 - 1.5 * q**2 + 0.75 * q**3,
            np.where(q < 2.0, 0.25 * (2.0 - q) ** 3, 0.0),
        )
        return self.sig * w

    def kernel_grad_coef(self, r):
        """∇W = coef(r) * r_vec となる係数 (dW/dq)/(h r)."""
        q = r / self.h
        dw = np.where(
            q < 1.0,
            -3.0 * q + 2.25 * q**2,
            np.where(q < 2.0, -0.75 * (2.0 - q) ** 2, 0.0),
        )
        return self.sig * dw / (self.h * np.maximum(r, 1e-12))

    def step(self, mouse=None):
        """1ステップ進める(密度総和 → 圧力 → 加速度 → 半陰的オイラー).

        mouse: (x, y, vx, vy) が与えられたら近傍の流体粒子をその速度へ引き込む。
        """
        if self.n_fluid == 0:
            self.t += self.dt
            return
        pos, vel, nf = self.pos, self.vel, self.n_fluid
        n = len(pos)
        tree = cKDTree(pos)
        pairs = tree.query_pairs(2.0 * self.h, output_type="ndarray")
        i, j = pairs[:, 0], pairs[:, 1]
        rij = pos[i] - pos[j]
        r = np.linalg.norm(rij, axis=1)

        # 密度(総和則、自己寄与込み)
        w = self.kernel(r)
        rho = self.mass * (
            self.kernel(np.zeros(n))
            + np.bincount(i, w, minlength=n)
            + np.bincount(j, w, minlength=n)
        )

        # 圧力(負圧は引張不安定を避けるためゼロに切り上げ)
        p = np.maximum(self.B * ((rho / RHO0) ** GAMMA - 1.0), 0.0)

        # 圧力項 + Monaghan 人工粘性
        vij = vel[i] - vel[j]
        vdotr = np.einsum("ij,ij->i", vij, rij)
        mu = self.h * vdotr / (r**2 + 0.01 * self.h**2)
        pi_visc = np.where(
            vdotr < 0.0, -ALPHA * self.c0 * mu / (0.5 * (rho[i] + rho[j])), 0.0
        )
        coef = -self.mass * (p[i] / rho[i] ** 2 + p[j] / rho[j] ** 2 + pi_visc)
        f_pair = (coef * self.kernel_grad_coef(r))[:, None] * rij

        acc = np.zeros_like(pos)
        for d in range(2):
            acc[:, d] = np.bincount(i, f_pair[:, d], minlength=n) - np.bincount(
                j, f_pair[:, d], minlength=n
            )
        acc[:, 1] -= G

        # 壁粒子は動かさない
        vel[:nf] += self.dt * acc[:nf]

        # マウス力: 作用半径内の粒子速度をマウス速度へ指数的に追従させる
        if mouse is not None:
            mx, my, mvx, mvy = mouse
            d2 = np.sum((pos[:nf] - (mx, my)) ** 2, axis=1)
            wgt = np.exp(-d2 / MOUSE_R**2)
            blend = (min(1.0, MOUSE_RATE * self.dt) * wgt)[:, None]
            vel[:nf] += blend * ((mvx, mvy) - vel[:nf])

        pos[:nf] += self.dt * vel[:nf]
        self.t += self.dt


# ================ 格子法: MAC ================
RHO = RHO0
DT_MAX = 2.0e-3
CFL = 0.3
SOR_OMEGA = 1.7


class MACSim:
    def __init__(self, n, sor_iters=300, sor_tol=1e-4, mask=None):
        self.n = n
        self.dx = L / n
        self.sor_iters = sor_iters
        self.sor_tol = sor_tol
        self.mask = dam_mask() if mask is None else mask
        # 面の座標(マウス力と移流の格子点計算用)
        idx = np.arange(n + 1)
        self.ux, self.uy = np.meshgrid(
            idx * self.dx, (np.arange(n) + 0.5) * self.dx, indexing="ij"
        )
        self.vx, self.vy = np.meshgrid(
            (np.arange(n) + 0.5) * self.dx, idx * self.dx, indexing="ij"
        )
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        self.red = (ii + jj) % 2 == 0
        self.reset()

    def reset(self):
        n = self.n
        # マーカー粒子: マスクの水セル内に間隔 dx/2 で配置
        s = self.dx / 2
        ax = np.arange(s / 2, L, s)
        gx, gy = np.meshgrid(ax, ax, indexing="ij")
        pts = np.column_stack([gx.ravel(), gy.ravel()])
        self.markers = pts[in_mask(self.mask, pts[:, 0], pts[:, 1])].copy()
        self.u = np.zeros((n + 1, n))
        self.v = np.zeros((n, n + 1))
        self.t = 0.0

    # ---- 補間 ----
    def sample_u(self, u, x, y):
        """u 面 (i*dx, (j+0.5)*dx) 上の値を双線形補間で取得."""
        n, dx = self.n, self.dx
        gx = np.clip(x / dx, 0.0, n)
        gy = np.clip(y / dx - 0.5, 0.0, n - 1)
        i0 = np.clip(gx.astype(int), 0, n - 1)
        j0 = np.clip(gy.astype(int), 0, n - 2)
        fx, fy = gx - i0, gy - j0
        return (
            (1 - fx) * (1 - fy) * u[i0, j0]
            + fx * (1 - fy) * u[i0 + 1, j0]
            + (1 - fx) * fy * u[i0, j0 + 1]
            + fx * fy * u[i0 + 1, j0 + 1]
        )

    def sample_v(self, v, x, y):
        """v 面 ((i+0.5)*dx, j*dx) 上の値を双線形補間で取得."""
        n, dx = self.n, self.dx
        gx = np.clip(x / dx - 0.5, 0.0, n - 1)
        gy = np.clip(y / dx, 0.0, n)
        i0 = np.clip(gx.astype(int), 0, n - 2)
        j0 = np.clip(gy.astype(int), 0, n - 1)
        fx, fy = gx - i0, gy - j0
        return (
            (1 - fx) * (1 - fy) * v[i0, j0]
            + fx * (1 - fy) * v[i0 + 1, j0]
            + (1 - fx) * fy * v[i0, j0 + 1]
            + fx * fy * v[i0 + 1, j0 + 1]
        )

    def apply_bc(self, u, v):
        """壁の法線速度をゼロに(自由すべり壁)."""
        u[0, :] = u[self.n, :] = 0.0
        v[:, 0] = v[:, self.n] = 0.0

    def advect(self, dt):
        """セミラグランジュ移流."""
        u, v = self.u, self.v
        xb = self.ux - dt * u
        yb = self.uy - dt * self.sample_v(v, self.ux, self.uy)
        u_new = self.sample_u(u, xb, yb)
        xb = self.vx - dt * self.sample_u(u, self.vx, self.vy)
        yb = self.vy - dt * v
        v_new = self.sample_v(v, xb, yb)
        self.u, self.v = u_new, v_new

    def pressure_solve(self, fluid, dt):
        """流体セル上でポアソン方程式を赤黒 SOR で解く."""
        n, dx = self.n, self.dx
        u, v = self.u, self.v
        div = (u[1:, :] - u[:-1, :] + v[:, 1:] - v[:, :-1]) / dx
        rhs = (RHO * dx**2 / dt) * div

        # 有効隣接数(壁=ノイマン境界は除外、空気=ディリクレ p=0 は含める)
        ncoef = np.full((n, n), 4.0)
        ncoef[0, :] -= 1
        ncoef[-1, :] -= 1
        ncoef[:, 0] -= 1
        ncoef[:, -1] -= 1

        p = np.zeros((n, n))
        for it in range(self.sor_iters):
            for color in (self.red, ~self.red):
                pp = np.pad(p, 1)  # 壁外は 0(和に寄与せず、ncoef で除外済み)
                nb = pp[:-2, 1:-1] + pp[2:, 1:-1] + pp[1:-1, :-2] + pp[1:-1, 2:]
                mask = fluid & color
                p[mask] = (1 - SOR_OMEGA) * p[mask] + SOR_OMEGA * (
                    nb[mask] - rhs[mask]
                ) / ncoef[mask]
            if it % 20 == 19:
                pp = np.pad(p, 1)
                nb = pp[:-2, 1:-1] + pp[2:, 1:-1] + pp[1:-1, :-2] + pp[1:-1, 2:]
                res = np.abs(nb - ncoef * p - rhs)[fluid]
                if res.size == 0 or res.max() < self.sor_tol * max(
                    np.abs(rhs).max(), 1.0
                ):
                    break
        return p

    def project(self, p, fluid, dt):
        """圧力勾配で速度を補正(流体セルに接する面のみ)."""
        scale = dt / (RHO * self.dx)
        fu = fluid[:-1, :] | fluid[1:, :]  # 内部 u 面
        self.u[1:-1, :][fu] -= scale * (p[1:, :] - p[:-1, :])[fu]
        fv = fluid[:, :-1] | fluid[:, 1:]
        self.v[:, 1:-1][fv] -= scale * (p[:, 1:] - p[:, :-1])[fv]

    @staticmethod
    def extrapolate(q, valid, n_pass=8):
        """流体に接しない面へ、有効な面の平均値を波及させる(マーカー移流用)."""
        q = q.copy()
        valid = valid.copy()
        for _ in range(n_pass):
            if valid.all():
                break
            qp = np.pad(q, 1)
            vp = np.pad(valid, 1).astype(float)
            s = qp[:-2, 1:-1] + qp[2:, 1:-1] + qp[1:-1, :-2] + qp[1:-1, 2:]
            c = vp[:-2, 1:-1] + vp[2:, 1:-1] + vp[1:-1, :-2] + vp[1:-1, 2:]
            grow = (~valid) & (c > 0)
            q[grow] = s[grow] / c[grow]
            valid |= grow
        return q

    def step(self, dt_cap=np.inf, mouse=None):
        """1ステップ進めて実際の dt を返す.

        mouse: (x, y, vx, vy) が与えられたら近傍の面速度をその速度へ引き込む。
        """
        n, dx = self.n, self.dx
        m = self.markers
        if len(m) == 0:
            self.t += DT_MAX
            return DT_MAX

        # セル分類: マーカーを含むセルが流体
        ci = np.clip((m[:, 0] / dx).astype(int), 0, n - 1)
        cj = np.clip((m[:, 1] / dx).astype(int), 0, n - 1)
        fluid = np.zeros((n, n), dtype=bool)
        fluid[ci, cj] = True

        vmax = max(np.abs(self.u).max(), np.abs(self.v).max(), 1e-6)
        dt = max(min(DT_MAX, CFL * dx / vmax, dt_cap), 1e-5)

        self.advect(dt)
        self.v -= G * dt

        # マウス力: 作用半径内の面速度をマウス速度へ指数的に追従させる
        if mouse is not None:
            mx, my, mvx, mvy = mouse
            blend = min(1.0, MOUSE_RATE * dt)
            wu = np.exp(-((self.ux - mx) ** 2 + (self.uy - my) ** 2) / MOUSE_R**2)
            self.u += blend * wu * (mvx - self.u)
            wv = np.exp(-((self.vx - mx) ** 2 + (self.vy - my) ** 2) / MOUSE_R**2)
            self.v += blend * wv * (mvy - self.v)

        self.apply_bc(self.u, self.v)
        p = self.pressure_solve(fluid, dt)
        self.project(p, fluid, dt)
        self.apply_bc(self.u, self.v)

        # 表面近傍の空気面へ速度を外挿してからマーカーを RK2 で移流
        uvalid = np.pad(fluid, ((1, 1), (0, 0)))[:-1, :] | np.pad(
            fluid, ((1, 1), (0, 0))
        )[1:, :]
        vvalid = np.pad(fluid, ((0, 0), (1, 1)))[:, :-1] | np.pad(
            fluid, ((0, 0), (1, 1))
        )[:, 1:]
        ue = self.extrapolate(self.u, uvalid)
        ve = self.extrapolate(self.v, vvalid)
        self.apply_bc(ue, ve)

        x, y = m[:, 0], m[:, 1]
        u1, v1 = self.sample_u(ue, x, y), self.sample_v(ve, x, y)
        xm, ym = x + 0.5 * dt * u1, y + 0.5 * dt * v1
        u2, v2 = self.sample_u(ue, xm, ym), self.sample_v(ve, xm, ym)
        eps = 1e-4
        m[:, 0] = np.clip(x + dt * u2, eps, L - eps)
        m[:, 1] = np.clip(y + dt * v2, eps, L - eps)

        self.t += dt
        return dt
