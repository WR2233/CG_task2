"""2次元ダムブレイク(水柱崩壊)の粒子法シミュレーション.

ソルバ本体は fluids.SPHSim(WCSPH)を参照。

実行:
  uv run python sph.py          # インタラクティブ表示(マウスドラッグで水を押せる)
  uv run python sph.py --save   # out/sph.gif, out/sph_snapshots.png を保存

操作: ドラッグ=水を押す / Space=一時停止 / R=リセット / Q=終了
(Web 版は `uv run python server.py` → http://127.0.0.1:8000)
"""

import sys
import time
from pathlib import Path

import numpy as np

SAVE = "--save" in sys.argv

import matplotlib

if SAVE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from fluids import L, MOUSE_VMAX, SPHSim


def make_axes(ax):
    ax.set_xlim(-0.05, L + 0.05)
    ax.set_ylim(-0.05, L + 0.05)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), L, L, fill=False, edgecolor="k", linewidth=1.5))


# ================ インタラクティブモード ================
def run_interactive():
    sim = SPHSim(dx=0.02, c0_factor=6.0)  # 実時間向けに粗め・低音速
    print(f"流体粒子 {sim.n_fluid}, dt={sim.dt:.1e}s, c0={sim.c0:.1f} m/s")

    fig, ax = plt.subplots(figsize=(6, 6.5))
    make_axes(ax)
    sc = ax.scatter(*sim.pos[: sim.n_fluid].T, s=12, c=[0] * sim.n_fluid,
                    cmap="viridis", vmin=0, vmax=2.0)
    fig.colorbar(sc, ax=ax, label="speed [m/s]", shrink=0.8)
    title = ax.set_title("")
    ax.set_xlabel("ドラッグ: 水を押す / Space: 一時停止 / R: リセット / Q: 終了")

    st = {"paused": False, "down": False, "mx": 0.0, "my": 0.0,
          "mvx": 0.0, "mvy": 0.0, "last": None}

    def on_press(ev):
        if ev.xdata is not None:
            st.update(down=True, mx=ev.xdata, my=ev.ydata,
                      last=(ev.xdata, ev.ydata, time.perf_counter()))

    def on_release(_ev):
        st.update(down=False, last=None, mvx=0.0, mvy=0.0)

    def on_motion(ev):
        if not st["down"] or ev.xdata is None:
            return
        now = time.perf_counter()
        if st["last"] is not None:
            lx, ly, lt = st["last"]
            dt = max(now - lt, 1e-3)
            # 急峻な値を抑えるため指数移動平均 + 上限クリップ
            st["mvx"] = np.clip(0.5 * st["mvx"] + 0.5 * (ev.xdata - lx) / dt,
                                -MOUSE_VMAX, MOUSE_VMAX)
            st["mvy"] = np.clip(0.5 * st["mvy"] + 0.5 * (ev.ydata - ly) / dt,
                                -MOUSE_VMAX, MOUSE_VMAX)
        st.update(mx=ev.xdata, my=ev.ydata, last=(ev.xdata, ev.ydata, now))

    def on_key(ev):
        if ev.key == " ":
            st["paused"] = not st["paused"]
        elif ev.key in ("r", "R"):
            sim.reset()
        elif ev.key in ("q", "Q"):
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_press)
    fig.canvas.mpl_connect("button_release_event", on_release)
    fig.canvas.mpl_connect("motion_notify_event", on_motion)
    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        if not st["paused"]:
            mouse = (st["mx"], st["my"], st["mvx"], st["mvy"]) if st["down"] else None
            deadline = time.perf_counter() + 0.025  # 1フレームの計算予算 [s]
            while time.perf_counter() < deadline:
                sim.step(mouse)
            st["mvx"] *= 0.7  # マウス静止時は押す力を減衰
            st["mvy"] *= 0.7
        sc.set_offsets(sim.pos[: sim.n_fluid])
        sc.set_array(np.linalg.norm(sim.vel[: sim.n_fluid], axis=1))
        title.set_text(f"SPH dam break  t = {sim.t:.2f} s"
                       + ("  [PAUSED]" if st["paused"] else ""))
        return sc, title

    _anim = FuncAnimation(fig, update, interval=1, cache_frame_data=False)
    plt.show()


# ================ 保存モード (--save) ================
def run_save():
    out = Path("out")
    out.mkdir(exist_ok=True)

    sim = SPHSim(dx=0.0125, c0_factor=10.0)
    print(f"流体粒子 {sim.n_fluid}, dt={sim.dt:.1e}s, c0={sim.c0:.1f} m/s")

    T_END, FRAME_DT = 1.2, 0.02
    frames = []
    n_steps = int(round(T_END / sim.dt))
    every = max(1, int(round(FRAME_DT / sim.dt)))
    t0 = time.time()
    for s in range(n_steps + 1):
        if s % every == 0:
            speed = np.linalg.norm(sim.vel[: sim.n_fluid], axis=1)
            frames.append((sim.pos[: sim.n_fluid].copy(), speed))
        sim.step()
        if s % 1000 == 0:
            print(f"  t={sim.t:.2f}s  ({time.time() - t0:.0f}s 経過)")

    fig, ax = plt.subplots(figsize=(5, 5))
    make_axes(ax)
    sc = ax.scatter([], [], s=4, c=[], cmap="viridis", vmin=0, vmax=2.5)
    fig.colorbar(sc, ax=ax, label="speed [m/s]", shrink=0.8)
    title = ax.set_title("")

    def update(k):
        p, spd = frames[k]
        sc.set_offsets(p)
        sc.set_array(spd)
        title.set_text(f"SPH dam break  t = {k * FRAME_DT:.2f} s")
        return sc, title

    anim = FuncAnimation(fig, update, frames=len(frames))
    anim.save(out / "sph.gif", writer=PillowWriter(fps=25), dpi=80)
    print(f"保存: {out / 'sph.gif'}")

    fig2, axes = plt.subplots(2, 2, figsize=(9, 9))
    for ax2, tq in zip(axes.flat, [0.0, 0.2, 0.5, 1.0]):
        k = int(round(tq / FRAME_DT))
        p, spd = frames[k]
        ax2.scatter(p[:, 0], p[:, 1], s=3, c=spd, cmap="viridis", vmin=0, vmax=2.5)
        make_axes(ax2)
        ax2.set_title(f"t = {tq:.1f} s")
    fig2.suptitle("SPH (particle method)")
    fig2.savefig(out / "sph_snapshots.png", dpi=120, bbox_inches="tight")
    print(f"保存: {out / 'sph_snapshots.png'}")


if __name__ == "__main__":
    run_save() if SAVE else run_interactive()
