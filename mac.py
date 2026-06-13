"""2次元ダムブレイク(水柱崩壊)の格子法シミュレーション.

ソルバ本体は fluids.MACSim(MAC 法)を参照。

実行:
  uv run python mac.py          # インタラクティブ表示(マウスドラッグで水を押せる)
  uv run python mac.py --save   # out/mac.gif, out/mac_snapshots.png を保存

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

from fluids import L, MOUSE_VMAX, MACSim


def make_axes(ax):
    ax.set_xlim(-0.05, L + 0.05)
    ax.set_ylim(-0.05, L + 0.05)
    ax.set_aspect("equal")
    ax.add_patch(Rectangle((0, 0), L, L, fill=False, edgecolor="k", linewidth=1.5))


# ================ インタラクティブモード ================
def run_interactive():
    sim = MACSim(n=48, sor_iters=120, sor_tol=1e-3)  # 実時間向けに粗め・低精度
    print(f"格子 {sim.n}x{sim.n}, マーカー {len(sim.markers)}")

    fig, ax = plt.subplots(figsize=(6, 6.5))
    make_axes(ax)
    sc = ax.scatter(*sim.markers.T, s=4, c="tab:blue")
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
                sim.step(mouse=mouse)
            st["mvx"] *= 0.7  # マウス静止時は押す力を減衰
            st["mvy"] *= 0.7
        sc.set_offsets(sim.markers)
        title.set_text(f"MAC dam break  t = {sim.t:.2f} s"
                       + ("  [PAUSED]" if st["paused"] else ""))
        return sc, title

    _anim = FuncAnimation(fig, update, interval=1, cache_frame_data=False)
    plt.show()


# ================ 保存モード (--save) ================
def run_save():
    out = Path("out")
    out.mkdir(exist_ok=True)

    sim = MACSim(n=64)
    print(f"格子 {sim.n}x{sim.n}, マーカー {len(sim.markers)}")

    T_END, FRAME_DT = 1.2, 0.02
    frames = []
    next_frame = 0.0
    t0 = time.time()
    while sim.t < T_END + 1e-9:
        if sim.t >= next_frame - 1e-9:
            frames.append(sim.markers.copy())
            next_frame += FRAME_DT
        prev_t = sim.t
        sim.step(dt_cap=next_frame - sim.t + 1e-9)
        if int(sim.t / 0.1) != int(prev_t / 0.1):
            print(f"  t={sim.t:.2f}s  ({time.time() - t0:.0f}s 経過)")

    fig, ax = plt.subplots(figsize=(5, 5))
    make_axes(ax)
    sc = ax.scatter([], [], s=2, c="tab:blue")
    title = ax.set_title("")

    def update(k):
        sc.set_offsets(frames[k])
        title.set_text(f"MAC dam break  t = {k * FRAME_DT:.2f} s")
        return sc, title

    anim = FuncAnimation(fig, update, frames=len(frames))
    anim.save(out / "mac.gif", writer=PillowWriter(fps=25), dpi=80)
    print(f"保存: {out / 'mac.gif'}")

    fig2, axes = plt.subplots(2, 2, figsize=(9, 9))
    for ax2, tq in zip(axes.flat, [0.0, 0.2, 0.5, 1.0]):
        k = int(round(tq / FRAME_DT))
        m = frames[k]
        ax2.scatter(m[:, 0], m[:, 1], s=2, c="tab:blue")
        make_axes(ax2)
        ax2.set_title(f"t = {tq:.1f} s")
    fig2.suptitle("MAC (grid method)")
    fig2.savefig(out / "mac_snapshots.png", dpi=120, bbox_inches="tight")
    print(f"保存: {out / 'mac_snapshots.png'}")


if __name__ == "__main__":
    run_save() if SAVE else run_interactive()
