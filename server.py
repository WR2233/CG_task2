"""Web フロントエンド用サーバ(FastAPI + WebSocket).

物理計算(fluids.SPHSim / fluids.MACSim)はサーバ側 Python で実行し、
粒子位置をバイナリフレームでブラウザへ配信する。ブラウザは Canvas 描画と
操作(タブ切替・水領域ペイント・スタート/一時停止/リセット・ドラッグ外力)のみ。

実行: uv run python server.py → http://127.0.0.1:8000

WebSocket プロトコル(クライアント→サーバ、JSON):
  {type:"start",  method:"sph"|"mac", mask:[0/1 × MASK_N²]}  # mask[i*MASK_N+j], i=x, j=y(下から上)
  {type:"pause"} / {type:"resume"} / {type:"reset"}
  {type:"drag", x,y,vx,vy} / {type:"drag_end"}               # 領域座標 [m]
サーバ→クライアント(バイナリ, float32):
  [t, n, x0,y0,speed0, x1,y1,speed1, ...]
"""

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from fluids import MASK_N, MACSim, SPHSim

app = FastAPI()
ROOT = Path(__file__).parent

FRAME_BUDGET = 0.025  # 1フレームあたりの計算予算 [s]
MOUSE_TIMEOUT = 0.2  # ドラッグ情報の有効期限 [s]


@app.get("/")
async def index():
    return FileResponse(ROOT / "static" / "index.html")


def make_sim(method, mask):
    if method == "sph":
        return SPHSim(dx=0.02, c0_factor=6.0, mask=mask)
    return MACSim(n=48, sor_iters=120, sor_tol=1e-3, mask=mask)


def encode_frame(sim):
    """粒子位置と速さを float32 バイナリにまとめる."""
    if isinstance(sim, SPHSim):
        pts = sim.pos[: sim.n_fluid]
        spd = np.linalg.norm(sim.vel[: sim.n_fluid], axis=1)
    else:
        pts = sim.markers
        spd = np.hypot(
            sim.sample_u(sim.u, pts[:, 0], pts[:, 1]),
            sim.sample_v(sim.v, pts[:, 0], pts[:, 1]),
        )
    body = np.column_stack([pts, spd]).ravel()
    return np.concatenate(([sim.t, len(pts)], body)).astype("<f4").tobytes()


async def step_loop(ws: WebSocket, st: dict):
    """シミュレーションを進めてフレームを送り続けるタスク."""
    while True:
        sim = st["sim"]
        if sim is not None and st["running"]:
            mouse = st["mouse"]
            if mouse is not None and time.perf_counter() - st["mouse_t"] > MOUSE_TIMEOUT:
                mouse = None
            deadline = time.perf_counter() + FRAME_BUDGET
            while time.perf_counter() < deadline:
                sim.step(mouse=mouse)
            await ws.send_bytes(encode_frame(sim))
            await asyncio.sleep(0.005)  # 受信処理に制御を譲る
        else:
            await asyncio.sleep(0.05)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    st = {"sim": None, "running": False, "mouse": None, "mouse_t": 0.0}
    stepper = asyncio.create_task(step_loop(ws, st))
    try:
        while True:
            msg = json.loads(await ws.receive_text())
            t = msg["type"]
            if t == "start":
                mask = (
                    np.array(msg["mask"], dtype=bool).reshape(MASK_N, MASK_N)
                )
                st["sim"] = make_sim(msg["method"], mask)
                st["running"] = True
            elif t == "pause":
                st["running"] = False
            elif t == "resume":
                st["running"] = st["sim"] is not None
            elif t == "reset":
                st["sim"] = None
                st["running"] = False
            elif t == "drag":
                st["mouse"] = (msg["x"], msg["y"], msg["vx"], msg["vy"])
                st["mouse_t"] = time.perf_counter()
            elif t == "drag_end":
                st["mouse"] = None
    except WebSocketDisconnect:
        pass
    finally:
        stepper.cancel()


if __name__ == "__main__":
    # 本番(Hugging Face Spaces 等)では 0.0.0.0 で待受。PORT 環境変数があれば従う
    # (HF Docker Space の既定ポートは 7860)。ローカルは従来どおり 8000。
    port = int(os.environ.get("PORT", 8000))
    host = "127.0.0.1" if port == 8000 else "0.0.0.0"
    uvicorn.run(app, host=host, port=port)
