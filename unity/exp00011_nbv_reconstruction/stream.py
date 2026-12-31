"""Unity(Windows のプレイヤー)から、物の周りの複数の視点の RGB・深度と物のメッシュを TCP で受け取る。

Python が待ち受け、起動したプレイヤーが繋いでくる(exp00010 の stream.py と同じ繋ぎ方)。やりとりは Unity の NbvStreamClient.cs の通り:
- Python → Unity: [長さ][JSON {"seed", "views": [方位角, 仰角, 距離, ...], "size", "fov", "rgb", "mesh"}]
- Unity → Python: [長さ][JSON {"n", "size", "fov", "cam_to_world", "mesh_v", "mesh_t"}][視点ごとに RGB?・深度 float32][頂点?][三角形?]
  (画像の行は下から順なので、受けた後に上下を反転する)
"""
from __future__ import annotations

import json
import os
import queue
import socket
import struct
import subprocess
import threading
from pathlib import Path

import numpy as np

# Windows のプレイヤー(NbvReconstruction.exe)の WSL のパス。環境変数 NBV_UNITY_EXE で変えられる(既定は unity/builds/exp00011/ の下)
EXE = Path(os.environ.get("NBV_UNITY_EXE", Path(__file__).resolve().parents[1] / "builds" / "exp00011" / "NbvReconstruction.exe"))


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("Unity との接続が切れた")
        got += k
    return bytes(buf)


def request_views(sock: socket.socket, seed: int, views: np.ndarray, size: int = 128, fov: float = 40.0,
                  rgb: bool = False, mesh: bool = False) -> dict:
    """1 つの物を複数の視点から撮って受け取る。

    Args:
        sock: Unity と繋いだソケット。
        seed: 物の seed。
        views: (V, 3) の [方位角 [度], 仰角 [度], 距離 [m]]。
        size: 画像の幅 = 高さ。
        fov: 縦の画角 [度]。
        rgb: RGB も受け取るか。
        mesh: 物のメッシュも受け取るか。

    Returns:
        {"depth": (V, size, size) float32 [m](物以外は 0), "cam_to_world": (V, 4, 4) float32,
         "rgb": (V, size, size, 3) uint8(rgb のとき), "verts": (Nv, 3) float32, "tris": (Nt, 3) int32(mesh のとき)}。
        画像の 0 行目が一番上。
    """
    req = json.dumps({"seed": int(seed), "views": [float(x) for x in np.asarray(views).reshape(-1)], "size": size,
                      "fov": fov, "rgb": rgb, "mesh": mesh}).encode()
    sock.sendall(struct.pack("<i", len(req)) + req)
    meta = json.loads(_recv_exact(sock, struct.unpack("<i", _recv_exact(sock, 4))[0]))
    n, s = meta["n"], meta["size"]
    rgbs, depths = [], []
    for _ in range(n):
        if rgb:
            rgbs.append(np.frombuffer(_recv_exact(sock, s * s * 3), np.uint8).reshape(s, s, 3)[::-1])
        depths.append(np.frombuffer(_recv_exact(sock, s * s * 4), "<f4").reshape(s, s)[::-1])
    out = {"depth": np.ascontiguousarray(np.stack(depths)),
           "cam_to_world": np.asarray(meta["cam_to_world"], np.float32).reshape(n, 4, 4)}
    if rgb:
        out["rgb"] = np.ascontiguousarray(np.stack(rgbs))
    if mesh:
        out["verts"] = np.frombuffer(_recv_exact(sock, meta["mesh_v"] * 12), "<f4").reshape(-1, 3).copy()
        out["tris"] = np.frombuffer(_recv_exact(sock, meta["mesh_t"] * 12), "<i4").reshape(-1, 3).copy()
    return out


def to_windows_path(path: Path) -> str:
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


class UnityPool:
    """Unity のプレイヤーを n 個起動し、空いているものに求めを渡す(どのスレッドからでも request を呼べる)。

    Args:
        players: 起動するプレイヤーの数。
        log_dir: プレイヤーのログを書く場所。
        port: 待ち受けるポート。
    """

    def __init__(self, players: int, log_dir: Path, port: int = 5700, exe: Path = EXE):
        self.server = socket.create_server(("0.0.0.0", port))  # 終わるまで閉じない(exp00010 で、閉じると届かなくなった)
        self.server.settimeout(180)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.procs = [subprocess.Popen([str(exe), "-batchmode", "-streamHost", "127.0.0.1", "-streamPort", str(port),
                                        "-logFile", to_windows_path(log_dir / f"player{i}.log")],
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                      for i in range(players)]
        self.free: queue.Queue[socket.socket] = queue.Queue()
        for _ in range(players):
            conn, _ = self.server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.free.put(conn)

    def request(self, *args, **kwargs) -> dict:
        conn = self.free.get()
        try:
            return request_views(conn, *args, **kwargs)
        finally:
            self.free.put(conn)

    def close(self) -> None:
        while not self.free.empty():
            self.free.get().close()
        for p in self.procs:
            p.terminate()
            p.wait(timeout=30)
        self.server.close()
