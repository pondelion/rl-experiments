"""Unity(Windows のプレイヤー)が描いた画像と正解を、保存せずに TCP で受け取る。

Python が待ち受け、起動した Unity のプレイヤーが繋いでくる(WSL の中で待ち受け、Windows のプレイヤーが 127.0.0.1 で繋ぐ)。
やりとりは Unity の GreenhouseStreamClient.cs と同じ:
- Python → Unity: [長さ][JSON {"seed": 場面の seed, "depth": 奥行きも送るか, "version": 場面の作り方の版}]
- Unity → Python: [長さ][ラベルの JSON][幅][高さ][RGB][番号][奥行き(depth のときだけ)]
  (数は little endian の 32 bit 整数。画像の行は下から順なので、受けた後に上下を反転する)

使い方(生成の速さを測る):
    .venv/bin/python unity/exp00010_greenhouse_tomato/stream.py --exe <GreenhouseTomato.exe の WSL のパス> --players 4 --seconds 60
"""
from __future__ import annotations

import argparse
import itertools
import json
import socket
import struct
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    """ちょうど n バイトを受け取る。"""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = sock.recv_into(view[got:], n - got)
        if k == 0:
            raise ConnectionError("Unity との接続が切れた")
        got += k
    return bytes(buf)


def _recv_int(sock: socket.socket) -> int:
    return struct.unpack("<i", _recv_exact(sock, 4))[0]


def request_frame(sock: socket.socket, seed: int, depth: bool = False, version: int = 1, scene: dict | None = None) -> dict | None:
    """1 フレームを求めて受け取る。

    Args:
        sock: Unity と繋いだソケット。
        seed: 場面の seed。
        depth: 奥行きも受け取るか。
        version: 場面の作り方の版(GreenhouseGenerator.SceneVersion)。
        scene: 版 3 以上の場面の設定(Unity の SceneParams の項目名と値。省いた項目は版 3 の既定値)。

    Returns:
        {"seed", "scene"(渡した設定), "label"(ラベルの JSON の dict), "image"(H, W, 3) uint8, "ids"(H, W) uint16, "depth"(H, W) uint16 [mm](depth のとき)}。
        上限を超える実が写るカメラしか見つからなかったときは None。
    """
    req = json.dumps({"seed": seed, "depth": depth, "version": version, **({"scene": scene} if scene else {})}).encode()
    sock.sendall(struct.pack("<i", len(req)) + req)
    label = json.loads(_recv_exact(sock, _recv_int(sock)))
    w, h = _recv_int(sock), _recv_int(sock)
    if w == 0:
        return None
    # 行は下から順なので上下を反転する: (H, W, ...) の 0 行目を画像の一番上にする
    image = np.frombuffer(_recv_exact(sock, h * w * 3), np.uint8).reshape(h, w, 3)[::-1]
    ids = np.frombuffer(_recv_exact(sock, h * w * 2), "<u2").reshape(h, w)[::-1]
    out = {"seed": seed, "scene": scene, "label": label, "image": np.ascontiguousarray(image), "ids": np.ascontiguousarray(ids)}
    if depth:
        out["depth"] = np.ascontiguousarray(np.frombuffer(_recv_exact(sock, h * w * 2), "<u2").reshape(h, w)[::-1])
    return out


def to_windows_path(path: Path) -> str:
    """WSL のパス(/mnt/c/...)を Windows のパス(C:\\...)にする。"""
    return subprocess.run(["wslpath", "-w", str(path)], check=True, capture_output=True, text=True).stdout.strip()


class FrameStream:
    """Unity のプレイヤーを n 個起動し、それぞれから絶え間なくフレームを受け取って on_frame に渡す(プレイヤーごとに 1 つのスレッド)。

    Args:
        exe: GreenhouseTomato.exe の WSL のパス。
        players: 起動するプレイヤーの数。
        seeds: 場面の seed を順に出すもの(全部のプレイヤーで共有する。同じ seed を 2 回使わない)。
        on_frame: 受け取ったフレーム(request_frame の返り値)を渡す関数。どのスレッドからも呼ばれる。
        log_dir: プレイヤーのログを書く場所(WSL のパス)。
        port: 待ち受けるポート。
        version: 場面の作り方の版。
        scene_fn: seed を受け取り、その場面の設定(request_frame の scene)を返す関数。None なら設定を渡さない。
    """

    def __init__(self, exe: Path, players: int, seeds: Iterator[int], on_frame: Callable[[dict], None], log_dir: Path,
                 port: int = 5600, extra_args: tuple[str, ...] = ("-batchmode",), version: int = 1,
                 scene_fn: Callable[[int], dict | None] | None = None):
        self.on_frame, self.stop, self.version, self.scene_fn = on_frame, threading.Event(), version, scene_fn
        self._seeds, self._seed_lock = seeds, threading.Lock()
        self.received, self.failed = 0, 0
        # 待ち受けのソケットは終わるまで閉じない(WSL2 では、繋いだ後に待ち受けを閉じると、Windows からの接続のデータが届かなくなった)
        self.server = server = socket.create_server(("0.0.0.0", port))
        server.settimeout(180)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.procs = [subprocess.Popen([str(exe), *extra_args, "-streamHost", "127.0.0.1", "-streamPort", str(port),
                                        "-logFile", to_windows_path(log_dir / f"player{i}.log")])
                      for i in range(players)]
        self.threads = []
        for i in range(players):
            conn, _ = server.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            t = threading.Thread(target=self._loop, args=(conn,), daemon=True)
            t.start()
            self.threads.append(t)

    def _next_seed(self) -> int:
        with self._seed_lock:
            return next(self._seeds)

    def _loop(self, conn: socket.socket) -> None:
        with conn:
            while not self.stop.is_set():
                seed = self._next_seed()
                frame = request_frame(conn, seed, version=self.version, scene=self.scene_fn(seed) if self.scene_fn else None)
                if frame is None:
                    self.failed += 1
                    continue
                self.received += 1
                self.on_frame(frame)

    def close(self) -> None:
        """受け取りを止め、起動したプレイヤーを終わらせる(起動したプロセスの番号で止める)。"""
        self.stop.set()
        for t in self.threads:
            t.join(timeout=30)
        for p in self.procs:
            p.terminate()
            p.wait(timeout=30)
        self.server.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--players", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--log-dir", type=Path, default=Path(__file__).parent / "runs" / "stream_bench")
    parser.add_argument("--version", type=int, default=1, help="場面の作り方の版")
    args = parser.parse_args()

    counts = []
    stream = FrameStream(args.exe, args.players, itertools.count(1), lambda f: counts.append(len(f["label"]["annotations"])),
                         args.log_dir, version=args.version)
    time.sleep(10)  # 起動直後(シェーダーの準備など)を除く
    n0, t0 = stream.received, time.time()
    time.sleep(args.seconds)
    n1, t1 = stream.received, time.time()
    stream.close()
    print(f"players={args.players} frames/s={(n1 - n0) / (t1 - t0):.2f} received={stream.received} failed={stream.failed} "
          f"instances/frame={np.mean(counts):.1f} (p10/p50/p90 {np.percentile(counts, [10, 50, 90])}, empty {np.mean(np.array(counts) == 0):.3f})")


if __name__ == "__main__":
    main()
