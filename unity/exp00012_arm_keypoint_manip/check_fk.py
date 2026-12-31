"""Unity で組み立てた腕(ArmBuilder.cs)の手先の位置・向きが、URDF の順運動学と合うかを確かめる。

1. URDF の関節の可動域の中で関節の角度をランダムに選び(0 の姿勢も含む)、Robot/fk_cases.json に書く
2. Unity の ArmBuilder.CheckFk を -batchmode で走らせ、腕をその角度に置いた手先(panda_hand_tcp)の位置・向きを Robot/fk_unity.json に書かせる
3. URDF の順運動学(ROS の座標)を M で Unity の座標に直し、位置・向きのずれを出す。関節の駆動の向き(-jointSign)の +1 / -1 の両方を試す

    .venv/bin/python unity/exp00012_arm_keypoint_manip/check_fk.py --urdf <panda.urdf> --robot <Unity の Robot フォルダ> \
        --unity <Unity.exe> --project <Unity のプロジェクト(Windows のパス)> --log <ログ(Windows のパス)>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from make_robot import M, pose


def urdf_fk(root: ET.Element, q: dict[str, float], tip: str) -> np.ndarray:
    """根元のリンクから tip のリンクまでの 4×4 の変換(ROS の座標)。"""
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain = []
    link = tip
    while link in by_child:
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    T = np.eye(4)
    for j in reversed(chain):
        T = T @ pose(j.find("origin"))
        if j.get("type") == "revolute":
            axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
            R = np.eye(4)
            R[:3, :3] = Rotation.from_rotvec(axis * q[j.get("name")]).as_matrix()
            T = T @ R
    return T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--unity", required=True)
    ap.add_argument("--project", required=True)
    ap.add_argument("--log", required=True)
    ap.add_argument("--cases", type=int, default=20)
    args = ap.parse_args()

    root = ET.parse(args.urdf).getroot()
    joints = [root.find(f"joint[@name='panda_joint{i}']") for i in range(1, 8)]
    lim = np.array([[float(j.find("limit").get(k)) for k in ("lower", "upper")] for j in joints])
    rng = np.random.default_rng(0)
    qs = [np.clip(np.zeros(7), lim[:, 0], lim[:, 1])] + [rng.uniform(lim[:, 0], lim[:, 1]) for _ in range(args.cases)]
    robot = Path(args.robot)
    (robot / "fk_cases.json").write_text(json.dumps({"cases": [{"q": q.tolist()} for q in qs]}))

    for sign in (1, -1):
        subprocess.run([args.unity, "-batchmode", "-quit", "-projectPath", args.project, "-logFile", args.log,
                        "-executeMethod", "ArmBuilder.CheckFk", "-jointSign", str(sign)], check=True)
        rows = json.loads((robot / "fk_unity.json").read_text())["rows"]
        dpos, drot, dq = [], [], []
        for q, r in zip(qs, rows):
            # 読み戻した角度で URDF の順運動学を計算する(形の変換の確かめ)。置いた角度とのずれは別に出す
            T = urdf_fk(root, {f"panda_joint{i + 1}": v for i, v in enumerate(r["q_read"])}, "panda_hand_tcp")
            p_ros, R_ros = T[:3, 3], T[:3, :3]
            p_u, R_u = M @ p_ros, M @ R_ros @ M.T
            R_unity = Rotation.from_quat(r["tcp_rot"]).as_matrix()
            dpos.append(np.linalg.norm(np.array(r["tcp_pos"]) - p_u))
            drot.append(np.degrees(np.linalg.norm(Rotation.from_matrix(R_unity @ R_u.T).as_rotvec())))
            dq.append(np.abs(np.array(r["q_read"]) - q).max())
        print(f"sign {sign:+d}: 位置のずれ 最大 {max(dpos) * 1000:.3f} mm、向きのずれ 最大 {max(drot):.3f}°、"
              f"読み戻した関節の角度のずれ 最大 {max(dq):.2e} rad")


if __name__ == "__main__":
    main()
