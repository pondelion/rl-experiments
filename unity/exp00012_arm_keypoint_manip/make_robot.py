"""Franka Panda の URDF(xacro で展開したもの)を読み、Unity のエディタの処理(ArmBuilder.cs)が腕を組み立てるための一覧を作る。

URDF は ROS の座標(x 前・y 左・z 上の右手系)、Unity は x 右・y 上・z 前の左手系。点・向きは
p_unity = M p_ros(M: (x, y, z) → (-y, z, x))、回転の行列は R_unity = M R_ros Mᵀ で直す(M は鏡映を含むので、回転の行列はこれで正しく移る)。
関節の回転の向きは Unity の側で決まるので、ここでは軸を M で移すだけにし、向きは check_fk.py で Python の順運動学と比べて確かめる。

書き出すもの(--out の下):
- panda.json: 質量のあるリンク(ArticulationBody にするもの)の一覧。親のリンク、親から見た関節の位置・向き、関節の種類・軸・可動域・速度と力の上限、
  慣性(質量・重心・主軸の慣性と向き)、見た目のメッシュ、当たり判定(メッシュか箱)。質量の無い枠(_sc・link8)の固定の関節はまとめて 1 つの姿勢にする。
  手先の枠(panda_hand_tcp)は、手のリンクから見た位置・向きとして書く
- collision/*.obj: 当たり判定の .stl を Unity の座標の .obj に直したもの
- visual/*.dae: 見た目のメッシュ(そのまま写す。Unity の取り込みでの軸の扱いは ArmBuilder.cs で合わせる)
- LICENSE, NOTICE: franka_ros の Apache-2.0 の文

    .venv/bin/python unity/exp00012_arm_keypoint_manip/make_robot.py --urdf <panda.urdf> --description <franka_description> \
        --out <Unity のプロジェクト>/Assets/Experiments/exp00012_arm_keypoint_manip/Robot
"""
from __future__ import annotations

import argparse
import json
import shutil
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

M = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])  # ROS → Unity


def pose(el: ET.Element | None) -> np.ndarray:
    """<origin xyz rpy> を 4×4 の同次変換(ROS の座標)にする。無ければ単位行列。"""
    T = np.eye(4)
    if el is None:
        return T
    T[:3, 3] = [float(v) for v in el.get("xyz", "0 0 0").split()]
    T[:3, :3] = Rotation.from_euler("xyz", [float(v) for v in el.get("rpy", "0 0 0").split()]).as_matrix()  # URDF の rpy は固定軸の x → y → z
    return T


def to_unity(T: np.ndarray) -> dict:
    """ROS の座標の 4×4 の変換を、Unity の位置と四元数 (x, y, z, w) にする。"""
    R = M @ T[:3, :3] @ M.T
    q = Rotation.from_matrix(R).as_quat()  # (x, y, z, w)
    return {"pos": (M @ T[:3, 3]).round(6).tolist(), "rot": q.round(6).tolist()}


def inertial(link: ET.Element) -> dict | None:
    """リンクの慣性を、Unity の座標の重心と、主軸の慣性 (3) ・主軸の向きの四元数にする。"""
    el = link.find("inertial")
    if el is None:
        return None
    T = pose(el.find("origin"))
    a = el.find("inertia").attrib
    I = np.array([[a["ixx"], a["ixy"], a["ixz"]], [a["ixy"], a["iyy"], a["iyz"]], [a["ixz"], a["iyz"], a["izz"]]], float)
    I_link = M @ (T[:3, :3] @ I @ T[:3, :3].T) @ M.T          # リンクの枠(Unity の座標)での慣性の行列
    w, V = np.linalg.eigh(I_link)
    if np.linalg.det(V) < 0:                                   # 主軸の向きを回転(右手の行列)にする
        V[:, 0] *= -1
    return {"mass": float(el.find("mass").get("value")), "com": (M @ T[:3, 3]).round(6).tolist(),
            "inertia": np.maximum(w, 1e-6).round(8).tolist(), "inertia_rot": Rotation.from_matrix(V).as_quat().round(6).tolist()}


def geometries(link: ET.Element, kind: str) -> list[dict]:
    out = []
    for el in link.findall(kind):
        g = el.find("geometry")[0]
        item = to_unity(pose(el.find("origin")))
        if g.tag == "mesh":
            item.update(type="mesh", mesh=Path(g.get("filename")).stem)
        elif g.tag == "box":
            sx, sy, sz = (float(v) for v in g.get("size").split())
            item.update(type="box", size=np.abs(M @ np.array([sx, sy, sz])).round(6).tolist())
        else:
            raise ValueError(f"未対応の形: {g.tag}")
        out.append(item)
    return out


def stl_to_obj(src: Path, dst: Path) -> int:
    """2 進数の .stl を Unity の座標の .obj にする(Unity は .obj の x を反転して取り込むので、その分も戻す)。三角形の数を返す。"""
    data = src.read_bytes()
    n = struct.unpack_from("<I", data, 80)[0]
    tri = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
    v = tri["v"].reshape(-1, 3).astype(float) @ M.T
    v[:, 0] *= -1  # Unity の .obj の取り込みは x を反転する(右手系の .obj を左手系にする)
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in v]
    # 当たり判定は凸包(MeshCollider の convex)にするので、三角形の表裏の向きは結果に効かない
    lines += [f"f {3 * i + 1} {3 * i + 2} {3 * i + 3}" for i in range(n)]
    dst.write_text("\n".join(lines) + "\n")
    return n


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--urdf", type=Path, required=True)
    p.add_argument("--description", type=Path, required=True, help="franka_description のフォルダ(メッシュ・ライセンス)")
    p.add_argument("--license-dir", type=Path, required=True, help="franka_ros の LICENSE・NOTICE があるフォルダ")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = ET.parse(args.urdf).getroot()
    links = {l.get("name"): l for l in root.findall("link")}
    joints = {j.find("child").get("link"): j for j in root.findall("joint")}

    def massive(name: str) -> bool:
        return links[name].find("inertial") is not None

    def body_parent(name: str) -> tuple[str, np.ndarray, ET.Element]:
        """質量のある親のリンクまで固定の関節をたどり、その親から見たこのリンクの関節の枠の変換と、このリンクの関節を返す。"""
        j = joints[name]
        T = pose(j.find("origin"))
        parent = j.find("parent").get("link")
        while not massive(parent):
            pj = joints[parent]
            assert pj.get("type") == "fixed", f"質量の無い {parent} の関節が固定でない"
            T = pose(pj.find("origin")) @ T
            parent = pj.find("parent").get("link")
        return parent, T, j

    bodies = []
    for name, link in links.items():
        if not massive(name):
            continue
        item = {"name": name, "inertial": inertial(link), "visual": geometries(link, "visual"),
                "collision": geometries(link, "collision")}
        if name in joints:
            parent, T, j = body_parent(name)
            item["parent"] = parent
            item["joint"] = {"name": j.get("name"), "type": j.get("type"), **to_unity(T)}
            if j.get("type") != "fixed":
                axis = np.array([float(v) for v in j.find("axis").get("xyz").split()])
                lim = j.find("limit").attrib
                item["joint"].update(axis=(M @ axis).round(6).tolist(), lower=float(lim["lower"]), upper=float(lim["upper"]),
                                     velocity=float(lim["velocity"]), effort=float(lim["effort"]))
                mimic = j.find("mimic")
                if mimic is not None:
                    item["joint"]["mimic"] = mimic.get("joint")
        bodies.append(item)
    # 手先の枠: panda_hand から見た panda_hand_tcp
    T = np.eye(4)
    name = "panda_hand_tcp"
    while name != "panda_hand":
        T = pose(joints[name].find("origin")) @ T
        name = joints[name].find("parent").get("link")
    out = {"source": "frankaemika/franka_ros franka_description (Apache-2.0), panda.urdf.xacro hand:=true gazebo:=true",
           "bodies": bodies, "tcp": {"parent": "panda_hand", **to_unity(T)}}

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "panda.json").write_text(json.dumps(out, indent=1))
    (args.out / "collision").mkdir(exist_ok=True)
    (args.out / "visual").mkdir(exist_ok=True)
    for f in sorted((args.description / "meshes" / "collision").glob("*.stl")):
        print("collision", f.name, stl_to_obj(f, args.out / "collision" / f"{f.stem}.obj"), "triangles")
    for f in sorted((args.description / "meshes" / "visual").glob("*.dae")):
        shutil.copy(f, args.out / "visual" / f.name)
    for f in ("LICENSE", "NOTICE"):
        shutil.copy(args.license_dir / f, args.out / f"{f}.txt")
    print("bodies", [b["name"] for b in bodies])


if __name__ == "__main__":
    main()
