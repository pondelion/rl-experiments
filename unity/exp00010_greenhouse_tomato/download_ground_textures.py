"""温室の地面に使う写真テクスチャを ambientCG(CC0、表記不要)から取ってきて、Unity のプロジェクトに置く。

テクスチャは git に入れない(容量が大きいため)。置き場所の Downloaded/ は
unity/sync_unity_project.sh がリポジトリへ写さない。新しい PC ではこのスクリプトを実行し直す。

置くもの(1 種類あたり):
- <id>_Color.jpg    : 色(1024 x 1024)
- <id>_NormalGL.jpg : 法線マップ(Unity と同じ OpenGL の向き)
- ground_textures.json : 種類ごとの実際の大きさ [m](ambientCG に記載がなければ 1.5 m とする)

使い方:
    .venv/bin/python unity/exp00010_greenhouse_tomato/download_ground_textures.py <Unity のプロジェクトのフォルダ>
"""

import argparse
import io
import json
import subprocess
import zipfile
from pathlib import Path

# 種類: 土・泥 11、砂利 4、コンクリート 4、シート・防草シート 4、アスファルト・ゴムマット・木くず・落ち葉 各 1
ASSETS = [
    "Ground036", "Ground048", "Ground066", "Ground082S", "Ground103", "Ground104",
    "Ground094A", "Ground094C", "Ground109", "Ground031", "Ground083",
    "Gravel023", "Gravel024", "Gravel043", "Ground091",
    "Concrete014", "Concrete017", "Concrete032", "Concrete047A",
    "Fabric010", "Plastic010", "Plastic012A", "Plastic013B",
    "Asphalt010", "Rubber001", "WoodChips003", "ScatteredLeaves009",
]
DEFAULT_SIZE_M = 1.5
API = "https://ambientcg.com/api/v2/full_json?type=Material&id={ids}&limit=100"
ZIP = "https://ambientcg.com/get?file={id}_1K-JPG.zip"


def fetch(url: str) -> bytes:
    """IPv4 で取る(この環境では IPv6 だと止まることがあるため curl -4 を使う)。"""
    return subprocess.run(["curl", "-s", "-4", "-L", "--fail", "--max-time", "120", url], check=True, capture_output=True).stdout


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("project", type=Path)
    args = parser.parse_args()
    out = args.project / "Assets/Experiments/exp00010_greenhouse_tomato/Textures/Downloaded/Ground"
    out.mkdir(parents=True, exist_ok=True)

    info = json.loads(fetch(API.format(ids=",".join(ASSETS))))
    dims = {a["assetId"]: a.get("dimensionX") or 0 for a in info["foundAssets"]}
    sizes = {}
    for asset in ASSETS:
        if not (out / f"{asset}_Color.jpg").exists():
            with zipfile.ZipFile(io.BytesIO(fetch(ZIP.format(id=asset)))) as z:
                for kind in ("Color", "NormalGL"):
                    (out / f"{asset}_{kind}.jpg").write_bytes(z.read(f"{asset}_1K-JPG_{kind}.jpg"))
        sizes[asset] = dims.get(asset, 0) / 100 or DEFAULT_SIZE_M  # ambientCG の大きさは cm
        print(f"{asset}: {sizes[asset]:.2f} m")
    (out / "ground_textures.json").write_text(json.dumps(sizes, indent=1))
    print(f"{len(sizes)} 種類 -> {out}")


if __name__ == "__main__":
    main()
