"""exp00010: 学習した重みを、実写のトマトのデータ(Laboro Tomato)で測る。

Laboro Tomato(温室で撮ったトマトのインスタンスセグメンテーション。CC BY-NC-SA 4.0。unity/data/laboro_tomato/ に一時的に置く。
この exp が終わったら消す)を、train の中から seed 固定で選んだ --n 枚を「実写の val」、test を「実写の test」として使う
(実写の test は最後の報告にだけ使う)。

クラスの対応: Laboro の熟度(赤い部分の割合: 90% 以上 = fully_ripened、30〜89% = half_ripened、それ未満 = green)を、
この exp の 3 クラス(赤・色づき始め・緑)に当てる。大きさの 2 種(普通・ミニ)はまとめる。熟度の区切りの定義は Unity(熟度 0.33・0.66)
と同じではないので、クラスを無視した AP も出す。

画像は 3024 × 4032 などと大きいので、長い辺を --long-side に縮め、正解の多角形も同じ倍率で縮めてから測る
(COCO の大きさの区分も、縮めた後の面積で決まる)。

使い方(リポジトリ直下で):
    .venv/bin/python -u unity/exp00010_greenhouse_tomato/eval_real.py --run unity/exp00010_greenhouse_tomato/runs/<名前>
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from pycocotools.coco import COCO

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))
sys.path.insert(0, str(EXP_DIR))

import train_seg as T  # noqa: E402

DATA = EXP_DIR.parent / "data" / "laboro_tomato" / "laboro_tomato"
TO_CLASS = {"fully_ripened": 2, "half_ripened": 1, "green": 0}  # Laboro の熟度 → この exp のクラスの番号(緑・色づき始め・赤)


def load_real(split: str, n: int | None, long_side: int, seed: int = 0, val_n: int = 150) -> tuple[list[np.ndarray], COCO]:
    """Laboro Tomato の画像と正解を読む。

    Args:
        split: "val"(train から n 枚を選ぶ)、"reward"(train のうち val_n 枚の val に入らなかった残りから n 枚を選ぶ。
            段 2a の方策の報酬に使い、val・test と重ならない)か "test"。
        n: val・reward の枚数。
        long_side: 縮めた後の長い辺の画素数。
        seed: val を選ぶ乱数の種(reward は残りから seed + 1 で選ぶ)。
        val_n: reward のときに除く val の枚数。

    Returns:
        (RGB の画像の並び, 縮めた正解の COCO。image_id は並びの番号、カテゴリーはこの exp の 3 クラス)。
    """
    src = json.load(open(DATA / "annotations" / f"{'test' if split == 'test' else 'train'}.json"))
    imgs = sorted(src["images"], key=lambda im: im["id"])
    if split == "val":
        imgs = sorted(random.Random(seed).sample(imgs, n), key=lambda im: im["id"])
    elif split == "reward":
        val_ids = {im["id"] for im in random.Random(seed).sample(imgs, val_n)}
        rest = [im for im in imgs if im["id"] not in val_ids]
        imgs = sorted(random.Random(seed + 1).sample(rest, n), key=lambda im: im["id"])
    cat = {c["id"]: TO_CLASS[c["name"][2:]] for c in src["categories"]}  # "b_fully_ripened" → "fully_ripened"
    by_img = {}
    for a in src["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    images, gt_imgs, gt_anns = [], [], []
    for k, im in enumerate(imgs):
        rgb = cv2.cvtColor(cv2.imread(str(DATA / ("test" if split == "test" else "train") / im["file_name"])), cv2.COLOR_BGR2RGB)
        assert rgb.shape[:2] == (im["height"], im["width"]), (im["file_name"], rgb.shape)  # 画像の向きが正解と合うか
        s = long_side / max(rgb.shape[:2])
        rgb = cv2.resize(rgb, (round(rgb.shape[1] * s), round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)
        images.append(rgb)
        gt_imgs.append({"id": k, "height": rgb.shape[0], "width": rgb.shape[1]})
        for a in by_img.get(im["id"], []):
            seg = [[v * s for v in poly] for poly in a["segmentation"]]
            gt_anns.append({"id": len(gt_anns) + 1, "image_id": k, "category_id": cat[a["category_id"]] + 1, "segmentation": seg,
                            "area": a["area"] * s * s, "bbox": [v * s for v in a["bbox"]], "iscrowd": 0})
    gt = COCO()
    gt.dataset = {"images": gt_imgs, "annotations": gt_anns, "categories": [{"id": i + 1, "name": c} for i, c in enumerate(T.CLASSES)]}
    gt.createIndex()
    return images, gt


def unlabeled_real_files(val_n: int = 150, seed: int = 0) -> list[Path]:
    """段 2b で正解なしに使う実写の画像: Laboro の train のうち、実写の val(load_real と同じ選び方)に入らない全部。test は使わない。"""
    imgs = sorted(json.load(open(DATA / "annotations" / "train.json"))["images"], key=lambda im: im["id"])
    val_ids = {im["id"] for im in random.Random(seed).sample(imgs, val_n)}
    return [DATA / "train" / im["file_name"] for im in imgs if im["id"] not in val_ids]


@torch.no_grad()
def predict(model: torch.nn.Module, images: list[np.ndarray], size: int) -> list[dict]:
    """評価と同じ変換・後処理で予測する(1 枚ずつ)。"""
    tf, preds = T.eval_transforms(size), []
    for k, rgb in enumerate(images):
        x = tf(image=rgb)["image"][None].cuda().contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            last = model(x)["layers"][-1]
        preds += T.rfdetr_to_predictions(last["logits"], last["boxes"], T.masks_from_parts(last["mask_parts"]),
                                         [{"image_id": k, "orig_size": rgb.shape[:2]}], pad_size=size)
    return preds


def agnostic(gt: COCO, preds: list[dict]) -> tuple[COCO, list[dict]]:
    """クラスを無視した正解と予測(同じ枠の重複予測は点数の一番高い 1 つに絞る)。"""
    d = copy.deepcopy(gt.dataset)
    for a in d["annotations"]:
        a["category_id"] = 1
    d["categories"] = [{"id": 1, "name": "tomato"}]
    g = COCO()
    g.dataset = d
    g.createIndex()
    best = {}
    for p in preds:
        key = (p["image_id"], tuple(np.round(p["bbox"], 2)))
        if key not in best or p["score"] > best[key]["score"]:
            best[key] = p
    return g, [dict(p, category_id=1) for p in best.values()]


@torch.no_grad()
def evaluate_real(model: torch.nn.Module, images: list[np.ndarray], gt: COCO) -> dict:
    """実写の画像で、3 クラスとクラスを無視した場合の mask・box の AP を測る。"""
    model.eval()
    preds = predict(model, images, T.SIZE)
    seg = lambda ps: [{k: v for k, v in q.items() if k != "bbox"} for q in ps]  # noqa: E731
    box = lambda ps: [{k: v for k, v in q.items() if k != "segmentation"} for q in ps]  # noqa: E731
    g1, p1 = agnostic(gt, preds)
    classes = T.CLASSES
    res = {"mask": T.coco_ap(gt, seg(preds), "segm"), "box": T.coco_ap(gt, box(preds), "bbox")}
    T.CLASSES = ["tomato"]
    res |= {"mask_agnostic": T.coco_ap(g1, seg(p1), "segm"), "box_agnostic": T.coco_ap(g1, box(p1), "bbox")}
    T.CLASSES = classes
    return res


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--ckpt", default="best.pt", help="best.pt(Unity の val で選んだ時点)か best_real.pt(実写の val で選んだ時点)")
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--n", type=int, default=150, help="実写の val の枚数(Laboro の train から選ぶ)")
    p.add_argument("--long-side", type=int, default=1280)
    p.add_argument("--vram-cap-gb", type=float, default=6)
    a = p.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.vram_cap_gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory))
    images, gt = load_real(a.split, a.n, a.long_side)
    ck = torch.load(a.run / a.ckpt, map_location="cuda", weights_only=False)
    model = T.GTRSeg(len(T.CLASSES), ck["args"]["backbone"], encoder="hybrid", **T.MODEL_KWARGS).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(ck["model"])
    res = evaluate_real(model, images, gt)
    out = {"run": a.run.name, "step": ck["step"], "val_mask_AP_unity": ck["val_mask_AP"], "split": a.split, "images": len(images),
           "instances": len(gt.anns), "long_side": a.long_side, **res}
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
