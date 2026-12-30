"""exp00010 の段 1: Unity が描く画像と正解で、インスタンスセグメンテーションのモデルを保存なしに学習する(場面はランダム)。

データの流れ:
- Unity の Windows のプレイヤーを --players 個起動し、stream.FrameStream で絶え間なくフレームを受け取る(場面の seed は 0 からの連番)
- 受けたフレームはメモリの上の入れ物(最新の --buffer 枚)に入れ、古いものから捨てる。学習はそこから無作為に選ぶ
  (生成が学習より遅いときは 1 枚を何回か使う。何回使ったかの平均を記録する)
- 評価の画像は、学習とは別の seed の範囲(val は 1,000,000 から、test は 2,000,000 から)で最初に受け取り、メモリの上に置いておく

モデルと学習の設定は cv-experiments の exp00105 の gtr_light_cnxtt_dinov3 と同じ(GTR 系 + hybrid encoder の軽い構成。
backbone は DINOv3 の ConvNeXt-T の学習済みの重み、残りはゼロから。AdamW 5e-4、backbone はその 0.03 倍、weight decay 1e-4
(正規化の層と bias は 0)、勾配の上限 0.1、flat-cosine、EMA 0.9999(τ 1000)、bf16、データ拡張は lsj、評価は長い辺を 512 にして埋める)。
クラスは熟度で 3 つ(緑 0.33 未満・色づき始め 0.66 未満・赤)。

評価: COCO の mask AP(1 枚あたりの予測は 100 個まで)を、EMA のモデルで val・test の両方で測る。一番良い時点は val の mask AP で選び、
最後にその時点の重みで test を測って報告する。
--scene-version で学習の場面の作り方の版を選ぶ(val・test は版 1 のまま。版 2 の val と、--real-val-n で実写の val も追加で測る。
実写の val のクラスを区別しない mask AP で一番良い時点の重みは best_real.pt に別に保存する)。
--teacher ppo で段 2a(scene_teacher.py): --teacher-round 回の更新ごとに、PPO の方策が場面の分布(SceneParams)を選び直し、
入れ物を空にしてその分布のフレームだけで学習する。報酬は報酬用の実写(--reward-n 枚。実写の val・test と重ならない)での伸び。
--scene-policies で段 2b: scene_policy.py で学んだ方策(実写との近さ・多様さ)を、場面ごとにランダムに選んで場面の設定を引く。

使い方(リポジトリ直下で):
    .venv/bin/python -u unity/exp00010_greenhouse_tomato/train_seg.py --name gtr_light_cnxtt_dinov3_stream_random_200k \\
        --exe <GreenhouseTomato.exe の WSL のパス> > unity/exp00010_greenhouse_tomato/runs/<name>.log 2>&1
    (動作確認: --max-steps 30 --eval-every 15 --val-n 8 --test-n 8 --players 2 --batch 4)
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import sys
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torch.optim.swa_utils import AveragedModel

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR.parent))  # unity/(lib_common を import するため)
sys.path.insert(0, str(EXP_DIR))

from lib_common.vision.gtr_criterion import GTRCriterion  # noqa: E402
from lib_common.vision.gtr_seg import GTRSeg  # noqa: E402
from lib_common.vision.matching import targets_from_masks  # noqa: E402
from lib_common.vision.postprocess import rfdetr_to_predictions  # noqa: E402
from lib_common.vision.rfdetr_parts import masks_from_parts  # noqa: E402
from lib_common.vision.transforms import eval_transforms, train_transforms  # noqa: E402
from stream import FrameStream  # noqa: E402

CLASSES = ["green", "turning", "red"]
RIPENESS_EDGES = (0.33, 0.66)  # 熟度がこの値未満なら緑・色づき始め、それ以上は赤
VAL_SEED0, TEST_SEED0 = 1_000_000, 2_000_000
SIZE = 512
MODEL_KWARGS = {"dim": 192, "ffn": 512, "mask_dim": 64, "enc_block": "dw"}  # exp00104 の G1 + E2(64) + E3


def ripeness_class(r: float) -> int:
    """熟度(0〜1)をクラスの番号(0 始まり)にする。"""
    return sum(r >= e for e in RIPENESS_EDGES)


def to_sample(frame: dict, transform) -> dict:
    """受けたフレームを、変換した学習・評価の 1 枚にする。

    番号の画像を 1 枚のマスクとして変換し(近い画素の値を使うので番号は壊れない)、変換の後で実ごとのマスクに分ける
    (先に実ごとに分けると、1280 × 720 のマスクを実の数だけ変換することになり遅い)。

    Args:
        frame: stream.request_frame の返り値。
        transform: transforms.train_transforms / eval_transforms。

    Returns:
        {"image": (3, S, S) float32, "masks": (T, S, S) uint8, "labels": (T,) int64, "seed": 場面の seed}。
    """
    out = transform(image=frame["image"], mask=frame["ids"])
    ids = out["mask"].to(torch.int32)  # (S, S) 変換した番号の画像
    cls = {a["id"]: ripeness_class(a["ripeness"]) for a in frame["label"]["annotations"]}
    present = [i for i in torch.unique(ids).tolist() if i in cls]
    masks = torch.stack([ids == i for i in present]).to(torch.uint8) if present else torch.zeros(0, SIZE, SIZE, dtype=torch.uint8)
    return {"image": out["image"], "masks": masks, "labels": torch.tensor([cls[i] for i in present], dtype=torch.int64),
            "seed": frame["seed"]}


def coco_ground_truth(frames: list[dict]) -> COCO:
    """評価の画像の正解を、元の大きさのマスクの RLE で pycocotools の COCO にする(image_id はフレームの並びの番号)。"""
    images, anns = [], []
    for k, f in enumerate(frames):
        h, w = f["ids"].shape
        images.append({"id": k, "height": h, "width": w})
        for a in f["label"]["annotations"]:
            rle = mask_utils.encode(np.asfortranarray(f["ids"] == a["id"]))
            rle["counts"] = rle["counts"].decode()
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": ripeness_class(a["ripeness"]) + 1,
                         "segmentation": rle, "area": float(mask_utils.area(rle)), "bbox": mask_utils.toBbox(rle).tolist(),
                         "iscrowd": 0})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": i + 1, "name": c} for i, c in enumerate(CLASSES)]}
    gt.createIndex()
    return gt


def coco_ap(gt: COCO, preds: list[dict], iou_type: str) -> dict:
    """COCO の AP を測る(1 枚あたりの予測は 100 個まで)。クラスごとの AP も返す。"""
    keys = ["AP", "AP50", "AP75", "APs", "APm", "APl", "AP50_s", "AP50_m", "AP50_l", "APs_iou20_50"]
    if not preds:
        return {k: 0.0 for k in keys} | {"per_class": {c: 0.0 for c in CLASSES}}
    mean = lambda p: float(p[p > -1].mean()) if (p > -1).any() else float("nan")  # noqa: E731  (-1 = 正解のない組み合わせ)
    dt = gt.loadRes(preds)
    ev = COCOeval(gt, dt, iou_type)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    s = ev.stats
    prec = ev.eval["precision"]  # (IoU の閾値, recall, クラス, 面積(全部・小・中・大), 予測の上限)
    per_class = {c: mean(prec[:, :, k, 0, -1]) for k, c in enumerate(CLASSES)}
    # 補助の指標(COCO の AP はそのまま): 大きさごとの AP50 と、小さい実だけ IoU の閾値を 0.2〜0.5 に下げた AP。
    # 小さい実は 1 画素の境界のずれで IoU が大きく下がるため(10 × 10 画素で全周 1 画素ずれると約 0.65)
    ev_low = COCOeval(gt, dt, iou_type)
    ev_low.params.iouThrs = np.round(np.arange(0.2, 0.51, 0.05), 2)  # 0.2, 0.25, …, 0.5 の 7 つ
    ev_low.evaluate()
    ev_low.accumulate()
    return {"AP": s[0], "AP50": s[1], "AP75": s[2], "APs": s[3], "APm": s[4], "APl": s[5],
            "AP50_s": mean(prec[0, :, :, 1, -1]), "AP50_m": mean(prec[0, :, :, 2, -1]), "AP50_l": mean(prec[0, :, :, 3, -1]),
            "APs_iou20_50": mean(ev_low.eval["precision"][:, :, :, 1, -1]), "per_class": per_class}


@torch.no_grad()
def evaluate(model: torch.nn.Module, frames: list[dict], gt: COCO, batch: int, pool: ThreadPoolExecutor) -> dict:
    """評価の画像で予測し、mask AP と box AP を測る。"""
    model.eval()
    tf = eval_transforms(SIZE)
    preds = []
    for i in range(0, len(frames), batch):
        chunk = frames[i:i + batch]
        samples = list(pool.map(lambda f: to_sample(f, tf), chunk))
        images = torch.stack([s["image"] for s in samples]).cuda().contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            last = model(images)["layers"][-1]
        metas = [{"image_id": i + k, "orig_size": f["ids"].shape} for k, f in enumerate(chunk)]
        preds += rfdetr_to_predictions(last["logits"], last["boxes"], masks_from_parts(last["mask_parts"]), metas, pad_size=SIZE)
    # pycocotools の loadRes は "bbox" があると枠の結果として読む(マスクの面積ではなく枠の面積を使う)ので、マスクの評価には枠を外して渡す
    return {"mask": coco_ap(gt, [{k: v for k, v in p.items() if k != "bbox"} for p in preds], "segm"),
            "box": coco_ap(gt, [{k: v for k, v in p.items() if k != "segmentation"} for p in preds], "bbox")}


def param_groups(model: torch.nn.Module, lr: float, backbone_lr_mult: float, weight_decay: float) -> list[dict]:
    """cv-experiments の GTR 系と同じ分け方: backbone は学習率 × backbone_lr_mult、名前に norm・bn・bias を含む重みは weight decay 0。"""
    nd = lambda n: any(s in n for s in ("norm", "bn", "bias"))  # noqa: E731
    named = list(model.named_parameters())
    bb = [(n, p) for n, p in named if n.startswith("backbone.")]
    other = [(n, p) for n, p in named if not n.startswith("backbone.")]
    return [{"params": [p for n, p in bb if not nd(n)], "lr": lr * backbone_lr_mult, "weight_decay": weight_decay},
            {"params": [p for n, p in bb if nd(n)], "lr": lr * backbone_lr_mult, "weight_decay": 0.0},
            {"params": [p for n, p in other if not nd(n)], "lr": lr, "weight_decay": weight_decay},
            {"params": [p for n, p in other if nd(n)], "lr": lr, "weight_decay": 0.0}]


def flat_cosine(step: int, total: int, warmup: int = 375, lrf: float = 0.5, flat_frac: float = 6 / 30,
                tail_frac: float = 2 / 30) -> float:
    """公式の GTR / DEIM の flat_cosine_schedule(cv-experiments の GTR_RECIPE と同じ値)。元の学習率に掛ける倍率を返す。"""
    if step < warmup:
        return ((step + 1) / warmup) ** 2
    flat, tail = round(flat_frac * total), round(tail_frac * total)
    if step <= flat:
        return 1.0
    if step >= total - tail:
        return lrf
    return lrf + (1 - lrf) * 0.5 * (1 + math.cos(math.pi * (step - flat) / (total - flat - tail)))


def build_ema(model: torch.nn.Module, decay: float = 0.9999, tau: float = 1000.0) -> AveragedModel:
    """重みの EMA(d_t = decay × (1 − exp(−t / tau))。BN の統計などの buffer も平均する。cv-experiments と同じ式)。"""
    def ema_fn(avg, cur, n):
        d = decay * (1 - math.exp(-float(n) / tau))
        if avg[0].is_floating_point():
            torch._foreach_lerp_(avg, cur, 1 - d)  # avg + (1 − d)(cur − avg)
        else:
            torch._foreach_copy_(avg, cur)
    ema = AveragedModel(model, multi_avg_fn=ema_fn, use_buffers=True)
    ema.update_parameters(model)
    return ema


class FrameBuffer:
    """受けたフレームを最新の maxlen 枚だけ持つ入れ物(どのスレッドからも入れられる)。"""

    def __init__(self, maxlen: int):
        self.frames, self.lock = deque(maxlen=maxlen), threading.Lock()

    def put(self, frame: dict) -> None:
        with self.lock:
            self.frames.append(frame)

    def sample(self, n: int) -> list[dict]:
        with self.lock:
            return random.choices(self.frames, k=n)

    def clear(self) -> None:
        with self.lock:
            self.frames.clear()

    def __len__(self) -> int:
        return len(self.frames)


def collect(stream_kwargs: dict, seeds: range) -> list[dict]:
    """評価の画像を受け取る(seed の順に並べて返す。上限を超えて撮れなかった seed は除く)。"""
    got = {}
    # 全部の seed を配り終えた後は、止めるまで最後の seed を繰り返し求める(同じ場面なので結果は同じ)
    st = FrameStream(seeds=itertools.chain(seeds, itertools.repeat(seeds[-1])),
                     on_frame=lambda f: got.__setitem__(f["seed"], f), **stream_kwargs)
    while len(got) + st.failed < len(seeds):
        time.sleep(0.2)
    st.close()
    return [got[s] for s in seeds if s in got]


def log(path: Path, rec: dict) -> None:
    rec = {"time": datetime.now().isoformat(timespec="seconds")} | rec
    print(json.dumps(rec), flush=True)
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--exe", type=Path, required=True)
    p.add_argument("--players", type=int, default=6)
    p.add_argument("--buffer", type=int, default=2000)
    p.add_argument("--min-fill", type=int, default=200, help="入れ物にこの枚数たまるまで学習を始めない")
    p.add_argument("--steps", type=int, default=12500, help="更新の回数(batch 16 × 12,500 = 20 万枚。exp00105 の 100 エポックと同じ)")
    p.add_argument("--max-steps", type=int, default=None, help="動作確認: この回数で止める(学習率の予定は --steps のまま)")
    p.add_argument("--batch", type=int, default=16, help="1 回の更新に使う画像の数(--grad-accum 回に分けて流す)")
    p.add_argument("--grad-accum", type=int, default=1, help="1 回の更新を何回に分けて勾配を足すか(VRAM を減らす)")
    p.add_argument("--vram-cap-gb", type=float, default=None,
                   help="この GB を超えたら共有メモリに落ちずにエラーで止める(他の学習と GPU を分け合うとき)")
    p.add_argument("--eval-every", type=int, default=1250)
    p.add_argument("--val-n", type=int, default=300)
    p.add_argument("--test-n", type=int, default=300)
    p.add_argument("--backbone", default="convnext_tiny.dinov3_lvd1689m")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--port", type=int, default=5600)
    p.add_argument("--workers", type=int, default=8, help="データの変換のスレッドの数")
    p.add_argument("--scene-version", type=int, default=1,
                   help="学習の場面の作り方の版(GreenhouseGenerator.SceneVersion)。val・test は版 1 のまま(条件の間で同じ画像)。"
                        "1 以外のときは、その版の val(seed は val と同じ)も測る")
    p.add_argument("--real-val-n", type=int, default=0,
                   help="0 より大きいと、評価のたびに実写の val(Laboro Tomato の train から選んだこの枚数。eval_real.py)も測り、"
                        "そのクラスを区別しない mask AP が一番良い時点の重みを best_real.pt にも保存する")
    p.add_argument("--teacher", choices=["none", "ppo"], default="none",
                   help="ppo: 段 2a。--teacher-round 回の更新ごとに、報酬用の実写での伸びを報酬に PPO の方策が場面の分布を選ぶ"
                        "(scene_teacher.py。--scene-version 3 以上と --real-val-n が要る)")
    p.add_argument("--scene-policies", type=Path, nargs="+", default=None,
                   help="段 2b: scene_policy.py が保存した方策(policy_A.pt など)。場面ごとにどれかを seed で等確率に選び、"
                        "その方策の分布から場面の設定を引く(--scene-version 3 以上が要る)")
    p.add_argument("--teacher-round", type=int, default=125, help="方策が場面の分布を選び直す間隔(更新の回数)")
    p.add_argument("--teacher-rollout", type=int, default=10, help="方策を 1 回更新するまでのラウンドの数")
    p.add_argument("--reward-n", type=int, default=150, help="報酬用の実写の枚数(Laboro の train のうち実写の val に入らない残りから)")
    args = p.parse_args()
    assert args.teacher == "none" or (args.scene_version >= 3 and args.real_val_n > 0)
    assert not args.scene_policies or (args.scene_version >= 3 and args.teacher == "none")

    torch.manual_seed(0)
    random.seed(0)
    torch.cuda.empty_cache()
    if args.vram_cap_gb:
        total_vram = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_cap_gb * 2 ** 30 / total_vram))
    assert args.batch % args.grad_accum == 0
    micro = args.batch // args.grad_accum  # 1 回に GPU へ流す画像の数
    run_dir = EXP_DIR / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    hist = run_dir / "history.jsonl"
    stream_kwargs = {"exe": args.exe, "players": args.players, "log_dir": run_dir / "players", "port": args.port}
    pool = ThreadPoolExecutor(args.workers)

    # 1. 評価の画像(学習とは別の seed の範囲)。
    t0 = time.time()
    val = collect(stream_kwargs, range(VAL_SEED0, VAL_SEED0 + args.val_n))
    test = collect(stream_kwargs, range(TEST_SEED0, TEST_SEED0 + args.test_n))
    gt_val, gt_test = coco_ground_truth(val), coco_ground_truth(test)
    extra_sets = {}  # 追加の評価: 名前 → (画像, 正解)。一番良い時点の選び方(版 1 の val)は変えない
    if args.scene_version != 1:
        v = collect(stream_kwargs | {"version": args.scene_version}, range(VAL_SEED0, VAL_SEED0 + args.val_n))
        extra_sets[f"val_v{args.scene_version}"] = (v, coco_ground_truth(v))
    real_val = None
    if args.real_val_n > 0:
        from eval_real import evaluate_real, load_real  # eval_real は train_seg を読み込むので、ここで読む
        real_val = load_real("val", args.real_val_n, 1280)
    teacher = reward_set = None
    if args.teacher == "ppo":
        from scene_teacher import SceneTeacher, ap_obs
        teacher = SceneTeacher(rollout=args.teacher_rollout)
        reward_set = load_real("reward", args.reward_n, 1280, val_n=args.real_val_n)
        extra_sets_info = {"reward": len(reward_set[0]), "reward_instances": len(reward_set[1].anns)}
    log(hist, {"event": "eval_sets", "val": len(val), "test": len(test), "seconds": round(time.time() - t0, 1),
               **(extra_sets_info if teacher else {}),
               "val_instances": len(gt_val.anns), "test_instances": len(gt_test.anns),
               **{f"{k}_instances": len(g.anns) for k, (_, g) in extra_sets.items()},
               **({"real_val": len(real_val[0]), "real_val_instances": len(real_val[1].anns)} if real_val else {})})

    # 2. モデル・損失・最適化。
    model = GTRSeg(len(CLASSES), args.backbone, encoder="hybrid", **MODEL_KWARGS).cuda().to(memory_format=torch.channels_last)
    criterion = GTRCriterion(groups=3).cuda()
    optimizer = torch.optim.AdamW(param_groups(model, args.lr, 0.03, 1e-4), fused=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: flat_cosine(s, args.steps))
    ema = build_ema(model)

    # 3. 学習のフレームを受け取り始める(seed は 0 からの連番。同じ場面を 2 回作らない)。
    buffer = FrameBuffer(args.buffer)
    if teacher:
        # 前のラウンドの設定で求めて、ラウンドが変わった後に届いたフレームは捨てる(学習はいまの分布のフレームだけにする)
        on_frame = lambda f: buffer.put(f) if teacher.seed_round.get(f["seed"]) == teacher.round else None  # noqa: E731
        stream = FrameStream(seeds=itertools.count(0), on_frame=on_frame, version=args.scene_version,
                             scene_fn=teacher.scene_fn, **stream_kwargs)
    elif args.scene_policies:
        from scene_teacher import PolicyMixScenes
        mix = PolicyMixScenes(args.scene_policies)
        stream = FrameStream(seeds=itertools.count(0), on_frame=buffer.put, version=args.scene_version,
                             scene_fn=mix.scene_fn, **stream_kwargs)
    else:
        stream = FrameStream(seeds=itertools.count(0), on_frame=buffer.put, version=args.scene_version, **stream_kwargs)
    while len(buffer) < args.min_fill:
        time.sleep(1)
    tf = train_transforms(SIZE)
    next_batch = lambda: pool.submit(lambda: list(pool.map(lambda f: to_sample(f, tf), buffer.sample(args.batch))))  # noqa: E731

    best, best_real, sums, n_rec, used = -1.0, -1.0, {}, 0, 0
    used_seeds: set[int] = set()  # 一度でも学習に使ったフレームの seed
    # RL の場面づくりと予算をそろえて比べるための、開始からの累計(学習の前に受けた分も含む)
    counts = lambda: {"samples_used": used, "distinct_frames_used": len(used_seeds),  # noqa: E731
                      "frames_received": stream.received, "frames_failed": stream.failed}
    t_start, t_rec, recv_rec = time.time(), time.time(), stream.received
    pending = next_batch()
    total = args.max_steps or args.steps
    prev_ap = 0.0  # 前のラウンドの初めの、報酬用の実写での AP(点)

    def teacher_step(step: int, done: bool = False) -> None:
        """ラウンドの境目: 報酬用の実写で測り、前のラウンドの報酬を渡し、次のラウンドの分布を選んで入れ物を入れ替える。"""
        nonlocal prev_ap
        t = time.time()
        # 学習中の重みで測る(EMA は 1 ラウンドの間の変化がとても小さく、行動の良し悪しが報酬に出にくい)
        ap = evaluate_real(model, *reward_set)["mask_agnostic"]
        first = teacher.round < 0
        reward = 0.0 if first else 100 * ap["AP"] - prev_ap
        obs = ap_obs(step / total, ap, reward)
        rec = {"event": "teacher", "step": step, "round": teacher.round, "reward": round(reward, 3),
               **{f"reward_set_{k}": ap[k] for k in ["AP", "AP50", "APs", "APm", "APl"]},
               "eval_seconds": round(time.time() - t, 1)}
        if not first:
            rec["ppo"] = teacher.give_reward(reward, obs, done)
        prev_ap = 100 * ap["AP"]
        if not done:
            rec["params"] = teacher.act(obs)
            buffer.clear()
            t = time.time()
            while len(buffer) < args.min_fill:
                time.sleep(0.5)
            rec["fill_seconds"] = round(time.time() - t, 1)
        log(hist, rec)

    for step in range(total):
        if teacher and step % args.teacher_round == 0:
            pending.result()  # 前のラウンドのフレームで作ったまとめは使わない
            teacher_step(step)
            pending = next_batch()
        model.train()
        samples, pending = pending.result(), next_batch()  # 次のまとめを、この更新の間に作っておく
        used += len(samples)
        used_seeds.update(s["seed"] for s in samples)
        optimizer.zero_grad(set_to_none=True)
        # batch 枚を micro 枚ずつ流し、損失を grad_accum で割って勾配を足す(batch 枚を一度に流した平均に相当)
        for i in range(0, len(samples), micro):
            chunk = samples[i:i + micro]
            images = torch.stack([s["image"] for s in chunk]).cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            targets = [{"masks": s["masks"].cuda(non_blocking=True), "labels": s["labels"].cuda(non_blocking=True)} for s in chunk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                outs = model(images, targets_from_masks(targets, (SIZE, SIZE)))
            loss, parts = criterion(outs, targets)
            (loss / args.grad_accum).backward()
            for k, v in {"loss": float(loss.detach()), **parts}.items():
                sums[k] = sums.get(k, 0.0) + v / args.grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        scheduler.step()
        ema.update_parameters(model)
        n_rec += 1

        if (step + 1) % 50 == 0 or step + 1 == total:
            now = time.time()
            received = stream.received
            log(hist, {"step": step + 1, **{k: v / n_rec for k, v in sums.items()}, "lr": scheduler.get_last_lr()[2],
                       "img_per_s": round(args.batch * n_rec / (now - t_rec), 2),
                       "frames_per_s": round((received - recv_rec) / (now - t_rec), 2),
                       "uses_per_frame": round(used / max(1, received), 2), "buffer": len(buffer), **counts(),
                       "vram_peak_gb": round(torch.cuda.max_memory_reserved() / 2 ** 30, 1),
                       "elapsed_s": round(now - t_start, 1)})
            sums, n_rec, t_rec, recv_rec = {}, 0, now, received

        if (step + 1) % args.eval_every == 0 or step + 1 == total:
            torch.cuda.empty_cache()
            m = ema.module
            rv, rt = evaluate(m, val, gt_val, 16, pool), evaluate(m, test, gt_test, 16, pool)
            extra = {k: evaluate(m, f, g, 16, pool) for k, (f, g) in extra_sets.items()}
            if real_val:
                extra["real_val"] = evaluate_real(m, *real_val)
            log(hist, {"event": "eval", "step": step + 1, **counts(), "elapsed_s": round(time.time() - t_start, 1), "val_mask_AP": rv["mask"]["AP"], "val_box_AP": rv["box"]["AP"],
                       "test_mask_AP": rt["mask"]["AP"], "test_box_AP": rt["box"]["AP"],
                       **{f"{k}_mask_AP": r["mask"]["AP"] for k, r in extra.items()},
                       **({"real_val_mask_agnostic_AP": extra["real_val"]["mask_agnostic"]["AP"]} if real_val else {}),
                       "val": rv, "test": rt, **extra})
            ckpt = {"model": m.state_dict(), "step": step + 1, "val_mask_AP": rv["mask"]["AP"], "args": vars(args) | {"exe": str(args.exe)}}
            if rv["mask"]["AP"] > best:
                best = rv["mask"]["AP"]
                torch.save(ckpt, run_dir / "best.pt")
            # 実写はクラスを区別しない mask AP で選ぶ(Laboro の熟度のクラスは赤い部分の割合で分けてあり、この exp のクラスと定義が違うため)
            if real_val and extra["real_val"]["mask_agnostic"]["AP"] > best_real:
                best_real = extra["real_val"]["mask_agnostic"]["AP"]
                torch.save(ckpt | {"real_val_mask_agnostic_AP": best_real}, run_dir / "best_real.pt")
            torch.cuda.empty_cache()

    if teacher:
        teacher_step(total, done=True)  # 最後のラウンドの報酬を記録する
        torch.save({"model": teacher.model.state_dict(), "params": teacher.params}, run_dir / "teacher.pt")
    stream.close()
    # 4. 一番良い時点(val の mask AP)の重みで test を測る。
    ckpt = torch.load(run_dir / "best.pt", map_location="cuda", weights_only=False)
    ema.module.load_state_dict(ckpt["model"])
    rt = evaluate(ema.module, test, gt_test, 16, pool)
    result = {"name": args.name, "best_step": ckpt["step"], "val_mask_AP": ckpt["val_mask_AP"], "test": rt,
              **counts(), "uses_per_frame": round(used / max(1, stream.received), 2),
              "train_seconds": round(time.time() - t_start, 1)}
    (EXP_DIR / "results").mkdir(exist_ok=True)
    (EXP_DIR / "results" / f"{args.name}.json").write_text(json.dumps(result, indent=1))
    log(hist, {"event": "final", **{k: v for k, v in result.items() if k != "test"}, "test_mask_AP": rt["mask"]["AP"],
               "test_box_AP": rt["box"]["AP"]})
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
