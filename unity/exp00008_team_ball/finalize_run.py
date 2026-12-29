"""途中で止まった学習(WSL の停止・早めの打ち切り)を、残った best.pt から仕上げる。

train_selfplay.py の最後と同じことだけを行う: best の重みで val・test を評価して log.jsonl に final_test を書き、
policy_best.onnx を書き出す。

使い方:
    .venv/bin/python -u unity/exp00008_team_ball/finalize_run.py --run-name self_latest_progress_s1 --reason wsl_crash
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from train_selfplay import Config, export_discrete_multi_input, log, make_camera_model, make_model, run_evals

RUNS = Path(__file__).resolve().parent / "runs"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--reason", default="stopped", help="途中で止まった理由(log.jsonl に残す)")
    parser.add_argument("--eval-layouts", type=int, default=None,
                        help="最後の評価の配置の数(学習中の評価を減らした条件で、ほかの条件と同じ 100 にそろえるとき)")
    args = parser.parse_args()
    run_dir = RUNS / args.run_name
    cfg = Config(**json.loads((run_dir / "config.json").read_text()))
    if args.eval_layouts is not None:
        cfg.eval_layouts = args.eval_layouts
    log_path = run_dir / "log.jsonl"
    records = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    sizes = next(r for r in records if r["event"] == "envs_ready")
    last_step = max(r["global_step"] for r in records if "global_step" in r)
    log(log_path, {"event": "stopped", "reason": args.reason, "global_step": last_step})

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if cfg.obs == "camera":
        shapes = [tuple(s) for s in sizes["obs_shapes"]]
        export_shapes = [s if len(s) > 1 else s[0] for s in shapes]
        model = make_camera_model(shapes, cfg.hidden).to(device)
    else:
        export_shapes = sizes["obs_sizes"]
        model = make_model(sizes["obs_size"], cfg.hidden).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    start = time.time()
    final = run_evals(model, cfg, device)
    export_discrete_multi_input(copy.deepcopy(model).cpu(), export_shapes, str(run_dir / "policy_best.onnx"))
    log(log_path, {"event": "final_test", "checkpoint": "best", "eval_layouts": cfg.eval_layouts, **final, "minutes": round((time.time() - start) / 60, 1)})
    print(json.dumps(final, ensure_ascii=False))


if __name__ == "__main__":
    main()
