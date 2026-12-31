"""結果の図: 選び方ごとの、撮った枚数と覆えた割合(test、正解の深度・推定の深度)と、PPO の学習曲線(val)。
    .venv/bin/python unity/exp00011_nbv_reconstruction/plot_results.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).parent


def main() -> None:
    files = [HERE / "results" / f for f in ("recon_test_gt.json", "recon_test_pred_depth60k.json")]
    fig, axes = plt.subplots(1, len(files) + 1, figsize=(5 * (len(files) + 1), 4))
    for ax, f in zip(axes, files):
        r = json.loads(f.read_text())
        for name, m in r["methods"].items():
            ax.plot(range(1, len(m["coverage"]) + 1), m["coverage"], marker="o", ms=3, label=f"{name} ({m['coverage_final']:.3f})")
        ax.set(title=f"test, depth = {r['obs']}" + (f" ({r['depth_model'].split('_')[-1]})" if r.get("depth_model") else ""), xlabel="views", ylabel="coverage (GT)")
        ax.grid(alpha=0.3); ax.legend(fontsize=7)
    ax = axes[-1]
    for h in sorted((HERE / "runs").glob("ppo_*/history.jsonl")):
        ev = [json.loads(l) for l in h.read_text().splitlines() if '"eval"' in l]
        ev = [e for e in ev if e.get("event") == "eval"]
        ax.plot([e["iter"] for e in ev], [e["val"]["coverage_final"] for e in ev], label=h.parent.name)
    ax.set(title="PPO: val coverage at 6 views", xlabel="PPO iteration", ylabel="coverage")
    ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "coverage.png", dpi=110)


if __name__ == "__main__":
    main()
