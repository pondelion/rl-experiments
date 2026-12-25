# rl-experiments

強化学習の実験。環境の種類ごとにフォルダを分け、学習した方策はブラウザで動かせるデモとして GitHub Pages に載せる。

デモ: https://pondelion.github.io/rl-experiments/

## 環境の種類

題材の性質に合わせて、環境を作る道具を使い分ける。

| フォルダ | 環境 | 向いている題材 |
| --- | --- | --- |
| [unity/](unity/README.md) | Unity で作った 3D の場面 | ゲームのような場面、カメラ画像を入力にする課題、見た目を毎回変える課題、複数エージェント、人の操作の記録から学ぶ課題 |
| [mujoco/](mujoco/README.md)(予定) | MuJoCo の物理シミュレーション | 歩行やロボットアームなど、物理の正確さが要る連続制御 |

学習は手元の PC で行い、学習済みの方策(ONNX など)とブラウザ用のビルドは Hugging Face の [tkyk1234/rl-experiments-models](https://huggingface.co/tkyk1234/rl-experiments-models) に置く。
