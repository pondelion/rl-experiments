# exp00001: Hello world

簡単な場面で学習し、Hugging Face に上げ、GitHub Pages で動かすまでの流れを一通り通す。

[![デモの画面(床の上の青い球と、橙の箱)](../../site/thumbs/unity_exp00001.jpg)](https://pondelion.github.io/rl-experiments/#unity/exp00001)

## 何を作るか

床の上の球(エージェント)が、毎回ランダムな位置に置かれる箱(目標)まで転がって行く場面。

| 項目 | 内容 |
|---|---|
| 観測 | 目標の位置、エージェントの位置と速度(計 8 次元) |
| 行動 | 水平 2 方向の力(連続値 2 次元) |
| 報酬 | 目標に触れたら +1 で終了、床から落ちたら終了(0) |
| 学習 | PyTorch で書いた独自の PPO(Unity との通信だけ ML-Agents の `mlagents_envs` を使う) |

ML-Agents の公式の入門と同じ程度の小さな課題で、数十万ステップで解けることが知られている。
ここでは学習の方式ではなく、**作る → 学習する → 書き出す → ブラウザで動かす**の流れが一通り動くことを確かめるのが目的。

## 進める順番

| 順 | 何をするか | 何がわかれば次に進むか |
|---|---|---|
| 1 | Unity のプロジェクトを作り、ML-Agents と Inference Engine のパッケージを入れる | エディタでプロジェクトが開き、パッケージがエラーなく読み込まれる |
| 2 | 場面と Agent の C# を書き、エディタのスクリプトで場面を生成する | エディタの Play で、手の入力(Heuristic)で球が動き、報酬と終了が正しく出る |
| 3 | Linux 向けの実行ファイルをバッチモードでビルドし、WSL の Python から `mlagents_envs` でつなぐ | ランダムな行動で数エピソード回り、観測・報酬の値が 2 と一致する |
| 4 | 独自の PPO で学習し、方策を ONNX に書き出す(実行ファイルを画面なしで並列に動かす) | 報酬の平均が 1 近くに達し、ONNX の入出力が Agent の読む形になっている |
| 5 | 学習した ONNX を Agent に入れ、Web 向けにビルドする(Decompression Fallback あり、推論は CPU) | 手元の HTTP サーバーで開き、球が自分で目標に行く |
| 6 | ビルドと ONNX を HF に上げ、GitHub Pages のページから読む | 公開したページで動く |

## 確かめること・注意点

- **ブラウザでの推論**: Inference Engine は CPU で動かすと WebAssembly になる。この課題の方策は小さな MLP で、ブラウザで目に見える遅れなく動いた。1 ステップの推論時間は未測定。
- **圧縮**: GitHub Pages・HF では `Content-Encoding` のヘッダを付けられないので、Decompression Fallback(ブラウザの JS で gzip を展開)を使う。ビルドは計 16.4 MB(WebAssembly 11.9 MB)。読み込みにかかる時間は未測定。
- **Web 向けのビルドで必要だった設定**(Unity 6000.7.1f1、ML-Agents 4.2.0、Inference Engine 2.6.1):
  - Inference Engine の依存の `com.unity.dt.app-ui` を 2.3.5 にする。既定で入る 2.3.3 の Web 用のネイティブのライブラリは、Unity 6000.7 の Emscripten(4.0.20)にない関数(`_emval_take_value` など)を要求し、リンクで失敗する
  - Emscripten のリンクの引数に `-lembind` を足す(同じライブラリが embind を使うため)
  - Windows のスマート アプリ コントロールが有効だと、Unity の Web 向けのビルド用の DLL が止められてビルドできない
- **学習した ONNX の形式**: ML-Agents の Agent は、入力 `obs_0`、出力 `version_number`(3)・`memory_size`(0)・`continuous_actions`・`continuous_action_output_shape`・`deterministic_continuous_actions` の ONNX なら、どの学習器で作ったものでも読む。独自の PPO の方策をこの形で包んで書き出す。

## 結果

学習した方策で動く場面は、[デモのページ](https://pondelion.github.io/rl-experiments/#unity/exp00001)でブラウザから動かせる
(Web 向けのビルドと ONNX は Hugging Face の [tkyk1234/rl-experiments-models](https://huggingface.co/tkyk1234/rl-experiments-models/tree/main/unity/exp00001) に置く)。

### 学習(独自の PPO、50 万回の行動、8 環境で並列)

test(学習・val と別の乱数の種で目標を置く環境)で、平均の行動(ばらつきなし)を使って測った。

| 重み | test の成功率 | 目標までの行動の回数(平均) | test のエピソード数 |
|---|---|---|---|
| best(val で選択) | 1.00 | 10.3 | 200 |

![学習中の報酬と、val・test の成功率・目標までの行動の回数の推移](figures/training_curves.png)

左から、学習中のエピソードの報酬の平均(更新 5 回分でならした値)、val・test の成功率、目標までの行動の回数(val・test 各 32 エピソード)。

- 最初の評価(2 万回の行動、学習開始から約 30 秒)の時点で、val・test とも成功率 1.00 に達し、最後まで 1.00 のままだった。課題としては簡単すぎるが、流れを通す目的には足りる。
- 学習にかかった時間は 11.1 分(CPU のみ。Unity の起動 10 秒を含む)。行動の収集は約 1000 回/秒。

<details>
<summary>学習中の評価の推移(val・test 各 32 エピソード)</summary>

| 更新の回数 | 行動の回数 | val の成功率 | val の長さ | test の成功率 | test の長さ |
|---|---|---|---|---|---|
| 10 | 20,480 | 1.00 | 9.0 | 1.00 | 9.8 |
| 70 | 143,360 | 1.00 | 10.3 | 1.00 | 10.9 |
| 130 | 266,240 | 1.00 | 9.8 | 1.00 | 10.2 |
| 190 | 389,120 | 1.00 | 9.4 | 1.00 | 9.6 |
| 244 | 499,712 | 1.00 | 11.2 | 1.00 | 9.8 |

best は「val の成功率が高い方、同じなら長さが短い方」で選んだので、最初の評価(更新 10 回目)の重みになった。

</details>
