# unity: Unity の 3D 環境での強化学習

Unity で作った 3D の場面を環境として強化学習のエージェントを学習し、学習した方策をブラウザ(GitHub Pages)の Unity の中で動かす。

最終的な目標は 2 つ。

1. ゲームのような任意の 3D の場面を、強化学習の環境として作れるようにする(観測・行動・報酬・リセットを Unity の中で定義し、Python から学習する)
2. 学習した方策を ONNX にして、Web 向けにビルドした Unity の中で推論し、GitHub Pages で誰でも動かせるようにする

## 構成

- **Unity のプロジェクトは 1 つ**にまとめ、実験ごとに場面とスクリプトを分ける(Unity のプロジェクトは作るたびにキャッシュが数 GB になるため)。
- **プロジェクトの本体は Windows 側**に置く(Windows の Unity は、大文字と小文字を区別する WSL のファイルシステムにプロジェクトを置けない)。`UnityProject/` は、git で管理するファイル(`Assets/`・`Packages/`・`ProjectSettings/`)を `sync_unity_project.sh` で本体から写したもの。
- **ML-Agents**: Unity 側は 4.2.0。Python 側は公式の同じ版のコードに、Python 3.12・numpy 2・protobuf 7 などの新しい版で動かすための修正(`patches/`)を当てて使う。
- **場面はコードで作る**(エディタのスクリプトで床・壁・エージェントなどを生成して保存する)。手作業の GUI の操作に頼らず、差分を追えるようにする。
- **学習は Python の側**で行う。Unity の環境は Linux 向けの実行ファイルに書き出し、画面なしで並列に動かす。
- **公開**: Web 向けのビルドと ONNX は Hugging Face のモデルのリポジトリに置き、GitHub Pages のページから直接読む。

```text
unity/
├── README.md
├── sync_unity_project.sh         # Windows 側の本体から UnityProject/ に写す
├── patches/                      # Python 側の ML-Agents への修正
├── UnityProject/                 # 全実験で共通の Unity のプロジェクト(写し)
│   └── Assets/Experiments/
│       └── exp00001_hello_world/ # 実験ごとの場面・C# のスクリプト
└── exp00001_hello_world/         # 実験ごとの Python(学習・評価)、設定、結果の README
```

## 実験の一覧

| exp | 場面・課題 | 学習の方式 | 目的 | 状態 |
|---|---|---|---|---|
| [exp00001](exp00001_hello_world/README.md) | 床の上の球が、ランダムな位置の箱まで転がって行く | 独自の PPO(PyTorch) | 作る → 学習する → HF に上げる → GitHub Pages で動かす、の流れを一通り通す | 完了 |

## 結果のまとめ

(まだない)
