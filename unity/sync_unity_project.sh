#!/usr/bin/env bash
# Windows 側に置いた Unity のプロジェクトから、git で管理するファイルだけをこのリポジトリに写す。
#
# Windows の Unity は、大文字と小文字を区別するファイルシステム(WSL の中)にプロジェクトを置けない。
# そのためプロジェクトの本体は Windows 側に置き、コミットの前にこのスクリプトで写す。
# 写すのは Assets/・Packages/・ProjectSettings/ だけ(Library/ などの作り直せるものは写さない)。
#
# 使い方:
#   unity/sync_unity_project.sh <Windows 側のプロジェクトのフォルダ(WSL のパス)> [写す先の unity/ の下のフォルダ名(既定 UnityProject)]
#   例: unity/sync_unity_project.sh /mnt/c/Users/<ユーザー名>/unity_projects/rl-experiments
#   例: unity/sync_unity_project.sh /mnt/c/Users/<ユーザー名>/unity_projects/rl-experiments-urp UnityProjectURP
set -euo pipefail

src="${1:?Windows 側の Unity のプロジェクトのフォルダを指定してください}"
dst="$(cd "$(dirname "$0")" && pwd)/${2:-UnityProject}"

mkdir -p "$dst"
for d in Assets Packages ProjectSettings; do
  # --delete: Windows 側で消したファイルはリポジトリからも消す(除いたものも、リポジトリ側から消す)
  # ML-Agents/Timers: エディタで Play したときに ML-Agents が書き出す処理時間の記録(起動したコマンドの PC のパスを含む)
  # Downloaded: 外から取ってきた素材(地面の写真テクスチャなど)。容量が大きいので写さず、取得スクリプトで取り直す
  rsync -a --delete --delete-excluded --exclude 'ML-Agents/Timers/' --exclude 'ML-Agents/Timers.meta' \
    --exclude 'Downloaded/' --exclude 'Downloaded.meta' \
    "$src/$d/" "$dst/$d/"
done
echo "copied: $src -> $dst"
