# StreamClip v2

ゲーム配信の長時間録画から、ロード画面を基準に区間を自動分割し、盛り上がり採点・AI字幕・切り抜きMP4・Premiere Pro連携ファイルを出力するデスクトップアプリ（Windows 11 / Python 3.12）。

## 区間の定義
クリップ = **ロード画面Nが出た瞬間 → ロード画面N+1が消えた瞬間**。隣り合うクリップは間のロード画面を共有します。
一致が途切れても約2.5秒以内なら同じロード画面として扱います。時刻は解析間隔の半分程度の誤差があるため、一覧の ±1s ボタンで微調整できます。

## 構成（`streamclip` は必ず小文字のフォルダ名）
```
main.py                   起動（フォルダ名・ファイルの検査つき。--selfcheck で診断）
build_exe.py / .ps1       単体 exe をビルド（dist\StreamClip.exe）
release.py / .ps1         GitHub リリース補助
StreamClip.spec           PyInstaller（onefile）  /  StreamClip_cpu.spec（CPU 版）
requirements*.txt         依存パッケージ（-cuda: GPU 用 / -build: ビルド用）
docs\                     設計メモ・リリース手順
streamclip\               ← 小文字
  config.py  models.py  util.py  env_check.py  analysis.py  transcribe.py
  export.py  project.py  vad.py  selfcheck.py  ui.py  __init__.py
```
大文字小文字が違うと `No module named 'streamclip'` になります。直し方は `docs/リリース手順.md` を参照。

## 実行 / ビルド
```
pip install -r requirements.txt        # GPU で字幕生成するなら requirements-cuda.txt
python main.py

pip install -r requirements-build.txt
python build_exe.py                    # → dist\StreamClip.exe（単体 exe）
python release.py --dry-run            # GitHub リリースの準備
```
- `ffmpeg.exe / ffprobe.exe / ffplay.exe` は exe（または main.py）と同じフォルダ、`ffmpeg\`、`bin\` の順に探し、なければ PATH を探します。
- `loading_template.png` は exe と同じフォルダに置くか、画面の「画像を変更…」で指定します。
- GPU で字幕生成する exe は、CUDA ライブラリ（`nvidia` フォルダ）を exe の横に置きます（`build_exe.py` が zip を作ります）。
- 不具合の調査: `StreamClip.exe --selfcheck`（結果は `streamclip_selfcheck.txt`）。
- 詳しい手順・オプション・トラブルシュート: `docs/リリース手順.md`

## 字幕の編集
Step 3 の欄は `開始秒 - 終了秒 | テキスト`（クリップ先頭基準）の1行1字幕です。時刻なしで1行だけ書くと、クリップ全体に表示されます。

## Premiere Pro 連携
- **シーケンスXML（推奨）**: 「ファイル ＞ 読み込み」で選択クリップが並んだシーケンスになり、点数・字幕がマーカーに入ります。元動画のパスが変わるとオフラインになります。
- **SRT**: 全体版（元動画の時刻）とクリップ個別版。
- **マーカーCSV**: 参考用。Premiere標準では読み込めません。

## v2.0.2 の追加機能
- **書き出し画面の改善**: クリップ一覧（チェック・字幕あり/なし/両方をクリップごとに指定）、波形・Step 2 との選択連動（波形は Ctrl+クリックで選択切替）、書き出し前の確認、失敗クリップと原因の表示、ログ保存。字幕を焼き込んだ MP4 のファイル名には `_sub` が付きます。詳しくは `docs/書き出し画面とPremiere連携.md`。
- **Premiere 用 XML の改善**: Premiere 自身の書き出しに合わせた構造に作り直し、音声のチャンネル数・サンプルレートを実ファイルに合わせ、NTSC レートを判定します。字幕は `.srt`（シーケンス基準の時刻）とマーカーで反映し、書き出し後に構造チェックを行います。読み込み手順は画面内にも表示されます。**XML は「ファイル ＞ 読み込み」で開きます（ダブルクリックでは Premiere に読み込まれません）。**

- **GPU の自動選択（複数枚対応）**: GPU がなければ CPU、1 枚ならその 1 枚、同じ性能の GPU が複数なら自動ですべて使います。性能が違う場合は選択できます（複数同時も可）。字幕生成は GPU ごとに分担し、NVENC 書き出しも並行します。GTX 10 シリーズなど float16 非対応の GPU でも、対応する計算精度を自動で選んで GPU のまま動かし、使えない場合は理由を表示します。詳しくは `docs/GPUの使い方.md`。

## v2.0.1 の追加機能
- **発話検出(VAD)**: Step 1「発話(VAD)も採点」で、発話率を盛り上がり点数に加えます（音量だけでは区別できない、大音量のBGMと実況の声を分けられます）。Step 3「発話のないクリップは字幕生成をスキップ」で、無音・BGMのみの区間での誤認識を防げます。どちらも初期値はオフで、VAD が使えない環境では自動で無効になり、従来どおり動きます。
- 音声情報（チャンネル数・サンプルレート）の取得、単体 exe のビルド（`build_exe.py`）、GitHub リリース補助（`release.py`）。
- 設計メモ: `docs/設計メモ_v2.0.1.md`

## v2.0 系の機能
- **解析結果の保存/読み込み（.json）**: Step 1 のボタンから。区間・点数・ロード画面位置・字幕・選択状態を保存し、再解析なしで続きから作業できます。元動画が見つからない/ファイルが壊れている場合はエラーパネルに理由を表示します。
- **ロード画面の確認**: Step 2 の「ロード画面候補 ◀ ▶」で検出位置を前後つきで再生。各区間の「頭±3s▶ / 尾±3s▶」で区間の端を確認。波形はクリックでその位置の静止画、ダブルクリックで前後を再生します。
- **条件で選択**: 最小尺・最大尺・最低点数で選択（「選択内を絞込」は現在の選択からさらに絞り込み）。
- **字幕の時刻整理**: Step 3 で選択クリップの字幕を一括で±秒ずらす／クリップ範囲に収める。
- 字幕の編集欄は入力が止まってから反映し、書き出し・保存・終了の前に必ず最新内容を反映します。
- 中止時は ffmpeg を terminate→待機→kill で確実に終了し、書きかけの `.part`・一時WAV・作業フォルダを削除します。起動時に前回の取り残し（24時間以上前）も掃除します。
- 字幕焼き込みは Windows のフォントフォルダ(`fontsdir`)を指定し、Yu Gothic UI → Meiryo UI → Meiryo → MS Gothic の順で実在するフォントを使います。

## 既知の注意点
- 横長のストリームコピーは、開始位置が直前のキーフレームにずれます。正確さが要る場合は「正確なカット」をオンにしてください（再エンコード）。
- 字幕の焼き込みフォントは `Yu Gothic UI`（`export.py` の `SUB_FONT` で変更可）。
- 無地（真っ黒など）のテンプレートは黒い画面全般に反応しやすいです。
