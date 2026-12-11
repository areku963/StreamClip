# -*- mode: python ; coding: utf-8 -*-
# 単体実行ファイル（onefile）。出力: dist/StreamClip.exe （variant=cpu のときは dist/StreamClip_cpu.exe）
#
# 通常は build_exe.py（または build_exe.ps1）から実行する。直接実行する場合:
#   pyinstaller --noconfirm --clean StreamClip.spec
# 挙動は環境変数で切り替える（build_exe.py が設定する）:
#   STREAMCLIP_VARIANT        gpu(既定) / cpu        … cpu は名前が StreamClip_cpu.exe になり CUDA 関連を一切含めない
#   STREAMCLIP_BUNDLE_CUDA=1  CUDA ライブラリ(cuBLAS/cuDNN)を exe に同梱（巨大・起動が遅い。通常は非推奨）
#   STREAMCLIP_BUNDLE_FFMPEG  ffmpeg.exe / ffprobe.exe / ffplay.exe があるフォルダ（exe に同梱する場合）
#   STREAMCLIP_BUNDLE_TEMPLATE=1  loading_template.png を同梱（exe の横に同名ファイルがあればそちらを優先）
#   STREAMCLIP_CONSOLE=1      コンソール付きで作る（デバッグ用）
#   STREAMCLIP_VERSION_FILE   Windows のファイルバージョン情報ファイル
import os
import sys

from PyInstaller.utils.hooks import collect_all, collect_dynamic_libs

ROOT = os.path.abspath(SPECPATH)  # noqa: F821  (PyInstaller が与える)
VARIANT = os.environ.get("STREAMCLIP_VARIANT", "gpu").lower()
BUNDLE_CUDA = os.environ.get("STREAMCLIP_BUNDLE_CUDA") == "1" and VARIANT == "gpu"
FFMPEG_DIR = os.environ.get("STREAMCLIP_BUNDLE_FFMPEG", "")
BUNDLE_TEMPLATE = os.environ.get("STREAMCLIP_BUNDLE_TEMPLATE") == "1"
CONSOLE = os.environ.get("STREAMCLIP_CONSOLE") == "1"
VERSION_FILE = os.environ.get("STREAMCLIP_VERSION_FILE") or None
NAME = "StreamClip" if VARIANT == "gpu" else "StreamClip_cpu"

if not os.path.isfile(os.path.join(ROOT, "streamclip", "__init__.py")):
    raise SystemExit("パッケージフォルダ 'streamclip'（小文字）が見つかりません: " + ROOT)

datas, binaries, hiddenimports = [], [], []


def _collect(pkg):
    try:
        d, b, h = collect_all(pkg)
    except Exception as e:  # 未導入のライブラリはここでは止めない（build_exe.py の事前確認で検出する）
        print(f"[StreamClip.spec] 警告: {pkg} を収集できませんでした: {e}")
        return
    datas.extend(d)
    binaries.extend(b)
    hiddenimports.extend(h)


# 同梱データ（テーマ、tkdnd、Silero VAD の onnx、トークナイザ等）や DLL を持つライブラリ
for _pkg in ("customtkinter", "tkinterdnd2", "faster_whisper", "ctranslate2", "onnxruntime", "tokenizers", "av"):
    _collect(_pkg)

if BUNDLE_CUDA:
    for _pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            binaries += collect_dynamic_libs(_pkg)  # nvidia/<pkg>/bin/*.dll の相対パスを保って入る
        except Exception as e:
            print(f"[StreamClip.spec] 警告: {_pkg} の DLL を収集できませんでした: {e}")

if BUNDLE_TEMPLATE and os.path.isfile(os.path.join(ROOT, "loading_template.png")):
    datas.append((os.path.join(ROOT, "loading_template.png"), "."))

if FFMPEG_DIR:
    _sfx = ".exe" if sys.platform == "win32" else ""
    for _exe in ("ffmpeg" + _sfx, "ffprobe" + _sfx, "ffplay" + _sfx):
        _p = os.path.join(FFMPEG_DIR, _exe)
        if os.path.isfile(_p):
            binaries.append((_p, "."))  # 実行時は _MEIPASS に展開され、util.find_tool が探す
        else:
            print(f"[StreamClip.spec] 警告: {_p} がありません（同梱しません）")

_icon = os.path.join(ROOT, "streamclip.ico")

a = Analysis(  # noqa: F821
    [os.path.join(ROOT, "main.py")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports + ["streamclip.selfcheck"],
    excludes=["torch", "tensorflow", "matplotlib", "scipy", "pandas", "IPython", "pytest"],
)
pyz = PYZ(a.pure)  # noqa: F821

exe = EXE(  # noqa: F821  onefile: COLLECT は使わず、バイナリとデータを EXE に直接入れる
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name=NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,  # UPX はウイルス対策ソフトの誤検知が増えるため使わない
    console=CONSOLE,
    icon=_icon if os.path.isfile(_icon) else None,
    version=VERSION_FILE,
)
