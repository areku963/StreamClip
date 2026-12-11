#!/usr/bin/env python
"""StreamClip を単体実行ファイル（onefile）にビルドする。1コマンドで事前確認 → ビルド → 自己診断 → 結果表示。

  python build_exe.py                      # dist/StreamClip.exe（GPU 対応版。CUDA ライブラリは同梱せず別 zip を作る）
  python build_exe.py --variant cpu        # dist/StreamClip_cpu.exe（CUDA 関連を一切含めない）
  python build_exe.py --bundle-cuda        # CUDA ライブラリを exe に同梱（巨大・起動が遅い。非推奨）
  python build_exe.py --bundle-ffmpeg C:\\tools\\ffmpeg\\bin   # ffmpeg.exe 等を同梱
  python build_exe.py --console            # デバッグ用（コンソール付き）
"""
import argparse
import hashlib
import importlib.util
import os
import re
import subprocess
import sys
import time
import zipfile

ROOT = os.path.dirname(os.path.abspath(__file__))
IS_WIN = sys.platform == "win32"
EXE_SUFFIX = ".exe" if IS_WIN else ""
REQUIRED_FILES = ("__init__.py", "config.py", "models.py", "util.py", "env_check.py", "analysis.py",
                  "transcribe.py", "export.py", "project.py", "vad.py", "selfcheck.py", "ui.py")
REQUIRED_LIBS = (("customtkinter", "customtkinter"), ("tkinterdnd2", "tkinterdnd2"), ("cv2", "opencv-python"),
                 ("numpy", "numpy"), ("PIL", "Pillow"), ("requests", "requests"),
                 ("faster_whisper", "faster-whisper"), ("ctranslate2", "ctranslate2"),
                 ("onnxruntime", "onnxruntime"))


def read_version() -> str:
    with open(os.path.join(ROOT, "streamclip", "config.py"), encoding="utf-8") as f:
        m = re.search(r'^CURRENT_VERSION\s*=\s*"([^"]+)"', f.read(), re.M)
    if not m:
        raise SystemExit("streamclip/config.py から CURRENT_VERSION を読み取れませんでした。")
    return m.group(1)


def has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def preflight(args):
    """戻り値: (エラーのリスト, 警告のリスト)"""
    errors, warns = [], []
    entries = os.listdir(ROOT)
    if "streamclip" not in entries:
        near = [e for e in entries if e.lower() == "streamclip" and os.path.isdir(os.path.join(ROOT, e))]
        if near:
            errors.append(f"パッケージフォルダの名前が '{near[0]}' です。小文字の 'streamclip' に変更してください。\n"
                          "    PowerShell: Rename-Item " + near[0] + " streamclip_tmp; Rename-Item streamclip_tmp streamclip")
        else:
            errors.append("パッケージフォルダ 'streamclip' が見つかりません。main.py 以外の .py は streamclip フォルダに入れます。")
    else:
        files = set(os.listdir(os.path.join(ROOT, "streamclip")))
        missing = [f for f in REQUIRED_FILES if f not in files]
        if missing:
            errors.append("streamclip フォルダに不足があります（名前は小文字）: " + ", ".join(missing))
    if not os.path.isfile(os.path.join(ROOT, "main.py")):
        errors.append("main.py がありません。")
    if not has_module("PyInstaller"):
        errors.append("PyInstaller が入っていません: pip install -r requirements-build.txt")
    for mod, pip_name in REQUIRED_LIBS:
        if not has_module(mod):
            errors.append(f"ライブラリ '{pip_name}' が入っていません: pip install -r requirements.txt")
    if sys.version_info < (3, 10):
        errors.append(f"Python {sys.version.split()[0]} は古すぎます（3.12 を推奨）。")
    elif sys.version_info[:2] != (3, 12):
        warns.append(f"Python {sys.version.split()[0]} でビルドします（動作確認は 3.12）。")
    if not IS_WIN:
        warns.append("Windows 以外では Windows 用の .exe は作れません（このOS用の実行ファイルができます）。")
    if args.bundle_cuda and args.variant == "gpu":
        for pkg in ("nvidia.cublas", "nvidia.cudnn"):
            if not has_module(pkg):
                errors.append(f"--bundle-cuda には {pkg} が必要です: pip install -r requirements-cuda.txt")
    if args.bundle_ffmpeg:
        for exe in ("ffmpeg", "ffprobe", "ffplay"):
            if not os.path.isfile(os.path.join(args.bundle_ffmpeg, exe + EXE_SUFFIX)):
                warns.append(f"{os.path.join(args.bundle_ffmpeg, exe + EXE_SUFFIX)} がありません（同梱しません）。")
    return errors, warns


def make_version_file(version: str, name: str) -> str:
    nums = [int(x) for x in re.findall(r"\d+", version)][:4]
    nums += [0] * (4 - len(nums))
    tup, text = tuple(nums), ".".join(str(n) for n in nums)
    content = f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={tup}, prodvers={tup}, mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('041104B0', [
      StringStruct('FileDescription', 'StreamClip'),
      StringStruct('FileVersion', '{text}'),
      StringStruct('InternalName', '{name}'),
      StringStruct('OriginalFilename', '{name}.exe'),
      StringStruct('ProductName', 'StreamClip'),
      StringStruct('ProductVersion', '{text}')])]),
    VarFileInfo([VarStruct('Translation', [1041, 1200])])
  ]
)
"""
    os.makedirs(os.path.join(ROOT, "build"), exist_ok=True)
    path = os.path.join(ROOT, "build", "version_info.txt")
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    try:  # PyInstaller が読める形式か確認（Windows）。失敗してもビルドは続ける＝版情報なしになる
        try:
            from PyInstaller.utils.win32.versioninfo import load_version_info_from_text_file
            load_version_info_from_text_file(path)
        except ImportError:  # Windows 以外では読み込めないため、構文だけ確認する
            stub = lambda *a, **k: (a, k)  # noqa: E731
            names = {n: stub for n in ("VSVersionInfo", "FixedFileInfo", "StringFileInfo", "StringTable",
                                       "StringStruct", "VarFileInfo", "VarStruct")}
            eval(content, {"__builtins__": {}}, names)
    except Exception as e:
        print(f"  警告: バージョン情報ファイルを検証できませんでした（{type(e).__name__}）。版情報なしでビルドします。")
        return ""
    return path


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n: int) -> str:
    return f"{n / 1024 / 1024:,.1f} MB"


def make_cuda_zip(dist_dir: str) -> str:
    """cuBLAS/cuDNN の DLL を nvidia/<pkg>/bin/... の構成で zip にする（exe の横に展開して使う）。"""
    if not IS_WIN:
        return ""
    roots = []
    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError):
            spec = None
        if spec and spec.submodule_search_locations:
            roots.append(list(spec.submodule_search_locations)[0])
    if not roots:
        return ""
    nvidia_root = os.path.dirname(roots[0])
    out = os.path.join(dist_dir, "StreamClip_cuda_libs.zip")
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for r in roots:
            for cur, _dirs, files in os.walk(r):
                for fn in files:
                    if fn.lower().endswith(".dll"):
                        full = os.path.join(cur, fn)
                        z.write(full, os.path.join("nvidia", os.path.relpath(full, nvidia_root)))
                        count += 1
    if count == 0:
        os.remove(out)
        return ""
    return out


def run_selfcheck(exe: str, dist_dir: str) -> int:
    print("\n[4/4] 自己診断を実行中（exe の初回起動は展開に時間がかかります）...")
    report = os.path.join(dist_dir, "streamclip_selfcheck.txt")
    if os.path.exists(report):
        os.remove(report)
    try:
        r = subprocess.run([exe, "--selfcheck"], cwd=dist_dir, timeout=900, capture_output=True)
    except subprocess.TimeoutExpired:
        print("  NG: 自己診断がタイムアウトしました（900秒）。")
        return 2
    if os.path.isfile(report):
        with open(report, encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        for line in lines:
            if line.startswith(("[NG", "[警告", "結果")):
                print("  " + line)
        print(f"  詳細: {report}")
    else:
        print("  診断レポートが作られませんでした（exe が起動できていない可能性）。--console で作り直して確認してください。")
        return 2
    return 0 if r.returncode == 0 else 2


def main() -> int:
    ap = argparse.ArgumentParser(description="StreamClip を単体 exe にビルドする")
    ap.add_argument("--variant", choices=("gpu", "cpu"), default="gpu", help="gpu=StreamClip.exe / cpu=StreamClip_cpu.exe")
    ap.add_argument("--bundle-cuda", action="store_true", help="CUDA ライブラリを exe に同梱（巨大。非推奨）")
    ap.add_argument("--bundle-ffmpeg", metavar="DIR", default="", help="ffmpeg.exe 等のあるフォルダを exe に同梱")
    ap.add_argument("--bundle-template", action="store_true", help="loading_template.png を exe に同梱")
    ap.add_argument("--console", action="store_true", help="コンソール付きで作る（デバッグ用）")
    ap.add_argument("--no-clean", action="store_true", help="PyInstaller のキャッシュを使う（再ビルドが速い）")
    ap.add_argument("--skip-selfcheck", action="store_true", help="ビルド後の自己診断を省略")
    args = ap.parse_args()
    t0 = time.time()
    version = read_version()
    name = "StreamClip" if args.variant == "gpu" else "StreamClip_cpu"
    dist_dir, work_dir = os.path.join(ROOT, "dist"), os.path.join(ROOT, "build")
    exe_path = os.path.join(dist_dir, name + EXE_SUFFIX)

    print(f"=== StreamClip {version} ビルド（{args.variant} / onefile）===")
    print("[1/4] 事前確認...")
    errors, warns = preflight(args)
    for w in warns:
        print("  警告:", w)
    if errors:
        for e in errors:
            print("  エラー:", e)
        print("\n修正してから、もう一度実行してください。")
        return 1
    print("  OK")

    print("[2/4] ビルド設定を準備...")
    version_file = make_version_file(version, name)
    env = dict(os.environ)
    env.update({"STREAMCLIP_VARIANT": args.variant,
                "STREAMCLIP_BUNDLE_CUDA": "1" if args.bundle_cuda else "0",
                "STREAMCLIP_BUNDLE_FFMPEG": args.bundle_ffmpeg,
                "STREAMCLIP_BUNDLE_TEMPLATE": "1" if args.bundle_template else "0",
                "STREAMCLIP_CONSOLE": "1" if args.console else "0",
                "STREAMCLIP_VERSION_FILE": version_file})
    spec = os.path.join(ROOT, "StreamClip.spec")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--distpath", dist_dir, "--workpath", work_dir]
    if not args.no_clean:
        cmd.append("--clean")
    cmd.append(spec)
    print("[3/4] PyInstaller を実行中（数分かかります）...")
    print("  $ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT, env=env)
    if r.returncode != 0 or not os.path.isfile(exe_path):
        print(f"\nビルドに失敗しました（終了コード {r.returncode}）。上のログを確認してください。")
        return 1

    cuda_zip = ""
    if args.variant == "gpu" and not args.bundle_cuda:
        cuda_zip = make_cuda_zip(dist_dir)

    rc = 0 if args.skip_selfcheck else run_selfcheck(exe_path, dist_dir)

    size = os.path.getsize(exe_path)
    print("\n=== 完了 ===")
    print(f"  実行ファイル: {exe_path}")
    print(f"  サイズ      : {human(size)}")
    print(f"  SHA-256     : {sha256_of(exe_path)}")
    if cuda_zip:
        print(f"  CUDA ライブラリ: {cuda_zip}（{human(os.path.getsize(cuda_zip))}）← GPU で字幕生成する人は exe の横に展開")
    elif args.variant == "gpu" and not args.bundle_cuda:
        print("  CUDA ライブラリ zip: 作成なし（pip install -r requirements-cuda.txt を実行した Windows 環境でのみ作成）")
    if size > 1.8 * 1024 ** 3:
        print("  注意: 2GB 近いため GitHub リリース（1ファイル 2GB 上限）に載せにくくなります。--bundle-cuda を外してください。")
    print(f"  所要時間    : {time.time() - t0:.0f} 秒")
    if rc:
        print("  自己診断で問題が見つかりました。上の [NG] を確認してください。")
    print("  次の手順   : python release.py --dry-run   （GitHub リリースの準備。docs/リリース手順.md 参照）")
    return rc


if __name__ == "__main__":
    sys.exit(main())
