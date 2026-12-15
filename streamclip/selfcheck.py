"""環境・同梱物の自己診断。`python main.py --selfcheck` / `StreamClip.exe --selfcheck`。

結果は標準出力と、exe の横の `streamclip_selfcheck.txt` に書く（ウィンドウ版 exe はコンソールが無いため）。
戻り値: 0 = 重大な問題なし / 1 = NG あり。ffmpeg 未導入・CUDA なしは警告・情報として扱う。
"""
import importlib
import os
import platform
import sys
import tempfile
import time

from . import config as C
from .util import find_tool, refresh_tools


def _report_path() -> str:
    for d in (C.get_app_dir(), tempfile.gettempdir()):
        try:
            probe = os.path.join(d, ".sc_probe")
            with open(probe, "w"):
                pass
            os.remove(probe)
            return os.path.join(d, "streamclip_selfcheck.txt")
        except OSError:
            continue
    return ""


def run() -> int:
    lines, state = [], {"ng": 0}

    def add(tag, name, detail=""):
        lines.append(f"[{tag}] {name}" + (f": {detail}" if detail else ""))

    def check(name, fn, warn_only=False):
        try:
            add("OK ", name, str(fn() or ""))
        except Exception as e:  # 診断は1項目の失敗で止めない
            if warn_only:
                add("警告", name, f"{type(e).__name__}: {e}")
            else:
                state["ng"] += 1
                add("NG ", name, f"{type(e).__name__}: {e}")

    frozen = bool(getattr(sys, "frozen", False))
    add("情報", "StreamClip", C.CURRENT_VERSION)
    add("情報", "Python / OS", f"{platform.python_version()} / {platform.platform()}")
    add("情報", "実行形態", "exe (PyInstaller)" if frozen else "ソース実行")
    add("情報", "アプリのフォルダ", C.get_app_dir())
    if frozen:
        add("情報", "展開先(_MEIPASS)", str(getattr(sys, "_MEIPASS", "")))

    # --- 自作モジュール（exe に入っているか） ---
    for mod in ("config", "models", "util", "env_check", "analysis", "transcribe", "export", "project", "vad"):
        check(f"モジュール streamclip.{mod}", lambda m=mod: importlib.import_module(f"streamclip.{m}") and "")

    # --- GUI 関連 ---
    for mod in ("tkinter", "customtkinter", "tkinterdnd2", "PIL.ImageTk"):
        check(f"GUI {mod}", lambda m=mod: importlib.import_module(m) and "")
    check("GUI streamclip.ui", lambda: importlib.import_module("streamclip.ui") and "")

    # --- 解析ライブラリ ---
    check("numpy", lambda: importlib.import_module("numpy").__version__)
    check("OpenCV", lambda: importlib.import_module("cv2").__version__)
    check("requests", lambda: importlib.import_module("requests").__version__)

    # --- 外部ツール ---
    refresh_tools()
    for tool in ("ffmpeg", "ffprobe", "ffplay"):
        path = find_tool(tool)
        add("OK " if path else "警告", f"外部ツール {tool}", path or "見つかりません（exe の横に置くか PATH に追加）")
    tpl = C.resource_path("loading_template.png")
    add("OK " if os.path.isfile(tpl) else "警告", "loading_template.png",
        tpl if os.path.isfile(tpl) else "見つかりません（exe の横に置くか、アプリ内で指定）")

    # --- AI / VAD / CUDA ---
    C.setup_dll_paths()

    def _whisper():
        import faster_whisper
        return faster_whisper.__version__
    check("faster-whisper", _whisper)

    def _ort():
        import onnxruntime
        return onnxruntime.__version__
    check("onnxruntime", _ort)

    def _vad():
        import numpy as np
        from . import vad
        t0 = time.perf_counter()
        segs = vad.speech_segments(np.zeros(16000 * 2, dtype=np.float32))  # 無音2秒→発話なし
        return f"Silero VAD 動作OK（無音の判定={len(segs)}件, {time.perf_counter() - t0:.2f}秒）"
    check("VAD (Silero)", _vad)

    def _cuda():
        import ctranslate2
        n = ctranslate2.get_cuda_device_count()
        return f"ctranslate2 {ctranslate2.__version__} / CUDA デバイス {n} 台" + ("" if n else "（CPU で動作）")
    check("ctranslate2 / CUDA", _cuda, warn_only=True)

    # --- GPU 一覧と、各 GPU が対応する Whisper の計算精度（float16 非対応の古い GPU は int8 等で動かす） ---
    try:
        from . import gpu
        gpus = gpu.detect_gpus()
        if not gpus:
            add("情報", "NVIDIA GPU", "見つかりません（CPU で動作します）")
        for g in gpus:
            try:
                import ctranslate2
                types_ = ", ".join(sorted(ctranslate2.get_supported_compute_types("cuda", g.index)))
                detail = f"対応する計算精度: {types_}" + ("" if "float16" in types_ else "（float16 は非対応: 自動で別の精度を使います）")
            except Exception as e:
                detail = f"計算精度を照会できません（{type(e).__name__}）"
            add("情報", g.label, detail)
        if gpus:
            add("情報", "GPU の自動選択", gpu.describe(gpus, gpu.choose_gpus(gpus), False))
    except Exception as e:
        add("警告", "GPU 一覧", f"{type(e).__name__}: {e}")

    dirs = []
    for root in (os.path.join(C.get_app_dir(), "nvidia"), os.path.join(getattr(sys, "_MEIPASS", ""), "nvidia")):
        if root and os.path.isdir(root):
            for cur, _d, files in os.walk(root):
                if any(f.lower().endswith(".dll") for f in files):
                    dirs.append(cur)
    add("情報", "CUDA ライブラリ(nvidia\\*)", f"{len(dirs)} 箇所" if dirs else "なし（GPU 字幕生成を使うなら exe の横に nvidia フォルダを置く）")

    # --- 書き込み ---
    check("設定ファイルの保存先", lambda: os.path.dirname(C.settings_path()))
    check("一時フォルダ", lambda: tempfile.gettempdir())

    lines.append("")
    lines.append("結果: " + ("問題なし" if state["ng"] == 0 else f"NG が {state['ng']} 件あります"))
    text = "\n".join(lines)
    try:
        print(text)
    except Exception:
        pass
    path = _report_path()
    if path:
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text + "\n")
        except OSError:
            pass
    return 1 if state["ng"] else 0
