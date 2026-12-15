"""環境診断。起動時は軽量チェックのみ、AI/GPU は必要になった時に診断する。"""
import re
import subprocess

from .util import NO_WINDOW, ffmpeg_path, refresh_tools


def diagnose_basic() -> dict:
    refresh_tools()
    return {
        "ffmpeg": ffmpeg_path() is not None,
        "ai_checked": False,
        "nvenc_available": False,
        "whisper_available": False,
        "cuda_available": False,
        "cuda_device_count": 0,
        "gpu_name": "GPU自動検出",
        "ai_error_type": None,
        "ai_error_title": "",
        "ai_error_detail": "",
    }


def classify_load_error(e: BaseException):
    """DLL 読み込み系の例外を (種別, タイトル, 対処法) に分類する。"""
    text = str(e)
    code = getattr(e, "winerror", None)
    if code is None:
        m = re.search(r"WinError\s*(\d+)", text)
        if m:
            code = int(m.group(1))
    if code == 4551 or "Application Control" in text or "アプリケーション制御" in text:
        return ("SAC_BLOCK",
                "Windows スマート アプリ コントロールによるDLLブロック (WinError 4551)",
                "Windows 11 の「スマート アプリ コントロール」が AI 用 DLL の読み込みをブロックしました。\n"
                "対処法: Windows セキュリティ ＞ アプリとブラウザー コントロール ＞ スマート アプリ コントロール設定 を確認し、"
                "オフにするか、配布元から入手した正規のビルドか確認してください。")
    if code == 126 or (isinstance(e, ImportError) and "DLL load failed" in text):
        return ("VCREDIST_MISSING",
                "追加部品（Visual C++ 再頒布可能パッケージ）が必要 (WinError 126)",
                "AI文字起こしに必要な Windows 共通部品（vc_redist.x64.exe）が見つからない可能性があります。\n"
                "対処法: 「再診断」を押すとダウンロードページが開きます。インストール後にもう一度「再診断」を押してください。")
    return ("OS_ERROR", f"AIライブラリ読み込みエラー ({type(e).__name__})", text)


def _detect_gpu_name():
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, creationflags=NO_WINDOW,
        )
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0]
    except Exception:
        pass
    return None


def _test_nvenc(ff: str) -> bool:
    try:
        r = subprocess.run(
            [ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
             "color=c=black:s=256x256:d=0.2", "-c:v", "h264_nvenc", "-f", "null", "-"],
            capture_output=True, timeout=20, creationflags=NO_WINDOW,
        )
        return r.returncode == 0
    except Exception:
        return False


def diagnose_ai(base: dict) -> dict:
    st = dict(base)
    refresh_tools()
    ff = ffmpeg_path()
    st.update(ffmpeg=ff is not None, ai_checked=True, nvenc_available=False,
              whisper_available=False, cuda_available=False, cuda_device_count=0, gpu_name="なし (CPUモード)",
              ai_error_type=None, ai_error_title="", ai_error_detail="")

    try:
        import ctranslate2
        st["cuda_device_count"] = int(ctranslate2.get_cuda_device_count())
        if st["cuda_device_count"] > 0:
            st["cuda_available"] = True
            st["gpu_name"] = _detect_gpu_name() or "NVIDIA GPU (CUDA)"
    except Exception:
        pass

    if ff:
        st["nvenc_available"] = _test_nvenc(ff)

    try:
        import importlib
        importlib.import_module("faster_whisper")
        st["whisper_available"] = True
    except ModuleNotFoundError as e:
        st.update(ai_error_type="IMPORT_ERROR", ai_error_title="AIライブラリ未導入 (faster-whisper)",
                  ai_error_detail=f"`python -m pip install faster-whisper` を実行してください。({e})")
    except (OSError, ImportError) as e:
        t, title, detail = classify_load_error(e)
        st.update(ai_error_type=t, ai_error_title=title, ai_error_detail=detail)
    except Exception as e:
        st.update(ai_error_type="UNKNOWN", ai_error_title="AI環境初期化エラー", ai_error_detail=str(e))
    return st
