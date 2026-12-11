"""書式変換・外部ツール探索・キャンセル可能なサブプロセス実行。"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction

from .config import get_app_dir
from .models import VideoInfo

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# ---------------- 書式 ----------------

def format_timestamp(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h:02d}:{m:02d}:{s:05.2f}"


def format_duration_hms(seconds: float) -> str:
    total = max(0.0, float(seconds))
    h = int(total // 3600)
    m = int((total % 3600) // 60)
    s = total % 60
    if h > 0:
        return f"{h}時間{m:02d}分{s:05.2f}秒"
    if m > 0:
        return f"{m}分{s:05.2f}秒"
    return f"{s:.2f}秒"


def format_srt_timestamp(seconds: float) -> str:
    ms_total = int(round(max(0.0, seconds) * 1000))
    h, rem = divmod(ms_total, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def format_timecode(seconds: float, fps: float = 30.0) -> str:
    fps = fps if fps > 0 else 30.0
    nominal = max(1, int(round(fps)))
    total_frames = int(round(max(0.0, seconds) * fps))
    frames = total_frames % nominal
    total_sec = total_frames // nominal
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{frames:02d}"


def open_folder(path: str) -> None:
    if not path or not os.path.isdir(path):
        return
    try:
        if sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


# ---------------- 外部ツール ----------------
_tool_cache: dict = {}


def find_tool(name: str):
    """exe と同じフォルダ（またはffmpeg/, bin/）を優先し、なければ PATH から探す。"""
    if name in _tool_cache:
        return _tool_cache[name]
    exe = name + (".exe" if sys.platform == "win32" else "")
    base = get_app_dir()
    dirs = [base, os.path.join(base, "ffmpeg"), os.path.join(base, "bin")]
    meipass = getattr(sys, "_MEIPASS", None)  # onefile exe に同梱した ffmpeg（exe の横にあるものを優先）
    if meipass:
        dirs += [meipass, os.path.join(meipass, "ffmpeg")]
    found = None
    for d in dirs:
        p = os.path.join(d, exe)
        if os.path.isfile(p):
            found = p
            break
    if found is None:
        found = shutil.which(name)
    _tool_cache[name] = found
    return found


def refresh_tools() -> None:
    _tool_cache.clear()


def ffmpeg_path():
    return find_tool("ffmpeg")


def _parse_rate(text) -> float:
    try:
        if not text:
            return 0.0
        v = float(Fraction(str(text)))
        return v if v > 0 else 0.0
    except Exception:
        return 0.0


def probe_video(path: str) -> VideoInfo:
    w = h = 0
    fps = dur = 0.0
    a_ch = a_rate = 0
    ffprobe = find_tool("ffprobe")
    if ffprobe:
        try:
            r = subprocess.run(
                [ffprobe, "-v", "error",
                 "-show_entries", "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,channels,sample_rate"
                                  ":format=duration",
                 "-of", "json", path],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=30, creationflags=NO_WINDOW,
            )
            d = json.loads(r.stdout or "{}")
            streams = d.get("streams") or []
            st = next((x for x in streams if x.get("codec_type") == "video"), {})
            w = int(st.get("width") or 0)
            h = int(st.get("height") or 0)
            fps = _parse_rate(st.get("avg_frame_rate")) or _parse_rate(st.get("r_frame_rate"))
            dur = float((d.get("format") or {}).get("duration") or 0)
            au = next((x for x in streams if x.get("codec_type") == "audio"), None)
            if au:
                a_ch = int(au.get("channels") or 0)
                a_rate = int(au.get("sample_rate") or 0)
        except Exception:
            pass
    if not (w and h and fps and dur):
        import cv2
        cap = cv2.VideoCapture(path)
        try:
            if cap.isOpened():
                fps = fps or (cap.get(cv2.CAP_PROP_FPS) or 0.0)
                w = w or int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = h or int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                if not dur and fps > 0:
                    dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
        finally:
            cap.release()
    if w <= 0 or h <= 0 or dur <= 0:
        raise RuntimeError("動画情報（解像度・長さ）を取得できませんでした。")
    return VideoInfo(path, w, h, fps or 30.0, dur, a_ch, a_rate)


# ---------------- サブプロセス管理 ----------------
def stop_process(p, timeout: float = 3.0, already_terminated: bool = False) -> None:
    """terminate → wait(timeout) → 終了しなければ kill して、プロセスハンドルを確実に解放する。"""
    try:
        if p.poll() is None:
            if not already_terminated:
                p.terminate()
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.kill()
                try:
                    p.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    pass
    except Exception:
        pass


class ProcRegistry:
    """実行中サブプロセスを記録し、中止時にまとめて終了させる。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._procs = set()

    def add(self, p):
        with self._lock:
            self._procs.add(p)

    def discard(self, p):
        with self._lock:
            self._procs.discard(p)

    def terminate_all(self, timeout: float = 3.0):
        """全プロセスに terminate を送り、timeout 内に終了しないものは kill する。
        wait を含むのでUIスレッドからは別スレッドで呼ぶこと。"""
        with self._lock:
            procs = list(self._procs)
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        for p in procs:
            stop_process(p, timeout, already_terminated=True)
            self.discard(p)


def run_cancellable(cmd, cancel_event, procs=None, cwd=None):
    """FFmpeg 等を実行する。stderr は一時ファイルに書くのでパイプ詰まりが起きない。
    戻り値: (returncode, stderr末尾)。中止された場合は (None, "")。"""
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=err, stdin=subprocess.DEVNULL,
            creationflags=NO_WINDOW, cwd=cwd,
        )
        if procs is not None:
            procs.add(p)
        try:
            while True:
                try:
                    rc = p.wait(timeout=0.2)
                    break
                except subprocess.TimeoutExpired:
                    if cancel_event.is_set():
                        stop_process(p)
                        return None, ""
        finally:
            if procs is not None:
                procs.discard(p)
            stop_process(p, 1.0)  # 例外終了時も孤児プロセスを残さない
        err.seek(0)
        tail = err.read()[-800:].decode("utf-8", "replace")
    return rc, tail


def remove_quietly(path) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def cleanup_stale_temp(max_age_sec: float) -> None:
    """前回の異常終了などで残った streamclip_* の一時ファイル/フォルダを削除する。"""
    tmp = tempfile.gettempdir()
    now = time.time()
    try:
        names = os.listdir(tmp)
    except OSError:
        return
    for name in names:
        if not name.startswith("streamclip_"):
            continue
        path = os.path.join(tmp, name)
        try:
            if now - os.path.getmtime(path) < max_age_sec:
                continue
            if os.path.isdir(path):
                shutil.rmtree(path, ignore_errors=True)
            else:
                os.remove(path)
        except OSError:
            pass
