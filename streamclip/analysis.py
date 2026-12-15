"""音声・映像解析、ロード画面の検出、区間分割・採点、クリップのフィルタ。
閾値・重みなどの定数は config.py に集約している。"""
import subprocess
import tempfile
import time
import wave
from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C
from .config import PIPE_FRAME_BYTES, PIPE_H, PIPE_W
from .models import Clip, VideoInfo
from .util import NO_WINDOW, ffmpeg_path, remove_quietly, run_cancellable, stop_process


# ---------------- 音声 ----------------
def extract_wav(video_path: str, out_wav: str, cancel, procs) -> bool:
    """16kHz モノラル WAV を抽出。中止・失敗時は書きかけの WAV を削除する。中止なら False。"""
    cmd = [ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error", "-i", video_path,
           "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", out_wav]
    try:
        rc, err = run_cancellable(cmd, cancel, procs)
    except BaseException:
        remove_quietly(out_wav)
        raise
    if rc is None:
        remove_quietly(out_wav)
        return False
    if rc != 0:
        remove_quietly(out_wav)
        raise RuntimeError(f"FFmpeg 音声抽出失敗 (コード {rc})。音声トラックがない可能性があります。\n{err}")
    return True


def _normalize(x: np.ndarray, pct: float, only_positive: bool = False) -> np.ndarray:
    if len(x) == 0:
        return x
    src = x[x > 0] if only_positive else x
    ref = float(np.percentile(src, pct)) if len(src) else 0.0
    if ref <= 0:
        ref = float(np.max(x)) if np.max(x) > 0 else 1.0
    return np.clip(x / ref, 0.0, 1.0).astype(np.float32)


def analyze_audio(wav_path: str, cancel) -> np.ndarray:
    """1秒ごとのRMS音量を基準パーセンタイルで 0〜1 に正規化（突発的な大音量に引きずられない）。"""
    with wave.open(wav_path, "rb") as wf:
        rate = wf.getframerate()
        secs = max(1, int(np.ceil(wf.getnframes() / rate)))
        rms = np.zeros(secs, dtype=np.float32)
        for i in range(secs):
            if i % 256 == 0 and cancel.is_set():
                break
            data = wf.readframes(rate)
            if not data:
                break
            x = np.frombuffer(data, dtype=np.int16).astype(np.float32)
            rms[i] = float(np.sqrt(np.mean(x * x)))
    return _normalize(rms, C.AUDIO_NORM_PCT)


def read_wav_range(wav_path: str, start: float, end: float):
    """WAV の一部だけを float32 で読む（配信全体をメモリに載せない）。"""
    with wave.open(wav_path, "rb") as wf:
        rate = wf.getframerate()
        s = max(0, int(start * rate))
        e = min(wf.getnframes(), int(end * rate))
        if e <= s:
            return np.zeros(0, dtype=np.float32), rate
        wf.setpos(s)
        data = wf.readframes(e - s)
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0, rate


# ---------------- テンプレート ----------------
def prepare_templates(tpl_gray: np.ndarray, vw: int, vh: int):
    """テンプレートが全画面画像かパーツ画像かを判別し、解析フレーム用のテンプレート群を作る。"""
    th, tw = tpl_gray.shape[:2]
    vw, vh = max(1, vw), max(1, vh)
    if tw / vw >= C.FULL_SCREEN_RATIO and th / vh >= C.FULL_SCREEN_RATIO:
        full = cv2.resize(tpl_gray, (PIPE_W, PIPE_H), interpolation=cv2.INTER_AREA)
        m = C.CENTER_CROP_MARGIN
        center = full[int(PIPE_H * m):int(PIPE_H * (1 - m)), int(PIPE_W * m):int(PIPE_W * (1 - m))]
        return [full, center], f"全画面＋中央領域モード ({tw}x{th})"

    sx, sy = PIPE_W / vw, PIPE_H / vh
    fit = min(1.0, vw / tw, vh / th)
    out, seen = [], set()
    for mult in C.TEMPLATE_SCALES:
        w = max(C.MIN_TEMPLATE_PX, min(PIPE_W - 2, int(round(tw * fit * sx * mult))))
        h = max(C.MIN_TEMPLATE_PX, min(PIPE_H - 2, int(round(th * fit * sy * mult))))
        if (w, h) in seen:
            continue
        seen.add((w, h))
        out.append(cv2.resize(tpl_gray, (w, h), interpolation=cv2.INTER_AREA))
    return out, f"パーツ探索モード ({tw}x{th})"


def match_score(frame: np.ndarray, tpl: np.ndarray) -> float:
    if tpl.shape[0] > frame.shape[0] or tpl.shape[1] > frame.shape[1]:
        return 0.0
    if float(tpl.std()) < C.FLAT_TEMPLATE_STD:
        # 無地テンプレートは相関係数が定義できないため、二乗平均誤差ベースで評価する
        res = cv2.matchTemplate(frame, tpl, cv2.TM_SQDIFF)
        msd = float(res.min()) / float(tpl.shape[0] * tpl.shape[1])
        return float(np.clip(1.0 - (msd ** 0.5) / C.FLAT_TEMPLATE_TOL, 0.0, 1.0))
    v = float(cv2.matchTemplate(frame, tpl, cv2.TM_CCOEFF_NORMED).max())
    return v if np.isfinite(v) else 0.0


def _best_match(frame: np.ndarray, tpls) -> float:
    best = 0.0
    for tp in tpls:
        best = max(best, match_score(frame, tp))
        if best >= C.MATCH_EARLY_EXIT:
            break
    return best


def _read_template(path: str) -> np.ndarray:
    tpl = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)  # 日本語パス対応
    if tpl is None:
        raise RuntimeError("loading_template.png の画像読み込みに失敗しました。")
    return tpl


# ---------------- 映像スキャン ----------------
@dataclass
class ScanResult:
    times: np.ndarray
    match: np.ndarray
    diff: np.ndarray  # 1秒ごとのフレーム間差分（未正規化）
    decode_mode: str
    best_score: float
    best_time: float
    tpl_desc: str
    frames: int


def decode_candidates(cpu_only: bool = False, gpu_index=None, allow_cuda: bool = True) -> list:
    """デコード方式の候補（試す順）。cpu_only なら CPU のみ。gpu_index を渡すと、その番号の GPU で CUDA デコードする。
    allow_cuda=False（NVIDIA GPU なし）なら CUDA は試さない。"""
    if cpu_only:
        return [("CPU", [])]
    cands = []
    if allow_cuda:
        if gpu_index is None:
            cands.append(("GPU: CUDA", ["-hwaccel", "cuda"]))
        else:
            cands.append((f"GPU{gpu_index}: CUDA", ["-hwaccel", "cuda", "-hwaccel_device", str(int(gpu_index))]))
    cands += [("GPU: D3D11VA", ["-hwaccel", "d3d11va"]), ("GPU: Auto", ["-hwaccel", "auto"]), ("CPU", [])]
    return cands


def _open_pipe(video_path, interval, cancel, procs, cpu_only, gpu_index=None, allow_cuda=True):
    """デコード方式を GPU(CUDA→D3D11VA→Auto)→CPU の順に試し、最初のフレームが読めたものを使う。"""
    cands = decode_candidates(cpu_only, gpu_index, allow_cuda)
    last_err = ""
    for label, hw in cands:
        if cancel.is_set():
            return None, None, "中止", None
        err = tempfile.TemporaryFile()
        cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", *hw, "-i", video_path,
               "-an", "-sn", "-vf", f"fps={1.0 / interval:.4f},scale={PIPE_W}:{PIPE_H}:flags=fast_bilinear,format=gray",
               "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                                creationflags=NO_WINDOW, bufsize=PIPE_FRAME_BYTES * 8)
        procs.add(proc)
        first = proc.stdout.read(PIPE_FRAME_BYTES)
        if first and len(first) == PIPE_FRAME_BYTES:
            return proc, first, label, err
        stop_process(proc)
        procs.discard(proc)
        try:
            err.seek(0)
            last_err = err.read()[-400:].decode("utf-8", "replace")
            proc.stdout.close()
        except Exception:
            pass
        err.close()
    if cancel.is_set():
        return None, None, "中止", None
    raise RuntimeError(f"FFmpeg による動画デコードの起動に失敗しました。\n{last_err}")


def _scan_pass(video, tpls, interval, cancel, procs, progress, cpu_only, nsec, expected,
               gpu_index=None, allow_cuda=True):
    """1回分のデコード＆マッチング。戻り値: (times, match, diff, mode, best, best_t, frames)"""
    times, match = [], []
    diff = np.zeros(nsec, dtype=np.float32)
    best, best_t = 0.0, 0.0
    proc, buf, mode, err = _open_pipe(video.path, interval, cancel, procs, cpu_only, gpu_index, allow_cuda)
    if proc is None:
        return times, match, diff, mode, best, best_t, 0
    prev, idx, last_ui = None, 0, 0.0
    try:
        while not cancel.is_set():
            if buf is None:
                buf = proc.stdout.read(PIPE_FRAME_BYTES)
            if not buf or len(buf) < PIPE_FRAME_BYTES:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((PIPE_H, PIPE_W))
            buf = None
            t = idx * interval
            m = _best_match(frame, tpls)
            times.append(t)
            match.append(m)
            if m > best:
                best, best_t = m, t
            if m < C.DIFF_SKIP_MATCH and prev is not None:
                d = float(cv2.absdiff(frame, prev).mean())
                s = min(nsec - 1, int(t))
                if d > diff[s]:
                    diff[s] = d
            prev = frame
            idx += 1
            now = time.perf_counter()
            if now - last_ui >= 0.3:
                progress(min(0.99, idx / expected), f"[{mode}] 最高一致 {best * 100:.0f}%", t)
                last_ui = now
    finally:
        # 先にパイプを閉じる（読み手がいなくなると ffmpeg が書き込みで詰まり terminate に反応しないため）
        try:
            proc.stdout.close()
        except Exception:
            pass
        stop_process(proc)  # 読み込み中断・例外・中止のどれでもハンドルを解放
        procs.discard(proc)
        if err is not None:
            err.close()
    return times, match, diff, mode, best, best_t, idx


def scan_video(video: VideoInfo, tpl_path: str, interval: float, cancel, procs, progress,
               hw: str = "auto", gpu_index=None, allow_cuda: bool = True) -> ScanResult:
    """hw="cpu" なら GPU を使わない。gpu_index で CUDA デコードに使う GPU を指定できる。"""
    tpls, desc = prepare_templates(_read_template(tpl_path), video.width, video.height)
    nsec = max(1, int(np.ceil(video.duration)) + 1)
    expected = max(1, int(np.ceil(video.duration / interval)))

    for cpu_only in ((True,) if hw == "cpu" else (False, True)):
        times, match, diff, mode, best, best_t, frames = _scan_pass(
            video, tpls, interval, cancel, procs, progress, cpu_only, nsec, expected, gpu_index, allow_cuda)
        if mode == "中止":
            return ScanResult(np.zeros(0), np.zeros(0), diff, mode, 0.0, 0.0, desc, 0)
        # GPUデコードが途中で止まった場合は CPU で最初からやり直す
        if not cancel.is_set() and mode != "CPU" and frames < expected * C.GPU_FALLBACK_MIN_RATIO:
            continue
        return ScanResult(np.array(times), np.array(match), diff, mode, best, best_t, desc, frames)
    return ScanResult(np.zeros(0), np.zeros(0), np.zeros(nsec, np.float32), "CPU", 0.0, 0.0, desc, 0)


# ---------------- ロード画面検出・区間分割 ----------------
def find_loadings(times, match, interval: float, threshold: float, duration: float):
    """ロード画面の (出現時刻, 消失時刻) のリストを返す。
    一致が途切れても gap 秒以内なら同じロード画面として継続扱いにして、分裂を防ぐ。"""
    gap = max(C.LOADING_GAP_MIN_SEC, interval * C.LOADING_GAP_INTERVAL_MULT)
    min_hits = 2 if interval <= C.FAST_INTERVAL_MAX else 1
    out = []
    start = last = None
    hits = 0

    def close(end_edge):
        if start is not None and hits >= min_hits:
            out.append((float(max(0.0, start - interval / 2)), float(min(duration, end_edge))))

    for t, m in zip(times, match):
        if m >= threshold:
            if start is None:
                start, hits = t, 0
            last = t
            hits += 1
        elif start is not None and t - last > gap:
            close(last + interval / 2)
            start = last = None
            hits = 0
    if start is not None:
        close(duration if (len(times) and times[-1] - last <= interval * 1.5) else last + interval / 2)
    return out


def combine_scores(audio, video_diff, duration: float, use_audio: bool, use_video: bool,
                   speech=None) -> np.ndarray:
    """音量・映像変化（・発話率）を重み付けして 0〜1 の盛り上がりスコアにする。
    speech（1秒ごとの発話率）を渡したときだけ VAD の重みを使う。渡さなければ従来と同じ計算。
    重みは有効な項目だけで正規化される。"""
    n = max(1, int(np.ceil(duration)) + 1)

    def fit(x):
        out = np.zeros(n, dtype=np.float32)
        k = min(n, len(x))
        out[:k] = x[:k]
        return out

    parts = {}
    if use_audio and audio is not None:
        parts["audio"] = fit(audio)
    if use_video and video_diff is not None:
        parts["video"] = fit(_normalize(np.asarray(video_diff, dtype=np.float32), C.VIDEO_NORM_PCT,
                                        only_positive=True))
    weights = C.SCORE_WEIGHTS
    if speech is not None:
        parts["speech"] = fit(np.asarray(speech, dtype=np.float32))
        weights = C.SCORE_WEIGHTS_VAD
    if not parts:
        return np.zeros(n, dtype=np.float32)
    total = sum(weights[k] for k in parts)
    return sum((weights[k] / total) * v for k, v in parts.items()).astype(np.float32)


def segment_scores(scores: np.ndarray, start: float, end: float) -> dict:
    if len(scores) == 0:
        return {"points": 0.0, "peak": 0.0, "avg": 0.0}
    s = max(0, int(start))
    e = min(len(scores), max(s + 1, int(np.ceil(end))))
    seg = scores[s:e]
    if len(seg) == 0:
        return {"points": 0.0, "peak": 0.0, "avg": 0.0}
    peak, avg = float(np.max(seg)), float(np.mean(seg))
    top = float(np.percentile(seg, C.SEG_TOP_PCT))
    pts = (C.SEG_WEIGHT_TOP * top + C.SEG_WEIGHT_PEAK * peak + C.SEG_WEIGHT_AVG * avg) * 100.0
    return {"points": round(pts, 1), "peak": peak, "avg": avg}


def build_clips(loadings, scores: np.ndarray) -> list:
    """クリップ = ロードN の出現 → ロードN+1 の消失。隣り合うクリップは間のロード画面を共有する。"""
    clips = []
    for i in range(len(loadings) - 1):
        start, end = loadings[i][0], loadings[i + 1][1]
        if end - start < C.MIN_CLIP_SEC:
            continue
        sc = segment_scores(scores, start, end)
        clips.append(Clip(start=start, end=end, start_tpl=i + 1, end_tpl=i + 2,
                          points=sc["points"], peak=sc["peak"], avg=sc["avg"]))
    return clips


def apply_top_percent(clips, pct: int) -> None:
    if not clips:
        return
    if pct <= 0:
        for c in clips:
            c.selected = False
        return
    if pct >= 100:
        for c in clips:
            c.selected = True
        return
    cutoff = float(np.percentile([c.points for c in clips], 100.0 - pct))
    for c in clips:
        c.selected = c.points >= cutoff


def filter_clips(clips, min_dur=None, max_dur=None, min_points=None, only_selected=False) -> int:
    """尺（秒）・点数の条件でクリップの選択状態を更新する。None の条件は無視。
    only_selected=True なら現在選択中のものの中から絞り込む（AND）。選択件数を返す。"""
    for c in clips:
        ok = ((min_dur is None or c.duration >= min_dur)
              and (max_dur is None or c.duration <= max_dur)
              and (min_points is None or c.points >= min_points))
        c.selected = ok and (c.selected if only_selected else True)
    return sum(1 for c in clips if c.selected)
