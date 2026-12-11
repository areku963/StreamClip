"""VAD（発話検出）。faster-whisper に同梱の Silero VAD を使う（追加の依存ライブラリなし）。

- 利用できない環境（DLL ブロック等）では VadUnavailable を投げる。呼び出し側は
  「VAD を無効にして従来どおり動く」ことで、解析・字幕生成を止めない。
- 長時間配信でも使えるよう、WAV は VAD_CHUNK_SEC ごとに読み込んで処理する。
"""
import math

import numpy as np

from . import config as C
from .analysis import read_wav_range

SAMPLE_RATE = 16000


class VadUnavailable(Exception):
    """VAD を使えない（ライブラリ未導入・DLL 読み込み失敗など）。メッセージは利用者向け。"""


def _load():
    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps
    except (ImportError, OSError) as e:  # OSError: WinError 126/4551 など
        raise VadUnavailable(f"VAD を読み込めませんでした（{type(e).__name__}）: {e}") from e
    return VadOptions, get_speech_timestamps


def _options(VadOptions):
    return VadOptions(threshold=C.VAD_THRESHOLD, min_speech_duration_ms=C.VAD_MIN_SPEECH_MS,
                      min_silence_duration_ms=C.VAD_MIN_SILENCE_MS, speech_pad_ms=C.VAD_SPEECH_PAD_MS)


def speech_segments(audio: np.ndarray):
    """16kHz モノラル float32 の音声から、発話区間 [(開始秒, 終了秒), ...] を返す。"""
    VadOptions, get_ts = _load()
    if len(audio) < SAMPLE_RATE * 0.1:
        return []
    try:
        ts = get_ts(audio.astype(np.float32, copy=False), _options(VadOptions))
    except Exception as e:  # モデルの読み込み/推論の失敗（onnxruntime など）
        raise VadUnavailable(f"VAD の実行に失敗しました（{type(e).__name__}）: {e}") from e
    return [(t["start"] / SAMPLE_RATE, t["end"] / SAMPLE_RATE) for t in ts]


def speech_seconds(audio: np.ndarray) -> float:
    """音声内の発話の合計秒数（クリップ単位の「無音スキップ」判定用）。"""
    return float(sum(e - s for s, e in speech_segments(audio)))


def _accumulate(cover: np.ndarray, start: float, end: float) -> None:
    """発話区間 [start, end] を 1 秒ごとの「発話していた割合」に加算する。"""
    n = len(cover)
    for i in range(max(0, int(start)), min(n, int(math.ceil(end)))):
        cover[i] += max(0.0, min(end, i + 1) - max(start, i))


def speech_ratio_per_second(wav_path: str, duration: float, cancel, progress=None) -> np.ndarray:
    """1 秒ごとの発話率（0〜1）。長さは ceil(duration)+1。中止された場合は途中までの結果を返す。"""
    n = max(1, int(math.ceil(duration)) + 1)
    cover = np.zeros(n, dtype=np.float32)
    chunk = float(C.VAD_CHUNK_SEC)
    t = 0.0
    while t < duration:
        if cancel.is_set():
            break
        audio, rate = read_wav_range(wav_path, t, min(duration, t + chunk))
        if rate != SAMPLE_RATE:
            raise VadUnavailable(f"WAV のサンプルレートが想定外です（{rate}Hz）。")
        for s, e in speech_segments(audio):
            _accumulate(cover, t + s, t + e)
        t += chunk
        if progress is not None:
            progress(min(1.0, t / max(duration, 1.0)))
    return np.clip(cover, 0.0, 1.0)


def is_available() -> bool:
    try:
        _load()
        return True
    except VadUnavailable:
        return False
