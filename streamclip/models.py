"""データモデルと、字幕テキストの変換ロジック（GUI非依存）。"""
import math
import re
from dataclasses import dataclass, field
from typing import Optional

EXPORT_MODES = ("sub", "nosub", "both")


def _num(v, name: str) -> float:
    """JSON由来の値を有限の float に変換する（不正値は ValueError）。"""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"{name} が数値ではありません")
    f = float(v)
    if not math.isfinite(f):
        raise ValueError(f"{name} が不正な値です")
    return f


@dataclass
class VideoInfo:
    path: str
    width: int
    height: int
    fps: float
    duration: float
    audio_channels: int = 0   # 0 = 音声なし/不明
    audio_rate: int = 0       # 0 = 不明

    def to_dict(self) -> dict:
        return {"path": self.path, "width": self.width, "height": self.height,
                "fps": self.fps, "duration": self.duration,
                "audio_channels": self.audio_channels, "audio_rate": self.audio_rate}

    @classmethod
    def from_dict(cls, d: dict) -> "VideoInfo":
        if not isinstance(d, dict) or not isinstance(d.get("path"), str):
            raise ValueError("動画情報が不正です")
        # 音声情報は v2.0.1 で追加。古いプロジェクトには無いので既定値で読む
        ch = d.get("audio_channels", 0)
        sr = d.get("audio_rate", 0)
        return cls(d["path"], int(_num(d.get("width"), "width")), int(_num(d.get("height"), "height")),
                   _num(d.get("fps"), "fps"), _num(d.get("duration"), "duration"),
                   int(_num(ch, "audio_channels")), int(_num(sr, "audio_rate")))


@dataclass
class Sub:
    start: float  # 動画全体での絶対時刻（秒）
    end: float
    text: str

    def to_dict(self) -> dict:
        return {"start": float(self.start), "end": float(self.end), "text": self.text}

    @classmethod
    def from_dict(cls, d: dict) -> "Sub":
        if not isinstance(d, dict) or not isinstance(d.get("text", ""), str):
            raise ValueError("字幕データが不正です")
        return cls(_num(d.get("start"), "字幕の開始"), _num(d.get("end"), "字幕の終了"), d.get("text", ""))


@dataclass
class Clip:
    start: float
    end: float
    start_tpl: int
    end_tpl: int
    points: float = 0.0
    peak: float = 0.0
    avg: float = 0.0
    selected: bool = True
    subs: list = field(default_factory=list)
    # 書き出し時の字幕モード: "sub"=字幕あり / "nosub"=字幕なし / "both"=両方(2本) / None=未指定(字幕があれば字幕あり)
    export_mode: Optional[str] = None

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.subs if s.text)

    # ---- 字幕の整理 ----
    def shift_subs(self, delta: float) -> None:
        """字幕の時刻を一括でずらす（秒、負も可）。"""
        for s in self.subs:
            s.start += delta
            s.end += delta

    def clamp_subs(self, min_len: float = 0.2) -> int:
        """字幕をクリップ範囲に収める。範囲外・短すぎるものは削除。変更/削除した件数を返す。"""
        kept, changed = [], 0
        for s in self.subs:
            a, b = max(self.start, s.start), min(self.end, s.end)
            if b - a < min_len:
                changed += 1
                continue
            if (a, b) != (s.start, s.end):
                changed += 1
            s.start, s.end = a, b
            kept.append(s)
        self.subs = kept
        return changed

    # ---- 保存/復元 ----
    def to_dict(self) -> dict:
        return {"start": float(self.start), "end": float(self.end),
                "start_tpl": int(self.start_tpl), "end_tpl": int(self.end_tpl),
                "points": float(self.points), "peak": float(self.peak), "avg": float(self.avg),
                "selected": bool(self.selected), "subs": [s.to_dict() for s in self.subs],
                "export_mode": self.export_mode}

    @classmethod
    def from_dict(cls, d: dict) -> "Clip":
        if not isinstance(d, dict):
            raise ValueError("クリップデータが不正です")
        start, end = _num(d.get("start"), "クリップの開始"), _num(d.get("end"), "クリップの終了")
        if not (0 <= start < end):
            raise ValueError("クリップの時刻が不正です")
        subs = d.get("subs", [])
        if not isinstance(subs, list):
            raise ValueError("字幕リストが不正です")
        mode = d.get("export_mode")
        if mode is not None and mode not in EXPORT_MODES:
            mode = None  # 不明な値は未指定として扱う（古い/壊れたデータで止めない）
        return cls(start=start, end=end, export_mode=mode,
                   start_tpl=int(_num(d.get("start_tpl", 0), "start_tpl")),
                   end_tpl=int(_num(d.get("end_tpl", 0), "end_tpl")),
                   points=_num(d.get("points", 0), "points"), peak=_num(d.get("peak", 0), "peak"),
                   avg=_num(d.get("avg", 0), "avg"), selected=bool(d.get("selected", True)),
                   subs=[Sub.from_dict(x) for x in subs])


_SUB_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*[-~〜～－]\s*(\d+(?:\.\d+)?)\s*[|｜]\s*(.*)$")


def subs_to_text(clip: Clip) -> str:
    """編集欄の表示用。時刻はクリップ先頭からの相対秒。"""
    return "\n".join(
        f"{s.start - clip.start:.1f} - {s.end - clip.start:.1f} | {s.text}" for s in clip.subs
    )


def parse_subs(text: str, clip: Clip) -> list:
    """編集欄のテキストを Sub のリストに戻す。
    `0.0 - 3.2 | テキスト` 形式の行は時刻つき字幕、時刻のない行だけの場合はクリップ全体に1つの字幕。"""
    subs, plain = [], []
    for line in text.splitlines():
        if not line.strip():
            continue
        m = _SUB_RE.match(line)
        if m:
            s, e = float(m.group(1)), float(m.group(2))
            if e > s:
                subs.append(Sub(clip.start + s, clip.start + e, m.group(3).strip()))
        else:
            plain.append(line.strip())
    if not subs and plain:
        subs = [Sub(clip.start, clip.end, " ".join(plain))]
    return subs
