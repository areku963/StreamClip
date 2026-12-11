"""faster-whisper による文字起こし（CUDA 失敗時は CPU へ自動フォールバック）。"""
from .models import Sub


def parse_dictionary(text: str) -> list:
    rules = []
    for line in text.strip().splitlines():
        if "=" in line:
            wrong, right = line.split("=", 1)
            if wrong.strip():
                rules.append((wrong.strip(), right.strip()))
    return rules


def apply_rules(text: str, rules: list) -> str:
    for wrong, right in rules:
        text = text.replace(wrong, right)
    return text


class Transcriber:
    def __init__(self, model_name: str, use_gpu: bool):
        self.name = model_name
        self.device = "cuda" if use_gpu else "cpu"
        self.model = None
        self._load()

    def _load(self):
        from faster_whisper import WhisperModel
        if self.device == "cuda":
            try:
                self.model = WhisperModel(self.name, device="cuda", compute_type="float16")
                return
            except Exception:
                self.device = "cpu"
        self.model = WhisperModel(self.name, device="cpu", compute_type="int8")

    @property
    def label(self) -> str:
        return "GPU" if self.device == "cuda" else "CPU"

    def _run(self, audio, prompt, cancel):
        segs, _ = self.model.transcribe(
            audio, language="ja", vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=400),
            initial_prompt=prompt, condition_on_previous_text=False,
        )
        out = []
        for s in segs:  # ジェネレータなので逐次キャンセル確認できる
            if cancel.is_set():
                break
            text = s.text.strip()
            if text:
                out.append((float(s.start), float(s.end), text))
        return out

    def transcribe(self, audio, prompt, cancel, rules):
        """戻り値: [(開始秒, 終了秒, テキスト)]（クリップ先頭からの相対時刻）"""
        try:
            raw = self._run(audio, prompt, cancel)
        except Exception:
            if self.device == "cuda" and not cancel.is_set():
                self.device = "cpu"
                self._load()
                raw = self._run(audio, prompt, cancel)
            else:
                raise
        return [(s, e, apply_rules(t, rules)) for s, e, t in raw]


def to_subs(clip_start: float, items) -> list:
    return [Sub(clip_start + s, clip_start + e, t) for s, e, t in items]
