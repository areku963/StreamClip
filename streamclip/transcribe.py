"""faster-whisper による文字起こし。

- GPU の計算精度は、その GPU が対応するものを自動で選ぶ（float16 非対応の古い GPU でも GPU のまま動かす）。
- GPU で動かせなかった場合は CPU に切り替え、その理由を `gpu_error` に残す（黙って CPU にならない）。
- 複数 GPU のときは、GPU ごとにモデルを読み込み、クリップを順番に取り合って並行処理する
  （速い GPU ほど多くのクリップを処理する）。
"""
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from . import config as C
from .analysis import read_wav_range
from .models import Sub

# 速い順。GPU が対応するものだけが使われる
COMPUTE_PREFERENCE = ("float16", "int8_float16", "int8", "float32")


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


def gpu_compute_candidates(device_index: int) -> list:
    """その GPU で試す計算精度（対応しているものを速い順）。照会できなければ全候補を順に試す。"""
    try:
        import ctranslate2
        supported = set(ctranslate2.get_supported_compute_types("cuda", device_index))
        found = [c for c in COMPUTE_PREFERENCE if c in supported]
        return found or list(COMPUTE_PREFERENCE)
    except Exception:
        return list(COMPUTE_PREFERENCE)


def _short(e: BaseException) -> str:
    text = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    return text[:160]


class Transcriber:
    def __init__(self, model_name: str, use_gpu: bool, device_index: int = 0):
        self.name = model_name
        self.index = int(device_index)
        self.device = "cuda" if use_gpu else "cpu"
        self.compute_type = ""
        self.gpu_error = ""          # GPU で動かせなかった理由（空なら問題なし）
        self.model = None
        self._load()

    def _load(self):
        from faster_whisper import WhisperModel
        if self.device == "cuda":
            errors = []
            for ct in gpu_compute_candidates(self.index):
                try:
                    self.model = WhisperModel(self.name, device="cuda", device_index=self.index, compute_type=ct)
                    self.compute_type = ct
                    return
                except Exception as e:
                    errors.append(f"{ct}: {_short(e)}")
            self.gpu_error = f"GPU{self.index} で読み込めませんでした（" + " / ".join(errors) + "）"
            self.device = "cpu"
        self.model = WhisperModel(self.name, device="cpu", compute_type="int8")
        self.compute_type = "int8"

    @property
    def label(self) -> str:
        return f"GPU{self.index}" if self.device == "cuda" else "CPU"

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
        except Exception as e:
            if self.device == "cuda" and not cancel.is_set():
                self.gpu_error = f"GPU{self.index} の実行中にエラー（{_short(e)}）。CPU に切り替えました"
                self.device = "cpu"
                self._load()
                raw = self._run(audio, prompt, cancel)
            else:
                raise
        return [(s, e, apply_rules(t, rules)) for s, e, t in raw]


def load_transcribers(model_name: str, device_indices, factory=None):
    """使う GPU ごとにモデルを読み込む（並行して読む）。戻り値: (作業者のリスト, [GPU が使えなかった理由])。
    device_indices が空なら CPU 1 本。複数 GPU で一部が CPU に落ちた場合、遅い CPU 作業者は外す。"""
    make = factory or Transcriber
    if not device_indices:
        return [make(model_name, False)], []
    with ThreadPoolExecutor(max_workers=len(device_indices)) as ex:
        loaded = list(ex.map(lambda i: make(model_name, True, i), device_indices))
    errors = [t.gpu_error for t in loaded if t.gpu_error]
    on_gpu = [t for t in loaded if t.device == "cuda"]
    return (on_gpu if on_gpu else loaded[:1]), errors


@dataclass
class RunResult:
    skipped: int = 0
    vad_error: str = ""
    per_worker: dict = field(default_factory=dict)   # 作業者名 -> 処理したクリップ数
    errors: list = field(default_factory=list)       # 実行中に GPU が CPU へ落ちた理由など


def run_clips(sel, workers, wav_path, prompt, rules, skip_silence, cancel, on_progress=None) -> RunResult:
    """sel = [(クリップ番号, Clip)] を、workers（Transcriber）で並行処理して clip.subs を埋める。
    発話のないクリップは skip_silence=True なら飛ばす（VAD が使えなければ全部処理）。"""
    from . import vad
    todo = queue.Queue()
    for item in sel:
        todo.put(item)
    total = len(sel)
    lock, vad_lock = threading.Lock(), threading.Lock()
    state = {"done": 0, "vad_ok": skip_silence, "error": None}
    res = RunResult()

    def finish(label, idx):
        with lock:
            state["done"] += 1
            res.per_worker[label] = res.per_worker.get(label, 0) + 1
            done = state["done"]
        if on_progress:
            on_progress(done, total, label, idx)

    def work(tr):
        while not cancel.is_set() and state["error"] is None:
            try:
                idx, c = todo.get_nowait()
            except queue.Empty:
                return
            try:
                audio, rate = read_wav_range(wav_path, c.start, c.end)
                if len(audio) < rate * 0.4:
                    c.subs = []
                    finish(tr.label, idx)
                    continue
                if state["vad_ok"]:
                    try:
                        with vad_lock:  # VAD は短時間なので直列化して安全側に
                            speech = vad.speech_seconds(audio)
                        if speech < C.VAD_SKIP_MIN_SPEECH_SEC:
                            c.subs = []
                            with lock:
                                res.skipped += 1
                            finish(tr.label, idx)
                            continue
                    except vad.VadUnavailable as e:  # 以降は VAD なしで全クリップを処理する
                        with lock:
                            state["vad_ok"] = False
                            res.vad_error = str(e)
                items = tr.transcribe(audio, prompt, cancel, rules)
                if cancel.is_set():
                    return
                c.subs = to_subs(c.start, items)
                finish(tr.label, idx)
            except Exception as e:
                with lock:
                    state["error"] = state["error"] or e
                return

    threads = [threading.Thread(target=work, args=(t,), daemon=True) for t in workers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    res.errors = [t.gpu_error for t in workers if t.gpu_error]
    if state["error"] is not None and not cancel.is_set():
        raise state["error"]
    return res


def to_subs(clip_start: float, items) -> list:
    return [Sub(clip_start + s, clip_start + e, t) for s, e, t in items]
