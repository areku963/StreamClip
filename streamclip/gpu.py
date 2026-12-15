"""GPU の検出と、使う GPU の選択ルール（GUI に依存しない）。

ルール:
  - GPU なし                → 使わない（CPU）
  - GPU 1 枚                → その 1 枚
  - 同じ性能の GPU が複数   → 自動ですべて使う
  - 性能の違う GPU が複数   → 自動では容量の大きい 1 枚。利用者がチェックで選ぶ（複数同時も可）
"""
import subprocess
from dataclasses import dataclass

from .util import NO_WINDOW


@dataclass(frozen=True)
class GpuInfo:
    index: int
    name: str
    memory_mb: int = 0

    @property
    def label(self) -> str:
        mem = f"・{self.memory_mb / 1024:.0f}GB" if self.memory_mb else ""
        return f"GPU{self.index}: {self.name}{mem}"


def parse_nvidia_smi(text: str) -> list:
    """`nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader,nounits` の出力を解釈する。"""
    gpus = []
    for line in (text or "").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            index, mem = int(parts[0]), int(float(parts[-1]))
        except ValueError:
            continue
        gpus.append(GpuInfo(index, ", ".join(parts[1:-1]).strip() or f"GPU {index}", mem))
    return sorted(gpus, key=lambda g: g.index)


def detect_gpus(timeout: float = 6.0) -> list:
    """NVIDIA GPU の一覧。nvidia-smi が無い・失敗した場合は空（= GPU なし扱い）。"""
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout, creationflags=NO_WINDOW,
        )
        return parse_nvidia_smi(r.stdout) if r.returncode == 0 else []
    except Exception:
        return []


def all_equivalent(gpus) -> bool:
    return len(gpus) > 1 and len({(g.name, g.memory_mb) for g in gpus}) == 1


def choose_gpus(gpus) -> list:
    """自動選択。戻り値は使う GPU の番号のリスト。"""
    if not gpus:
        return []
    if len(gpus) == 1 or all_equivalent(gpus):
        return [g.index for g in gpus]
    best = max(gpus, key=lambda g: (g.memory_mb, -g.index))  # 性能の違う場合は容量の大きい1枚
    return [best.index]


def resolve_selection(gpus, manual: bool, saved):
    """保存された手動選択を、実在する GPU に合わせる。戻り値: (選択された番号のリスト, 手動か)"""
    available = [g.index for g in gpus]
    if manual and isinstance(saved, list):
        valid = [i for i in saved if isinstance(i, int) and i in available]
        if valid or not saved:   # 全部外した（= CPU にしたい）場合もそのまま尊重する
            return valid, True
    return choose_gpus(gpus), False


def describe(gpus, selected, manual: bool) -> str:
    """選択状況の説明（画面に表示）。"""
    if not gpus:
        return "GPU が見つかりません。CPU で処理します。"
    if not selected:
        return "GPU が選ばれていないため、CPU で処理します。"
    names = "・".join(f"GPU{i}" for i in selected)
    if manual:
        return f"手動で選択: {names}" + ("（同時に使います）" if len(selected) > 1 else "")
    if len(gpus) == 1:
        return f"GPU が 1 枚のため、{names} を使います。"
    if all_equivalent(gpus):
        return f"同じ性能の GPU が {len(gpus)} 枚あるため、すべて使います（{names}）。"
    return (f"性能の違う GPU です。自動では容量の大きい {names} だけを使います。"
            "両方使うならチェックを付けてください（速い方が多くの処理を受け持ちます）。")
