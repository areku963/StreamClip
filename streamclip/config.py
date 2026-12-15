"""定数・パス解決・設定ファイルの読み書き。"""
import json
import os
import sys

CURRENT_VERSION = "v2.0.2"
GITHUB_REPO = "areku963/StreamClip"
APP_TITLE = f"StreamClip {CURRENT_VERSION}"

PREVIEW_W = 596
PREVIEW_H = 335

# 解析用フレーム解像度（縦横は歪ませて縮小し、テンプレートも同じ倍率で縮小する）
PIPE_W = 480
PIPE_H = 270
PIPE_FRAME_BYTES = PIPE_W * PIPE_H

TEMPLATE_MATCH_THRESHOLD = 0.65
VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".avi", ".webm")

# ---------------- 解析パラメータ（analysis.py が参照） ----------------
FULL_SCREEN_RATIO = 0.75        # テンプレートが動画の何割以上なら「全画面画像」とみなすか
CENTER_CROP_MARGIN = 0.20       # 全画面モードで追加する中央領域の余白割合
TEMPLATE_SCALES = (0.8, 0.9, 1.0, 1.1, 1.25)  # パーツ探索時の倍率
MIN_TEMPLATE_PX = 8             # 縮小後テンプレートの最小サイズ
FLAT_TEMPLATE_STD = 3.0         # これ未満の標準偏差は「無地テンプレート」扱い
FLAT_TEMPLATE_TOL = 40.0        # 無地テンプレートの許容誤差（輝度）
MATCH_EARLY_EXIT = 0.85         # この一致率に達したら残りのスケールを試さない
DIFF_SKIP_MATCH = 0.5           # これ以上ロード画面に似ているフレームは映像変化の計算から除外
GPU_FALLBACK_MIN_RATIO = 0.5    # GPUデコードが期待フレーム数のこの割合未満で止まったらCPUで再試行
LOADING_GAP_MIN_SEC = 2.5       # 一致が途切れてもこの秒数以内なら同じロード画面として継続
LOADING_GAP_INTERVAL_MULT = 3   # 上記の下限と「解析間隔×この値」の大きい方を使用
FAST_INTERVAL_MAX = 0.5         # この間隔以下では2回連続一致を要求（ノイズ対策）
MIN_CLIP_SEC = 1.0              # これより短い区間は作らない
AUDIO_NORM_PCT = 98.0           # 音量正規化の基準パーセンタイル
VIDEO_NORM_PCT = 95.0           # 映像変化正規化の基準パーセンタイル
SCORE_AUDIO_WEIGHT = 0.7        # 音声と映像を両方使うときの重み
SCORE_VIDEO_WEIGHT = 0.3
SEG_TOP_PCT = 80.0              # 区間内の上位パーセンタイル（盛り上がりの持続を見る）
SEG_WEIGHT_TOP = 0.5            # 点数 = 上位値×0.5 + 最高値×0.3 + 平均×0.2
SEG_WEIGHT_PEAK = 0.3
SEG_WEIGHT_AVG = 0.2

# ---------------- VAD（発話検出）----------------
# Silero VAD は faster-whisper に同梱されたものを使う（追加の依存ライブラリなし）
VAD_THRESHOLD = 0.5             # 発話確率のしきい値
VAD_MIN_SPEECH_MS = 250         # これより短い発話は無視
VAD_MIN_SILENCE_MS = 300        # これより短い無音は発話の途切れとみなさない
VAD_SPEECH_PAD_MS = 100         # 発話区間の前後に足す余白
VAD_CHUNK_SEC = 600             # 長時間配信を分割して処理する単位（メモリ節約）
VAD_SKIP_MIN_SPEECH_SEC = 1.0   # クリップ内の発話がこの秒数未満なら字幕生成をスキップ
# 採点の重み（有効な項目だけで正規化される）。VAD オフ時は従来どおり 音声0.7 / 映像0.3
SCORE_WEIGHTS = {"audio": 0.7, "video": 0.3}
SCORE_WEIGHTS_VAD = {"audio": 0.4, "video": 0.2, "speech": 0.4}

# ---------------- Premiere Pro 用 XML ----------------
XML_PATHURL_STYLE = "premiere"  # "premiere": file://localhost/C%3a/... / "rfc8089": file:///C:/...
XML_MAX_AUDIO_TRACKS = 2        # 配置する音声トラック数の上限（ステレオまで）
XML_DEFAULT_SAMPLE_RATE = 48000 # 音声情報が取れなかった場合の既定値
XML_NTSC_TIMEBASES = (24, 30, 48, 60, 120)  # x*1000/1001 のとき ntsc=TRUE とする

# ---------------- UI ----------------
PREVIEW_AUDIO_LATENCY = 0.25    # ffplay の音声が出始めるまでの目安（秒）
PREVIEW_CONTEXT_SEC = 3.0       # 区間の頭/尾・波形ダブルクリックで再生する前後の秒数
LOADING_CONTEXT_SEC = 1.5       # ロード画面候補の確認再生で前後に足す秒数
SUBS_DEBOUNCE_MS = 400          # 字幕編集欄の反映待ち時間
STALE_TEMP_MAX_AGE_SEC = 24 * 3600  # これより古い streamclip_* 一時ファイルは起動時に掃除

# ---------------- プロジェクトファイル ----------------
PROJECT_FORMAT = "streamclip-project"
PROJECT_FORMAT_VERSION = 1

LAYOUTS = [
    ("landscape", "横長 16:9（元比率のまま高速書き出し）"),
    ("blur", "縦長 9:16（ぼかし背景＋中央に16:9配置）"),
    ("crop", "縦長 9:16（中央クロップ・全画面拡大）"),
]
SPEED_MODES = [
    ("超高速 (1.0秒間隔)", 1.0),
    ("高速 (0.5秒間隔)", 0.5),
    ("高精度 (0.2秒間隔)", 0.2),
]
WHISPER_MODELS = [
    ("tiny (最速・軽量)", "tiny"),
    ("base (標準・高速)", "base"),
    ("small (高精度)", "small"),
    ("medium (超高精度)", "medium"),
    ("large-v3-turbo (最高精度・高速)", "large-v3-turbo"),
]


# クリップごとの字幕モード（書き出し画面のドロップダウン）
SUB_MODES = [
    ("sub", "字幕あり"),
    ("nosub", "字幕なし"),
    ("both", "両方（2本）"),
]
# Premiere Pro 用 XML の書式
XML_PROFILES = [
    ("premiere", "Premiere形式（標準）"),
    ("simple", "簡易（読み込めない時に試す）"),
]
XML_PATHURL_STYLES = [
    ("premiere", "file://localhost/C%3a/…（Premiere形式）"),
    ("rfc8089", "file:///C:/…（標準形式）"),
]


def label_to_key(table, label, default):
    for key, text in table:
        if text == label:
            return key
    return default


def key_to_label(table, key, default_index=0):
    for k, text in table:
        if k == key:
            return text
    return table[default_index][1]


def layout_key(label: str) -> str:
    for key, text in LAYOUTS:
        if text == label:
            return key
    return "landscape"


def speed_interval(label: str) -> float:
    for text, sec in SPEED_MODES:
        if text == label:
            return sec
    return 1.0


def whisper_name(label: str) -> str:
    for text, name in WHISPER_MODELS:
        if text == label:
            return name
    return "base"


def get_app_dir() -> str:
    if getattr(sys, "frozen", False):
        return os.path.dirname(sys.executable)
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resource_path(relative_path: str) -> str:
    """exe と同じフォルダを優先し、なければ PyInstaller の展開先を探す。"""
    local = os.path.join(get_app_dir(), relative_path)
    if os.path.exists(local):
        return local
    base = getattr(sys, "_MEIPASS", get_app_dir())
    return os.path.join(base, relative_path)


def settings_path() -> str:
    d = get_app_dir()
    try:
        probe = os.path.join(d, ".sc_write_test")
        with open(probe, "w"):
            pass
        os.remove(probe)
        return os.path.join(d, "streamclip_settings.json")
    except OSError:
        base = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "StreamClip")
        os.makedirs(base, exist_ok=True)
        return os.path.join(base, "streamclip_settings.json")


def load_settings() -> dict:
    p = settings_path()
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            pass
    return {}


def save_settings(data: dict) -> None:
    try:
        with open(settings_path(), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def setup_dll_paths() -> None:
    """同梱/pip導入された CUDA DLL (cuBLAS, cuDNN) を検索パスに追加する。"""
    # CUDA の GPU 番号を nvidia-smi と同じ（PCI バス順）にそろえる。性能の違う GPU を番号で選ぶ時に取り違えない。
    # CUDA を初期化する前に設定する必要がある。FFmpeg など子プロセスにも引き継がれる。
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if sys.platform != "win32":
        return
    roots = []
    exe_dir = get_app_dir()
    roots.append(os.path.join(exe_dir, "nvidia"))
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(os.path.join(meipass, "nvidia"))
    try:
        import nvidia  # type: ignore
        roots.extend(list(getattr(nvidia, "__path__", [])))
    except Exception:
        pass
    for root in roots:
        if not os.path.isdir(root):
            continue
        for cur, _dirs, files in os.walk(root):
            if any(f.lower().endswith(".dll") for f in files):
                try:
                    os.add_dll_directory(cur)
                except Exception:
                    pass
                os.environ["PATH"] = cur + os.pathsep + os.environ.get("PATH", "")
