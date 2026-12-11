"""解析結果（動画情報・ロード画面・点数・クリップ・字幕）のプロジェクト保存/読み込み。"""
import json
import math
import os
import time

import numpy as np

from .config import CURRENT_VERSION, PROJECT_FORMAT, PROJECT_FORMAT_VERSION
from .models import Clip, VideoInfo

MAX_SCORES = 5_000_000


class ProjectError(Exception):
    """利用者にそのまま見せられる日本語メッセージを持つ例外。"""


def _file_stat(path: str):
    try:
        st = os.stat(path)
        return {"size": st.st_size, "mtime": st.st_mtime}
    except OSError:
        return {"size": None, "mtime": None}


def save_project(path: str, video: VideoInfo, template_path: str, loadings, scores, clips, extra=None) -> None:
    """一時ファイルに書いてから置き換えるので、保存中に失敗しても既存ファイルを壊さない。"""
    tpl = {"path": template_path or "", "name": os.path.basename(template_path or "")}
    tpl.update(_file_stat(template_path) if template_path else {})
    data = {
        "format": PROJECT_FORMAT,
        "version": PROJECT_FORMAT_VERSION,
        "app_version": CURRENT_VERSION,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "video": {**video.to_dict(), **_file_stat(video.path)},
        "template": tpl,
        "loadings": [[float(a), float(b)] for a, b in loadings],
        "scores": [round(float(x), 3) for x in scores],
        "clips": [c.to_dict() for c in clips],
        "extra": extra or {},
    }
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        os.replace(tmp, path)
    except OSError as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise ProjectError(f"プロジェクトを保存できませんでした:\n{e}") from e


def load_project(path: str) -> dict:
    """戻り値: {video, template_path, loadings, scores, clips, extra, warnings}。
    不正・欠落があれば ProjectError（日本語メッセージ）。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as e:
        raise ProjectError(f"ファイルを開けませんでした:\n{e}") from e
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ProjectError("StreamClip のプロジェクトファイルではありません（JSONとして読めません）。") from e

    if not isinstance(data, dict) or data.get("format") != PROJECT_FORMAT:
        raise ProjectError("StreamClip のプロジェクトファイルではありません。")
    ver = data.get("version")
    if not isinstance(ver, int) or ver < 1:
        raise ProjectError("プロジェクトのバージョン情報が不正です。")
    if ver > PROJECT_FORMAT_VERSION:
        raise ProjectError(f"このプロジェクトは新しい StreamClip（形式 v{ver}）で保存されています。アプリを更新してください。")

    try:
        vd = data.get("video")
        video = VideoInfo.from_dict(vd)
        if video.duration <= 0 or video.width <= 0 or video.height <= 0 or video.fps <= 0:
            raise ValueError("動画情報の値が不正です")

        loadings = []
        for item in data.get("loadings", []):
            if not (isinstance(item, (list, tuple)) and len(item) == 2):
                raise ValueError("ロード画面データが不正です")
            a, b = float(item[0]), float(item[1])
            if not (math.isfinite(a) and math.isfinite(b)) or a < 0 or b <= a:
                raise ValueError("ロード画面の時刻が不正です")
            loadings.append((a, b))

        raw_scores = data.get("scores", [])
        if not isinstance(raw_scores, list) or len(raw_scores) > MAX_SCORES:
            raise ValueError("点数データが不正です")
        scores = np.asarray(raw_scores, dtype=np.float32)
        if len(scores) and not np.all(np.isfinite(scores)):
            raise ValueError("点数データに不正な値があります")

        clips_raw = data.get("clips", [])
        if not isinstance(clips_raw, list):
            raise ValueError("クリップデータが不正です")
        clips = [Clip.from_dict(c) for c in clips_raw]
        for c in clips:
            if c.end > video.duration + 1.0:
                raise ValueError("クリップが動画の長さを超えています")
    except (ValueError, TypeError) as e:
        raise ProjectError(f"プロジェクトファイルの内容が壊れています:\n{e}") from e

    if not os.path.isfile(video.path):
        raise ProjectError(f"元の動画ファイルが見つかりません:\n{video.path}\n"
                           "動画を保存時の場所に戻してから、もう一度読み込んでください。")

    warnings = []
    saved_size = (vd or {}).get("size")
    now_size = _file_stat(video.path)["size"]
    if isinstance(saved_size, int) and now_size is not None and saved_size != now_size:
        warnings.append("動画ファイルのサイズが保存時と異なります。区間や点数がずれている可能性があります。")

    tpl = data.get("template") if isinstance(data.get("template"), dict) else {}
    tpath = tpl.get("path") if isinstance(tpl.get("path"), str) else ""
    return {"video": video, "template_path": tpath, "loadings": loadings, "scores": scores,
            "clips": clips, "extra": data.get("extra") if isinstance(data.get("extra"), dict) else {},
            "warnings": warnings}
