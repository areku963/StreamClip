import os
# Windows環境でのsubprocess文字コードエラー(cp932)を防止
os.environ["PYTHONUTF8"] = "1"

import time
import json
import subprocess
import sys
import threading
import tempfile
import shutil
import re
import webbrowser
from pathlib import Path
from tkinter import filedialog, messagebox
from PIL import Image
import customtkinter as ctk

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from tkinterdnd2 import TkinterDnD, DND_FILES
    DND_AVAILABLE = True
except ImportError:
    DND_AVAILABLE = False

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

# --- AI Whisper の読み込み（DLL不足等のOSErrorも含めて安全にキャッチ） ---
WHISPER_AVAILABLE = False
WHISPER_ERROR_DETAIL = ""
try:
    import whisper
    import torch
    WHISPER_AVAILABLE = True
except Exception as e:
    WHISPER_AVAILABLE = False
    WHISPER_ERROR_DETAIL = str(e)

# =====================================================
# バージョン・自動アップデート設定
# =====================================================
CURRENT_VERSION = "v1.0.1"
REPO_OWNER = "areku963"
REPO_NAME = "StreamClip"

# 追加コンポーネントの公式ダウンロードURL
VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
FFMPEG_DOWNLOAD_URL = "https://ffmpeg.org/download.html"


def check_and_update():
    # PyInstallerでexe化されている場合のみ実行
    if not getattr(sys, 'frozen', False) or not REQUESTS_AVAILABLE:
        return

    current_exe = sys.executable
    old_exe = current_exe + ".old"
    if os.path.exists(old_exe):
        try:
            os.remove(old_exe)
        except Exception:
            pass

    try:
        headers = {"Accept": "application/vnd.github.v3+json"}
        api_url = f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/releases/latest"
        response = requests.get(api_url, headers=headers, timeout=5)
        if response.status_code == 200:
            data = response.json()
            latest_version = data.get("tag_name")
            if latest_version and latest_version != CURRENT_VERSION:
                for asset in data.get("assets", []):
                    if asset["name"].endswith(".exe"):
                        download_url = asset.get("browser_download_url") or asset["url"]
                        os.rename(current_exe, old_exe)
                        dl_res = requests.get(download_url, stream=True, timeout=60)
                        dl_res.raise_for_status()
                        with open(current_exe, 'wb') as f:
                            for chunk in dl_res.iter_content(chunk_size=8192):
                                if chunk:
                                    f.write(chunk)
                        # PyInstallerの一時展開パス環境変数をクリアして新exeを起動
                        for k in list(os.environ.keys()):
                            if k.upper().startswith('_MEI') or k.upper() in ['TCL_LIBRARY', 'TK_LIBRARY']:
                                os.environ.pop(k, None)
                        os.startfile(current_exe)
                        sys.exit()
    except Exception:
        # ダウンロード途中で失敗した場合は元のexeに復元
        if os.path.exists(old_exe) and not os.path.exists(current_exe):
            try:
                os.rename(old_exe, current_exe)
            except Exception:
                pass


# アプリ起動時に自動更新をチェック
check_and_update()

CONFIG_DIR = os.path.join(Path.home(), ".streamclip")
os.makedirs(CONFIG_DIR, exist_ok=True)
CONFIG_FILE = os.path.join(CONFIG_DIR, "settings.json")


class FastMatchDetector:
    COARSE_INTERVAL = 2.0
    FINE_INTERVAL = 0.2
    DARK_THRESHOLD = 45.0
    MATCH_THRESHOLD = 0.75
    FINE_WINDOW_BEFORE = 4.0
    FINE_WINDOW_AFTER = 4.0
    EVENT_GAP_TOLERANCE = 0.6
    PROCESS_WIDTH = 480

    def _get_video_info(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("動画を開けませんでした。")
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration = total_frames / fps if fps > 0 else 0.0
        cap.release()
        return width, height, duration

    def _is_dark_frame(self, image):
        if image is None or image.size == 0:
            return False
        return float(np.mean(image)) < self.DARK_THRESHOLD

    def _is_loading_frame(self, image, template):
        if image is None or image.size == 0:
            return False, 0.0
        if float(np.mean(image)) >= self.DARK_THRESHOLD:
            return False, 0.0
        th, tw = template.shape[:2]
        ih, iw = image.shape[:2]
        if th > ih or tw > iw:
            return False, 0.0
        result = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        score = float(cv2.minMaxLoc(result)[1])
        return score >= self.MATCH_THRESHOLD, score

    def _merge_windows(self, candidate_times, video_duration):
        windows = []
        for sec in sorted(candidate_times):
            start = max(0.0, sec - self.FINE_WINDOW_BEFORE)
            end = min(video_duration, sec + self.FINE_WINDOW_AFTER)
            if windows and start <= windows[-1][1]:
                windows[-1] = (windows[-1][0], max(windows[-1][1], end))
            else:
                windows.append((start, end))
        return windows

    def _stream_ffmpeg_frames(self, video_path, fps_str, start_sec=None, duration_sec=None, use_gpu=False):
        hwaccel = ["-hwaccel", "cuda"] if use_gpu else []
        ss_args = ["-ss", str(start_sec)] if start_sec is not None else []
        t_args = ["-t", str(duration_sec)] if duration_sec is not None else []
        cmd = ["ffmpeg", "-y", "-loglevel", "error"] + hwaccel + ss_args + [
            "-i", video_path
        ] + t_args + [
            "-vf", f"fps={fps_str},scale={self.PROCESS_WIDTH}:-1",
            "-f", "image2pipe", "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-"
        ]
        creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            creationflags=creationflags, bufsize=10**8
        )
        return proc

    def detect(self, video_path, use_gpu=False, use_black=True, use_loading=True, progress_callback=None, cancel_check=None):
        orig_w, orig_h, video_duration = self._get_video_info(video_path)
        if video_duration <= 0:
            return []
        orig_w, orig_h = max(1, orig_w), max(1, orig_h)
        process_w = self.PROCESS_WIDTH
        process_h = int(orig_h * (process_w / orig_w))
        process_h = process_h if process_h % 2 == 0 else process_h + 1
        frame_size = process_w * process_h * 3

        template = None
        if use_loading:
            base_dir = getattr(sys, '_MEIPASS', os.path.dirname(os.path.abspath(__file__)))
            template_path = os.path.join(base_dir, "loading_template.png")
            if not video_path or cv2 is None or np is None or not os.path.exists(template_path):
                if progress_callback:
                    progress_callback(1, 1.0, "ファイル不足")
                return []
            with open(template_path, "rb") as f:
                img_array = np.frombuffer(f.read(), dtype=np.uint8)
            template = cv2.imdecode(img_array, cv2.IMREAD_GRAYSCALE)
            scale = process_w / orig_w
            template = cv2.resize(template, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        candidate_times = []
        if use_black:
            if progress_callback:
                progress_callback(1, 0.0, "第1段階(粗探)...")
            coarse_fps = 1.0 / self.COARSE_INTERVAL
            proc = self._stream_ffmpeg_frames(video_path, fps_str=str(coarse_fps), use_gpu=use_gpu)
            frame_idx = 0
            expected_total_frames = max(1, int(video_duration * coarse_fps))
            while True:
                if cancel_check and cancel_check():
                    proc.kill()
                    raise InterruptedError("処理がキャンセルされました。")
                raw_frame = proc.stdout.read(frame_size)
                if len(raw_frame) != frame_size:
                    break
                image = np.frombuffer(raw_frame, dtype=np.uint8).reshape((process_h, process_w, 3))
                gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                if self._is_dark_frame(gray_image):
                    candidate_times.append(frame_idx * self.COARSE_INTERVAL)
                frame_idx += 1
                if progress_callback and frame_idx % 5 == 0:
                    progress_callback(1, min(1.0, frame_idx / expected_total_frames), f"第1段階: {frame_idx}/{expected_total_frames}")
            proc.stdout.close()
            proc.wait()
            if progress_callback:
                progress_callback(1, 1.0, "第1段階完了")
        else:
            if progress_callback:
                progress_callback(1, 1.0, "スキップ (オフ)")
            candidate_times = list(np.arange(0, video_duration, self.COARSE_INTERVAL))

        if not candidate_times:
            return []

        events = []
        if use_loading:
            windows = self._merge_windows(candidate_times, video_duration)
            fine_matches = []
            fine_fps = 1.0 / self.FINE_INTERVAL
            for index, (window_start, window_end) in enumerate(windows):
                if progress_callback:
                    progress_callback(2, index / len(windows), f"第2段階: ({index + 1}/{len(windows)})")
                duration_sec = max(0.0, window_end - window_start)
                proc_fine = self._stream_ffmpeg_frames(video_path, fps_str=str(fine_fps), start_sec=window_start, duration_sec=duration_sec, use_gpu=use_gpu)
                fine_idx = 0
                while True:
                    if cancel_check and cancel_check():
                        proc_fine.kill()
                        raise InterruptedError("処理がキャンセルされました。")
                    raw_frame = proc_fine.stdout.read(frame_size)
                    if len(raw_frame) != frame_size:
                        break
                    image = np.frombuffer(raw_frame, dtype=np.uint8).reshape((process_h, process_w, 3))
                    gray_image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                    matched, score = self._is_loading_frame(gray_image, template)
                    if matched:
                        sec = min(window_end, window_start + fine_idx * self.FINE_INTERVAL)
                        fine_matches.append((sec, score))
                    fine_idx += 1
                proc_fine.stdout.close()
                proc_fine.wait()
            events = self._build_loading_events(fine_matches, video_duration)
            if progress_callback:
                progress_callback(2, 1.0, "第2段階完了")
        else:
            if progress_callback:
                progress_callback(2, 1.0, "スキップ (オフ)")
            fine_matches = [(t, 1.0) for t in candidate_times]
            original_tol = self.EVENT_GAP_TOLERANCE
            self.EVENT_GAP_TOLERANCE = self.COARSE_INTERVAL + 0.5
            events = self._build_loading_events(fine_matches, video_duration)
            self.EVENT_GAP_TOLERANCE = original_tol

        return events

    def _make_event(self, frames, video_duration):
        start = frames[0][0]
        end = min(video_duration, frames[-1][0] + self.FINE_INTERVAL)
        return {"start": float(start), "end": float(max(start, end)), "score": float(max(score for _, score in frames) * 100.0)}

    def _build_loading_events(self, matches, video_duration):
        if not matches:
            return []
        unique = {}
        for sec, score in matches:
            key = round(sec, 2)
            unique[key] = max(score, unique.get(key, 0.0))
        ordered = sorted((sec, score) for sec, score in unique.items())
        events, current = [], [ordered[0]]
        for item in ordered[1:]:
            if item[0] - current[-1][0] <= self.EVENT_GAP_TOLERANCE:
                current.append(item)
            else:
                events.append(self._make_event(current, video_duration))
                current = [item]
        events.append(self._make_event(current, video_duration))
        return events


# ==========================================
# GUI Application
# ==========================================
if DND_AVAILABLE:
    class CustomTkDnD(ctk.CTk, TkinterDnD.DnDWrapper):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.TkdndVersion = TkinterDnD._require(self)
else:
    class CustomTkDnD(ctk.CTk):
        pass


class StreamClipApp(CustomTkDnD):
    def __init__(self):
        super().__init__()
        self.title(f"StreamClip {CURRENT_VERSION} - 全編自動テロップ対応版")
        self.geometry("1250x850")
        self.minsize(1100, 750)
        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("blue")

        self.video_path = None
        self.settings = self.load_settings()
        self.clips = []
        self.sorted_clips = []
        self.sort_var = ctk.StringVar(value="時間順")

        self.tab3_rows = []
        self.tab4_rows = []
        self.current_focused_idx = 0

        self.dynamic_bars = {}
        self.cancel_flag = False

        self._preview_request_id = 0

        self.ffmpeg_available = bool(shutil.which("ffmpeg"))
        self.ffplay_available = bool(shutil.which("ffplay"))

        self.build_ui()
        self.apply_saved_settings()

        self.bind("<Up>", self.on_up_key)
        self.bind("<Down>", self.on_down_key)
        self.bind("<space>", self.on_space_key)

    def open_vc_redist_download(self):
        if messagebox.askyesno(
            "AI文字起こし用コンポーネントの入手",
            "AI文字起こし機能（Whisper）を利用するには、Microsoft公式の「Visual C++ 再頒布可能パッケージ (x64)」が必要です。\n\n"
            "「はい」を押すとブラウザが開き、公式インストーラー（vc_redist.x64.exe）のダウンロードが始まります。\n"
            "インストール完了後、このアプリを再起動するとAIテロップ機能が使えるようになります。\n\n"
            "ダウンロードページを開きますか？"
        ):
            webbrowser.open(VC_REDIST_URL)

    def open_ffmpeg_guide(self):
        if messagebox.askyesno(
            "FFmpeg（動画解析・書き出し機能）の入手",
            "動画のハイライト自動解析や切り抜き書き出しを行うには「FFmpeg」が必要です。\n"
            "（同梱の『はじめに_お読みください.txt』にも詳しい導入手順を記載しています）\n\n"
            "「はい」を押すとブラウザでFFmpeg公式ダウンロードページを開きます。\n"
            "導入後、このアプリを再起動してください。\n\n"
            "公式ページを開きますか？"
        ):
            webbrowser.open(FFMPEG_DOWNLOAD_URL)

    def ensure_ffmpeg_ready(self):
        self.ffmpeg_available = bool(shutil.which("ffmpeg"))
        if not self.ffmpeg_available:
            self.open_ffmpeg_guide()
            return False
        return True

    def load_settings(self):
        ds = {"use_gpu": False, "ai_model": "base", "export_mode": "正確"}
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                    ds.update(json.load(f))
            except Exception:
                pass
        return ds

    def save_settings(self):
        try:
            with open(CONFIG_FILE, "w", encoding="utf-8") as f:
                json.dump(self.settings, f, ensure_ascii=False, indent=4)
        except Exception:
            pass

    def _is_text_focused(self):
        fw = self.focus_get()
        return fw and fw.winfo_class() in ('Text', 'Entry')

    def on_up_key(self, event):
        if self._is_text_focused() or not self.sorted_clips:
            return
        self.current_focused_idx = max(0, self.current_focused_idx - 1)
        self.update_list_focus()

    def on_down_key(self, event):
        if self._is_text_focused() or not self.sorted_clips:
            return
        self.current_focused_idx = min(len(self.sorted_clips) - 1, self.current_focused_idx + 1)
        self.update_list_focus()

    def on_space_key(self, event):
        if self._is_text_focused() or not self.sorted_clips:
            return
        t = self.tabview.get()
        if 0 <= self.current_focused_idx < len(self.sorted_clips):
            if t == "3. AIテロップエディタ":
                v = self.sorted_clips[self.current_focused_idx]["telop_var"]
                v.set(not v.get())
                self.on_down_key(None)
            elif t == "4. 結果確認・書き出し":
                v = self.sorted_clips[self.current_focused_idx]["export_var"]
                v.set(not v.get())
                self.on_down_key(None)

    def set_focus_by_mouse(self, idx):
        self.current_focused_idx = idx
        self.update_list_focus()

    def update_list_focus(self):
        t = self.tabview.get()
        for r in self.tab3_rows:
            r.configure(fg_color="transparent")
        for r in self.tab4_rows:
            r.configure(fg_color="transparent")
        if 0 <= self.current_focused_idx < len(self.sorted_clips):
            hc = "#3a4a5a"
            if t == "3. AIテロップエディタ" and self.tab3_rows:
                self.tab3_rows[self.current_focused_idx].configure(fg_color=hc)
            elif t == "4. 結果確認・書き出し" and self.tab4_rows:
                self.tab4_rows[self.current_focused_idx].configure(fg_color=hc)
            clip = self.sorted_clips[self.current_focused_idx]
            self.update_preview_thumbnail(self.video_path, clip["start"])

    def build_ui(self):
        self.grid_columnconfigure(0, weight=7)
        self.grid_columnconfigure(1, weight=3)
        self.grid_rowconfigure(0, weight=1)

        self.tabview = ctk.CTkTabview(self, command=self.update_list_focus)
        self.tabview.grid(row=0, column=0, padx=(20, 10), pady=20, sticky="nsew")
        self.tab_load = self.tabview.add("1. 動画読込・設定")
        self.tab_detect = self.tabview.add("2. 解析・検出")
        self.tab_telop = self.tabview.add("3. AIテロップエディタ")
        self.tab_export = self.tabview.add("4. 結果確認・書き出し")

        self.build_tab_load()
        self.build_tab_detect()
        self.build_tab_telop()
        self.build_tab_export()

        self.sidebar = ctk.CTkFrame(self, corner_radius=10)
        self.sidebar.grid(row=0, column=1, padx=(10, 20), pady=20, sticky="nsew")
        self.build_sidebar()

    def build_tab_load(self):
        df = ctk.CTkFrame(self.tab_load, height=200, corner_radius=15, fg_color="#2b2b2b")
        df.pack(fill="x", padx=40, pady=(30, 20))
        df.pack_propagate(False)
        ctk.CTkLabel(df, text="📁", font=("Yu Gothic UI", 48)).pack(pady=(40, 10))
        dnd_t = "ここに動画をドラッグ＆ドロップ\nまたはクリックして選択" if DND_AVAILABLE else "ここをクリックして動画を選択"
        self.video_label = ctk.CTkLabel(df, text=dnd_t, font=("Yu Gothic UI", 14))
        self.video_label.pack()
        df.bind("<Button-1>", lambda e: self.select_video_click())
        self.video_label.bind("<Button-1>", lambda e: self.select_video_click())
        if DND_AVAILABLE:
            df.drop_target_register(DND_FILES)
            df.dnd_bind('<<Drop>>', self.on_drop_video)

        # --- 追加機能・動作環境ステータス表示パネル ---
        env_frame = ctk.CTkFrame(self.tab_load, corner_radius=12, fg_color="#252526")
        env_frame.pack(fill="x", padx=40, pady=(10, 20))

        ctk.CTkLabel(
            env_frame,
            text="🛠️ 動作環境・追加機能のセットアップ状況（必要な機能だけ導入できます）",
            font=("Yu Gothic UI", 14, "bold")
        ).pack(anchor="w", padx=20, pady=(15, 10))

        # 1. FFmpeg ステータス
        ff_row = ctk.CTkFrame(env_frame, fg_color="transparent")
        ff_row.pack(fill="x", padx=20, pady=5)
        if self.ffmpeg_available:
            ctk.CTkLabel(
                ff_row,
                text="✅ 動画切り抜き・書き出しエンジン (FFmpeg)：利用可能",
                font=("Yu Gothic UI", 13),
                text_color="#4ade80"
            ).pack(side="left")
        else:
            ctk.CTkLabel(
                ff_row,
                text="⚠️ 動画切り抜き・書き出しエンジン (FFmpeg)：未導入",
                font=("Yu Gothic UI", 13),
                text_color="#facc15"
            ).pack(side="left")
            ctk.CTkButton(
                ff_row,
                text="📥 入手方法を見る",
                width=140,
                height=28,
                fg_color="#b45309",
                hover_color="#92400e",
                command=self.open_ffmpeg_guide
            ).pack(side="right")

        # 2. AI文字起こし (Whisper / Visual C++ 再頒布可能パッケージ) ステータス
        ai_row = ctk.CTkFrame(env_frame, fg_color="transparent")
        ai_row.pack(fill="x", padx=20, pady=(5, 15))
        if WHISPER_AVAILABLE:
            ctk.CTkLabel(
                ai_row,
                text="✅ AI自動テロップ・文字起こしエンジン (Whisper)：利用可能",
                font=("Yu Gothic UI", 13),
                text_color="#4ade80"
            ).pack(side="left")
        else:
            ctk.CTkLabel(
                ai_row,
                text="⚠️ AI自動テロップ機能：追加部品（Visual C++ 再頒布可能パッケージ）が必要",
                font=("Yu Gothic UI", 13),
                text_color="#facc15"
            ).pack(side="left")
            ctk.CTkButton(
                ai_row,
                text="📥 公式DLを開く",
                width=140,
                height=28,
                fg_color="#0284c7",
                hover_color="#0369a1",
                command=self.open_vc_redist_download
            ).pack(side="right")

    def build_tab_detect(self):
        ctk.CTkLabel(self.tab_detect, text="使用する検出エンジン", font=("Yu Gothic UI", 16, "bold")).pack(pady=(20, 10), anchor="w", padx=40)
        self.use_black_var = ctk.BooleanVar(value=True)
        self.use_loading_var = ctk.BooleanVar(value=True)
        self.use_audio_var = ctk.BooleanVar(value=True)
        self.engine_gpu_var = ctk.BooleanVar(value=self.settings.get("use_gpu", False))

        ctk.CTkCheckBox(self.tab_detect, text="⬛ 1. 黒い画面検出", variable=self.use_black_var).pack(pady=8, anchor="w", padx=60)
        ctk.CTkCheckBox(self.tab_detect, text="🎯 2. LOADING画面検出", variable=self.use_loading_var).pack(pady=8, anchor="w", padx=60)
        ctk.CTkCheckBox(self.tab_detect, text="🔊 3. 音声盛り上がり解析", variable=self.use_audio_var).pack(pady=8, anchor="w", padx=60)
        ctk.CTkFrame(self.tab_detect, height=2, fg_color="#444444").pack(fill="x", padx=40, pady=15)
        ctk.CTkCheckBox(self.tab_detect, text="⚡ NVIDIA GPU (CUDA) を使用", variable=self.engine_gpu_var, command=self.update_settings).pack(pady=10, anchor="w", padx=60)

        self.start_btn = ctk.CTkButton(self.tab_detect, text="🔍 ハイライト解析スタート (不要シーンをカット)", height=45, font=("Yu Gothic UI", 14, "bold"), command=self.start_analysis)
        self.start_btn.pack(pady=(15, 10), padx=40, fill="x")

        self.skip_detect_btn = ctk.CTkButton(self.tab_detect, text="⏭️ 解析をスキップして動画全体に自動テロップ", height=45, fg_color="#2b825b", hover_color="#1e5c40", font=("Yu Gothic UI", 14, "bold"), command=self.skip_detection_to_telop)
        self.skip_detect_btn.pack(pady=10, padx=40, fill="x")

    def skip_detection_to_telop(self):
        if not self.video_path:
            messagebox.showwarning("警告", "まずは「1. 動画読込・設定」タブで動画を選択してください。")
            return

        try:
            cap = cv2.VideoCapture(self.video_path)
            if not cap.isOpened():
                raise RuntimeError("動画を開けませんでした。")
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            duration = total_frames / fps if fps > 0 else 0.0
            cap.release()

            if duration <= 0:
                raise ValueError("動画の長さを取得できませんでした。")

            self.clips = [{
                "start": 0.0,
                "end": duration,
                "original_index": 1,
                "is_full_video": True,
                "telop_var": ctk.BooleanVar(value=True),
                "export_var": ctk.BooleanVar(value=True)
            }]

            self.status_label.configure(text="動画全体を読み込みました。テロップ作成に進みます。")
            self.start_btn.configure(state="normal")
            self.export_btn.configure(state="normal")
            self.play_btn.configure(state="normal")

            self.render_clip_lists()
            self.tabview.set("3. AIテロップエディタ")

        except Exception as e:
            messagebox.showerror("エラー", f"エラーが発生しました:\n{str(e)}")

    def build_tab_telop(self):
        ctk.CTkLabel(self.tab_telop, text="AI テロップ自動生成", font=("Yu Gothic UI", 16, "bold")).pack(pady=(10, 5), anchor="w", padx=40)

        sf = ctk.CTkFrame(self.tab_telop, fg_color="transparent")
        sf.pack(fill="x", padx=40, pady=2)
        ctk.CTkLabel(sf, text="AIの賢さ:").grid(row=0, column=0, padx=5)
        self.ai_model_var = ctk.StringVar(value=self.settings.get("ai_model", "base"))
        mo = ["tiny (最速)", "base (標準)", "small (高精度)", "medium (超高精度)", "large (最高精度)"]
        ctk.CTkOptionMenu(sf, variable=self.ai_model_var, values=mo, command=self.update_settings).grid(row=0, column=1, padx=5)

        if not WHISPER_AVAILABLE:
            warn_banner = ctk.CTkFrame(self.tab_telop, fg_color="#3b2618", corner_radius=8)
            warn_banner.pack(fill="x", padx=40, pady=(8, 4))
            ctk.CTkLabel(
                warn_banner,
                text="⚠️ AI文字起こしを使うには「Microsoft Visual C++ 再頒布可能パッケージ」の追加が必要です。",
                font=("Yu Gothic UI", 12, "bold"),
                text_color="#fdba74"
            ).pack(side="left", padx=12, pady=8)
            ctk.CTkButton(
                warn_banner,
                text="📥 公式インストーラーをダウンロード",
                width=220,
                height=30,
                fg_color="#0284c7",
                hover_color="#0369a1",
                command=self.open_vc_redist_download
            ).pack(side="right", padx=12, pady=6)

        sortf = ctk.CTkFrame(self.tab_telop, fg_color="#333333", corner_radius=8)
        sortf.pack(fill="x", padx=40, pady=8)
        ctk.CTkLabel(sortf, text="並べ替え:").pack(side="left", padx=10, pady=5)
        ctk.CTkRadioButton(sortf, text="時間順", variable=self.sort_var, value="時間順", command=self.render_clip_lists).pack(side="left", padx=10)
        ctk.CTkRadioButton(sortf, text="🔥 盛り上がり順", variable=self.sort_var, value="盛り上がり順", command=self.render_clip_lists).pack(side="left", padx=10)

        self.clips_list_frame_tab3 = ctk.CTkScrollableFrame(self.tab_telop, height=130, label_text="文字起こしするクリップ")
        self.clips_list_frame_tab3.pack(fill="x", padx=40, pady=5)

        bf = ctk.CTkFrame(self.tab_telop, fg_color="transparent")
        bf.pack(fill="x", padx=40, pady=5)

        self.telop_btn = ctk.CTkButton(bf, text="✨ AIで自動文字起こし開始", height=40, font=("Yu Gothic UI", 13, "bold"), command=self.start_transcription)
        if not WHISPER_AVAILABLE:
            self.telop_btn.configure(state="disabled")
        self.telop_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self.telop_skip_btn = ctk.CTkButton(bf, text="⏭️ そのまま書き出しへ", height=40, font=("Yu Gothic UI", 13, "bold"), fg_color="#555555", hover_color="#333333", command=lambda: self.tabview.set("4. 結果確認・書き出し"))
        self.telop_skip_btn.pack(side="right", fill="x", expand=True, padx=(5, 0))

        self.telop_textbox = ctk.CTkTextbox(self.tab_telop, height=100, font=("Yu Gothic UI", 13))
        self.telop_textbox.pack(fill="both", expand=True, padx=40, pady=5)

    def build_tab_export(self):
        ctk.CTkLabel(self.tab_export, text="出力設定と書き出し", font=("Yu Gothic UI", 16, "bold")).pack(pady=(10, 5), anchor="w", padx=40)

        mf = ctk.CTkFrame(self.tab_export, fg_color="transparent")
        mf.pack(fill="x", padx=40, pady=5)
        ctk.CTkLabel(mf, text="切り抜き精度:").pack(side="left", padx=(0, 10))
        self.export_mode_var = ctk.StringVar(value=self.settings.get("export_mode", "正確"))
        ctk.CTkRadioButton(mf, text="正確 (再エンコード)", variable=self.export_mode_var, value="正確", command=self.update_settings).pack(side="left", padx=10)
        ctk.CTkRadioButton(mf, text="高速 (無劣化ズレあり)", variable=self.export_mode_var, value="高速", command=self.update_settings).pack(side="left", padx=10)

        subf = ctk.CTkFrame(self.tab_export, fg_color="transparent")
        subf.pack(fill="x", padx=40, pady=5)
        ctk.CTkLabel(subf, text="テロップ・字幕:").pack(side="left", padx=(0, 10))
        self.export_srt_var = ctk.BooleanVar(value=True)
        self.burn_srt_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(subf, text="SRTファイル出力", variable=self.export_srt_var).pack(side="left", padx=10)
        ctk.CTkCheckBox(subf, text="動画に直接焼き付ける (再エンコード必須)", variable=self.burn_srt_var).pack(side="left", padx=10)

        self.clips_list_frame_tab4 = ctk.CTkScrollableFrame(self.tab_export, height=200, label_text="書き出すクリップを選択")
        self.clips_list_frame_tab4.pack(fill="both", expand=True, padx=40, pady=10)

        self.export_btn = ctk.CTkButton(self.tab_export, text="🎬 チェックしたクリップを書き出す", height=50, font=("Yu Gothic UI", 16, "bold"), command=self.start_export, state="disabled")
        self.export_btn.pack(pady=20, padx=40, fill="x")

    def build_sidebar(self):
        self.preview_label = ctk.CTkLabel(self.sidebar, text="NO VIDEO", fg_color="black", height=180, width=320, corner_radius=5)
        self.preview_label.pack(padx=20, pady=(20, 10))

        self.play_btn = ctk.CTkButton(self.sidebar, text="▶ クリップを再生 (プレビュー)", font=("Yu Gothic UI", 12, "bold"), command=self.play_current_clip, state="disabled")
        self.play_btn.pack(pady=(0, 15), padx=20, fill="x")

        self.bars_frame = ctk.CTkFrame(self.sidebar, fg_color="transparent")
        self.bars_frame.pack(fill="x", padx=10, pady=5)

        self.status_label = ctk.CTkLabel(self.sidebar, text="待機中...", font=("Yu Gothic UI", 12), text_color="#aaaaaa")
        self.status_label.pack(pady=5)

        self.cancel_btn = ctk.CTkButton(self.sidebar, text="🛑 処理をキャンセル", fg_color="#aa0000", hover_color="#880000", font=("Yu Gothic UI", 14, "bold"), command=self.cancel_process)
        self.cancel_btn.pack(pady=15, padx=20, fill="x")
        self.cancel_btn.pack_forget()

    def cancel_process(self):
        if messagebox.askyesno("確認", "現在の処理をキャンセルしますか？"):
            self.cancel_flag = True
            self.status_label.configure(text="キャンセルしています...")
            self.cancel_btn.configure(state="disabled")

    def show_cancel_button(self):
        self.cancel_flag = False
        self.cancel_btn.configure(state="normal")
        self.cancel_btn.pack(side="bottom", pady=15, padx=20, fill="x")

    def hide_cancel_button(self):
        self.cancel_btn.pack_forget()

    def setup_progress_bars(self, bar_configs):
        for widget in self.bars_frame.winfo_children():
            widget.destroy()
        self.dynamic_bars.clear()
        for bar_id, title in bar_configs:
            lbl = ctk.CTkLabel(self.bars_frame, text=f"{title} 0%", font=("Yu Gothic UI", 12))
            lbl.pack(pady=(5, 0), anchor="w", padx=10)
            bar = ctk.CTkProgressBar(self.bars_frame)
            bar.set(0)
            bar.pack(fill="x", padx=10, pady=(0, 10))
            self.dynamic_bars[bar_id] = {"label": lbl, "bar": bar, "title": title}

    def update_progress_stage(self, stage_id, percent, text):
        sp = max(0.0, min(float(percent), 1.0))
        pct_text = f"{int(sp * 100)}%"

        def _u():
            if stage_id in self.dynamic_bars:
                bi = self.dynamic_bars[stage_id]
                bi["bar"].set(sp)
                bi["label"].configure(text=f"{bi['title']} {pct_text}")
            self.status_label.configure(text=text)

        self.after(0, _u)

    def apply_saved_settings(self):
        if hasattr(self, 'engine_gpu_var'):
            self.engine_gpu_var.set(self.settings.get("use_gpu", False))
        if hasattr(self, 'export_mode_var'):
            self.export_mode_var.set(self.settings.get("export_mode", "正確"))
        sam = self.settings.get("ai_model", "base")
        if hasattr(self, 'ai_model_var'):
            for opt in ["tiny (最速)", "base (標準)", "small (高精度)", "medium (超高精度)", "large (最高精度)"]:
                if opt.startswith(sam):
                    self.ai_model_var.set(opt)
                    break

    def update_settings(self, *args):
        self.settings["use_gpu"] = self.engine_gpu_var.get()
        if hasattr(self, 'ai_model_var'):
            self.settings["ai_model"] = self.ai_model_var.get().split(" ")[0]
        if hasattr(self, 'export_mode_var'):
            self.settings["export_mode"] = self.export_mode_var.get()
        self.save_settings()

    def select_video_click(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.mkv *.mov *.avi *.webm")])
        if path:
            self.load_video(path)

    def on_drop_video(self, event):
        files = self.tk.splitlist(event.data)
        if files:
            self.load_video(files[0])

    def load_video(self, path):
        self.video_path = path
        self.update_preview_thumbnail(path, 10.0)
        self.tabview.set("2. 解析・検出")

    def update_preview_thumbnail(self, video_path, time_sec=10.0):
        self._preview_request_id += 1
        req_id = self._preview_request_id

        def _task():
            if cv2 is None:
                return
            cap = cv2.VideoCapture(video_path)
            cap.set(cv2.CAP_PROP_POS_MSEC, time_sec * 1000.0)
            ret, frame = cap.read()
            if not ret:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
            cap.release()

            if self._preview_request_id != req_id:
                return

            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img = Image.fromarray(frame_rgb)
                c_img = ctk.CTkImage(light_image=img, dark_image=img, size=(320, 180))
                self.after(0, lambda: self.preview_label.configure(image=c_img, text=""))

        threading.Thread(target=_task, daemon=True).start()

    def play_current_clip(self):
        if not self.sorted_clips or not self.video_path:
            return
        if not shutil.which("ffplay"):
            self.open_ffmpeg_guide()
            return

        clip = self.sorted_clips[self.current_focused_idx]
        start = clip["start"]
        duration = clip["end"] - start

        if clip.get("is_full_video"):
            title = "Preview - 全編再生"
        else:
            title = f"Preview - Clip {clip['original_index']}"

        cmd = ["ffplay", "-ss", str(start), "-t", str(duration), "-autoexit", "-window_title", title, "-x", "854", "-y", "480", self.video_path]
        subprocess.Popen(cmd, creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)

    def calculate_audio_score(self, video_path, start_sec, end_sec):
        duration = end_sec - start_sec
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-ss", str(start_sec), "-i", video_path, "-t", str(duration), "-vn", "-f", "f32le", "-ac", "1", "-ar", "16000", "-"]
        cf = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, creationflags=cf)
        raw_audio, _ = proc.communicate()
        if not raw_audio:
            return 0
        audio_data = np.frombuffer(raw_audio, dtype=np.float32)
        if len(audio_data) == 0:
            return 0
        rms = np.sqrt(np.mean(audio_data**2))
        return int(np.clip(rms * 500, 0, 100))

    def start_analysis(self):
        if not self.video_path:
            messagebox.showwarning("警告", "まずは「1. 動画読込・設定」タブで動画を選択してください。")
            return
        if not self.ensure_ffmpeg_ready():
            return
        if not self.use_black_var.get() and not self.use_loading_var.get():
            return
        self.start_btn.configure(state="disabled")

        stages = []
        if self.use_black_var.get():
            stages.append((1, "1. 黒い画面"))
        if self.use_loading_var.get():
            stages.append((2, "2. LOADING"))
        if self.use_audio_var.get():
            stages.append((3, "3. 音声解析"))

        self.setup_progress_bars(stages)
        self.show_cancel_button()

        ug, ub, ul, ua = self.engine_gpu_var.get(), self.use_black_var.get(), self.use_loading_var.get(), self.use_audio_var.get()
        threading.Thread(target=self.run_analysis_thread, args=(self.video_path, ug, ub, ul, ua), daemon=True).start()

    def run_analysis_thread(self, v_path, use_gpu, use_black, use_loading, use_audio):
        try:
            det = FastMatchDetector()
            highlights = det.detect(v_path, use_gpu, use_black, use_loading, self.update_progress_stage, lambda: self.cancel_flag)

            if self.cancel_flag:
                raise InterruptedError("キャンセルされました")

            self.clips = []
            le = sorted(highlights, key=lambda x: x["start"])
            for i in range(len(le) - 1):
                s, ns, ne = float(le[i]["start"]), float(le[i + 1]["start"]), float(le[i + 1]["end"])
                e = ns + max(0.0, ne - ns) * 0.5
                if e - s > 30:
                    self.clips.append({"start": s, "end": e})

            tc = len(self.clips)
            if use_audio:
                for i, clip in enumerate(self.clips):
                    if self.cancel_flag:
                        raise InterruptedError("キャンセルされました")
                    self.update_progress_stage(3, i / max(1, tc), f"音声解析中... ({i+1}/{tc})")
                    clip["audio_score"] = self.calculate_audio_score(v_path, clip["start"], clip["end"])
                    clip["original_index"] = i + 1
                    clip["telop_var"] = ctk.BooleanVar(value=True)
                    clip["export_var"] = ctk.BooleanVar(value=True)
                    clip["is_full_video"] = False
                self.update_progress_stage(3, 1.0, "音声解析完了")
            else:
                for i, clip in enumerate(self.clips):
                    clip["audio_score"], clip["original_index"] = 0, i + 1
                    clip["telop_var"], clip["export_var"] = ctk.BooleanVar(value=True), ctk.BooleanVar(value=True)
                    clip["is_full_video"] = False
            self.after(0, self.analysis_finished)
        except Exception as e:
            self.after(0, lambda msg=str(e): self.status_label.configure(text=f"エラー: {msg}"))
            self.after(0, lambda: self.start_btn.configure(state="normal"))
        finally:
            self.after(0, self.hide_cancel_button)

    def analysis_finished(self):
        self.status_label.configure(text="解析が完了しました！")
        self.start_btn.configure(state="normal")
        if self.clips:
            self.export_btn.configure(state="normal")
            self.play_btn.configure(state="normal")
            self.render_clip_lists()
            self.tabview.set("3. AIテロップエディタ")
        else:
            for w in self.clips_list_frame_tab3.winfo_children():
                w.destroy()
            for w in self.clips_list_frame_tab4.winfo_children():
                w.destroy()
            self.export_btn.configure(state="disabled")
            self.play_btn.configure(state="disabled")

    def render_clip_lists(self):
        for w in self.clips_list_frame_tab3.winfo_children():
            w.destroy()
        for w in self.clips_list_frame_tab4.winfo_children():
            w.destroy()
        self.tab3_rows.clear()
        self.tab4_rows.clear()

        sm = self.sort_var.get()
        self.sorted_clips = sorted(self.clips, key=lambda c: c.get("audio_score", 0), reverse=True) if sm == "盛り上がり順" else sorted(self.clips, key=lambda c: c["start"])

        for idx, clip in enumerate(self.sorted_clips):
            oi, s, e = clip["original_index"], clip["start"], clip["end"]
            sc = clip.get("audio_score", 0)
            is_full = clip.get("is_full_video", False)

            ss = f"{int(s//3600):02d}:{int((s%3600)//60):02d}:{int(s%60):02d}"
            es = f"{int(e//3600):02d}:{int((e%3600)//60):02d}:{int(e%60):02d}"
            dur = f"{int((e-s)//60):02d}分{int((e-s)%60):02d}秒"

            if is_full:
                txt = f"🎬 動画全体 [{ss} ～ {es}] ({dur})"
            else:
                icon = "🔥🔥🔥" if sc >= 80 else "🔥" if sc >= 50 else "🎵" if sc >= 20 else "💤"
                txt = f"🎬 クリップ {oi:02d} [{ss} ～ {es}] ({dur}) | {icon} {sc}点" if self.use_audio_var.get() else f"🎬 クリップ {oi:02d} [{ss} ～ {es}] ({dur})"

            # Tab 3
            r3 = ctk.CTkFrame(self.clips_list_frame_tab3, fg_color="transparent")
            r3.pack(fill="x", pady=2)
            ctk.CTkCheckBox(r3, text=txt, variable=clip["telop_var"]).pack(side="left", padx=10)
            ctk.CTkButton(r3, text="選択", width=60, height=26, command=lambda i=idx: self.set_focus_by_mouse(i)).pack(side="right", padx=10)
            self.tab3_rows.append(r3)
            # Tab 4
            r4 = ctk.CTkFrame(self.clips_list_frame_tab4, fg_color="transparent")
            r4.pack(fill="x", pady=2)
            ctk.CTkCheckBox(r4, text=txt, variable=clip["export_var"]).pack(side="left", padx=10)
            ctk.CTkButton(r4, text="選択", width=60, height=26, command=lambda i=idx: self.set_focus_by_mouse(i)).pack(side="right", padx=10)
            self.tab4_rows.append(r4)

        self.current_focused_idx = 0
        self.update_list_focus()

    def start_transcription(self):
        if not WHISPER_AVAILABLE:
            self.open_vc_redist_download()
            return
        if not self.ensure_ffmpeg_ready():
            return
        targets = [c for c in self.sorted_clips if c.get("telop_var") and c["telop_var"].get()]
        if not targets:
            return
        self.setup_progress_bars([("transcribe", "📝 AI文字起こし")])
        self.show_cancel_button()
        self.telop_btn.configure(state="disabled")
        self.telop_skip_btn.configure(state="disabled")
        self.telop_textbox.delete("1.0", ctk.END)
        threading.Thread(target=self.run_transcription_thread, args=(targets,), daemon=True).start()

    def run_transcription_thread(self, targets):
        tmp_wav = None
        try:
            mod = self.settings.get("ai_model", "base")
            dev = "cuda" if (self.settings.get("use_gpu") and torch.cuda.is_available()) else "cpu"
            self.update_progress_stage("transcribe", 0, f"AIモデル({mod})読込中...")
            model = whisper.load_model(mod, device=dev)

            fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
            os.close(fd)

            for idx, clip in enumerate(targets):
                if self.cancel_flag:
                    raise InterruptedError("キャンセルされました")

                oi = clip["original_index"]
                is_full = clip.get("is_full_video", False)
                prog_name = "動画全体" if is_full else f"クリップ {oi}"

                self.update_progress_stage("transcribe", idx / max(1, len(targets)), f"{prog_name} 音声抽出...")
                cf = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                res = subprocess.run([
                    "ffmpeg", "-y", "-i", self.video_path, "-ss", str(clip["start"]), "-to", str(clip["end"]),
                    "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_wav
                ], creationflags=cf, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

                if res.returncode != 0:
                    raise RuntimeError(f"音声抽出失敗 ({prog_name})")
                if self.cancel_flag:
                    raise InterruptedError("キャンセルされました")

                self.update_progress_stage("transcribe", idx / max(1, len(targets)) + 0.1, f"{prog_name} 文字起こし...")
                use_fp16 = True if dev == "cuda" else False
                result = model.transcribe(tmp_wav, language="ja", fp16=use_fp16)
                self.after(0, self.append_telop_text, oi, clip["start"], result["segments"], is_full)

            if not self.cancel_flag:
                self.after(0, self.transcription_finished)
        except Exception as e:
            self.after(0, lambda msg=str(e): self.status_label.configure(text=f"AIエラー: {msg}"))
        finally:
            self.after(0, lambda: self.telop_btn.configure(state="normal"))
            self.after(0, lambda: self.telop_skip_btn.configure(state="normal"))
            self.after(0, self.hide_cancel_button)
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except Exception:
                    pass

    def append_telop_text(self, clip_idx, clip_start_sec, segments, is_full=False):
        header = "=== 🎬 動画全体のテロップ ===\n" if is_full else f"=== 🎬 クリップ {clip_idx:02d} のテロップ ===\n"
        self.telop_textbox.insert(ctk.END, header)

        for seg in segments:
            ss, es = clip_start_sec + seg["start"], clip_start_sec + seg["end"]
            s_str = f"{int(ss//3600):02d}:{int((ss%3600)//60):02d}:{ss%60:06.3f}"
            e_str = f"{int(es//3600):02d}:{int((es%3600)//60):02d}:{es%60:06.3f}"
            txt = seg["text"].strip()
            if txt:
                self.telop_textbox.insert(ctk.END, f"[{s_str} -> {e_str}] {txt}\n")
        self.telop_textbox.insert(ctk.END, "\n")

    def transcription_finished(self):
        self.update_progress_stage("transcribe", 1.0, "文字起こし完了！")
        self.tabview.set("4. 結果確認・書き出し")

    def parse_srt_from_textbox(self, clip_idx, clip_start_sec, is_full=False):
        txt = self.telop_textbox.get("1.0", ctk.END)
        header = "=== 🎬 動画全体のテロップ ===" if is_full else f"=== 🎬 クリップ {clip_idx:02d} のテロップ ==="

        if header not in txt:
            return ""
        try:
            block = txt.split(header)[1].split("=== 🎬")[0]
        except IndexError:
            return ""

        pat = re.compile(r"\[(\d{2}:\d{2}:\d{2}(?:\.\d+)?) -> (\d{2}:\d{2}:\d{2}(?:\.\d+)?)\]\s*(.*)")
        srt_out = ""
        srt_id = 1

        def pt(t_str):
            h, m, s = t_str.split(':')
            return int(h) * 3600 + int(m) * 60 + float(s)

        def fs(sec):
            ms = int(round((sec - int(sec)) * 1000))
            return f"{int(sec//3600):02d}:{int((sec%3600)//60):02d}:{int(sec%60):02d},{ms:03d}"

        for line in block.strip().split('\n'):
            line = line.strip()
            if not line:
                continue
            m = pat.search(line)
            if m:
                s_sec = max(0.0, pt(m.group(1)) - clip_start_sec)
                e_sec = max(0.0, pt(m.group(2)) - clip_start_sec)
                text_content = m.group(3).strip()
                srt_out += f"{srt_id}\n{fs(s_sec)} --> {fs(e_sec)}\n{text_content}\n\n"
                srt_id += 1
        return srt_out

    def start_export(self):
        if not self.ensure_ffmpeg_ready():
            return
        targets = [c for c in self.sorted_clips if c.get("export_var") and c["export_var"].get()]
        if not targets:
            return
        sd = filedialog.askdirectory(title="保存先フォルダを選択")
        if not sd:
            return

        self.setup_progress_bars([("export", "🎬 動画書き出し")])
        self.show_cancel_button()
        self.export_btn.configure(state="disabled")
        threading.Thread(target=self.run_export_thread, args=(sd, targets), daemon=True).start()

    def run_export_thread(self, save_dir, targets):
        try:
            bn = os.path.splitext(os.path.basename(self.video_path))[0]
            em = self.settings.get("export_mode", "正確")
            cf = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

            for idx, clip in enumerate(targets):
                if self.cancel_flag:
                    raise InterruptedError("キャンセルされました")
                oi = clip["original_index"]
                is_full = clip.get("is_full_video", False)

                self.update_progress_stage("export", idx / len(targets), f"書き出し中... ({idx+1}/{len(targets)})")

                suffix = "_auto_telop" if is_full else f"_clip{oi:02d}"
                out_mp4 = os.path.join(save_dir, f"{bn}{suffix}.mp4")
                out_srt = os.path.join(save_dir, f"{bn}{suffix}.srt")
                tmp_srt = f"temp_subtitle_{oi}.srt"
                tmp_srt_path = os.path.join(save_dir, tmp_srt)

                srt_text = self.parse_srt_from_textbox(oi, clip["start"], is_full)
                has_srt = bool(srt_text.strip())
                do_export_srt = has_srt and self.export_srt_var.get()
                do_burn_srt = has_srt and self.burn_srt_var.get()

                if has_srt and (do_export_srt or do_burn_srt):
                    with open(tmp_srt_path, "w", encoding="utf-8") as f:
                        f.write(srt_text)

                cmd = ["ffmpeg", "-y", "-i", self.video_path, "-ss", str(clip["start"]), "-to", str(clip["end"])]

                if do_burn_srt:
                    cmd.extend(["-vf", f"subtitles={tmp_srt}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac"])
                elif em == "高速":
                    cmd.extend(["-c", "copy"])
                else:
                    cmd.extend(["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac"])

                cmd.append(out_mp4)

                res = subprocess.run(cmd, creationflags=cf, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=save_dir)
                if res.returncode != 0:
                    raise RuntimeError(f"出力失敗 (Clip {oi})")

                if do_export_srt:
                    if os.path.exists(tmp_srt_path):
                        os.rename(tmp_srt_path, out_srt)
                elif do_burn_srt and os.path.exists(tmp_srt_path):
                    try:
                        os.remove(tmp_srt_path)
                    except Exception:
                        pass

            if not self.cancel_flag:
                self.after(0, lambda: self.update_progress_stage("export", 1.0, f"完了！場所: {save_dir}"))
        except Exception as e:
            self.after(0, lambda msg=str(e): self.status_label.configure(text=f"エラー: {msg}"))
        finally:
            self.after(0, lambda: self.export_btn.configure(state="normal"))
            self.after(0, self.hide_cancel_button)


if __name__ == "__main__":
    app = StreamClipApp()
    app.mainloop()