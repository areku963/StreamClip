"""GUI（customtkinter）。ワーカースレッドからの UI 操作はすべて post() 経由でメインスレッドに渡す。"""
import os
import queue
import subprocess
import tempfile
import threading
import time
import traceback
import webbrowser
from concurrent.futures import ThreadPoolExecutor

import customtkinter as ctk
import cv2
import numpy as np
import requests
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

from . import analysis, export, project, vad
from .config import (APP_TITLE, CURRENT_VERSION, GITHUB_REPO, LAYOUTS, LOADING_CONTEXT_SEC,
                     PREVIEW_AUDIO_LATENCY, PREVIEW_CONTEXT_SEC, PREVIEW_H, PREVIEW_W,
                     SPEED_MODES, STALE_TEMP_MAX_AGE_SEC, SUBS_DEBOUNCE_MS, TEMPLATE_MATCH_THRESHOLD,
                     VAD_SKIP_MIN_SPEECH_SEC,
                     VIDEO_EXTS, WHISPER_MODELS, layout_key, load_settings, resource_path,
                     save_settings, speed_interval, whisper_name)
from .env_check import diagnose_ai, diagnose_basic
from .models import parse_subs, subs_to_text
from .transcribe import Transcriber, parse_dictionary, to_subs
from .util import (NO_WINDOW, ProcRegistry, cleanup_stale_temp, find_tool, format_duration_hms,
                   format_timestamp, open_folder, probe_video, remove_quietly, stop_process)

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
    HAS_DND = True
except Exception:  # pragma: no cover
    HAS_DND = False

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

if HAS_DND:
    class _Base(ctk.CTk, TkinterDnD.DnDWrapper):
        pass
else:
    _Base = ctk.CTk


def _ver_tuple(v: str):
    try:
        return tuple(int(x) for x in v.lstrip("vV").split("."))
    except ValueError:
        return (0,)


class StreamClipApp(_Base):
    def __init__(self):
        super().__init__()
        self.dnd_ok = False
        if HAS_DND:
            try:
                self.TkdndVersion = TkinterDnD._require(self)
                self.dnd_ok = True
            except Exception:
                self.dnd_ok = False

        self.title(APP_TITLE)
        self.geometry("1240x800")
        self.minsize(1160, 740)

        self._q = queue.Queue()
        self._pending_frame = None
        self._photo = None

        self.video = None
        self.clips = []
        self.loadings = []
        self.scores = np.zeros(0, dtype=np.float32)
        self.focus_idx = 0
        self.last_scan_info = None

        self.cancel_event = threading.Event()
        self.procs = ProcRegistry()
        self.is_running = False
        self.is_detecting = False
        self._busy = None
        self._preview_gen = 0
        self._audio_proc = None
        self.wav_path = ""
        self.wav_key = None
        self.exec_times = {}
        self._card_refs = {}
        self._telop_boxes = {}
        self._in_threshold = False      # スライダー同期の再入防止
        self._subs_dirty = set()        # 編集済みでまだモデルに反映していないクリップ番号
        self._subs_timers = {}          # クリップ番号 -> after() のID（デバウンス）
        self._load_idx = -1             # ロード画面候補の巡回位置

        self.env = diagnose_basic()
        self.saved = load_settings()

        self._build_ui()
        self._apply_settings()
        self._switch_step(1)
        self._init_error_state()

        if self.dnd_ok:
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self._on_drop)

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(33, self._pump)
        threading.Thread(target=self._check_update, daemon=True).start()
        threading.Thread(target=cleanup_stale_temp, args=(STALE_TEMP_MAX_AGE_SEC,), daemon=True).start()

    # ======================================================
    # スレッド間通信
    # ======================================================
    def post(self, fn, *a, **k):
        self._q.put((fn, a, k))

    def _pump(self):
        try:
            while True:
                fn, a, k = self._q.get_nowait()
                try:
                    fn(*a, **k)
                except Exception:
                    traceback.print_exc()
        except queue.Empty:
            pass
        fr = self._pending_frame
        if fr is not None:
            self._pending_frame = None
            self._draw_frame(fr)
        self.after(33, self._pump)

    # ======================================================
    # 設定
    # ======================================================
    def _collect_settings(self) -> dict:
        return {
            "use_audio": self.v_audio.get(), "use_video": self.v_video.get(),
            "speed_mode": self.v_speed.get(), "whisper_model": self.v_model.get(),
            "use_gpu": self.v_gpu.get(), "threshold": int(round(self.sl_main.get())),
            "initial_prompt": self.e_prompt.get().strip(),
            "replace_dict": self.t_dict.get("1.0", "end").strip(),
            "export_layout": self.v_layout.get(), "burn_subtitles": self.v_burn.get(),
            "open_folder_after_export": self.v_open.get(), "precise_cut": self.v_precise.get(),
            "template_path": self.template_override,
            "use_vad": self.v_vad.get(), "vad_skip_silence": self.v_vad_skip.get(),
            "xml_subtitle_markers": self.v_xml_sub.get(),
        }

    def _apply_settings(self):
        s = self.saved
        pairs = [("use_audio", self.v_audio), ("use_video", self.v_video), ("use_gpu", self.v_gpu),
                 ("burn_subtitles", self.v_burn), ("open_folder_after_export", self.v_open),
                 ("precise_cut", self.v_precise), ("use_vad", self.v_vad),
                 ("vad_skip_silence", self.v_vad_skip), ("xml_subtitle_markers", self.v_xml_sub)]
        for key, var in pairs:
            if key in s:
                var.set(bool(s[key]))
        if s.get("speed_mode") in [t for t, _ in SPEED_MODES]:
            self.v_speed.set(s["speed_mode"])
        if s.get("whisper_model") in [t for t, _ in WHISPER_MODELS]:
            self.v_model.set(s["whisper_model"])
        if s.get("export_layout") in [t for _, t in LAYOUTS]:
            self.v_layout.set(s["export_layout"])
        if "threshold" in s:
            self._on_threshold(max(0, min(100, float(s["threshold"]))))
        if s.get("initial_prompt"):
            self.e_prompt.delete(0, "end")
            self.e_prompt.insert(0, s["initial_prompt"])
        if s.get("replace_dict"):
            self.t_dict.delete("1.0", "end")
            self.t_dict.insert("1.0", s["replace_dict"])
        tp = s.get("template_path") or ""
        if tp and os.path.isfile(tp):
            self.template_override = tp
        self._refresh_template_label()

    def _on_close(self):
        self._flush_subs()
        self._stop_preview()
        self.cancel_event.set()
        self.procs.terminate_all(1.5)
        save_settings(self._collect_settings())
        self._cleanup_wav()
        self.destroy()

    # ======================================================
    # UI 構築
    # ======================================================
    def _build_ui(self):
        self.template_override = ""
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        bar = ctk.CTkFrame(self, fg_color="#1f2329", corner_radius=8)
        bar.grid(row=0, column=0, padx=14, pady=(10, 6), sticky="ew")
        for i in range(4):
            bar.grid_columnconfigure(i, weight=1)
        self.step_btns = {}
        for i, (n, t) in enumerate([(1, "1 動画読込・設定"), (2, "2 ロード画面区間・点数"),
                                    (3, "3 テロップエディタ（字幕付け）"), (4, "4 結果確認・書き出し")]):
            b = ctk.CTkButton(bar, text=t, height=34, corner_radius=6,
                              font=ctk.CTkFont(size=13, weight="bold"),
                              command=lambda n=n: self._switch_step(n))
            b.grid(row=0, column=i, padx=6, pady=6, sticky="ew")
            self.step_btns[n] = b

        split = ctk.CTkFrame(self, fg_color="transparent")
        split.grid(row=1, column=0, padx=14, pady=4, sticky="nsew")
        split.grid_columnconfigure((0, 1), weight=1, uniform="cols")
        split.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(split, fg_color="#1f2329", corner_radius=10)
        left.grid(row=0, column=0, padx=(0, 8), sticky="nsew")
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        self.step_frames = {}
        for n in (1, 2, 3, 4):
            f = ctk.CTkFrame(left, fg_color="transparent")
            f.grid(row=0, column=0, sticky="nsew")
            self.step_frames[n] = f

        self._build_step1(self.step_frames[1])
        self._build_step2(self.step_frames[2])
        self._build_step3(self.step_frames[3])
        self._build_step4(self.step_frames[4])
        self._build_right(split)
        self._build_error_panel()

        self._lockable = [self.btn_detect, self.btn_transcribe, self.btn_export, self.btn_goto_telop,
                          self.btn_goto_export, self.btn_srt, self.btn_xml, self.btn_csv,
                          self.btn_proj_save, self.btn_proj_load]
        self._cancel_btns = [self.btn_cancel2, self.btn_cancel3, self.btn_cancel4]

    def _switch_step(self, n: int):
        for k, f in self.step_frames.items():
            if k == n:
                f.tkraise()
                self.step_btns[k].configure(fg_color="#1f6aa5", text_color="#ffffff")
            else:
                self.step_btns[k].configure(fg_color="#2b3038", text_color="#b0b8c4")
        if n == 3:
            self._rebuild_telop()

    # ---------- Step 1 ----------
    def _build_step1(self, p):
        p.grid_columnconfigure(0, weight=1)
        p.grid_rowconfigure(0, weight=1)
        self.drop_label = ctk.CTkLabel(
            p, text="📁\n\nここに動画をドラッグ＆ドロップ\nまたはクリックして選択",
            font=ctk.CTkFont(size=16, weight="bold"), fg_color="#262b33", height=240, corner_radius=12)
        self.drop_label.grid(row=0, column=0, padx=16, pady=(16, 8), sticky="nsew")
        self.drop_label.bind("<Button-1>", lambda e: self.select_video())
        self.file_info = ctk.CTkLabel(p, text="選択中の動画: なし", font=ctk.CTkFont(size=12), text_color="#a0aab8")
        self.file_info.grid(row=1, column=0, padx=18, pady=(0, 6), sticky="w")

        card = ctk.CTkFrame(p, fg_color="#262b33", corner_radius=10)
        card.grid(row=2, column=0, padx=16, pady=4, sticky="ew")
        card.grid_columnconfigure(0, weight=1)

        trow = ctk.CTkFrame(card, fg_color="transparent")
        trow.grid(row=0, column=0, padx=14, pady=(10, 4), sticky="ew")
        trow.grid_columnconfigure(0, weight=1)
        self.tpl_label = ctk.CTkLabel(trow, text="", font=ctk.CTkFont(size=11, weight="bold"), anchor="w",
                                      wraplength=420, justify="left")
        self.tpl_label.grid(row=0, column=0, sticky="w")
        ctk.CTkButton(trow, text="画像を変更…", width=90, height=24, font=ctk.CTkFont(size=11),
                      command=self.choose_template).grid(row=0, column=1, padx=(6, 0))

        crow = ctk.CTkFrame(card, fg_color="transparent")
        crow.grid(row=1, column=0, padx=14, pady=(2, 4), sticky="ew")
        self.v_audio = ctk.BooleanVar(value=True)
        self.v_video = ctk.BooleanVar(value=True)
        self.v_vad = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(crow, text="音量盛り上がり採点", variable=self.v_audio).pack(side="left", padx=(0, 14))
        ctk.CTkCheckBox(crow, text="映像変化盛り上がり採点", variable=self.v_video).pack(side="left", padx=(0, 14))
        ctk.CTkCheckBox(crow, text="発話(VAD)も採点", variable=self.v_vad).pack(side="left")

        orow = ctk.CTkFrame(card, fg_color="transparent")
        orow.grid(row=2, column=0, padx=14, pady=(4, 10), sticky="ew")
        orow.grid_columnconfigure(1, weight=1)
        self.v_speed = ctk.StringVar(value=SPEED_MODES[0][0])
        ctk.CTkOptionMenu(orow, variable=self.v_speed, width=165,
                          values=[t for t, _ in SPEED_MODES]).grid(row=0, column=0, padx=(0, 12))
        self.lbl_main_pct = ctk.CTkLabel(orow, text="初期選択: 上位 100%", font=ctk.CTkFont(size=12))
        self.lbl_main_pct.grid(row=0, column=1, sticky="w")
        self.sl_main = ctk.CTkSlider(orow, from_=0, to=100, number_of_steps=100, width=170,
                                     command=self._on_threshold)
        self.sl_main.set(100)
        self.sl_main.grid(row=0, column=2, padx=(6, 0))

        self.btn_detect = ctk.CTkButton(p, text="▶ ロード画面の区間で切り抜き＆盛り上がり採点", height=44,
                                        font=ctk.CTkFont(size=14, weight="bold"), command=self.start_detection)
        self.btn_detect.grid(row=3, column=0, padx=16, pady=(10, 6), sticky="ew")

        prow = ctk.CTkFrame(p, fg_color="transparent")
        prow.grid(row=4, column=0, padx=16, pady=(0, 14), sticky="ew")
        prow.grid_columnconfigure((0, 1), weight=1)
        self.btn_proj_save = ctk.CTkButton(prow, text="💾 解析結果を保存 (.json)", height=32, fg_color="#3a3f47",
                                           command=self.save_project_file)
        self.btn_proj_save.grid(row=0, column=0, padx=(0, 4), sticky="ew")
        self.btn_proj_load = ctk.CTkButton(prow, text="📂 解析結果を読み込み (.json)", height=32, fg_color="#3a3f47",
                                           command=self.load_project_file)
        self.btn_proj_load.grid(row=0, column=1, padx=(4, 0), sticky="ew")

    def template_path(self) -> str:
        return self.template_override or resource_path("loading_template.png")

    def _refresh_template_label(self):
        p = self.template_path()
        ok = os.path.isfile(p)
        txt = (f"基準画像: {os.path.basename(p)}（全画面/パーツ自動判別・GPUデコード）" if ok else
               "⚠ loading_template.png が見つかりません（exeと同じフォルダに置くか、右の「画像を変更…」で指定）")
        self.tpl_label.configure(text=txt, text_color="#81c784" if ok else "#ff8a80")

    def choose_template(self):
        p = filedialog.askopenfilename(title="ロード画面の基準画像を選択",
                                       filetypes=[("画像", "*.png *.jpg *.jpeg *.bmp"), ("すべて", "*.*")])
        if p:
            self.template_override = p
            self._refresh_template_label()

    # ---------- Step 2 ----------
    def _build_step2(self, p):
        p.grid_columnconfigure(0, weight=1)
        p.grid_rowconfigure(1, weight=1)
        top = ctk.CTkFrame(p, fg_color="#262b33")
        top.grid(row=0, column=0, padx=14, pady=(14, 6), sticky="ew")
        top.grid_columnconfigure(0, weight=1)

        r1 = ctk.CTkFrame(top, fg_color="transparent")
        r1.grid(row=0, column=0, padx=8, pady=(6, 2), sticky="ew")
        ctk.CTkLabel(r1, text="並び替え:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(0, 6))
        self.v_sort = ctk.StringVar(value="動画の順番（時間順）")
        ctk.CTkOptionMenu(r1, variable=self.v_sort, width=210, height=28,
                          values=["動画の順番（時間順）", "盛り上がり点数順（高い順）"],
                          command=lambda _: self._rebuild_clip_list()).pack(side="left", padx=(0, 10))
        self.lbl_count = ctk.CTkLabel(r1, text="選択中: 0 / 0 件", font=ctk.CTkFont(size=12, weight="bold"))
        self.lbl_count.pack(side="left", padx=6)
        self.btn_cancel2 = ctk.CTkButton(r1, text="⏹ 中止", width=68, height=28, fg_color="#b71c1c",
                                         hover_color="#d32f2f", state="disabled", command=self.request_cancel)
        self.btn_cancel2.pack(side="right")

        r2 = ctk.CTkFrame(top, fg_color="transparent")
        r2.grid(row=1, column=0, padx=8, pady=(2, 6), sticky="ew")
        ctk.CTkButton(r2, text="全選択", width=58, height=25,
                      command=lambda: self._set_all(True)).pack(side="left", padx=(0, 4))
        ctk.CTkButton(r2, text="全解除", width=58, height=25, fg_color="#444444",
                      command=lambda: self._set_all(False)).pack(side="left", padx=(0, 12))
        self.lbl_pct2 = ctk.CTkLabel(r2, text="点数上位選択: 100%", font=ctk.CTkFont(size=11, weight="bold"))
        self.lbl_pct2.pack(side="left", padx=(0, 6))
        self.sl_step2 = ctk.CTkSlider(r2, from_=0, to=100, number_of_steps=100, width=145,
                                      command=self._on_threshold)
        self.sl_step2.set(100)
        self.sl_step2.pack(side="left", padx=(0, 10))
        self.lbl_best = ctk.CTkLabel(r2, text="", font=ctk.CTkFont(size=11, weight="bold"), text_color="#ffd54f")
        self.lbl_best.pack(side="left")

        r3 = ctk.CTkFrame(top, fg_color="transparent")
        r3.grid(row=2, column=0, padx=8, pady=(0, 2), sticky="ew")
        ctk.CTkLabel(r3, text="条件選択:", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left", padx=(0, 4))
        self.e_min_dur = self._small_entry(r3, "最小尺(秒)")
        self.e_max_dur = self._small_entry(r3, "最大尺(秒)")
        self.e_min_pts = self._small_entry(r3, "最低点数")
        ctk.CTkButton(r3, text="条件で選択", width=76, height=25, font=ctk.CTkFont(size=11),
                      command=lambda: self.apply_filter(False)).pack(side="left", padx=(6, 3))
        ctk.CTkButton(r3, text="選択内を絞込", width=84, height=25, font=ctk.CTkFont(size=11), fg_color="#444444",
                      command=lambda: self.apply_filter(True)).pack(side="left")

        r4 = ctk.CTkFrame(top, fg_color="transparent")
        r4.grid(row=3, column=0, padx=8, pady=(0, 6), sticky="ew")
        ctk.CTkLabel(r4, text="ロード画面候補:", font=ctk.CTkFont(size=11, weight="bold")).pack(side="left", padx=(0, 4))
        ctk.CTkButton(r4, text="◀", width=30, height=25,
                      command=lambda: self._cycle_loading(-1)).pack(side="left", padx=1)
        self.lbl_load = ctk.CTkLabel(r4, text="- / 0", width=64, font=ctk.CTkFont(size=11))
        self.lbl_load.pack(side="left")
        ctk.CTkButton(r4, text="▶", width=30, height=25,
                      command=lambda: self._cycle_loading(1)).pack(side="left", padx=1)
        ctk.CTkButton(r4, text="再確認▶", width=62, height=25, fg_color="#444444", font=ctk.CTkFont(size=11),
                      command=self._replay_loading).pack(side="left", padx=(6, 0))
        ctk.CTkLabel(r4, text="（波形クリック=その位置の静止画 / ダブルクリック=前後を再生）", font=ctk.CTkFont(size=10),
                     text_color="#8892a0").pack(side="left", padx=(8, 0))

        self.clip_list = ctk.CTkScrollableFrame(p, fg_color="#262b33")
        self.clip_list.grid(row=1, column=0, padx=14, pady=4, sticky="nsew")
        self.clip_list.grid_columnconfigure(0, weight=1)

        box = ctk.CTkFrame(p, fg_color="#232a34", border_width=1, border_color="#3b82f6", corner_radius=10)
        box.grid(row=2, column=0, padx=14, pady=(6, 14), sticky="ew")
        box.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(box, text="区間の確認後、次の操作を選択してください：", font=ctk.CTkFont(size=12, weight="bold"),
                     text_color="#93c5fd").grid(row=0, column=0, columnspan=2, padx=12, pady=(8, 4), sticky="w")
        self.btn_goto_telop = ctk.CTkButton(box, text="💬 選択クリップに字幕付け →", height=38,
                                            font=ctk.CTkFont(size=13, weight="bold"),
                                            command=lambda: self._switch_step(3))
        self.btn_goto_telop.grid(row=1, column=0, padx=(12, 6), pady=(2, 10), sticky="ew")
        self.btn_goto_export = ctk.CTkButton(box, text="✂ 字幕なしで書き出しへ →", height=38, fg_color="#2e7d32",
                                             hover_color="#388e3c", font=ctk.CTkFont(size=13, weight="bold"),
                                             command=lambda: self._switch_step(4))
        self.btn_goto_export.grid(row=1, column=1, padx=(6, 12), pady=(2, 10), sticky="ew")
        self._rebuild_clip_list()

    # ---------- Step 3 ----------
    def _build_step3(self, p):
        p.grid_columnconfigure(0, weight=1)
        p.grid_rowconfigure(1, weight=1)
        card = ctk.CTkFrame(p, fg_color="#262b33")
        card.grid(row=0, column=0, padx=14, pady=(14, 6), sticky="ew")
        card.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(card, text="AIモデル:", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=0, column=0, padx=(12, 6), pady=(8, 4), sticky="w")
        self.v_model = ctk.StringVar(value=WHISPER_MODELS[1][0])
        ctk.CTkOptionMenu(card, variable=self.v_model, values=[t for t, _ in WHISPER_MODELS]).grid(
            row=0, column=1, padx=4, pady=(8, 4), sticky="ew")
        self.btn_transcribe = ctk.CTkButton(card, text="▶ 選択クリップに字幕生成", height=34,
                                            font=ctk.CTkFont(size=13, weight="bold"), command=self.start_transcription)
        self.btn_transcribe.grid(row=0, column=2, padx=(8, 4), pady=(8, 4))
        self.btn_cancel3 = ctk.CTkButton(card, text="⏹ 中止", width=72, height=34, fg_color="#b71c1c",
                                         hover_color="#d32f2f", state="disabled", command=self.request_cancel)
        self.btn_cancel3.grid(row=0, column=3, padx=(0, 10), pady=(8, 4))
        self.v_gpu = ctk.BooleanVar(value=True)
        self.chk_gpu = ctk.CTkCheckBox(card, text=self._gpu_text(), variable=self.v_gpu)
        self.chk_gpu.grid(row=1, column=0, columnspan=4, padx=12, pady=(2, 2), sticky="w")
        self.v_vad_skip = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(card, text="発話のないクリップは字幕生成をスキップ（VAD・無音での誤認識を防ぐ）",
                        variable=self.v_vad_skip).grid(row=2, column=0, columnspan=4, padx=12, pady=(0, 8), sticky="w")

        self.telop_scroll = ctk.CTkScrollableFrame(p, fg_color="#262b33")
        self.telop_scroll.grid(row=1, column=0, padx=14, pady=4, sticky="nsew")
        self.telop_scroll.grid_columnconfigure(0, weight=1)

        bot = ctk.CTkFrame(p, fg_color="#262b33")
        bot.grid(row=2, column=0, padx=14, pady=(6, 14), sticky="ew")
        bot.grid_columnconfigure(0, weight=1)
        self.e_prompt = ctk.CTkEntry(bot, placeholder_text="AI事前ヒント（句読点・固有名詞）")
        self.e_prompt.insert(0, "こんにちは、ゲーム実況の切り抜きです。句読点を入れた自然な日本語で文字起こしします。")
        self.e_prompt.grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4), sticky="ew")
        self.t_dict = ctk.CTkTextbox(bot, height=48, font=ctk.CTkFont(size=12))
        self.t_dict.grid(row=1, column=0, padx=(10, 6), pady=(0, 8), sticky="ew")
        self.t_dict.insert("1.0", "ぷれいやー=プレイヤー\nきりぬき=切り抜き")
        stack = ctk.CTkFrame(bot, fg_color="transparent")
        stack.grid(row=1, column=1, padx=(0, 10), pady=(0, 8), sticky="ns")
        ctk.CTkButton(stack, text="辞書適用", width=95, height=22, command=self.apply_dictionary).pack(pady=(0, 4))
        ctk.CTkButton(stack, text="書き出しへ →", width=95, height=24,
                      command=lambda: self._switch_step(4)).pack()
        sr = ctk.CTkFrame(bot, fg_color="transparent")
        sr.grid(row=2, column=0, columnspan=2, padx=10, pady=(0, 8), sticky="ew")
        ctk.CTkLabel(sr, text="字幕の時刻整理（選択クリップ）:", font=ctk.CTkFont(size=11, weight="bold")).pack(
            side="left", padx=(0, 6))
        self.e_shift = ctk.CTkEntry(sr, width=64, height=26, placeholder_text="±秒")
        self.e_shift.pack(side="left", padx=(0, 4))
        ctk.CTkButton(sr, text="ずらす", width=60, height=26, command=self.shift_subs_selected).pack(
            side="left", padx=(0, 6))
        ctk.CTkButton(sr, text="クリップ範囲に収める", width=130, height=26, fg_color="#444444",
                      command=self.clamp_subs_selected).pack(side="left")

    # ---------- Step 4 ----------
    def _build_step4(self, p):
        p.grid_columnconfigure(0, weight=1)
        card = ctk.CTkFrame(p, fg_color="#262b33", corner_radius=10)
        card.grid(row=0, column=0, padx=16, pady=(16, 10), sticky="ew")
        card.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(card, text="🎬 切り抜き動画の書き出し設定", font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, padx=14, pady=(12, 6), sticky="w")
        ctk.CTkLabel(card, text="動画レイアウト（縦型ショート 9:16 を含む）:", font=ctk.CTkFont(size=12, weight="bold")).grid(
            row=1, column=0, padx=14, pady=(2, 2), sticky="w")
        self.v_layout = ctk.StringVar(value=LAYOUTS[0][1])
        ctk.CTkOptionMenu(card, variable=self.v_layout, values=[t for _, t in LAYOUTS]).grid(
            row=2, column=0, padx=14, pady=(2, 8), sticky="ew")
        self.v_burn = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(card, text="作成した字幕を動画に焼き込む（字幕付きMP4・再エンコード）",
                        variable=self.v_burn).grid(row=3, column=0, padx=14, pady=4, sticky="w")
        self.v_precise = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(card, text="正確なカット（横長でも再エンコード。オフ時は高速コピーで開始位置が直前のキーフレームにずれる）",
                        variable=self.v_precise).grid(row=4, column=0, padx=14, pady=4, sticky="w")
        self.v_open = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(card, text="書き出し完了後に保存先フォルダを開く", variable=self.v_open).grid(
            row=5, column=0, padx=14, pady=4, sticky="w")
        row = ctk.CTkFrame(card, fg_color="transparent")
        row.grid(row=6, column=0, padx=14, pady=(10, 14), sticky="ew")
        row.grid_columnconfigure(0, weight=4)
        row.grid_columnconfigure(1, weight=1)
        self.btn_export = ctk.CTkButton(row, text="▶ 選択したクリップをMP4書き出し", height=42,
                                        font=ctk.CTkFont(size=14, weight="bold"), command=self.export_clips)
        self.btn_export.grid(row=0, column=0, padx=(0, 8), sticky="ew")
        self.btn_cancel4 = ctk.CTkButton(row, text="⏹ 中止", height=42, fg_color="#b71c1c", hover_color="#d32f2f",
                                         state="disabled", font=ctk.CTkFont(size=14, weight="bold"),
                                         command=self.request_cancel)
        self.btn_cancel4.grid(row=0, column=1, sticky="ew")

        nle = ctk.CTkFrame(p, fg_color="#262b33", corner_radius=10)
        nle.grid(row=1, column=0, padx=16, pady=(0, 16), sticky="ew")
        nle.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(nle, text="🎞️ Premiere Pro 連携出力（選択中クリップのみ）",
                     font=ctk.CTkFont(size=14, weight="bold")).grid(row=0, column=0, columnspan=2, padx=14,
                                                                  pady=(12, 8), sticky="w")
        self.v_xml_sub = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(nle, text="字幕ごとのマーカーもXMLに入れる", variable=self.v_xml_sub).grid(
            row=1, column=0, columnspan=2, padx=14, pady=(0, 6), sticky="w")
        self.btn_xml = ctk.CTkButton(nle, text="🎬 シーケンスXML（Premiereで読み込み）", height=36,
                                     command=self.export_xml)
        self.btn_xml.grid(row=2, column=0, columnspan=2, padx=14, pady=(0, 8), sticky="ew")
        self.btn_srt = ctk.CTkButton(nle, text="📄 字幕ファイル（.srt）", height=36, command=self.export_srt)
        self.btn_srt.grid(row=3, column=0, padx=(14, 6), pady=(0, 14), sticky="ew")
        self.btn_csv = ctk.CTkButton(nle, text="📍 マーカーCSV（参考用）", height=36, fg_color="#3a3f47",
                                     command=self.export_csv)
        self.btn_csv.grid(row=3, column=1, padx=(6, 14), pady=(0, 14), sticky="ew")

    # ---------- 右ペイン ----------
    def _build_right(self, parent):
        r = ctk.CTkFrame(parent, fg_color="#1f2329", corner_radius=10)
        r.grid(row=0, column=1, padx=(8, 0), sticky="nsew")
        r.grid_columnconfigure(0, weight=1)
        r.grid_rowconfigure(5, weight=1)

        holder = tk.Frame(r, width=PREVIEW_W, height=PREVIEW_H, bg="#000000")
        holder.grid(row=0, column=0, pady=(0, 6))
        holder.pack_propagate(False)
        self.preview = tk.Label(holder, text="NO VIDEO", bg="#000000", fg="#ffffff", font=("Meiryo", 12, "bold"))
        self.preview.pack(fill="both", expand=True)

        pr = ctk.CTkFrame(r, fg_color="transparent")
        pr.grid(row=1, column=0, padx=10, pady=(0, 6), sticky="ew")
        pr.grid_columnconfigure(0, weight=4)
        pr.grid_columnconfigure(1, weight=1)
        ctk.CTkButton(pr, text="▶ クリップを再生(プレビュー)", height=30, font=ctk.CTkFont(size=12, weight="bold"),
                      command=self.play_focused).grid(row=0, column=0, padx=(0, 6), sticky="ew")
        ctk.CTkButton(pr, text="⏹ 停止", height=30, fg_color="#444444",
                      command=self._stop_preview).grid(row=0, column=1, sticky="ew")

        self.lbl_status = ctk.CTkLabel(r, text="待機中... (0%)", font=ctk.CTkFont(size=12, weight="bold"),
                                       fg_color="#262b33", corner_radius=6, height=30)
        self.lbl_status.grid(row=2, column=0, padx=10, pady=(0, 4), sticky="ew")
        prow = ctk.CTkFrame(r, fg_color="transparent")
        prow.grid(row=3, column=0, padx=10, pady=(0, 6), sticky="ew")
        prow.grid_columnconfigure(0, weight=1)
        self.pbar = ctk.CTkProgressBar(prow, height=12)
        self.pbar.set(0)
        self.pbar.grid(row=0, column=0, padx=(0, 8), sticky="ew")
        self.lbl_pct = ctk.CTkLabel(prow, text="0%", width=46, anchor="e", text_color="#4fc3f7",
                                    font=ctk.CTkFont(family="Consolas", size=14, weight="bold"))
        self.lbl_pct.grid(row=0, column=1)

        self.wave = tk.Canvas(r, height=58, bg="#14171c", highlightthickness=1, highlightbackground="#333333")
        self.wave.grid(row=4, column=0, padx=10, pady=(0, 6), sticky="ew")
        self.wave.bind("<Configure>", lambda e: self._draw_wave())
        self.wave.bind("<Button-1>", self._on_wave_click)
        self.wave.bind("<Double-Button-1>", self._on_wave_double)

        tc = ctk.CTkFrame(r, fg_color="#262b33", corner_radius=8)
        tc.grid(row=5, column=0, padx=10, pady=(0, 10), sticky="nsew")
        tc.grid_columnconfigure(0, weight=1)
        tc.grid_rowconfigure(1, weight=1)
        hd = ctk.CTkFrame(tc, fg_color="transparent")
        hd.grid(row=0, column=0, padx=10, pady=(6, 2), sticky="ew")
        hd.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(hd, text="⏱ 実行時間", font=ctk.CTkFont(size=12, weight="bold")).grid(row=0, column=0, sticky="w")
        ctk.CTkButton(hd, text="リセット", width=55, height=20, font=ctk.CTkFont(size=10), fg_color="#444444",
                      command=self._reset_times).grid(row=0, column=1)
        self.time_frame = ctk.CTkScrollableFrame(tc, fg_color="transparent")
        self.time_frame.grid(row=1, column=0, padx=8, pady=(0, 6), sticky="nsew")
        self.time_frame.grid_columnconfigure(0, weight=1)
        self._render_times()

    def _build_error_panel(self):
        self.err_panel = ctk.CTkFrame(self, fg_color="#3b1818", border_width=1, border_color="#ef5350", corner_radius=8)
        self.err_panel.grid_columnconfigure(0, weight=1)
        top = ctk.CTkFrame(self.err_panel, fg_color="transparent")
        top.grid(row=0, column=0, padx=10, pady=(6, 2), sticky="ew")
        top.grid_columnconfigure(0, weight=1)
        self.err_title = ctk.CTkLabel(top, text="", font=ctk.CTkFont(size=13, weight="bold"),
                                      text_color="#ff8a80", anchor="w")
        self.err_title.grid(row=0, column=0, sticky="w")
        ctk.CTkButton(top, text="再診断", width=70, height=24, font=ctk.CTkFont(size=11), fg_color="#1f6aa5",
                      command=self.recheck_environment).grid(row=0, column=1, padx=(0, 6))
        ctk.CTkButton(top, text="エラーを消去", width=85, height=24, font=ctk.CTkFont(size=11), fg_color="#5c2b2b",
                      hover_color="#7a3838", command=self.clear_error).grid(row=0, column=2)
        self.err_detail = ctk.CTkLabel(self.err_panel, text="", font=ctk.CTkFont(size=12), text_color="#ffcdd2",
                                       justify="left", anchor="w", wraplength=1100)
        self.err_detail.grid(row=1, column=0, padx=12, pady=(0, 8), sticky="w")
        self.bind("<Configure>", self._on_resize, add="+")

    def _on_resize(self, event):
        if event.widget is self:
            self.err_detail.configure(wraplength=max(400, event.width - 80))

    # ======================================================
    # エラー・ステータス・実行時間（ワーカーから呼べる）
    # ======================================================
    def show_error(self, title, detail=""):
        def _u():
            self.err_title.configure(text=f"⚠ {title}")
            self.err_detail.configure(text=detail.strip())
            self.err_panel.grid(row=2, column=0, padx=14, pady=(2, 10), sticky="ew")
        self.post(_u)

    def clear_error(self):
        def _u():
            self.err_title.configure(text="")
            self.err_detail.configure(text="")
            self.err_panel.grid_remove()
        self.post(_u)

    def _env_error_state(self, initial=False):
        if not self.env["ffmpeg"]:
            self.show_error("FFmpeg が見つかりません",
                            "exe と同じフォルダに ffmpeg.exe / ffprobe.exe / ffplay.exe を置くか、PowerShell で "
                            "`winget install Gyan.FFmpeg` を実行して再起動し、「再診断」を押してください。")
        elif self.env.get("ai_checked") and self.env["ai_error_type"]:
            self.show_error(self.env["ai_error_title"], self.env["ai_error_detail"])
        else:
            self.clear_error()
            if not initial:
                self.set_status(0.0, "環境チェック正常：エラーはありません")

    def _init_error_state(self):
        self._env_error_state(initial=True)

    def set_status(self, progress, text):
        p = max(0.0, min(1.0, float(progress)))
        pct = int(round(p * 100))

        def _u():
            self.pbar.set(p)
            self.lbl_pct.configure(text=f"{pct}%")
            self.lbl_status.configure(text=f"{text} ({pct}%)")
        self.post(_u)

    def rec(self, label, seconds=None, text=None, subtotal=False):
        def _u():
            self.exec_times[label] = (seconds, text, subtotal)
            self._render_times()
        self.post(_u)

    def _reset_times(self):
        self.exec_times.clear()
        self._render_times()

    def _render_times(self):
        for w in self.time_frame.winfo_children():
            w.destroy()
        if not self.exec_times:
            ctk.CTkLabel(self.time_frame, text="実行した項目の所要時間がここに表示されます",
                         font=ctk.CTkFont(size=11), text_color="#8892a0").grid(row=0, column=0, columnspan=2, sticky="w")
            return
        total, has = 0.0, False
        for i, (label, (sec, txt, sub)) in enumerate(self.exec_times.items()):
            if isinstance(sec, (int, float)):
                val = format_duration_hms(sec)
                if not sub:
                    total += sec
                    has = True
            else:
                val = txt or "計測中..."
            f = ctk.CTkFont(size=12, weight="bold" if sub else "normal")
            clr = "#81c784" if sub else "#e2e8f0"
            ctk.CTkLabel(self.time_frame, text=label, font=f, text_color=clr).grid(row=i, column=0, sticky="w")
            ctk.CTkLabel(self.time_frame, text=val, font=f, text_color=clr).grid(row=i, column=1, sticky="e")
        if has:
            n = len(self.exec_times)
            f = ctk.CTkFont(size=12, weight="bold")
            ctk.CTkLabel(self.time_frame, text="★ 合計", font=f, text_color="#4fc3f7").grid(row=n, column=0, sticky="w")
            ctk.CTkLabel(self.time_frame, text=format_duration_hms(total), font=f,
                         text_color="#4fc3f7").grid(row=n, column=1, sticky="e")

    # ======================================================
    # 実行状態・中止
    # ======================================================
    def _begin(self, btn, run_text):
        self.is_running = True
        self.cancel_event.clear()
        self._busy = (btn, btn.cget("text"))
        for b in self._lockable:
            b.configure(state="disabled")
        for b in self._cancel_btns:
            b.configure(state="normal")
        btn.configure(text=run_text)

    def _end(self):
        """ワーカーの finally から post して呼ぶ。ボタン状態と実行時間表示を必ず整合させる。"""
        cancelled = self.cancel_event.is_set()
        self.is_running = False
        self.is_detecting = False
        for b in self._lockable:
            b.configure(state="normal")
        for b in self._cancel_btns:
            b.configure(state="disabled")
        if self._busy:
            self._busy[0].configure(text=self._busy[1])
            self._busy = None
        # 「計測中...」のまま残った項目を、中止/エラーとして確定させる
        stale = [k for k, (sec, txt, _sub) in self.exec_times.items()
                 if not isinstance(sec, (int, float)) and (txt is None or txt == "計測中...")]
        for k in stale:
            self.exec_times[k] = (None, "中止" if cancelled else "エラー中断", False)
        if stale:
            self._render_times()

    def request_cancel(self):
        if not self.is_running:
            return
        self.cancel_event.set()
        # terminate → wait → kill は時間がかかり得るので、UIを止めないよう別スレッドで行う
        threading.Thread(target=self.procs.terminate_all, daemon=True).start()
        self.set_status(0.0, "処理を中止しています...")

    # ======================================================
    # 動画読込
    # ======================================================
    def _on_drop(self, event):
        try:
            files = self.tk.splitlist(event.data)
        except Exception:
            files = [event.data]
        if files:
            self.load_video(files[0])

    def select_video(self):
        p = filedialog.askopenfilename(
            title="解析する動画ファイルを選択",
            filetypes=[("動画ファイル", " ".join("*" + e for e in VIDEO_EXTS)), ("すべて", "*.*")])
        if p:
            self.load_video(p)

    def load_video(self, path):
        if self.is_running:
            return
        if not os.path.isfile(path):
            self.show_error("ファイル読み込みエラー", f"ファイルが存在しません: {path}")
            return
        if not path.lower().endswith(VIDEO_EXTS):
            self.show_error("非対応の形式", f"対応形式: {', '.join(VIDEO_EXTS)}")
            return
        try:
            info = probe_video(path)
        except Exception as e:
            self.show_error("動画オープン失敗", str(e))
            return
        self._set_video(info)

    def _set_video(self, info):
        """動画を切り替える（解析結果・字幕編集・プレビューをリセット）。"""
        self._stop_preview()
        self._discard_subs_edits()
        if self._file_key(info.path) != self.wav_key:
            self._cleanup_wav()
        self.video = info
        self.clips, self.loadings = [], []
        self.scores = np.zeros(0, dtype=np.float32)
        self.focus_idx = 0
        self._load_idx = -1
        self._reset_times()

        cap = cv2.VideoCapture(info.path)
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            self._show_bgr(frame)
        else:
            self.preview.configure(image="", text="NO VIDEO")

        name = os.path.basename(info.path)
        self.drop_label.configure(text=f"📁\n\n選択済み:\n{name}")
        self.file_info.configure(
            text=f"長さ: {format_duration_hms(info.duration)} ({info.width}x{info.height}) / FPS: {info.fps:.2f}")
        self.set_status(0.0, f"読込完了: {name}")
        if self.env["ffmpeg"] and not self.env["ai_error_type"]:
            self.clear_error()
        self._refresh_load_label()
        self._rebuild_clip_list()
        self._draw_wave()

    # ======================================================
    # プロジェクト（解析結果）の保存・読み込み
    # ======================================================
    def save_project_file(self):
        if self.is_running:
            return
        if not self.video or not self.loadings:
            self.show_error("保存する解析結果がありません", "先に動画を解析してから保存してください。")
            return
        self._flush_subs()
        base = os.path.splitext(os.path.basename(self.video.path))[0]
        path = filedialog.asksaveasfilename(
            title="解析結果の保存先", initialfile=f"{base}_streamclip.json", defaultextension=".json",
            filetypes=[("StreamClip プロジェクト", "*.json")])
        if not path:
            return
        try:
            project.save_project(path, self.video, self.template_path(), self.loadings, self.scores, self.clips,
                                 extra={"threshold": int(round(self.sl_main.get())), "vad": bool(self.v_vad.get())})
        except project.ProjectError as e:
            self.show_error("プロジェクト保存エラー", str(e))
            return
        self.clear_error()
        self.set_status(1.0, f"解析結果を保存しました: {os.path.basename(path)}")

    def load_project_file(self):
        if self.is_running:
            return
        path = filedialog.askopenfilename(title="解析結果（プロジェクト）を選択",
                                          filetypes=[("StreamClip プロジェクト", "*.json"), ("すべて", "*.*")])
        if not path:
            return
        try:
            data = project.load_project(path)
        except project.ProjectError as e:
            self.show_error("プロジェクト読み込みエラー", str(e))
            return
        saved = data["video"]
        try:
            info = probe_video(saved.path)
        except Exception as e:
            self.show_error("動画オープン失敗", f"{saved.path}\n{e}")
            return
        warnings = list(data["warnings"])
        if abs(info.duration - saved.duration) > 1.0:
            warnings.append(f"動画の長さが保存時と異なります（保存時 {format_duration_hms(saved.duration)} / "
                            f"現在 {format_duration_hms(info.duration)}）。")
        self._set_video(info)
        self.loadings, self.scores, self.clips = data["loadings"], data["scores"], data["clips"]
        tp = data["template_path"]
        if tp and os.path.isfile(tp):
            self.template_override = tp
            self._refresh_template_label()
        self.focus_idx = 0
        self._refresh_load_label()
        self._rebuild_clip_list()
        self._draw_wave()
        self._switch_step(2)
        if warnings:
            self.show_error("プロジェクトを読み込みました（注意）", "\n".join(warnings))
        else:
            self.clear_error()
        self.set_status(1.0, f"解析結果を読み込みました（区間 {len(self.clips)} 件 / ロード画面 {len(self.loadings)} 箇所）")

    # ======================================================
    # WAV キャッシュ
    # ======================================================
    @staticmethod
    def _file_key(path):
        try:
            st = os.stat(path)
            return (os.path.abspath(path), st.st_mtime, st.st_size)
        except OSError:
            return None

    def _wav_valid(self):
        return bool(self.video and self.wav_path and os.path.exists(self.wav_path)
                    and self.wav_key == self._file_key(self.video.path) and os.path.getsize(self.wav_path) > 44)

    def _cleanup_wav(self):
        remove_quietly(self.wav_path)
        self.wav_path, self.wav_key = "", None

    def _ensure_wav(self):
        """戻り値: (パス or None(中止), キャッシュ利用か, 所要秒)"""
        t0 = time.perf_counter()
        if self._wav_valid():
            return self.wav_path, True, 0.0
        self._cleanup_wav()
        fd, tmp = tempfile.mkstemp(prefix="streamclip_audio_", suffix=".wav")
        os.close(fd)
        ok = analysis.extract_wav(self.video.path, tmp, self.cancel_event, self.procs)
        if not ok:
            return None, False, time.perf_counter() - t0
        self.wav_path, self.wav_key = tmp, self._file_key(self.video.path)
        return tmp, False, time.perf_counter() - t0

    # ======================================================
    # 解析（Step 1 → 2）
    # ======================================================
    def start_detection(self):
        if self.is_running:
            return
        if not self.video:
            self.show_error("動画が未選択です", "先に動画をドラッグ＆ドロップまたはクリックして選択してください。")
            return
        if not self.env["ffmpeg"]:
            self.show_error("FFmpeg 未導入エラー", "解析には FFmpeg が必要です。「再診断」で再確認できます。")
            return
        tpl = self.template_path()
        if not os.path.isfile(tpl):
            self.show_error("loading_template.png が見つかりません", f"基準画像 `{tpl}` を配置してください。")
            return
        self.clear_error()
        save_settings(self._collect_settings())
        self._discard_subs_edits()
        self.is_detecting = True
        self._begin(self.btn_detect, "⏳ 解析中...")
        self.set_status(0.02, "解析の準備中...")
        self._rebuild_clip_list()
        self._switch_step(2)
        args = (self.video, tpl, self.v_audio.get(), self.v_video.get(), speed_interval(self.v_speed.get()),
                int(round(self.sl_main.get())), self.v_vad.get())
        threading.Thread(target=self._detect_worker, args=args, daemon=True).start()

    def _detect_worker(self, video, tpl, use_audio, use_video, interval, pct, use_vad=False):
        t_all = time.perf_counter()
        cancel = self.cancel_event
        try:
            wav = None
            if use_audio or use_vad:  # VAD も WAV を使う
                if self._wav_valid():
                    self.rec("1. 音声抽出 (キャッシュ利用)", seconds=0.0)
                    wav = self.wav_path
                else:
                    self.set_status(0.04, "音声を抽出中 (FFmpeg)...")
                    self.rec("1. 音声抽出 (FFmpeg)", text="計測中...")
                    wav, _, t = self._ensure_wav()
                    if wav is None:
                        self.rec("1. 音声抽出 (FFmpeg)", text="中止")
                        self.set_status(0.0, "解析を中止しました")
                        return
                    self.rec("1. 音声抽出 (FFmpeg)", seconds=t)
            vad_err = None
            self.rec("2. 映像・ロード画面解析", text="計測中...")
            t_scan = time.perf_counter()
            base = 0.10 if wav else 0.04

            def prog(r, text, t):
                self.set_status(base + (0.88 - base) * r, f"{text} / {format_timestamp(t)}")

            with ThreadPoolExecutor(max_workers=3) as ex:
                fa = ex.submit(self._timed_audio, wav, cancel) if (wav and use_audio) else None
                fs = ex.submit(self._timed_vad, wav, video.duration, cancel) if (wav and use_vad) else None
                fv = ex.submit(analysis.scan_video, video, tpl, interval, cancel, self.procs, prog)
                audio = speech = None
                if fa:
                    audio, ta = fa.result()
                    self.rec("2a. 音量解析", seconds=ta)
                if fs:
                    speech, vad_err, tv = fs.result()
                    if vad_err:  # VAD が使えなくても解析は止めない（音量・映像のみで採点）
                        self.rec("2c. 発話検出 (VAD)", text="スキップ")
                    else:
                        self.rec("2c. 発話検出 (VAD)", seconds=tv)
                scan = fv.result()
            if cancel.is_set():
                self.set_status(0.0, "解析を中止しました")
                self.rec("2. 映像・ロード画面解析", text="中止")
                return
            self.post(self.exec_times.pop, "2. 映像・ロード画面解析", None)
            self.rec(f"2b. 映像解析 ({scan.decode_mode})", seconds=time.perf_counter() - t_scan)

            self.set_status(0.95, "区間分割と盛り上がり点数を計算中...")
            loadings = analysis.find_loadings(scan.times, scan.match, interval, TEMPLATE_MATCH_THRESHOLD,
                                              video.duration)
            scores = analysis.combine_scores(audio, scan.diff, video.duration, use_audio, use_video, speech=speech)
            clips = analysis.build_clips(loadings, scores)
            analysis.apply_top_percent(clips, pct)
            self.loadings, self.scores, self.clips, self.focus_idx = loadings, scores, clips, 0
            sub = time.perf_counter() - t_all
            self.rec("└ 区間切り抜き・採点 小計", seconds=sub, subtotal=True)
            self.set_status(1.0, f"完了！（ロード画面 {len(loadings)} 箇所 / 区間 {len(clips)} 件 / "
                                 f"{format_duration_hms(sub)}）")
            if len(loadings) < 2:
                self.show_error(
                    f"ロード画面の検出数が不足しています（{len(loadings)} 箇所 / 最高一致率 {scan.best_score * 100:.1f}%"
                    f" @ {format_timestamp(scan.best_time)}）",
                    f"判定モード: {scan.tpl_desc}（しきい値 {TEMPLATE_MATCH_THRESHOLD * 100:.0f}%）\n"
                    "・基準画像が、この動画のロード画面（同じ解像度のスクリーンショット）か確認してください。")
            elif vad_err:
                self.show_error("発話検出(VAD)を使えませんでした（音量・映像のみで採点しました）", vad_err)
            else:
                self.clear_error()
        except Exception as e:
            if not cancel.is_set():
                self.set_status(0.0, "エラーにより解析が中断されました")
                self.show_error(f"解析エラー ({type(e).__name__})", str(e))
        finally:
            self.post(self._after_detect)

    @staticmethod
    def _timed_vad(wav, duration, cancel):
        """戻り値: (1秒ごとの発話率 or None, エラーメッセージ or None, 所要秒)。VAD が使えなくても例外にしない。"""
        t0 = time.perf_counter()
        try:
            return vad.speech_ratio_per_second(wav, duration, cancel), None, time.perf_counter() - t0
        except vad.VadUnavailable as e:
            return None, str(e), time.perf_counter() - t0

    @staticmethod
    def _timed_audio(wav, cancel):
        t0 = time.perf_counter()
        return analysis.analyze_audio(wav, cancel), time.perf_counter() - t0

    def _after_detect(self):
        self._end()
        self._load_idx = -1
        self._refresh_load_label()
        self._rebuild_clip_list()
        self._draw_wave()

    # ======================================================
    # Step 2: クリップ一覧
    # ======================================================
    def _on_threshold(self, val):
        if self._in_threshold:
            return
        self._in_threshold = True
        try:
            pct = int(round(float(val)))
            for sl in (self.sl_main, self.sl_step2):
                if int(round(sl.get())) != pct:
                    sl.set(pct)
            self.lbl_main_pct.configure(text=f"初期選択: 上位 {pct}%")
            self.lbl_pct2.configure(text=f"点数上位選択: {pct}%")
            if self.clips and not self.is_detecting:
                analysis.apply_top_percent(self.clips, pct)
                self._sync_checks()
        finally:
            self._in_threshold = False

    @staticmethod
    def _small_entry(parent, placeholder):
        e = ctk.CTkEntry(parent, width=84, height=25, placeholder_text=placeholder, font=ctk.CTkFont(size=11))
        e.pack(side="left", padx=2)
        return e

    @staticmethod
    def _opt_float(entry, name):
        t = entry.get().strip()
        if not t:
            return None
        try:
            v = float(t)
        except ValueError:
            raise ValueError(f"{name}は数値で入力してください（入力: {t}）")
        if v < 0:
            raise ValueError(f"{name}は0以上で入力してください（入力: {t}）")
        return v

    def apply_filter(self, only_selected):
        """尺・点数の条件でクリップを選択する。only_selected=True なら現在の選択の中から絞り込む。"""
        if self.is_detecting or not self.clips:
            self.set_status(0.0, "区間がありません")
            return
        try:
            mn = self._opt_float(self.e_min_dur, "最小尺")
            mx = self._opt_float(self.e_max_dur, "最大尺")
            mp = self._opt_float(self.e_min_pts, "最低点数")
        except ValueError as e:
            self.show_error("条件の入力エラー", str(e))
            return
        if mn is None and mx is None and mp is None:
            self.show_error("条件が空です", "最小尺・最大尺・最低点数のいずれか1つ以上を入力してください。")
            return
        if mn is not None and mx is not None and mn > mx:
            self.show_error("条件が矛盾しています", f"最小尺（{mn:g}秒）が最大尺（{mx:g}秒）を超えています。")
            return
        self.clear_error()
        n = analysis.filter_clips(self.clips, mn, mx, mp, only_selected)
        self._sync_checks()
        self.set_status(0.0, f"条件に合う {n} / {len(self.clips)} 件を選択しました")

    def _set_all(self, state):
        for c in self.clips:
            c.selected = state
        self._sync_checks()

    def _sync_checks(self):
        for idx, ref in self._card_refs.items():
            if idx < len(self.clips):
                ref["var"].set(self.clips[idx].selected)
        self._update_count()
        self._draw_wave()

    def _update_count(self):
        n = sum(1 for c in self.clips if c.selected)
        self.lbl_count.configure(text=f"選択中: {n} / {len(self.clips)} 件")

    def _rebuild_clip_list(self):
        for w in self.clip_list.winfo_children():
            w.destroy()
        self._card_refs = {}
        if self.is_detecting:
            self.lbl_count.configure(text="解析中...")
            self.lbl_best.configure(text="")
            ctk.CTkLabel(self.clip_list, text="⏳ ロード画面の検出と盛り上がり採点を実行しています...\n"
                         "右側の進捗と実行時間をご覧ください。", font=ctk.CTkFont(size=13, weight="bold"),
                         text_color="#4fc3f7").grid(row=0, column=0, pady=50)
            return
        if not self.clips:
            self.lbl_count.configure(text="選択中: 0 / 0 件")
            self.lbl_best.configure(text="")
            ctk.CTkLabel(self.clip_list, text="区間がありません。「1 動画読込・設定」で解析を実行してください\n"
                         "（ロード画面が2回以上検出されると区間が作られます）。",
                         text_color="#9aa5b4").grid(row=0, column=0, pady=40)
            return
        self._update_count()
        best = max(range(len(self.clips)), key=lambda i: self.clips[i].points)
        self.lbl_best.configure(text=f"🏆 最高得点: #{best + 1:02d} ({self.clips[best].points:.1f}点)")

        order = list(range(len(self.clips)))
        by_score = "点数順" in self.v_sort.get()
        if by_score:
            order.sort(key=lambda i: self.clips[i].points, reverse=True)

        for rank, idx in enumerate(order):
            c = self.clips[idx]
            card = ctk.CTkFrame(self.clip_list, corner_radius=8)
            card.grid(row=rank, column=0, padx=4, pady=3, sticky="ew")
            card.grid_columnconfigure(1, weight=1)
            var = ctk.BooleanVar(value=c.selected)
            prefix = f"{rank + 1}位 " if by_score else ""
            ctk.CTkCheckBox(card, text=f"{prefix}#{idx + 1:02d}", width=72, variable=var,
                            font=ctk.CTkFont(size=12, weight="bold"),
                            command=lambda i=idx, v=var: self._on_check(i, v.get())).grid(
                row=0, column=0, padx=(8, 4), pady=(6, 2), sticky="w")
            lt = ctk.CTkLabel(card, text="", font=ctk.CTkFont(family="Consolas", size=11))
            lt.grid(row=0, column=1, padx=4, pady=(6, 2), sticky="w")
            bb = ctk.CTkFrame(card, fg_color="transparent")
            bb.grid(row=0, column=2, padx=(4, 8), pady=(4, 2), sticky="e")
            for txt, w, ds, de in (("開始-1s", 52, -1, 0), ("開始+1s", 52, 1, 0), ("終了-1s", 52, 0, -1), ("終了+1s", 52, 0, 1)):
                ctk.CTkButton(bb, text=txt, width=w, height=24, fg_color="#3a3f47", font=ctk.CTkFont(size=11),
                              command=lambda i=idx, a=ds, b=de: self._adjust(i, float(a), float(b))).pack(side="left", padx=1)
            ctk.CTkButton(bb, text="▶", width=34, height=24,
                          command=lambda i=idx: self._focus_and_play(i)).pack(side="left", padx=(4, 0))
            ls = ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=12, weight="bold"), anchor="w")
            ls.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 4), sticky="w")
            cb = ctk.CTkFrame(card, fg_color="transparent")
            cb.grid(row=1, column=2, padx=(4, 8), pady=(0, 4), sticky="e")
            ctk.CTkButton(cb, text=f"頭±{PREVIEW_CONTEXT_SEC:g}s▶", width=62, height=22, fg_color="#3a3f47",
                          font=ctk.CTkFont(size=11),
                          command=lambda i=idx: self._play_edge(i, True)).pack(side="left", padx=1)
            ctk.CTkButton(cb, text=f"尾±{PREVIEW_CONTEXT_SEC:g}s▶", width=62, height=22, fg_color="#3a3f47",
                          font=ctk.CTkFont(size=11),
                          command=lambda i=idx: self._play_edge(i, False)).pack(side="left", padx=1)
            lx = ctk.CTkLabel(card, text="", font=ctk.CTkFont(size=12), text_color="#a5d6a7", anchor="w",
                              justify="left", wraplength=520)
            lx.grid(row=2, column=0, columnspan=3, padx=12, pady=(0, 4), sticky="w")
            self._card_refs[idx] = {"card": card, "var": var, "time": lt, "score": ls, "text": lx}
            self._update_card(idx)

    def _update_card(self, idx):
        ref = self._card_refs.get(idx)
        if not ref or idx >= len(self.clips):
            return
        c = self.clips[idx]
        focused = idx == self.focus_idx
        ref["card"].configure(fg_color="#2a394a" if focused else "#1f2329",
                              border_width=1 if focused else 0, border_color="#4fc3f7")
        ref["time"].configure(
            text=f"[ロード{c.start_tpl}→{c.end_tpl}] {format_timestamp(c.start)} ～ {format_timestamp(c.end)} "
                 f"({format_duration_hms(c.duration)})")
        ref["score"].configure(
            text=f"★ 盛り上がり点数: {c.points:.1f} 点 （平均 {int(round(c.avg * 100))}% / 瞬間最高 {int(round(c.peak * 100))}%）",
            text_color="#ffd54f" if c.points >= 60.0 else "#90caf9")
        txt = c.text
        ref["text"].configure(text=f"💬 {txt}" if txt else "")
        if txt:
            ref["text"].grid()
        else:
            ref["text"].grid_remove()

    def _on_check(self, idx, val):
        self.clips[idx].selected = val
        self._update_count()
        self._draw_wave()

    def _adjust(self, idx, ds, de):
        c = self.clips[idx]
        c.start = max(0.0, min(c.end - 1.0, c.start + ds))
        c.end = max(c.start + 1.0, min(self.video.duration, c.end + de))
        sc = analysis.segment_scores(self.scores, c.start, c.end)
        c.points, c.peak, c.avg = sc["points"], sc["peak"], sc["avg"]
        self._set_focus(idx)
        self._update_card(idx)
        self._draw_wave()

    def _set_focus(self, idx):
        old = self.focus_idx
        self.focus_idx = idx
        if old != idx:
            self._update_card(old)
        self._update_card(idx)

    def _focus_and_play(self, idx):
        self._set_focus(idx)
        self._draw_wave()
        self.play_focused()

    # ======================================================
    # 波形
    # ======================================================
    def _draw_wave(self):
        c = self.wave
        c.delete("all")
        w, h = c.winfo_width(), c.winfo_height()
        if w <= 10 or h <= 10:
            return
        if len(self.scores) == 0 or not self.video:
            c.create_text(w // 2, h // 2, text="解析後に盛り上がり波形とロード画面位置が表示されます（クリックで区間を選択）",
                          fill="#64748b", font=("Meiryo", 9))
            return
        dur = max(1.0, self.video.duration)
        for i, cl in enumerate(self.clips):
            x1 = int(cl.start / dur * w)
            x2 = max(x1 + 2, int(cl.end / dur * w))
            fill = "#1e88e5" if i == self.focus_idx else ("#2e7d32" if cl.selected else "#2d333b")
            c.create_rectangle(x1, 0, x2, h, fill=fill, outline="")
        n = len(self.scores)
        pts = []
        for px in range(w):
            i = min(n - 1, int(px / w * n))
            pts += [px, h - int(float(self.scores[i]) * (h - 10)) - 4]
        if len(pts) >= 4:
            c.create_line(pts, fill="#4fc3f7", width=1)
        for a, b in self.loadings:
            c.create_rectangle(int(a / dur * w), 0, max(int(a / dur * w) + 1, int(b / dur * w)), h,
                               fill="", outline="#ffd54f")

    def _wave_time(self, event):
        if not self.video:
            return None
        w = max(1, self.wave.winfo_width())
        return max(0.0, min(self.video.duration, event.x / w * self.video.duration))

    def _on_wave_click(self, event):
        """クリック: 該当区間にフォーカスし、その位置の静止画を表示する。"""
        t = self._wave_time(event)
        if t is None or len(self.scores) == 0:
            return
        for i, c in enumerate(self.clips):
            if c.start <= t <= c.end:
                self._set_focus(i)
                self._draw_wave()
                break
        self.show_frame_at(t)
        if not self.is_running:
            self.set_status(0.0, f"位置 {format_timestamp(t)}")

    def _on_wave_double(self, event):
        """ダブルクリック: その位置の前後を再生する。"""
        t = self._wave_time(event)
        if t is None or len(self.scores) == 0:
            return
        self.play_range(t - PREVIEW_CONTEXT_SEC, t + PREVIEW_CONTEXT_SEC, f"再生中: {format_timestamp(t)} 前後")

    # ======================================================
    # プレビュー（映像: OpenCV / 音声: ffplay）
    # ======================================================
    def _show_bgr(self, bgr):
        self._draw_frame(self._fit(bgr))

    @staticmethod
    def _fit(bgr):
        h, w = bgr.shape[:2]
        s = min(PREVIEW_W / max(1, w), PREVIEW_H / max(1, h))
        small = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)

    def _draw_frame(self, rgb):
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.preview.configure(image=self._photo, text="")

    def play_focused(self):
        if not self.video:
            self.show_error("動画が未選択です", "先に動画を読み込んでください。")
            return
        if self.clips and 0 <= self.focus_idx < len(self.clips):
            c = self.clips[self.focus_idx]
            self.play_range(c.start, c.end, f"再生中: #{self.focus_idx + 1:02d}")
        else:
            self.play_range(0.0, min(10.0, self.video.duration), "再生中: 冒頭 10 秒")

    def play_range(self, start, end, label):
        """動画の start〜end 秒を再生する（範囲は動画の長さに丸める）。"""
        if not self.video:
            return
        start, end = max(0.0, start), min(self.video.duration, end)
        if end - start < 0.2:
            return
        self._stop_preview()
        gen = self._preview_gen
        threading.Thread(target=self._preview_loop, args=(gen, self.video.path, start, end, label),
                         daemon=True).start()

    def _play_edge(self, idx, head):
        """クリップの頭（ロード画面の出現付近）/ 尾（次のロード画面の消失付近）の前後を再生。"""
        if idx >= len(self.clips):
            return
        c = self.clips[idx]
        t = c.start if head else c.end
        self._set_focus(idx)
        self._draw_wave()
        self.play_range(t - PREVIEW_CONTEXT_SEC, t + PREVIEW_CONTEXT_SEC,
                        f"#{idx + 1:02d} の{'頭' if head else '尾'}前後")

    def show_frame_at(self, sec):
        """指定秒の静止画をプレビューに表示する（再生中なら停止）。"""
        if not self.video:
            return
        self._stop_preview()
        gen = self._preview_gen
        path = self.video.path

        def _w():
            cap = cv2.VideoCapture(path)
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, sec) * 1000.0)
                ok, frame = cap.read()
            finally:
                cap.release()
            if ok and frame is not None and gen == self._preview_gen:
                self._pending_frame = self._fit(frame)
        threading.Thread(target=_w, daemon=True).start()

    def _refresh_load_label(self):
        n = len(self.loadings)
        self.lbl_load.configure(text=f"{self._load_idx + 1} / {n}" if (n and self._load_idx >= 0) else f"- / {n}")

    def _cycle_loading(self, step):
        n = len(self.loadings)
        if n == 0:
            self.set_status(0.0, "ロード画面が検出されていません")
            return
        self._load_idx = (self._load_idx + step) % n if self._load_idx >= 0 else (0 if step > 0 else n - 1)
        self._refresh_load_label()
        self._replay_loading()

    def _replay_loading(self):
        if not self.loadings:
            return
        if self._load_idx < 0:
            self._load_idx = 0
            self._refresh_load_label()
        a, b = self.loadings[self._load_idx]
        self.play_range(a - LOADING_CONTEXT_SEC, b + LOADING_CONTEXT_SEC,
                        f"ロード候補 {self._load_idx + 1}/{len(self.loadings)} "
                        f"({format_timestamp(a)}～{format_timestamp(b)})")

    def _stop_preview(self):
        self._preview_gen += 1
        p, self._audio_proc = self._audio_proc, None
        if p is not None:
            try:
                p.terminate()
            except Exception:
                pass
            # 終了待ち・kill・ハンドル解放はUIを止めないよう別スレッドで
            threading.Thread(target=stop_process, args=(p, 2.0, True), daemon=True).start()

    def _preview_loop(self, gen, path, start, end, label):
        ffplay = find_tool("ffplay")
        ap = None
        if ffplay:
            try:
                ap = subprocess.Popen(
                    [ffplay, "-nodisp", "-autoexit", "-loglevel", "quiet", "-ss", f"{start:.2f}",
                     "-t", f"{end - start:.2f}", path],
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=NO_WINDOW)
            except Exception:
                ap = None
        if ap is not None:
            if gen != self._preview_gen:  # 起動中に停止/別の再生が要求された
                stop_process(ap, 1.0)
                return
            self._audio_proc = ap
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)
        span = max(0.1, end - start)
        t0 = time.perf_counter() + (PREVIEW_AUDIO_LATENCY if ap else 0.0)
        idx, last_ui = 0, 0.0
        self.set_status(0.0, label)
        try:
            while gen == self._preview_gen:
                el = time.perf_counter() - t0
                if el < 0:
                    time.sleep(0.01)
                    continue
                if el >= span:
                    break
                want = int(el * fps)
                if idx > want:
                    time.sleep(0.003)
                    continue
                ok = True
                while idx < want and ok:
                    ok = cap.grab()
                    idx += 1
                if not ok:
                    break
                ok, frame = cap.read()
                idx += 1
                if not ok:
                    break
                self._pending_frame = self._fit(frame)
                now = time.perf_counter()
                if now - last_ui > 0.25:
                    self.set_status(el / span, label)
                    last_ui = now
        finally:
            cap.release()
            if ap is not None:
                stop_process(ap, 1.0)
            if gen == self._preview_gen:
                self.set_status(0.0, "プレビュー終了")

    # ======================================================
    # Step 3: 字幕
    # ======================================================
    def _gpu_text(self):
        e = self.env
        if not e.get("ai_checked"):
            return f"GPU高速化 ({e['gpu_name']})"
        tag = " + NVENC" if e["nvenc_available"] else ""
        return f"GPU高速化 ({e['gpu_name']}{tag})" if e["cuda_available"] else f"GPU高速化 ({e['gpu_name']})"

    def _sync_gpu_checkbox(self):
        self.chk_gpu.configure(text=self._gpu_text(),
                               state="normal" if self.env["cuda_available"] or self.env["nvenc_available"] else "disabled")
        if not (self.env["cuda_available"] or self.env["nvenc_available"]):
            self.v_gpu.set(False)

    def _ensure_ai(self):
        """ワーカースレッドから呼ぶ。"""
        if not self.env.get("ai_checked"):
            self.env = diagnose_ai(self.env)
            self.post(self._sync_gpu_checkbox)
        return self.env

    def _rebuild_telop(self, flush=True):
        if flush:
            self._flush_subs()  # 編集中の内容をモデルへ反映してから作り直す
        for w in self.telop_scroll.winfo_children():
            w.destroy()
        self._telop_boxes = {}
        sel = [(i, c) for i, c in enumerate(self.clips) if c.selected]
        if not sel:
            ctk.CTkLabel(self.telop_scroll, text="「2 ロード画面区間・点数」で選択されたクリップがありません。",
                         text_color="#9aa5b4").grid(row=0, column=0, pady=30)
            return
        for r, (i, c) in enumerate(sel):
            box = ctk.CTkFrame(self.telop_scroll, fg_color="#1f2329")
            box.grid(row=r, column=0, padx=4, pady=3, sticky="ew")
            box.grid_columnconfigure(0, weight=1)
            ctk.CTkLabel(box, text=f"#{i + 1:02d} {format_timestamp(c.start)} ～ {format_timestamp(c.end)} "
                                   f"({c.points:.1f}点)　※書式: 開始秒 - 終了秒 | テキスト（クリップ先頭基準）",
                         font=ctk.CTkFont(family="Consolas", size=11, weight="bold")).grid(
                row=0, column=0, padx=8, pady=(4, 2), sticky="w")
            tb = ctk.CTkTextbox(box, height=70, font=ctk.CTkFont(size=12))
            tb.insert("1.0", subs_to_text(c))
            tb.grid(row=1, column=0, padx=8, pady=(0, 6), sticky="ew")
            tb.bind("<KeyRelease>", lambda e, i=i, t=tb: self._on_subs_edited(i, t))
            self._telop_boxes[i] = tb

    def _on_subs_edited(self, idx, tb):
        """キー入力ごとに解析・再描画せず、入力が止まってから反映する（デバウンス）。"""
        self._subs_dirty.add(idx)
        old = self._subs_timers.pop(idx, None)
        if old is not None:
            try:
                self.after_cancel(old)
            except Exception:
                pass
        self._subs_timers[idx] = self.after(SUBS_DEBOUNCE_MS, lambda i=idx: self._commit_subs(i))

    def _commit_subs(self, idx):
        self._subs_timers.pop(idx, None)
        if idx not in self._subs_dirty:
            return
        self._subs_dirty.discard(idx)
        tb = self._telop_boxes.get(idx)
        if tb is None or idx >= len(self.clips):
            return
        try:
            text = tb.get("1.0", "end")
        except Exception:  # ウィジェットが既に破棄されている
            return
        self.clips[idx].subs = parse_subs(text, self.clips[idx])
        self._update_card(idx)

    def _flush_subs(self):
        """未反映の字幕編集を即時に反映する（書き出し・保存・終了・再描画の前に呼ぶ）。"""
        for t in list(self._subs_timers.values()):
            try:
                self.after_cancel(t)
            except Exception:
                pass
        self._subs_timers.clear()
        for idx in list(self._subs_dirty):
            self._commit_subs(idx)

    def _discard_subs_edits(self):
        """字幕をプログラム側で置き換える/動画を切り替える時に、古い編集内容を破棄する。"""
        for t in list(self._subs_timers.values()):
            try:
                self.after_cancel(t)
            except Exception:
                pass
        self._subs_timers.clear()
        self._subs_dirty.clear()

    def _after_subs_changed(self):
        self._discard_subs_edits()
        self._rebuild_telop(flush=False)
        for i in list(self._card_refs):
            self._update_card(i)

    def shift_subs_selected(self):
        self._flush_subs()
        try:
            delta = float(self.e_shift.get().strip())
        except ValueError:
            self.show_error("秒数が不正です", "「±秒」欄に 0.5 や -1 のような数値を入力してください。")
            return
        n = 0
        for _i, c in self._selected():
            if c.subs:
                c.shift_subs(delta)
                n += 1
        self.clear_error()
        self._after_subs_changed()
        self.set_status(0.0, f"{n} 件のクリップの字幕を {delta:+g} 秒ずらしました（範囲外は「クリップ範囲に収める」で整理）")

    def clamp_subs_selected(self):
        self._flush_subs()
        changed = sum(c.clamp_subs() for _i, c in self._selected())
        self.clear_error()
        self._after_subs_changed()
        self.set_status(0.0, f"字幕をクリップ範囲に収めました（変更・削除 {changed} 件）")

    def apply_dictionary(self):
        self._flush_subs()
        rules = parse_dictionary(self.t_dict.get("1.0", "end"))
        for c in self.clips:
            for s in c.subs:
                for wrong, right in rules:
                    s.text = s.text.replace(wrong, right)
        self._rebuild_telop()
        for i in list(self._card_refs):
            self._update_card(i)
        save_settings(self._collect_settings())
        self.set_status(0.0, f"置換辞書（{len(rules)}件）を適用しました")

    def start_transcription(self):
        if self.is_running:
            return
        sel = [(i, c) for i, c in enumerate(self.clips) if c.selected]
        if not sel:
            self.show_error("クリップが未選択です", "「2 ロード画面区間・点数」で字幕を付けるクリップを選択してください。")
            return
        if not self.env["ffmpeg"]:
            self.show_error("FFmpeg 未導入エラー", "音声抽出に FFmpeg が必要です。")
            return
        self._flush_subs()
        self.clear_error()
        save_settings(self._collect_settings())
        self._begin(self.btn_transcribe, "⏳ 字幕生成中...")
        self.set_status(0.03, "AI環境を確認中...")
        args = (sel, whisper_name(self.v_model.get()), self.v_gpu.get(), self.e_prompt.get().strip() or None,
                parse_dictionary(self.t_dict.get("1.0", "end")), self.v_vad_skip.get())
        threading.Thread(target=self._transcribe_worker, args=args, daemon=True).start()

    def _transcribe_worker(self, sel, model_name, want_gpu, prompt, rules, skip_silence=False):
        t0 = time.perf_counter()
        cancel = self.cancel_event
        label = "4. AI字幕生成"
        try:
            env = self._ensure_ai()
            if not env["whisper_available"]:
                self.show_error(env["ai_error_title"], env["ai_error_detail"])
                self.set_status(0.0, "AI環境エラーのため中止しました")
                return
            self.rec(label, text="計測中...")
            self.set_status(0.08, f"AIモデル ({model_name}) 読込中...（初回はダウンロードあり）")
            tr = Transcriber(model_name, want_gpu and env["cuda_available"])
            label = f"4. AI字幕生成 ({tr.label})"
            self.post(self.exec_times.pop, "4. AI字幕生成", None)
            self.rec(label, text="計測中...")
            if cancel.is_set():
                self.rec(label, text="中止")
                return
            wav = self.wav_path if self._wav_valid() else self._ensure_wav()[0]
            if not wav or cancel.is_set():
                self.rec(label, text="中止")
                self.set_status(0.0, "字幕生成を中止しました")
                return
            total = len(sel)
            vad_ok, vad_err, skipped = skip_silence, None, 0
            for n, (idx, c) in enumerate(sel, start=1):
                if cancel.is_set():
                    self.rec(label, text="中止")
                    self.set_status(0.0, "字幕生成を中止しました")
                    return
                self.set_status(0.15 + 0.85 * (n - 1) / total, f"字幕生成中 ({n}/{total}) [#{idx + 1:02d}]")
                audio, rate = analysis.read_wav_range(wav, c.start, c.end)
                if len(audio) < rate * 0.4:
                    c.subs = []
                    continue
                if vad_ok:
                    try:
                        if vad.speech_seconds(audio) < VAD_SKIP_MIN_SPEECH_SEC:
                            c.subs = []
                            skipped += 1
                            continue
                    except vad.VadUnavailable as e:  # 以降は VAD なしで全クリップを文字起こしする
                        vad_ok, vad_err = False, str(e)
                items = tr.transcribe(audio, prompt, cancel, rules)
                if cancel.is_set():
                    break
                c.subs = to_subs(c.start, items)
            if cancel.is_set():
                self.rec(label, text="中止")
                self.set_status(0.0, "字幕生成を中止しました")
                return
            el = time.perf_counter() - t0
            self.rec(label, seconds=el)
            note = f" / 発話なしでスキップ {skipped} 件" if skipped else ""
            self.set_status(1.0, f"字幕生成完了！（{format_duration_hms(el)}{note}）")
            if vad_err:
                self.show_error("発話検出(VAD)を使えなかったため、全クリップを文字起こししました", vad_err)
            else:
                self.clear_error()
            self.post(self._after_subs_changed)
        except Exception as e:
            if not cancel.is_set():
                self.rec(label, text="エラー中断")
                self.set_status(0.0, "エラーにより字幕生成が中断されました")
                self.show_error(f"AI字幕生成エラー ({type(e).__name__})", str(e))
        finally:
            self.post(self._end)

    # ======================================================
    # Step 4: 書き出し
    # ======================================================
    def _selected(self):
        return [(i, c) for i, c in enumerate(self.clips) if c.selected]

    def export_clips(self):
        if self.is_running:
            return
        self._flush_subs()
        sel = self._selected()
        if not self.video or not sel:
            self.show_error("書き出し対象がありません", "「2 ロード画面区間・点数」で書き出すクリップを選択してください。")
            return
        if not self.env["ffmpeg"]:
            self.show_error("FFmpeg 未導入エラー", "書き出しには FFmpeg が必要です。")
            return
        out_dir = filedialog.askdirectory(title="切り抜き動画の保存先フォルダを選択")
        if not out_dir:
            return
        self.clear_error()
        save_settings(self._collect_settings())
        self._begin(self.btn_export, "⏳ 書き出し中...")
        self.set_status(0.02, "書き出しを準備中...")
        args = (out_dir, sel, layout_key(self.v_layout.get()), self.v_burn.get(), self.v_precise.get(),
                self.v_gpu.get(), self.v_open.get())
        threading.Thread(target=self._export_worker, args=args, daemon=True).start()

    def _export_worker(self, out_dir, sel, layout, burn, precise, use_gpu, open_after):
        t0 = time.perf_counter()
        label = "5. 動画書き出し"
        try:
            vertical = layout != "landscape"
            has_subs = burn and any(c.subs for _, c in sel)
            reencode = vertical or has_subs or precise
            nvenc = False
            if reencode:
                nvenc = use_gpu and self._ensure_ai()["nvenc_available"]
            label = ("5. 動画書き出し (高速コピー)" if not reencode else
                     "5. 動画書き出し (GPU: h264_nvenc)" if nvenc else "5. 動画書き出し (CPU: libx264)")
            self.rec(label, text="計測中...")
            base = os.path.splitext(os.path.basename(self.video.path))[0]
            n = export.export_videos(self.video, sel, out_dir, base, layout, burn, precise, nvenc,
                                     self.cancel_event, self.procs, self.set_status)
            if n < 0 or self.cancel_event.is_set():
                self.rec(label, text="中止")
                self.set_status(0.0, "書き出しを中止しました（書きかけのファイルは削除済み）")
                return
            el = time.perf_counter() - t0
            self.rec(label, seconds=el)
            self.set_status(1.0, f"書き出し完了！（{format_duration_hms(el)} / {n} 本）")
            self.clear_error()
            if open_after:
                self.post(open_folder, out_dir)
            self.post(messagebox.showinfo, "書き出し完了", f"{n} 本の動画を保存しました。\n所要時間: {format_duration_hms(el)}")
        except Exception as e:
            if not self.cancel_event.is_set():
                self.rec(label, text="エラー中断")
                self.set_status(0.0, "エラーにより書き出しが中断されました")
                self.show_error(f"動画書き出しエラー ({type(e).__name__})", str(e))
        finally:
            self.post(self._end)

    def _need_selection(self):
        self._flush_subs()
        sel = self._selected()
        if not self.video or not sel:
            self.show_error("出力対象がありません", "先にクリップを選択してください。")
            return None
        return sel

    def export_srt(self):
        sel = self._need_selection()
        if not sel:
            return
        out_dir = filedialog.askdirectory(title="SRT字幕ファイルの保存先フォルダを選択")
        if not out_dir:
            return
        try:
            base = os.path.splitext(os.path.basename(self.video.path))[0]
            n = export.export_srt(out_dir, base, sel)
            self.clear_error()
            self.set_status(1.0, f"SRT字幕出力完了（{n}件）")
            if self.v_open.get():
                open_folder(out_dir)
            messagebox.showinfo("SRT出力完了", f"字幕ファイルを保存しました。\n保存先: {out_dir}")
        except Exception as e:
            self.show_error("SRT書き出しエラー", str(e))

    def export_xml(self):
        sel = self._need_selection()
        if not sel:
            return
        base = os.path.splitext(os.path.basename(self.video.path))[0]
        path = filedialog.asksaveasfilename(title="Premiere Pro 用シーケンスXMLの保存先", initialfile=f"{base}_clips.xml",
                                            defaultextension=".xml", filetypes=[("XML", "*.xml")])
        if not path:
            return
        try:
            warnings = export.export_fcpxml(path, self.video, sel, f"{base}_clips",
                                            subtitle_markers=self.v_xml_sub.get())
            self.clear_error()
            self.set_status(1.0, f"シーケンスXML出力完了（{len(sel)}件）")
            if self.v_open.get():
                open_folder(os.path.dirname(path))
            msg = ("Premiere Pro の「ファイル ＞ 読み込み」でこのXMLを選択してください。\n"
                   f"元動画のパスが変わるとメディアがオフラインになります。\n{path}")
            if warnings:
                msg += "\n\n【注意】\n" + "\n".join(warnings)
            messagebox.showinfo("XML出力完了", msg)
        except Exception as e:
            self.show_error("XML出力エラー", str(e))

    def export_csv(self):
        sel = self._need_selection()
        if not sel:
            return
        base = os.path.splitext(os.path.basename(self.video.path))[0]
        path = filedialog.asksaveasfilename(title="マーカーCSVの保存先", initialfile=f"{base}_markers.csv",
                                            defaultextension=".csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            export.export_csv(path, self.video, sel)
            self.clear_error()
            self.set_status(1.0, f"マーカーCSV出力完了（{len(sel)}件）")
            if self.v_open.get():
                open_folder(os.path.dirname(path))
            messagebox.showinfo("CSV出力完了", f"保存しました。\n{path}")
        except Exception as e:
            self.show_error("マーカーCSV出力エラー", str(e))

    # ======================================================
    # 環境再診断・アップデート確認
    # ======================================================
    def recheck_environment(self):
        if self.env.get("ai_error_type") == "VCREDIST_MISSING":
            webbrowser.open("https://aka.ms/vs/17/release/vc_redist.x64.exe")
        self.set_status(0.1, "AI・GPU環境を診断中...")

        def _w():
            env = diagnose_ai(diagnose_basic())
            self.env = env

            def _u():
                self._sync_gpu_checkbox()
                if env["cuda_available"] or env["nvenc_available"]:
                    self.v_gpu.set(True)
                self._env_error_state(initial=False)
            self.post(_u)
        threading.Thread(target=_w, daemon=True).start()

    def _check_update(self):
        """新版があれば通知し、リリースページを開く（自己置換はしない）。"""
        import sys
        if not getattr(sys, "frozen", False):
            return
        try:
            r = requests.get(f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest", timeout=5)
            if r.status_code != 200:
                return
            d = r.json()
            tag = d.get("tag_name", "")
            if tag and _ver_tuple(tag) > _ver_tuple(CURRENT_VERSION):
                self.post(self._ask_update, tag, d.get("html_url", f"https://github.com/{GITHUB_REPO}/releases"))
        except Exception:
            pass

    def _ask_update(self, tag, url):
        if messagebox.askyesno("アップデート通知", f"新しいバージョン ({tag}) があります。\n"
                               f"現在: {CURRENT_VERSION}\n\nダウンロードページを開きますか？"):
            webbrowser.open(url)
