"""MP4 書き出し、SRT、Premiere Pro 用 FCP7 XML、マーカーCSV。"""
import csv
import os
import re
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote

from . import config as C

from .util import (ffmpeg_path, format_srt_timestamp, format_timecode, remove_quietly,
                   run_cancellable)

# 字幕フォント: 上から順に、Windows のフォントフォルダに実在するものを使う
_FONT_CANDIDATES = [
    ("Yu Gothic UI", ("yugothr.ttc", "yugothm.ttc", "yugothl.ttc", "yugothb.ttc")),
    ("Meiryo UI", ("meiryoui.ttc",)),
    ("Meiryo", ("meiryo.ttc",)),
    ("MS Gothic", ("msgothic.ttc",)),
]


def windows_fonts_dir():
    """Windows のフォントフォルダ（なければ None）。"""
    win = os.environ.get("WINDIR") or os.environ.get("SystemRoot")
    if win:
        d = os.path.join(win, "Fonts")
        if os.path.isdir(d):
            return d
    return None


def pick_subtitle_font(fonts_dir=None) -> str:
    fd = fonts_dir if fonts_dir is not None else windows_fonts_dir()
    if fd:
        try:
            files = {f.lower() for f in os.listdir(fd)}
        except OSError:
            files = set()
        for family, names in _FONT_CANDIDATES:
            if any(n in files for n in names):
                return family
    return _FONT_CANDIDATES[0][0]


def ff_filter_path(path: str) -> str:
    """フィルタ引数用のパス表記（区切りを / にし、ドライブの : を \\: にする）。"""
    return path.replace("\\", "/").replace(":", "\\:")


# ---------------- 字幕 ----------------
def wrap_text(text: str, width: int) -> str:
    """日本語は単語区切りがないため、一定文字数で強制改行する。"""
    out = []
    for line in text.splitlines() or [""]:
        while len(line) > width:
            out.append(line[:width])
            line = line[width:]
        out.append(line)
    return "\n".join(out)


def clip_subs_relative(clip):
    """クリップ内に収まる字幕を、クリップ先頭基準の (開始, 終了, テキスト) にして返す。"""
    dur = clip.duration
    res = []
    for s in clip.subs:
        a = max(0.0, s.start - clip.start)
        b = min(dur, s.end - clip.start)
        if s.text.strip() and b - a >= 0.2:
            res.append((a, b, s.text.strip()))
    return res


def srt_text(entries, wrap: int = 0) -> str:
    lines = []
    for i, (a, b, t) in enumerate(entries, start=1):
        body = wrap_text(t, wrap) if wrap else t
        lines.append(f"{i}\n{format_srt_timestamp(a)} --> {format_srt_timestamp(b)}\n{body}\n")
    return "\n".join(lines)


def export_srt(out_dir: str, base: str, selected) -> int:
    """タイムライン全体版（元動画の時刻）と、クリップ個別版を出力する。"""
    entries = []
    for idx, c in selected:
        subs = [(s.start, s.end, s.text) for s in c.subs if s.text.strip()]
        entries.extend(subs or [(c.start, c.end, f"クリップ #{idx + 1} ({c.points:.1f}点)")])
    with open(os.path.join(out_dir, f"{base}_selected_timeline.srt"), "w", encoding="utf-8") as f:
        f.write(srt_text(sorted(entries)))
    for idx, c in selected:
        with open(os.path.join(out_dir, f"{base}_clip_{idx + 1:02d}.srt"), "w", encoding="utf-8") as f:
            f.write(srt_text(clip_subs_relative(c)))
    return len(selected)


# ---------------- Premiere Pro 連携 ----------------
def export_csv(path: str, video, selected) -> None:
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["マーカー名", "説明", "イン", "アウト", "デュレーション", "マーカータイプ"])
        for idx, c in selected:
            w.writerow([f"Clip_{idx + 1:02d} ({c.points:.1f}pt)", c.text,
                        format_timecode(c.start, video.fps), format_timecode(c.end, video.fps),
                        format_timecode(c.duration, video.fps), "Comment"])


def _el(parent, tag, text=None, **attrs):
    e = ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})
    if text is not None:
        e.text = str(text)
    return e


def xml_rate(fps: float):
    """FCP7 XML 用のレート情報。戻り値: (timebase, ntsc, 実効fps, 警告またはNone)。
    29.97 なら (30, True, 30000/1001)。整数でない特殊なFPSは丸めて警告を返す。"""
    fps = fps if fps and fps > 0 else 30.0
    for tb in C.XML_NTSC_TIMEBASES:
        if abs(fps - tb * 1000.0 / 1001.0) < 0.01:
            return tb, True, tb * 1000.0 / 1001.0, None
    tb = max(1, int(round(fps)))
    warn = None
    if abs(fps - tb) > 0.01:
        warn = (f"フレームレート {fps:.3f}fps は整数でないため {tb}fps として扱いました"
                "（可変フレームレートの録画では位置が少しずれることがあります）。")
    return tb, False, float(tb), warn


def xml_pathurl(path: str, style=None) -> str:
    """メディアの場所を表す pathurl。style: "premiere"（file://localhost/C%3a/...）または "rfc8089"（file:///C:/...）。"""
    style = style or C.XML_PATHURL_STYLE
    p = path.replace("\\", "/")
    if not (re.match(r"^[A-Za-z]:/", p) or p.startswith("/")):
        p = os.path.abspath(path).replace("\\", "/")
    m = re.match(r"^([A-Za-z]):(/.*)$", p)
    if m:
        drive, rest = m.group(1), quote(m.group(2), safe="/")
        return f"file:///{drive}:{rest}" if style == "rfc8089" else f"file://localhost/{drive}%3a{rest}"
    q = quote(p, safe="/")
    return f"file://{q}" if style == "rfc8089" else f"file://localhost{q}"


def export_fcpxml(path: str, video, selected, name: str, subtitle_markers: bool = False) -> list:
    """選択クリップを順に並べたシーケンス（FCP7 XML / xmeml v4）を書き出す。
    Premiere Pro の「ファイル ＞ 読み込み」で開く想定。戻り値は利用者に見せる警告のリスト。
      - 音声のチャンネル数・サンプルレートは実際のファイルに合わせる（音声なしなら映像のみ）
      - フレームレートは NTSC（29.97 等）を判定し、フレーム数は実効FPSで計算
      - マーカー: クリップごと（点数＋字幕全文）。subtitle_markers=True で字幕ごとのマーカーも追加"""
    warnings = []
    tb, ntsc, fps, warn = xml_rate(video.fps)
    if warn:
        warnings.append(warn)

    def fr(sec):
        return int(round(sec * fps))

    a_src = int(video.audio_channels)
    a_tracks = min(a_src, C.XML_MAX_AUDIO_TRACKS) if a_src > 0 else 0
    a_rate = int(video.audio_rate) if video.audio_rate > 0 else C.XML_DEFAULT_SAMPLE_RATE
    if a_src == 0:
        warnings.append("音声トラックを検出できなかったため、映像のみのシーケンスにしました。")
    elif a_src > C.XML_MAX_AUDIO_TRACKS:
        warnings.append(f"音声が {a_src}ch のため、先頭 {C.XML_MAX_AUDIO_TRACKS}ch だけを配置しました。")

    def rate(parent):
        r = _el(parent, "rate")
        _el(r, "timebase", tb)
        _el(r, "ntsc", "TRUE" if ntsc else "FALSE")

    def timecode(parent):
        t = _el(parent, "timecode")
        rate(t)
        _el(t, "string", "00:00:00:00")
        _el(t, "frame", 0)
        _el(t, "displayformat", "DF" if ntsc else "NDF")

    # 各クリップの (タイムライン開始, 終了, 元動画の in, out) をフレームで算出（境界の丸めがずれないよう累積）
    spans, cursor = [], 0
    for _idx, c in selected:
        n = max(1, fr(c.end) - fr(c.start))
        spans.append((cursor, cursor + n, fr(c.start), fr(c.start) + n))
        cursor += n
    total = cursor
    file_frames = fr(video.duration)

    root = ET.Element("xmeml", {"version": "4"})
    seq = _el(root, "sequence", id="sequence-1")
    _el(seq, "name", name)
    _el(seq, "duration", total)
    rate(seq)

    media = _el(seq, "media")
    vid = _el(media, "video")
    fmt = _el(vid, "format")
    sc = _el(fmt, "samplecharacteristics")
    rate(sc)
    _el(sc, "width", video.width)
    _el(sc, "height", video.height)
    _el(sc, "anamorphic", "FALSE")
    _el(sc, "pixelaspectratio", "square")
    _el(sc, "fielddominance", "none")
    _el(sc, "colordepth", 24)
    vtrack = _el(vid, "track")
    atracks = []
    if a_tracks:
        aud = _el(media, "audio")
        _el(aud, "numOutputChannels", 2)
        af = _el(aud, "format")
        asc = _el(af, "samplecharacteristics")
        _el(asc, "depth", 16)
        _el(asc, "samplerate", a_rate)
        for ch in range(1, a_tracks + 1):
            t = _el(aud, "track")
            atracks.append(t)

    file_uri = xml_pathurl(video.path)
    stem = Path(video.path).stem

    def add_links(parent, clip_no):
        refs = [("video", 1, f"clipitem-v{clip_no}")]
        refs += [("audio", ch, f"clipitem-a{ch}-{clip_no}") for ch in range(1, a_tracks + 1)]
        for mt, ti, cid in refs:
            ln = _el(parent, "link")
            _el(ln, "linkclipref", cid)
            _el(ln, "mediatype", mt)
            _el(ln, "trackindex", ti)
            _el(ln, "clipindex", clip_no)

    def file_def(parent):
        f = _el(parent, "file", id="file-1")
        _el(f, "name", Path(video.path).name)
        _el(f, "pathurl", file_uri)
        rate(f)
        _el(f, "duration", file_frames)
        timecode(f)
        fm = _el(f, "media")
        fv = _el(fm, "video")
        fsc = _el(fv, "samplecharacteristics")
        rate(fsc)
        _el(fsc, "width", video.width)
        _el(fsc, "height", video.height)
        if a_tracks:
            fa = _el(fm, "audio")
            fas = _el(fa, "samplecharacteristics")
            _el(fas, "depth", 16)
            _el(fas, "samplerate", a_rate)
            _el(fa, "channelcount", a_src)

    for i, ((idx, _c), (ts, te, tin, tout)) in enumerate(zip(selected, spans), start=1):
        label = f"{stem}_clip_{idx + 1:02d}"

        def clipitem(parent, cid, kind, ch=None):
            ci = _el(parent, "clipitem", id=cid)
            _el(ci, "name", label)
            _el(ci, "enabled", "TRUE")
            _el(ci, "duration", file_frames)
            rate(ci)
            _el(ci, "start", ts)
            _el(ci, "end", te)
            _el(ci, "in", tin)
            _el(ci, "out", tout)
            if i == 1 and kind == "video":
                file_def(ci)
            else:
                _el(ci, "file", id="file-1")
            if kind == "audio":
                st = _el(ci, "sourcetrack")
                _el(st, "mediatype", "audio")
                _el(st, "trackindex", ch)
            add_links(ci, i)

        clipitem(vtrack, f"clipitem-v{i}", "video")
        for ch in range(1, a_tracks + 1):
            clipitem(atracks[ch - 1], f"clipitem-a{ch}-{i}", "audio", ch)

    for el in [vtrack] + atracks:  # トラックの属性は clipitem の後ろに置く（FCP7 の並び）
        _el(el, "enabled", "TRUE")
        _el(el, "locked", "FALSE")
    for n, t in enumerate(atracks, start=1):
        _el(t, "outputchannelindex", n)

    timecode(seq)

    def marker(mname, comment, pos):
        m = _el(seq, "marker")
        _el(m, "comment", comment)
        _el(m, "name", mname)
        _el(m, "in", pos)
        _el(m, "out", -1)

    for (idx, c), (ts, te, tin, _tout) in zip(selected, spans):
        marker(f"Clip_{idx + 1:02d} ({c.points:.1f}pt)", c.text, ts)
        if subtitle_markers:
            for sub in c.subs:
                text = sub.text.strip()
                pos = ts + max(0, fr(max(c.start, sub.start)) - tin)
                if text and pos < te:
                    marker(text[:40], text, pos)

    ET.indent(root)
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n')
        f.write(ET.tostring(root, encoding="unicode"))
    return warnings


# ---------------- 動画書き出し ----------------
def _build_vf(layout: str, sub_name, sub_size: int, sub_margin: int, orig_size: str) -> str:
    chain = []
    if layout == "blur":
        chain.append("split[a][b];[b]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                     "boxblur=20:5[bg];[a]scale=1080:-2[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    elif layout == "crop":
        chain.append("scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920")
    if sub_name:
        fonts_dir = windows_fonts_dir()
        font = pick_subtitle_font(fonts_dir)
        style = (f"FontName={font},FontSize={sub_size},PrimaryColour=&H00FFFFFF,"
                 f"OutlineColour=&H00000000,BorderStyle=1,Outline=3,Shadow=0,Alignment=2,MarginV={sub_margin}")
        # シングルクォート内では ' をエスケープできないため、該当パスでは fontsdir を付けない
        fd_opt = f":fontsdir='{ff_filter_path(fonts_dir)}'" if fonts_dir and "'" not in fonts_dir else ""
        chain.append(f"subtitles='{sub_name}'{fd_opt}:original_size={orig_size}:force_style='{style}'")
    if chain:
        chain.append("format=yuv420p")
    return ",".join(chain)


def _build_cmd(video_path, start, dur, out_tmp, vf, nvenc, copy):
    cmd = [ffmpeg_path(), "-y", "-hide_banner", "-loglevel", "error",
           "-ss", f"{start:.3f}", "-i", video_path, "-t", f"{dur:.3f}",
           "-map", "0:v:0", "-map", "0:a?", "-sn"]
    if copy:
        cmd += ["-c", "copy", "-avoid_negative_ts", "make_zero"]
    else:
        if vf:
            cmd += ["-vf", vf]
        if nvenc:
            cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23", "-b:v", "0"]
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22"]
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", "-f", "mp4", out_tmp]
    return cmd


def export_videos(video, selected, out_dir, base, layout, burn, precise, want_nvenc,
                  cancel, procs, progress):
    """戻り値: 書き出したファイル数。中止時は -1（書きかけファイルは削除済み）。"""
    total = len(selected)
    vertical = layout in ("blur", "crop")
    done = 0
    for n, (idx, c) in enumerate(selected, start=1):
        if cancel.is_set():
            return -1
        progress((n - 1) / total, f"書き出し中 ({n}/{total}) [#{idx + 1:02d}]")
        entries = clip_subs_relative(c) if burn else []
        suffix = "_short9x16" if vertical else ""
        final = os.path.join(out_dir, f"{base}_clip_{idx + 1:02d}{suffix}.mp4")
        tmp_out = final + ".part"
        work = tempfile.mkdtemp(prefix="streamclip_")
        try:
            sub_name = None
            if entries:
                if vertical:
                    size, margin, wrap, orig = 54, 260, 15, "1080x1920"
                else:
                    size = max(16, round(video.height * 0.052))
                    margin = round(video.height * 0.06)
                    wrap = max(10, int(video.width * 0.85 / size))
                    orig = f"{video.width}x{video.height}"
                with open(os.path.join(work, "sub.srt"), "w", encoding="utf-8") as f:
                    f.write(srt_text(entries, wrap))
                sub_name = "sub.srt"  # cwd を work にして相対指定（パスのエスケープ問題を避ける）
            else:
                size = margin = 0
                orig = ""
            vf = _build_vf(layout, sub_name, size, margin, orig) if (vertical or sub_name) else ""
            copy = not vertical and not sub_name and not precise
            dur = max(1.0, c.duration)
            use_nvenc = want_nvenc and not copy

            cmd = _build_cmd(video.path, c.start, dur, tmp_out, vf, use_nvenc, copy)
            rc, err = run_cancellable(cmd, cancel, procs, cwd=work)
            if rc is not None and rc != 0 and use_nvenc:
                progress((n - 1) / total, f"CPUエンコードへ自動切替中 ({n}/{total})")
                remove_quietly(tmp_out)
                cmd = _build_cmd(video.path, c.start, dur, tmp_out, vf, False, False)
                rc, err = run_cancellable(cmd, cancel, procs, cwd=work)
            if rc is None:
                remove_quietly(tmp_out)
                return -1
            if rc != 0:
                remove_quietly(tmp_out)
                raise RuntimeError(f"クリップ #{idx + 1} の書き出しに失敗しました:\n{err}")
            os.replace(tmp_out, final)
            done += 1
            progress(n / total, f"書き出し中 ({n}/{total}) 完了")
        finally:
            remove_quietly(tmp_out)
            shutil.rmtree(work, ignore_errors=True)
    return done
