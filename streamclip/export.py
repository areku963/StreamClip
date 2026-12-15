"""MP4 書き出し、SRT、Premiere Pro 用 FCP7 XML、マーカーCSV。"""
import csv
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote, unquote

from . import config as C

from .util import (NO_WINDOW, ffmpeg_path, find_tool, format_srt_timestamp, format_timecode,
                   remove_quietly, run_cancellable)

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


# ---------------- Premiere Pro シーケンスXML（FCP7 XML / xmeml v4） ----------------
PREMIERE_GUIDE = (
    "【Premiere Pro での読み込み手順】\n"
    "1. Premiere Pro を起動し、プロジェクトを開く（新規でも可）\n"
    "2. メニュー「ファイル ＞ 読み込み」（Ctrl+I）で、書き出した .xml を選ぶ\n"
    "   ※ .xml をダブルクリックしてもブラウザ（Edge など）で開くだけで、Premiere には読み込まれません\n"
    "3. プロジェクトパネルにシーケンスができるので、ダブルクリックでタイムラインを開く\n"
    "4. 映像が「メディアオフライン」なら、クリップを右クリック ＞「メディアのリンク」で元の動画を指定する\n"
    "5. 字幕: 一緒に保存された .srt を「ファイル ＞ 読み込み」で取り込み、タイムラインにドラッグする\n"
    "   （この .srt の時刻は、シーケンスの先頭を 0 秒とした位置に合わせてあります）\n"
    "6. 区間と点数は、シーケンスのマーカー（マーカーパネル）に入っています\n"
    "\n"
    "うまく読み込めない時は:\n"
    "・「XMLの書式」を「簡易」に変える / 「メディアの場所の書式」を切り替えて、もう一度書き出す\n"
    "・動画を、英数字だけのフォルダ（例 C:\\video）にコピーして、そこから解析し直す\n"
    "・エラーが出た場合は、その文面を控えてください（原因の調査に使えます）"
)


@dataclass
class XmlOptions:
    profile: str = "premiere"          # "premiere"=Premiere の書き出しに近い構造 / "simple"=最小構成
    pathurl_style: str = ""            # ""=config.XML_PATHURL_STYLE
    include_audio: bool = True
    subtitle_markers: bool = False     # 字幕ごとのマーカーも入れる
    subtitle_clip_ids: object = None   # 字幕を反映するクリップ番号(0始まり)の集合。None=すべて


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


def pathurl_to_path(url: str) -> str:
    """pathurl を OS のパス表記に戻す（検証用）。"""
    u = re.sub(r"^file://(localhost)?", "", url)
    u = unquote(u)
    if re.match(r"^/[A-Za-z]:", u):
        u = u[1:]
    return u


@dataclass
class SeqLayout:
    """選択クリップを順に並べたシーケンスの配置（XML と シーケンスSRT で共有し、時刻のずれを防ぐ）。"""
    tb: int
    ntsc: bool
    fps: float                 # 実効FPS（NTSC なら tb*1000/1001）
    spans: list                # [(タイムライン開始f, 終了f, 元動画in f, out f)]
    total: int
    file_frames: int
    warnings: list = field(default_factory=list)

    def fr(self, sec: float) -> int:
        return int(round(sec * self.fps))

    def sec(self, frames: int) -> float:
        return frames / self.fps


def layout_sequence(video, selected) -> SeqLayout:
    tb, ntsc, fps, warn = xml_rate(video.fps)
    lay = SeqLayout(tb, ntsc, fps, [], 0, 0, [warn] if warn else [])
    cursor = 0
    for _idx, c in selected:
        n = max(1, lay.fr(c.end) - lay.fr(c.start))
        lay.spans.append((cursor, cursor + n, lay.fr(c.start), lay.fr(c.start) + n))
        cursor += n
    lay.total = cursor
    lay.file_frames = lay.fr(video.duration)
    return lay


def _sub_positions(lay, clip, span):
    """クリップ内の字幕を、シーケンス上の (開始f, 終了f, テキスト) にする。範囲外・極端に短いものは除く。"""
    ts, te, tin, _tout = span
    out = []
    for sub in clip.subs:
        text = sub.text.strip()
        if not text:
            continue
        a = ts + max(0, lay.fr(max(clip.start, sub.start)) - tin)
        b = min(te, ts + max(0, lay.fr(min(clip.end, sub.end)) - tin))
        if a < te and lay.sec(b - a) >= 0.2:
            out.append((a, b, text))
    return out


def _wants_subs(opts, idx) -> bool:
    return opts.subtitle_clip_ids is None or idx in opts.subtitle_clip_ids


def export_sequence_srt(path: str, video, selected, options=None) -> int:
    """シーケンスの先頭を 0 秒とした字幕ファイル（Premiere のキャプションとして読み込む用）。件数を返す。"""
    opts = options or XmlOptions()
    lay = layout_sequence(video, selected)
    entries = []
    for (idx, c), span in zip(selected, lay.spans):
        if _wants_subs(opts, idx):
            entries.extend((lay.sec(a), lay.sec(b), t) for a, b, t in _sub_positions(lay, c, span))
    with open(path, "w", encoding="utf-8") as f:
        f.write(srt_text(entries))
    return len(entries)


def export_fcpxml(path: str, video, selected, name: str, subtitle_markers: bool = False, options=None) -> list:
    """選択クリップを順に並べたシーケンスXMLを書き出す。戻り値は利用者に見せる警告のリスト。

    profile="premiere": Premiere Pro 自身の書き出し（masterclipid・音声リンクの groupindex・出力グループ・
                        ファイル情報の詳細など）に合わせた構造。
    profile="simple"  : 最小構成（読み込めない場合の切り分け用）。
    音声のチャンネル数・サンプルレートは実ファイルに合わせ、フレームレートは NTSC を判定する。"""
    opts = options or XmlOptions(subtitle_markers=subtitle_markers)
    full = opts.profile != "simple"
    lay = layout_sequence(video, selected)
    warnings = list(lay.warnings)
    tb, ntsc, total, file_frames = lay.tb, lay.ntsc, lay.total, lay.file_frames

    a_src = int(video.audio_channels) if opts.include_audio else 0
    a_tracks = min(a_src, C.XML_MAX_AUDIO_TRACKS) if a_src > 0 else 0
    a_rate = int(video.audio_rate) if video.audio_rate > 0 else C.XML_DEFAULT_SAMPLE_RATE
    if opts.include_audio:
        if int(video.audio_channels) == 0:
            warnings.append("音声トラックを検出できなかったため、映像のみのシーケンスにしました。")
        elif int(video.audio_channels) > C.XML_MAX_AUDIO_TRACKS:
            warnings.append(f"音声が {video.audio_channels}ch のため、先頭 {C.XML_MAX_AUDIO_TRACKS}ch だけを配置しました。")
    stereo = a_tracks >= 2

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

    def meta(parent):  # Premiere が各クリップに書く空のメタ情報
        lg = _el(parent, "logginginfo")
        for t in ("description", "scene", "shottake", "lognote", "good", "originalvideofilename", "originalaudiofilename"):
            _el(lg, t)
        ci = _el(parent, "colorinfo")
        for t in ("lut", "lut1", "asc_sop", "asc_sat", "lut2"):
            _el(ci, t)
        lb = _el(parent, "labels")
        _el(lb, "label2", "Iris")

    root = ET.Element("xmeml", {"version": "4"})
    seq = _el(root, "sequence", id="sequence-1")
    if full:
        _el(seq, "uuid", str(uuid.uuid4()))
        _el(seq, "duration", total)
        rate(seq)
        _el(seq, "name", name)
    else:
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
    vtrack = _el(vid, "track", **({"TL.SQTrackShy": 0, "TL.SQTrackExpandedHeight": 41, "TL.SQTrackExpanded": 0,
                                    "MZ.TrackTargeted": 1} if full else {}))
    atracks = []
    if a_tracks:
        aud = _el(media, "audio")
        _el(aud, "numOutputChannels", 2)
        af = _el(aud, "format")
        asc = _el(af, "samplecharacteristics")
        _el(asc, "depth", 16)
        _el(asc, "samplerate", a_rate)
        if full:
            outs = _el(aud, "outputs")
            for g in (1, 2):
                grp = _el(outs, "group")
                _el(grp, "index", g)
                _el(grp, "numchannels", 1)
                _el(grp, "downmix", 0)
                _el(_el(grp, "channel"), "index", g)
        for ch in range(1, a_tracks + 1):
            attrs = {}
            if full:
                attrs = {"TL.SQTrackAudioKeyframeStyle": 0, "TL.SQTrackShy": 0, "TL.SQTrackExpandedHeight": 41,
                         "TL.SQTrackExpanded": 0, "MZ.TrackTargeted": 1, "currentExplodedTrackIndex": ch - 1,
                         "totalExplodedTrackCount": a_tracks, "premiereTrackType": "Stereo" if stereo else "Mono"}
            atracks.append(_el(aud, "track", **attrs))

    file_uri = xml_pathurl(video.path, opts.pathurl_style)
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
            if full and mt == "audio":
                _el(ln, "groupindex", 1)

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
        _el(fsc, "anamorphic", "FALSE")
        _el(fsc, "pixelaspectratio", "square")
        _el(fsc, "fielddominance", "none")
        if a_tracks:
            fa = _el(fm, "audio")
            fas = _el(fa, "samplecharacteristics")
            _el(fas, "depth", 16)
            _el(fas, "samplerate", a_rate)
            _el(fa, "channelcount", int(video.audio_channels))

    for i, ((idx, _c), (ts, te, tin, tout)) in enumerate(zip(selected, lay.spans), start=1):
        label = f"{stem}_clip_{idx + 1:02d}"

        def clipitem(parent, cid, kind, ch=None):
            attrs = {"premiereChannelType": "stereo" if stereo else "mono"} if (full and kind == "audio") else {}
            ci = _el(parent, "clipitem", id=cid, **attrs)
            if full:
                _el(ci, "masterclipid", "masterclip-1")
            _el(ci, "name", label)
            _el(ci, "enabled", "TRUE")
            _el(ci, "duration", file_frames)
            rate(ci)
            _el(ci, "start", ts)
            _el(ci, "end", te)
            _el(ci, "in", tin)
            _el(ci, "out", tout)
            if full and kind == "video":
                _el(ci, "alphatype", "none")
                _el(ci, "pixelaspectratio", "square")
                _el(ci, "anamorphic", "FALSE")
            if i == 1 and kind == "video":
                file_def(ci)
            else:
                _el(ci, "file", id="file-1")
            if kind == "audio":
                st = _el(ci, "sourcetrack")
                _el(st, "mediatype", "audio")
                _el(st, "trackindex", ch)
            add_links(ci, i)
            if full:
                meta(ci)

        clipitem(vtrack, f"clipitem-v{i}", "video")
        for ch in range(1, a_tracks + 1):
            clipitem(atracks[ch - 1], f"clipitem-a{ch}-{i}", "audio", ch)

    if not full:  # 簡易版は従来どおり、トラックの有効/ロックを映像にも書く
        _el(vtrack, "enabled", "TRUE")
        _el(vtrack, "locked", "FALSE")
    for n, t in enumerate(atracks, start=1):
        _el(t, "enabled", "TRUE")
        _el(t, "locked", "FALSE")
        _el(t, "outputchannelindex", n)

    timecode(seq)

    def marker(mname, comment, pos):
        m = _el(seq, "marker")
        _el(m, "comment", comment)
        _el(m, "name", mname)
        _el(m, "in", pos)
        _el(m, "out", -1)

    for (idx, c), span in zip(selected, lay.spans):
        with_subs = _wants_subs(opts, idx)
        marker(f"Clip_{idx + 1:02d} ({c.points:.1f}pt)", c.text if with_subs else "", span[0])
        if opts.subtitle_markers and with_subs:
            for a, _b, text in _sub_positions(lay, c, span):
                marker(text[:40], text, a)

    if full:
        _el(_el(seq, "labels"), "label2", "Forest")
        lg = _el(seq, "logginginfo")
        for t in ("description", "scene", "shottake", "lognote", "good", "originalvideofilename", "originalaudiofilename"):
            _el(lg, t)

    ET.indent(root)
    with open(path, "w", encoding="utf-8") as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE xmeml>\n')
        f.write(ET.tostring(root, encoding="unicode"))
    return warnings


def validate_fcpxml(path: str) -> list:
    """書き出した XML を自己点検する。問題の説明のリストを返す（空なら構造上の問題なし）。
    ※ Premiere Pro 本体で読み込めることの保証ではない（構造・参照・時刻の整合性の確認）。"""
    problems = []
    try:
        root = ET.parse(path).getroot()
    except (ET.ParseError, OSError) as e:
        return [f"XML として読めません: {e}"]
    if root.tag != "xmeml" or root.get("version") != "4":
        problems.append("ルート要素が <xmeml version=\"4\"> ではありません。")
    seq = root.find("sequence")
    if seq is None:
        return problems + ["<sequence> がありません。"]

    def num(elem, tag):
        v = elem.findtext(tag)
        try:
            return int(v)
        except (TypeError, ValueError):
            problems.append(f"<{tag}> が整数ではありません（{v!r}）。")
            return None

    total = num(seq, "duration")
    if total is not None and total <= 0:
        problems.append("シーケンスの長さが 0 以下です。")
    if seq.find("rate/timebase") is None:
        problems.append("シーケンスに <rate><timebase> がありません。")

    items = list(seq.iter("clipitem"))
    ids = [e.get("id") for e in items]
    if len(ids) != len(set(ids)):
        problems.append("clipitem の id が重複しています。")
    idset = set(ids)
    for ref in seq.iter("linkclipref"):
        if ref.text not in idset:
            problems.append(f"link が存在しない clipitem を指しています: {ref.text}")

    files = {}
    for f in seq.iter("file"):
        fid = f.get("id")
        if f.find("pathurl") is not None:
            files[fid] = f
    for f in seq.iter("file"):
        if f.get("id") not in files:
            problems.append(f"file '{f.get('id')}' の定義（pathurl）がありません。")
            break
    for fid, f in files.items():
        url = f.findtext("pathurl") or ""
        if not url.startswith("file://"):
            problems.append(f"pathurl が file:// で始まっていません: {url[:60]}")
        if " " in url or any(ord(ch) > 127 for ch in url):
            problems.append("pathurl に未エンコードの空白/日本語が含まれています。")
        local = pathurl_to_path(url)
        if not os.path.exists(local):
            problems.append(f"元動画が見つかりません（Premiere ではメディアオフラインになります）: {local}")
        fdur = f.findtext("duration")
        files[fid] = int(fdur) if fdur and fdur.isdigit() else None

    for track in list(seq.iter("track")):
        cursor, last_end = None, 0
        for ci in track.findall("clipitem"):
            s, e, i_, o = (num(ci, t) for t in ("start", "end", "in", "out"))
            if None in (s, e, i_, o):
                continue
            if e - s != o - i_:
                problems.append(f"{ci.get('id')}: タイムライン上の長さ(end-start)と元動画の長さ(out-in)が違います。")
            if s < last_end:
                problems.append(f"{ci.get('id')}: 前のクリップと重なっています。")
            last_end = e
            fref = ci.find("file")
            fdur = files.get(fref.get("id")) if fref is not None else None
            if fdur is not None and o > fdur + 1:
                problems.append(f"{ci.get('id')}: out({o}) が元動画の長さ({fdur})を超えています。")
            cursor = e
        if cursor is not None and total is not None and cursor != total:
            problems.append("トラックの終端がシーケンスの長さと一致しません。")
    for m in seq.findall("marker"):
        pos = num(m, "in")
        if pos is not None and total is not None and not (0 <= pos <= total):
            problems.append(f"マーカー位置がシーケンス外です: {pos}")
    return problems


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


def _build_cmd(video_path, start, dur, out_tmp, vf, nvenc, copy, gpu=None):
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
            if gpu is not None:
                cmd += ["-gpu", str(int(gpu))]  # 使う GPU の番号（複数 GPU の分担・利用者の選択）
        else:
            cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22"]
        cmd += ["-c:a", "aac", "-b:a", "192k"]
    cmd += ["-movflags", "+faststart", "-f", "mp4", out_tmp]
    return cmd


# ---------------- MP4 書き出し（ジョブ単位・エラーを握りつぶさない） ----------------
def clip_has_subs(clip) -> bool:
    return bool(clip_subs_relative(clip))


@dataclass
class ExportJob:
    clip_id: int                 # 元のクリップ番号（0始まり）
    clip: object
    include_subtitle: bool       # 実際に字幕を焼き込むか（字幕あり指定 かつ 字幕データあり）
    requested_subtitle: bool     # 利用者が字幕ありを指定したか
    layout: str                  # landscape / blur / crop
    out_name: str
    note: str = ""

    @property
    def label(self) -> str:
        return f"#{self.clip_id + 1:02d} " + ("字幕あり" if self.include_subtitle else "字幕なし")


@dataclass
class JobResult:
    job: ExportJob
    ok: bool = False
    path: str = ""
    rc: object = None
    cmd: str = ""
    stderr: str = ""
    seconds: float = 0.0
    error: str = ""
    warning: str = ""
    fallback: bool = False       # NVENC が失敗して CPU に切り替えた


@dataclass
class ExportReport:
    results: list = field(default_factory=list)
    cancelled: bool = False
    log_path: str = ""

    @property
    def succeeded(self):
        return [r for r in self.results if r.ok]

    @property
    def failed(self):
        return [r for r in self.results if not r.ok and not r.error.startswith("中止")]


def build_jobs(base: str, selected, layout: str, mode_of) -> list:
    """選択クリップと字幕モードから、書き出す MP4 の一覧を作る。
    mode_of(clip) は "sub"/"nosub"/"both" を返す。字幕ありは `_sub` 付きの名前にして、字幕なしと衝突させない。"""
    vertical = layout in ("blur", "crop")
    suffix = "_short9x16" if vertical else ""
    jobs, by_name = [], {}
    for idx, c in selected:
        wants = {"sub": [True], "nosub": [False], "both": [False, True]}.get(mode_of(c), [False])
        has = clip_has_subs(c)
        for want in wants:
            include = want and has
            name = f"{base}_clip_{idx + 1:02d}{suffix}{'_sub' if include else ''}.mp4"
            note = "字幕が未生成のため、字幕なしで出力します" if (want and not has) else ""
            if name in by_name:  # 字幕未生成の「両方」は、同じ字幕なしの1本にまとめる
                if note and not by_name[name].note:
                    by_name[name].note = note
                continue
            job = ExportJob(idx, c, include, want, layout, name, note)
            by_name[name] = job
            jobs.append(job)
    return jobs


def plan_text(jobs, out_dir: str, max_lines: int = 25) -> str:
    """書き出し前の確認用テキスト（どのクリップを・字幕あり/なしのどちらで・何本）。"""
    n_sub = sum(1 for j in jobs if j.include_subtitle)
    clips = len({j.clip_id for j in jobs})
    lines = [f"クリップ {clips} 件 → MP4 {len(jobs)} 本（字幕あり {n_sub} / 字幕なし {len(jobs) - n_sub}）",
             f"保存先: {out_dir}", ""]
    for n, j in enumerate(jobs[:max_lines], start=1):
        mark = []
        if j.note:
            mark.append("※" + j.note)
        if os.path.exists(os.path.join(out_dir, j.out_name)):
            mark.append("（同名ファイルを上書き）")
        lines.append(f"{n:>2}. {j.out_name}  [{j.label}] " + " ".join(mark))
    if len(jobs) > max_lines:
        lines.append(f"    …ほか {len(jobs) - max_lines} 本")
    return "\n".join(lines)


_ERROR_HINTS = [
    (r"No space left|disk full|ディスクの空き", "保存先の空き容量が足りません。"),
    (r"Permission denied|Access is denied|アクセスが拒否", "保存先に書き込めません（権限がない、または他のアプリがファイルを使用中です）。"),
    # 字幕まわりは、出力ファイルの汎用エラーより先に判定する（"Unable to open sub.srt" など）
    (r"sub\.srt|subtitles|libass|fontconfig", "字幕の焼き込みに失敗しました（字幕ファイルまたはフォントの問題）。字幕なしで書き出すと成功するか試してください。"),
    (r"Could not write header|Error opening output|Error initializing output|Unable to open .*\.(part|mp4)",
     "保存先にファイルを作れません。保存先フォルダの場所・権限・パスの長さを確認してください。"),
    (r"nvcuda|OpenEncodeSessionEx|NVENC|No NVENC capable|Cannot load nvcuda", "GPU(NVENC) でのエンコードに失敗しました（CPU への自動切替を試みます）。"),
    (r"Unknown encoder|Encoder .* not found", "必要なエンコーダが FFmpeg にありません。FFmpeg を入れ直してください。"),
    (r"Invalid data found|moov atom not found|Invalid argument.*input", "元動画を読み込めません。ファイルが壊れているか、録画が途中で止まっている可能性があります。"),
    (r"Filter .* not found|No such filter", "FFmpeg に必要なフィルタがありません（字幕/ぼかし対応のビルドが必要です）。"),
    (r"No such file or directory", "元の動画ファイルが見つかりません（移動・削除されていないか確認してください）。"),
]


def explain_ffmpeg_error(stderr: str, rc=None) -> str:
    """FFmpeg のエラー出力から、利用者向けの原因を推定する（該当なしなら末尾を返す）。"""
    text = stderr or ""
    for pattern, message in _ERROR_HINTS:
        if re.search(pattern, text, re.I | re.S):
            return message
    tail = " ".join(text.strip().splitlines()[-3:]) if text.strip() else "FFmpeg からエラー出力がありませんでした"
    return f"原因を特定できませんでした（FFmpeg 終了コード {rc}）: {tail[-300:]}"


def _media_seconds(path: str):
    ffprobe = find_tool("ffprobe")
    if not ffprobe:
        return None
    try:
        r = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                           capture_output=True, text=True, timeout=30, creationflags=NO_WINDOW)
        return float(r.stdout.strip())
    except Exception:
        return None


def _write_log(out_dir: str, lines) -> str:
    name = f"streamclip_export_log_{time.strftime('%Y%m%d_%H%M%S')}.txt"
    for d in (out_dir, tempfile.gettempdir()):
        try:
            path = os.path.join(d, name)
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines) + "\n")
            return path
        except OSError:
            continue
    return ""


def _needs_encode(job, precise: bool) -> bool:
    return precise or job.layout in ("blur", "crop") or job.include_subtitle


def _run_job(video, job, out_dir, precise, want_nvenc, gpu, cancel, procs, progress, label_prefix=""):
    """1 本を書き出す。戻り値: (JobResult, ログ行のリスト)。例外は結果に入れ、呼び出し側を止めない。"""
    c = job.clip
    res = JobResult(job)
    log = [f"--- {job.out_name} ({job.label}) {format_srt_timestamp(c.start)}～{format_srt_timestamp(c.end)}"
           + (f" [GPU{gpu}]" if gpu is not None and want_nvenc else "")]
    if job.note:
        log.append(f"    注意: {job.note}")
    final = os.path.join(out_dir, job.out_name)
    tmp_out = final + ".part"
    work = tempfile.mkdtemp(prefix="streamclip_")
    t0 = time.perf_counter()
    try:
        vertical = job.layout in ("blur", "crop")
        entries = clip_subs_relative(c) if job.include_subtitle else []
        sub_name, size, margin, orig = None, 0, 0, ""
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
        vf = _build_vf(job.layout, sub_name, size, margin, orig) if (vertical or sub_name) else ""
        copy = not vertical and not sub_name and not precise
        dur = max(1.0, c.duration)
        use_nvenc = want_nvenc and not copy

        cmd = _build_cmd(video.path, c.start, dur, tmp_out, vf, use_nvenc, copy, gpu)
        res.cmd = subprocess.list2cmdline(cmd)
        log.append("    $ " + res.cmd)
        rc, err = run_cancellable(cmd, cancel, procs, cwd=work)
        if rc is not None and rc != 0 and use_nvenc:
            log.append(f"    NVENC 失敗(終了コード {rc}) → CPU で再試行\n    stderr: {err.strip()[-600:]}")
            res.fallback = True
            remove_quietly(tmp_out)
            cmd = _build_cmd(video.path, c.start, dur, tmp_out, vf, False, False)
            res.cmd = subprocess.list2cmdline(cmd)
            log.append("    $ " + res.cmd)
            rc, err = run_cancellable(cmd, cancel, procs, cwd=work)
        res.rc, res.stderr = rc, err
        if rc is None:
            res.error = "中止"
            log.append("    中止されました")
        elif rc != 0:
            res.error = explain_ffmpeg_error(err, rc)
            log.append(f"    失敗: 終了コード {rc}\n    stderr: {err.strip()[-1500:]}")
        elif not os.path.exists(tmp_out) or os.path.getsize(tmp_out) < 1024:
            res.error = "出力ファイルが作成されませんでした（空のファイルです）。"
            log.append("    失敗: " + res.error)
        else:
            os.replace(tmp_out, final)
            res.ok, res.path = True, final
            actual = _media_seconds(final)
            if actual is not None and abs(actual - dur) > max(3.0, dur * 0.1):
                res.warning = (f"長さが想定({dur:.1f}秒)と異なります({actual:.1f}秒)。"
                               "高速コピーでは開始位置が直前のキーフレームにずれることがあります。")
            log.append(f"    成功: {final}" + (f"\n    注意: {res.warning}" if res.warning else ""))
    except Exception as e:  # 想定外でも、他のクリップは続ける
        res.error = f"{type(e).__name__}: {e}"
        log.append("    例外: " + res.error)
    finally:
        res.seconds = time.perf_counter() - t0
        remove_quietly(tmp_out)
        shutil.rmtree(work, ignore_errors=True)
    return res, log


def export_jobs(video, jobs, out_dir, precise, want_nvenc, cancel, procs, progress, gpu_indices=None) -> ExportReport:
    """ジョブを書き出す。1本が失敗しても残りを続け、すべての結果（コマンド・終了コード・stderr）を
    ログファイルに残す。中止時は書きかけの .part と作業フォルダを必ず削除する。

    gpu_indices: NVENC に使う GPU の番号。2 枚以上で、再エンコードが必要なジョブがある時は、
    GPU ごとに作業者を立てて並行して書き出す（速い GPU ほど多く処理する）。"""
    report = ExportReport()
    total = len(jobs)
    gpus = list(gpu_indices or [])
    parallel = want_nvenc and len(gpus) > 1 and any(_needs_encode(j, precise) for j in jobs)
    workers = len(gpus) if parallel else 1
    header = [f"StreamClip 書き出しログ {time.strftime('%Y-%m-%d %H:%M:%S')}",
              f"元動画: {video.path}", f"保存先: {out_dir}",
              f"ジョブ数: {total} / 正確なカット: {precise} / NVENC 使用: {want_nvenc}"
              + (f" / 使用 GPU: {gpus}" if want_nvenc and gpus else "")
              + (f" / 並行 {workers}" if parallel else ""), ""]
    results = [None] * total
    logs = [None] * total
    lock = threading.Lock()
    state = {"done": 0, "cancelled": False}
    todo = queue.Queue()
    for n, job in enumerate(jobs):
        todo.put((n, job))

    def worker(gpu):
        while not cancel.is_set():
            try:
                n, job = todo.get_nowait()
            except queue.Empty:
                return
            with lock:
                done = state["done"]
            progress(done / total, f"書き出し中 ({done + 1}/{total}) {job.label}"
                     + (f" [GPU{gpu}]" if parallel else ""))
            res, log = _run_job(video, job, out_dir, precise, want_nvenc, gpu, cancel, procs, progress)
            results[n], logs[n] = res, log
            if res.error == "中止":
                with lock:
                    state["cancelled"] = True
                return
            with lock:
                state["done"] += 1
                done = state["done"]
            progress(done / total, f"書き出し中 ({done}/{total}) 完了")

    if workers == 1:
        worker(gpus[0] if (want_nvenc and gpus) else None)
    else:
        threads = [threading.Thread(target=worker, args=(g,), daemon=True) for g in gpus]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    report.cancelled = state["cancelled"] or cancel.is_set()
    lines = list(header)
    for res, log in zip(results, logs):
        if res is not None:
            report.results.append(res)
            lines += log
    if any(r is None for r in results) and report.cancelled:
        lines.append("（中止のため、一部のクリップは実行されませんでした）")
    lines += ["", f"結果: 成功 {len(report.succeeded)} / 失敗 {len(report.failed)} / "
              + ("中止あり" if report.cancelled else "最後まで実行")]
    report.log_path = _write_log(out_dir, lines)
    return report


def export_videos(video, selected, out_dir, base, layout, burn, precise, want_nvenc,
                  cancel, procs, progress):
    """（互換用）従来の呼び出し形式。戻り値: 書き出した本数 / 中止時は -1 / 失敗があれば RuntimeError。"""
    jobs = build_jobs(base, selected, layout, lambda c: "sub" if burn else "nosub")
    rep = export_jobs(video, jobs, out_dir, precise, want_nvenc, cancel, procs, progress)
    if rep.cancelled:
        return -1
    if rep.failed:
        f = rep.failed[0]
        raise RuntimeError(f"{f.job.label} の書き出しに失敗しました: {f.error}\n{f.stderr.strip()[-400:]}")
    return len(rep.succeeded)
