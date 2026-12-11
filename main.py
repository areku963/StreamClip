"""StreamClip 起動スクリプト。

パッケージ `streamclip/`（小文字）が見つからない・大文字小文字が違う・ファイルが欠けている場合は、
原因と直し方を表示する。フォルダ名の大文字小文字だけが違う場合は、警告を出したうえで自動で読み込む。
"""
import importlib.util
import multiprocessing
import os
import sys

PACKAGE = "streamclip"
REQUIRED_FILES = ("__init__.py", "config.py", "models.py", "util.py", "env_check.py", "analysis.py",
                  "transcribe.py", "export.py", "project.py", "vad.py", "selfcheck.py", "ui.py")
BASE = os.path.dirname(os.path.abspath(__file__))


def _fail(title: str, message: str):
    """メッセージをコンソールに出し、可能ならダイアログも出して終了する。"""
    text = f"[StreamClip] {title}\n\n{message}\n"
    try:
        sys.stderr.write(text)
    except Exception:
        pass
    try:  # ダブルクリック起動などコンソールが見えない場合のため
        import tkinter
        from tkinter import messagebox
        root = tkinter.Tk()
        root.withdraw()
        messagebox.showerror("StreamClip", f"{title}\n\n{message}")
        root.destroy()
    except Exception:
        pass
    sys.exit(1)


def _expected_layout() -> str:
    return ("StreamClip\\            ← 任意の名前のプロジェクトフォルダ\n"
            "├─ main.py\n"
            f"└─ {PACKAGE}\\          ← 必ず小文字\n"
            "   ├─ __init__.py\n"
            "   └─ config.py, models.py, util.py, ... ui.py, vad.py など")


def _find_package_dir():
    """main.py と同じ場所から、名前が streamclip（大文字小文字を問わない）のフォルダを探す。"""
    try:
        names = os.listdir(BASE)
    except OSError:
        return None
    for name in sorted(names):
        full = os.path.join(BASE, name)
        if name.lower() == PACKAGE and os.path.isdir(full):
            return full, name
    return None


def bootstrap_package() -> None:
    """streamclip パッケージを確実に import できる状態にする（exe 化後は何もしない）。"""
    if getattr(sys, "frozen", False):
        return
    if BASE not in sys.path:
        sys.path.insert(0, BASE)

    found = _find_package_dir()
    if found is None:
        listing = ", ".join(sorted(os.listdir(BASE))[:30])
        _fail("streamclip フォルダが見つかりません",
              f"main.py の場所: {BASE}\n現在のフォルダ: {os.getcwd()}\n"
              f"この場所にあるもの: {listing}\n\n正しい構成:\n{_expected_layout()}\n\n"
              "main.py 以外の .py ファイルを、小文字の streamclip フォルダの中に入れてください。")
    pkg_dir, actual_name = found

    files = set(os.listdir(pkg_dir))
    missing = [f for f in REQUIRED_FILES if f not in files]
    if missing:
        lower = {f.lower(): f for f in files}
        wrong_case = [f"{lower[m.lower()]} → {m}" for m in missing if m.lower() in lower]
        absent = [m for m in missing if m.lower() not in lower]
        parts = []
        if wrong_case:
            parts.append("ファイル名の大文字小文字が違います（すべて小文字にしてください）:\n  " + "\n  ".join(wrong_case))
        if absent:
            parts.append("見つからないファイル:\n  " + "\n  ".join(absent))
        nested = os.path.join(pkg_dir, PACKAGE)
        if "__init__.py" not in files and os.path.isdir(nested):
            parts.append(f"フォルダが二重になっています。{nested} の中身を一つ上へ移してください。")
        _fail("streamclip フォルダの中身が不足しています",
              f"場所: {pkg_dir}\n\n" + "\n\n".join(parts) + f"\n\n正しい構成:\n{_expected_layout()}")

    if actual_name != PACKAGE:
        sys.stderr.write(f"[StreamClip] 注意: フォルダ名が '{actual_name}' です。小文字の '{PACKAGE}' に"
                         "変更してください（今回は自動で読み込みます）。\n")
        spec = importlib.util.spec_from_file_location(
            PACKAGE, os.path.join(pkg_dir, "__init__.py"), submodule_search_locations=[pkg_dir])
        module = importlib.util.module_from_spec(spec)
        sys.modules[PACKAGE] = module
        spec.loader.exec_module(module)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    bootstrap_package()

    if "--selfcheck" in argv:  # 環境・同梱物の診断（exe でも使える）
        from streamclip import selfcheck
        return selfcheck.run()

    from streamclip.config import setup_dll_paths
    setup_dll_paths()
    try:
        from streamclip.ui import StreamClipApp
    except ModuleNotFoundError as e:
        name = e.name or ""
        if name == PACKAGE or name.startswith(PACKAGE + "."):
            _fail("streamclip の一部が読み込めません", f"{e}\n\nREADME の「フォルダ構成」を確認してください。")
        _fail("必要なライブラリが入っていません",
              f"不足: {name}\n\nPowerShell で次を実行してください:\n  pip install -r requirements.txt")
    StreamClipApp().mainloop()
    return 0


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
