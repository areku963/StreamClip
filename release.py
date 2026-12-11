#!/usr/bin/env python
"""GitHub リリースの準備・実行を補助する。まず --dry-run で内容を確認してから、本番を実行する。

  python release.py --dry-run     # 何も変更せず、検査・資材の準備・実行予定のコマンドを表示
  python release.py               # 確認プロンプトのあと git tag / git push / gh release create を実行
  python release.py --variant cpu # CPU 版（StreamClip_cpu.exe）をリリースする

やること: ①バージョン(config.py)と tag の整合確認 ②dist の exe を確認 ③git の状態確認
          ④release/<tag>/ にアップロード用ファイル（exe, SHA-256, 必要なら CUDA ライブラリ zip, notes.md）を用意
          ⑤git tag → git push → gh release create（GitHub CLI がある場合）
"""
import argparse
import hashlib
import os
import re
import shlex
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
PLACEHOLDER = "（ここに変更内容を書いてください）"


def read_config(key: str) -> str:
    with open(os.path.join(ROOT, "streamclip", "config.py"), encoding="utf-8") as f:
        m = re.search(rf'^{key}\s*=\s*"([^"]+)"', f.read(), re.M)
    if not m:
        raise SystemExit(f"streamclip/config.py から {key} を読み取れませんでした。")
    return m.group(1)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def human(n: int) -> str:
    return f"{n / 1024 / 1024:,.1f} MB"


def git(*args, check=False):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                          errors="replace", check=check)


def newest_source_mtime() -> float:
    newest = 0.0
    for base in (os.path.join(ROOT, "streamclip"), ROOT):
        for name in os.listdir(base):
            if name.endswith((".py", ".spec")):
                newest = max(newest, os.path.getmtime(os.path.join(base, name)))
    return newest


def default_notes(tag, assets_info, variant) -> str:
    rows = "\n".join(f"| `{n}` | {d} | `{h}` |" for n, d, h in assets_info)
    cuda = ("\n3. GPU で字幕生成する場合は、`StreamClip-cuda-libs-" + tag + ".zip` を展開して、できた `nvidia` フォルダを exe と同じ場所に置く"
            if any("cuda" in n for n, _d, _h in assets_info) else "")
    return f"""## StreamClip {tag}

### 変更点
- {PLACEHOLDER}

### ダウンロード
| ファイル | 説明 | SHA-256 |
|---|---|---|
{rows}

### 使い方
1. exe を、書き込みできるフォルダ（デスクトップなど）に置いて起動する（設定ファイルは exe の横に保存されます）
2. FFmpeg が必要です。`winget install Gyan.FFmpeg` で入れるか、`ffmpeg.exe` / `ffprobe.exe` / `ffplay.exe` を exe の横に置く{cuda}
4. `loading_template.png`（ゲームのロード画面の画像）を exe の横に置くか、アプリ内の「画像を変更…」で指定する

不具合の調査には `StreamClip.exe --selfcheck` を実行して、できた `streamclip_selfcheck.txt` を添えてください。

### 注意
- 署名のない exe のため、Windows の SmartScreen やスマート アプリ コントロールが警告・ブロックすることがあります。
  ダウンロード後に SHA-256 を照合してください（PowerShell: `Get-FileHash .\\<ファイル名>`）。
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="GitHub リリース補助")
    ap.add_argument("--variant", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--dry-run", action="store_true", help="検査と資材の準備だけ行い、git/gh は実行しない")
    ap.add_argument("--yes", action="store_true", help="確認プロンプトを省略")
    ap.add_argument("--draft", action="store_true", help="下書きリリースにする")
    ap.add_argument("--prerelease", action="store_true")
    ap.add_argument("--notes", metavar="FILE", help="リリースノート（省略時は release/<tag>/notes.md を作成/再利用）")
    ap.add_argument("--no-cuda-libs", action="store_true", help="CUDA ライブラリ zip を載せない")
    ap.add_argument("--allow-dirty", action="store_true", help="未コミットの変更があっても続行")
    ap.add_argument("--allow-placeholder", action="store_true", help="リリースノートの未記入を許可")
    ap.add_argument("--repo", default="", help="OWNER/REPO（省略時は config.py の GITHUB_REPO）")
    args = ap.parse_args()

    version = read_config("CURRENT_VERSION")
    repo = args.repo or read_config("GITHUB_REPO")
    tag = version
    errors, warns = [], []
    if not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
        errors.append(f"CURRENT_VERSION '{tag}' が v1.2.3 の形式ではありません（アプリの更新確認が正しく動きません）。")

    name = "StreamClip" if args.variant == "gpu" else "StreamClip_cpu"
    dist = os.path.join(ROOT, "dist")
    exe = os.path.join(dist, name + EXE_SUFFIX)
    if not os.path.isfile(exe):
        errors.append(f"{exe} がありません。先に `python build_exe.py` を実行してください。")
    elif os.path.getmtime(exe) < newest_source_mtime():
        warns.append("exe より新しいソースがあります。古いビルドをリリースしようとしていないか確認してください"
                     "（最新にするなら `python build_exe.py` を再実行）。")

    have_git = shutil.which("git") is not None
    branch = commit = ""
    if not have_git:
        errors.append("git が見つかりません。")
    elif git("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        errors.append("ここは git リポジトリではありません（`git init` と `git remote add origin ...` が必要です）。")
    else:
        branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        commit = git("rev-parse", "--short", "HEAD").stdout.strip()
        if not commit:
            errors.append("コミットがありません。先に `git add` / `git commit` してください。")
        if git("status", "--porcelain", "--untracked-files=no").stdout.strip() and not args.allow_dirty:
            errors.append("未コミットの変更があります。コミットするか --allow-dirty を付けてください。")
        if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}").returncode == 0:
            errors.append(f"tag '{tag}' は既にあります。config.py の CURRENT_VERSION を上げるか、tag を削除してください。")
        r = git("ls-remote", "--tags", "origin", tag)
        if r.returncode != 0:
            warns.append("リモート 'origin' を確認できませんでした（未設定またはネットワーク/認証の問題）。")
        elif r.stdout.strip():
            errors.append(f"リモートに tag '{tag}' が既にあります。")

    print(f"=== リリース準備: {repo} {tag}（{args.variant}）===")
    if branch:
        print(f"  ブランチ: {branch} / コミット: {commit}")
    for w in warns:
        print("  警告:", w)
    if errors:
        for e in errors:
            print("  エラー:", e)
        return 1

    # ---- アップロード用ファイルを用意 ----
    out = os.path.join(ROOT, "release", tag)
    os.makedirs(out, exist_ok=True)
    asset_exe = f"StreamClip-{tag}-win64{'-cpu' if args.variant == 'cpu' else ''}.exe"
    shutil.copy2(exe, os.path.join(out, asset_exe))
    exe_hash = sha256_of(exe)
    with open(os.path.join(out, asset_exe + ".sha256"), "w", encoding="utf-8") as f:
        f.write(f"{exe_hash} *{asset_exe}\n")
    assets = [os.path.join(out, asset_exe), os.path.join(out, asset_exe + ".sha256")]
    info = [(asset_exe, "StreamClip 本体" + ("（CPU 版）" if args.variant == "cpu" else ""), exe_hash)]

    cuda_src = os.path.join(dist, "StreamClip_cuda_libs.zip")
    if args.variant == "gpu" and not args.no_cuda_libs and os.path.isfile(cuda_src):
        cuda_asset = f"StreamClip-cuda-libs-{tag}.zip"
        shutil.copy2(cuda_src, os.path.join(out, cuda_asset))
        assets.append(os.path.join(out, cuda_asset))
        info.append((cuda_asset, "GPU 字幕生成用（展開して nvidia フォルダを exe の横へ）", sha256_of(cuda_src)))

    if args.notes:
        notes = os.path.abspath(args.notes)
        if not os.path.isfile(notes):
            print(f"  エラー: --notes のファイルがありません: {notes}")
            return 1
    else:
        notes = os.path.join(out, "notes.md")
        if not os.path.isfile(notes):
            with open(notes, "w", encoding="utf-8") as f:
                f.write(default_notes(tag, info, args.variant))
            print(f"  リリースノートの雛形を作りました: {notes}\n  → 「変更点」を書き換えてから、もう一度実行してください。")
    with open(notes, encoding="utf-8") as f:
        notes_text = f.read()
    placeholder_left = PLACEHOLDER in notes_text

    print("  アップロード予定:")
    for a in assets:
        print(f"    - {os.path.basename(a)}  ({human(os.path.getsize(a))})")
        if os.path.getsize(a) >= 2 * 1024 ** 3:
            print("      エラー: GitHub のリリースは 1ファイル 2GB までです。")
            return 1

    gh_cmd = ["gh", "release", "create", tag, *assets, "--repo", repo, "--title", f"StreamClip {tag}",
              "--notes-file", notes, "--verify-tag"]
    if args.draft:
        gh_cmd.append("--draft")
    if args.prerelease:
        gh_cmd.append("--prerelease")
    commands = [["git", "tag", "-a", tag, "-m", f"StreamClip {tag}"], ["git", "push", "origin", tag], gh_cmd]
    print("\n  実行予定のコマンド:")
    for c in commands:
        print("    $ " + " ".join(shlex.quote(x) for x in c))

    if placeholder_left and not args.allow_placeholder:
        print(f"\n  リリースノートに未記入の箇所があります（{PLACEHOLDER}）。{notes} を編集してください。")
        return 0 if args.dry_run else 1
    if args.dry_run:
        print("\n  --dry-run のため、ここまでです（何も変更していません）。")
        return 0
    if shutil.which("gh") is None:
        print("\n  GitHub CLI (gh) が見つかりません。次のどちらかで進めてください:")
        print("   A) https://cli.github.com/ から gh を入れて `gh auth login` のあと、もう一度実行")
        print(f"   B) 手動: `git tag -a {tag} -m \"StreamClip {tag}\"` → `git push origin {tag}` →")
        print(f"      GitHub の Releases › Draft a new release で tag {tag} を選び、{out} のファイルをアップロード")
        return 0
    if not args.yes:
        if input("\n  本当に実行しますか？ [y/N] ").strip().lower() != "y":
            print("  中止しました。")
            return 0
    for c in commands:
        print("  $ " + " ".join(shlex.quote(x) for x in c))
        r = subprocess.run(c, cwd=ROOT)
        if r.returncode != 0:
            print(f"  エラー: コマンドが失敗しました（終了コード {r.returncode}）。ここで中断します。")
            if c[0] == "gh":
                print("  tag は push 済みです。やり直す場合は上の gh コマンドだけを再実行してください。")
            return 1
    print("\n  完了しました。GitHub の Releases ページで内容を確認してください。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
