# -*- mode: python ; coding: utf-8 -*-
# CPU 版（dist/StreamClip_cpu.exe）。StreamClip.spec を variant=cpu で実行するだけの薄いラッパー。
import os

os.environ["STREAMCLIP_VARIANT"] = "cpu"
os.environ.pop("STREAMCLIP_BUNDLE_CUDA", None)
_main_spec = os.path.join(os.path.abspath(SPECPATH), "StreamClip.spec")  # noqa: F821
exec(compile(open(_main_spec, encoding="utf-8").read(), _main_spec, "exec"), globals())
