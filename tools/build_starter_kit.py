#!/usr/bin/env python3
"""Pack examples/starter-kit/ (+ tools/make_link.py) into examples/projekt-starter-kit.zip.

Run after changing anything in the starter kit:
    node tools/build_format_reference.mjs && python3 tools/build_starter_kit.py
Timestamps are fixed so the zip only changes when its contents do.
"""
import os, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KIT = os.path.join(ROOT, "examples", "starter-kit")
OUT = os.path.join(ROOT, "examples", "projekt-starter-kit.zip")
PREFIX = "projekt-starter-kit/"

files = []
for d, _, names in os.walk(KIT):
    for n in names:
        if not n.startswith("."):
            p = os.path.join(d, n)
            files.append((p, PREFIX + os.path.relpath(p, KIT).replace(os.sep, "/")))
files.append((os.path.join(ROOT, "tools", "make_link.py"), PREFIX + "tools/make_link.py"))

with zipfile.ZipFile(OUT, "w") as z:
    for src, arc in sorted(files, key=lambda f: f[1]):
        info = zipfile.ZipInfo(arc, date_time=(2026, 1, 1, 0, 0, 0))
        info.external_attr = (0o755 if arc.endswith(".py") else 0o644) << 16
        # images are already compressed: store them, deflate the text files
        info.compress_type = zipfile.ZIP_STORED if arc.endswith((".jpg", ".png", ".webp")) else zipfile.ZIP_DEFLATED
        with open(src, "rb") as f:
            z.writestr(info, f.read())
print(f"wrote {os.path.relpath(OUT, ROOT)}: {len(files)} files, {os.path.getsize(OUT) / 1024:.0f} KB")
