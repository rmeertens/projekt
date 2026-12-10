#!/usr/bin/env python3
"""Build a https://projekt.meertens.dev/#b=... link with calibration + images inside it.

    python3 tools/make_link.py calibration.json [images...] [--lines lines.json]
                               [--max-width 480] [--quality 60] [--format webp|jpeg] [--gray]

Images are matched to cameras by the calibration's "image" field (file name),
otherwise by camera name. With Pillow installed (pip install pillow) images are
shrunk and re-encoded; without it they are embedded as they are.

The payload is base64url( deflate-raw( UTF-8 JSON bundle ) ), the same format the
site's "Share / download" dialog produces.
"""
import argparse, base64, io, json, os, sys, zlib

SITE = "https://projekt.meertens.dev/"


def camera_list(root):
    lst = root.get("cameras", root) if isinstance(root, dict) else root
    if isinstance(lst, list):
        return lst
    return [v for v in lst.values() if isinstance(v, dict)]


def encode_image(path, max_width, quality, fmt, gray):
    try:
        from PIL import Image
    except ImportError:
        data = open(path, "rb").read()
        ext = os.path.splitext(path)[1].lower().lstrip(".")
        mime = {"jpg": "jpeg"}.get(ext, ext)
        return data, f"image/{mime}", None, (1.0, 1.0)
    im = Image.open(path)
    w0, h0 = im.size
    scale = min(1.0, max_width / w0) if max_width else 1.0
    w, h = w0, h0
    if scale < 1:
        w, h = max(1, round(w0 * scale)), max(1, round(h0 * scale))
        im = im.resize((w, h), Image.LANCZOS)
    im = im.convert("L" if gray else "RGB")
    buf = io.BytesIO()
    im.save(buf, format=fmt.upper(), quality=quality)
    # width and height are rounded separately: x and y scale slightly differently
    return buf.getvalue(), f"image/{fmt}", (w0, h0), (w / w0, h / h0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("calibration")
    ap.add_argument("images", nargs="*")
    ap.add_argument("--lines")
    ap.add_argument("--max-width", type=int, default=480)
    ap.add_argument("--quality", type=int, default=60)
    ap.add_argument("--format", choices=["webp", "jpeg"], default="webp")
    ap.add_argument("--gray", action="store_true")
    ap.add_argument("--site", default=SITE)
    a = ap.parse_args()

    calib = json.load(open(a.calibration))
    cams = camera_list(calib)
    by_name = {os.path.basename(p).lower(): p for p in a.images}
    by_stem = {os.path.splitext(os.path.basename(p))[0].lower(): p for p in a.images}
    images, scales = {}, {}
    for i, cam in enumerate(cams):
        name = str(cam.get("name", f"cam{i}"))
        ref = cam.get("image") or ""
        path = by_name.get(os.path.basename(ref).lower()) or by_stem.get(os.path.splitext(os.path.basename(ref))[0].lower()) or by_stem.get(name.lower())
        if not path:
            print(f"warning: no image for camera {name}", file=sys.stderr)
            continue
        data, mime, orig_size, scale = encode_image(path, a.max_width, a.quality, a.format, a.gray)
        key = f"{name}.{mime.split('/')[1].replace('jpeg', 'jpg')}"
        images[key] = f"data:{mime};base64," + base64.b64encode(data).decode()
        cam["image"] = key
        if orig_size and not any(k in cam for k in ("width", "image_width", "resolution")):
            cam["width"], cam["height"] = orig_size  # intrinsics refer to the original resolution
        scales[name] = scale
        print(f"{key}: {len(data) / 1024:.1f} KB", file=sys.stderr)

    bundle = {"projekt": 1, "calibration": calib, "images": images}
    if a.lines:
        lines = json.load(open(a.lines))
        lines = lines.get("lines", lines) if isinstance(lines, dict) else lines
        for l in lines:
            s = scales.get(str(l["camera"]), (1.0, 1.0))
            l["a"] = [round(v * k, 2) for v, k in zip(l["a"], s)]
            l["b"] = [round(v * k, 2) for v, k in zip(l["b"], s)]
        bundle["lines"] = lines

    raw = json.dumps(bundle, separators=(",", ":")).encode()
    c = zlib.compressobj(9, zlib.DEFLATED, -15)  # raw deflate, no zlib header
    payload = base64.urlsafe_b64encode(c.compress(raw) + c.flush()).decode().rstrip("=")
    url = f"{a.site}#b={payload}"
    print(f"link length: {len(url):,} characters", file=sys.stderr)
    if len(url) > 1_000_000:
        print("warning: over 1 MB; Firefox will refuse it (Chrome/Edge allow 2 MB)", file=sys.stderr)
    print(url)


if __name__ == "__main__":
    main()
