#!/usr/bin/env python3
"""
Detect and repair JPEG files that use a DNL (Define Number of Lines) marker.

The JPEG standard allows an encoder to write 0 as the image height in the
frame header (SOFn) and supply the real height afterwards in a DNL marker
(FFDC) following the first scan. Almost no decoder supports this (libjpeg
reports "Empty JPEG image (DNL not supported)"), so such files fail to open
in most software even though the image data is intact.

This tool:
  1. walks the marker structure (skipping entropy-coded data correctly,
     including byte stuffing and RSTn markers),
  2. if the frame height is 0, takes the height from the DNL marker (or from
     --height if the DNL is missing) and writes it into the SOF header,
  3. removes the DNL marker,
  4. optionally converts SOF1 (extended sequential) to SOF0 (baseline) when
     the file already satisfies baseline constraints, for maximum
     compatibility (--no-baseline to skip),
  5. verifies the result decodes, if Pillow is installed.

Usage:
  python fix_dnl_jpeg.py image.jpg [more.jpg ...]      # writes image_fixed.jpg
  python fix_dnl_jpeg.py -r photos/ -o repaired/       # batch, recursive
  python fix_dnl_jpeg.py --check *.jpg                 # report only
  python fix_dnl_jpeg.py --in-place image.jpg          # keeps image.jpg.bak
"""

import argparse
import io
import os
import shutil
import struct
import sys

JPEG_EXTS = {".jpg", ".jpeg", ".jpe", ".jfif"}

# Markers without a length field.
STANDALONE = {0x01, 0xD8, 0xD9} | set(range(0xD0, 0xD8))
# Frame header markers (SOF0-SOF15 minus DHT/JPG/DAC).
SOF_MARKERS = set(range(0xC0, 0xD0)) - {0xC4, 0xC8, 0xCC}
SOF_NAMES = {
    0xC0: "baseline", 0xC1: "extended sequential", 0xC2: "progressive",
    0xC3: "lossless", 0xC5: "differential sequential",
    0xC6: "differential progressive", 0xC7: "differential lossless",
    0xC9: "arithmetic sequential", 0xCA: "arithmetic progressive",
    0xCB: "arithmetic lossless", 0xCD: "arithmetic differential sequential",
    0xCE: "arithmetic differential progressive",
    0xCF: "arithmetic differential lossless",
}


class JpegError(Exception):
    pass


class Segment:
    def __init__(self, marker, offset, end):
        self.marker = marker  # second marker byte, e.g. 0xC0
        self.offset = offset  # offset of the 0xFF byte
        self.end = end        # offset just past the segment (and its scan data, for SOS)


def skip_entropy_data(data, pos):
    """Return the offset of the first marker that ends the entropy-coded data at pos."""
    n = len(data)
    while True:
        pos = data.find(b"\xff", pos)
        if pos < 0 or pos + 1 >= n:
            return n  # truncated file: data runs to EOF
        nxt = data[pos + 1]
        if nxt == 0x00 or 0xD0 <= nxt <= 0xD7:  # stuffed byte or restart marker
            pos += 2
        elif nxt == 0xFF:  # fill byte before a marker
            pos += 1
        else:
            return pos


def parse_segments(data):
    if not data.startswith(b"\xff\xd8"):
        raise JpegError("not a JPEG file (missing SOI marker)")
    segments = [Segment(0xD8, 0, 2)]
    pos, n = 2, len(data)
    while pos < n:
        if data[pos] != 0xFF:
            raise JpegError(f"expected marker at offset 0x{pos:x}, found 0x{data[pos]:02x}")
        while pos + 1 < n and data[pos + 1] == 0xFF:  # fill bytes
            pos += 1
        if pos + 1 >= n:
            break
        marker = data[pos + 1]
        if marker in STANDALONE:
            segments.append(Segment(marker, pos, pos + 2))
            pos += 2
            if marker == 0xD9:
                break
            continue
        if pos + 4 > n:
            raise JpegError(f"truncated segment header at offset 0x{pos:x}")
        length = struct.unpack(">H", data[pos + 2:pos + 4])[0]
        if length < 2 or pos + 2 + length > n:
            raise JpegError(f"bad length {length} for marker FF{marker:02X} at 0x{pos:x}")
        end = pos + 2 + length
        if marker == 0xDA:
            end = skip_entropy_data(data, end)
        segments.append(Segment(marker, pos, end))
        pos = end
    return segments


def analyze(data):
    """Return a dict describing the file's frame, DNL marker and baseline compatibility."""
    segments = parse_segments(data)
    info = {"segments": segments, "sof": None, "dnl": [], "eoi": False,
            "max_huff_id": 0, "scans": 0}
    for seg in segments:
        m = seg.marker
        if m in SOF_MARKERS:
            if info["sof"] is not None:
                raise JpegError("multiple frame headers (hierarchical JPEG) not supported")
            p = seg.offset + 4
            precision, height, width, ncomp = struct.unpack(">BHHB", data[p:p + 6])
            info.update(sof=seg, sof_type=m, precision=precision,
                        height=height, width=width, ncomp=ncomp)
        elif m == 0xDC:
            height = struct.unpack(">H", data[seg.offset + 4:seg.offset + 6])[0]
            info["dnl"].append((seg, height))
        elif m == 0xC4:
            p, end = seg.offset + 4, seg.offset + 2 + struct.unpack(">H", data[seg.offset + 2:seg.offset + 4])[0]
            while p + 17 <= end:
                info["max_huff_id"] = max(info["max_huff_id"], data[p] & 0x0F)
                p += 17 + sum(data[p + 1:p + 17])
        elif m == 0xDA:
            info["scans"] += 1
            ns = data[seg.offset + 4]
            for i in range(ns):
                t = data[seg.offset + 6 + 2 * i]
                info["max_huff_id"] = max(info["max_huff_id"], t >> 4, t & 0x0F)
        elif m == 0xD9:
            info["eoi"] = True
    if info["sof"] is None:
        raise JpegError("no frame header (SOF) found")
    return info


def repair(data, height_override=None, to_baseline=True):
    """Return (fixed_bytes or None, list of messages). None means nothing needed fixing."""
    info = analyze(data)
    msgs = []
    sof_type = info["sof_type"]
    msgs.append(f"SOF{sof_type - 0xC0} ({SOF_NAMES.get(sof_type, '?')}), "
                f"{info['width']}x{info['height']}, {info['ncomp']} component(s), "
                f"{info['precision']}-bit, {info['scans']} scan(s)")

    out = bytearray(data)
    changed = False
    dnl_height = info["dnl"][0][1] if info["dnl"] else None
    if info["dnl"]:
        msgs.append(f"DNL marker at 0x{info['dnl'][0][0].offset:x} declares height {dnl_height}")

    if info["height"] == 0:
        new_height = height_override or dnl_height
        if not new_height:
            raise JpegError("frame height is 0 and no DNL marker was found; "
                            "pass --height N to supply one")
        if height_override and dnl_height and height_override != dnl_height:
            msgs.append(f"warning: --height {height_override} overrides DNL height {dnl_height}")
        struct.pack_into(">H", out, info["sof"].offset + 5, new_height)
        msgs.append(f"fixed: frame height 0 -> {new_height}")
        changed = True
    elif height_override and height_override != info["height"]:
        struct.pack_into(">H", out, info["sof"].offset + 5, height_override)
        msgs.append(f"fixed: frame height {info['height']} -> {height_override} (forced)")
        changed = True

    if to_baseline and sof_type == 0xC1 and changed:
        if info["precision"] == 8 and info["max_huff_id"] <= 1:
            out[info["sof"].offset + 1] = 0xC0
            msgs.append("fixed: SOF1 -> SOF0 (file already meets baseline constraints)")
        else:
            msgs.append("note: kept SOF1 (not baseline-compatible)")

    if info["dnl"] and (changed or info["height"] != 0):
        # Remove DNL segments, back to front so earlier offsets stay valid.
        for seg, _ in reversed(info["dnl"]):
            del out[seg.offset:seg.end]
        msgs.append(f"fixed: removed {len(info['dnl'])} DNL marker(s)")
        changed = True

    if changed and not info["eoi"]:
        out += b"\xff\xd9"
        msgs.append("fixed: appended missing EOI marker")

    return (bytes(out) if changed else None), msgs


def verify(data):
    """Try to decode with Pillow. Returns a status string, or None if Pillow is unavailable."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return f"OK ({im.size[0]}x{im.size[1]} {im.mode})"
    except Exception as e:
        return f"FAILED ({e})"


def iter_inputs(paths, recursive):
    for p in paths:
        if os.path.isdir(p):
            walker = os.walk(p) if recursive else [(p, [], os.listdir(p))]
            for root, _, files in walker:
                for f in sorted(files):
                    if os.path.splitext(f)[1].lower() in JPEG_EXTS:
                        yield os.path.join(root, f)
        else:
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(description="Detect and repair JPEGs that rely on a DNL marker "
                                             "(height 0 in the frame header).")
    ap.add_argument("paths", nargs="+", help="JPEG files or directories")
    ap.add_argument("-r", "--recursive", action="store_true", help="recurse into directories")
    ap.add_argument("-o", "--output-dir", help="write repaired files here (default: next to input)")
    ap.add_argument("--suffix", default="_fixed", help="suffix for output names (default: _fixed)")
    ap.add_argument("--in-place", action="store_true", help="overwrite inputs, keeping a .bak copy")
    ap.add_argument("--check", action="store_true", help="only report, don't write anything")
    ap.add_argument("--height", type=int, help="height to use if the DNL marker is missing")
    ap.add_argument("--no-baseline", action="store_true", help="don't convert SOF1 to SOF0")
    ap.add_argument("-q", "--quiet", action="store_true", help="only print files that need fixing")
    args = ap.parse_args(argv)

    counts = {"fixed": 0, "ok": 0, "error": 0}
    for path in iter_inputs(args.paths, args.recursive):
        try:
            with open(path, "rb") as f:
                data = f.read()
            fixed, msgs = repair(data, args.height, not args.no_baseline)
        except (OSError, JpegError) as e:
            print(f"{path}: ERROR: {e}")
            counts["error"] += 1
            continue

        if fixed is None:
            counts["ok"] += 1
            if not args.quiet:
                print(f"{path}: no DNL problem found ({msgs[0]})")
            continue

        counts["fixed"] += 1
        print(f"{path}: needs repair")
        for m in msgs:
            print(f"    {m}")
        if args.check:
            continue

        if args.in_place:
            dest = path
            shutil.copy2(path, path + ".bak")
        else:
            base, ext = os.path.splitext(os.path.basename(path))
            folder = args.output_dir or os.path.dirname(path)
            os.makedirs(folder or ".", exist_ok=True)
            dest = os.path.join(folder, base + args.suffix + ext)
        with open(dest, "wb") as f:
            f.write(fixed)
        status = verify(fixed)
        print(f"    wrote {dest}" + (f", decode check: {status}" if status else ""))

    if not args.quiet or counts["fixed"] or counts["error"]:
        print(f"\n{counts['fixed']} repaired{' (check only)' if args.check else ''}, "
              f"{counts['ok']} fine, {counts['error']} error(s)")
    return 1 if counts["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
