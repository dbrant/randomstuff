"""Convert an odc (POSIX.1 portable, magic 070707) cpio archive to tar,
preserving mtime, mode, uid/gid, without extracting to disk.
Dmitry Brant, 2026"""
import io
import stat
import sys
import tarfile

src, dst = sys.argv[1], sys.argv[2]
seen = {}  # (dev, ino) -> name, for reporting hard links
count = 0

with open(src, "rb") as f, tarfile.open(dst, "w", format=tarfile.PAX_FORMAT) as tar:
    while True:
        hdr = f.read(76)
        if len(hdr) < 76:
            sys.exit("unexpected EOF in header")
        if hdr[:6] != b"070707":
            sys.exit(f"bad magic at offset {f.tell() - 76}: {hdr[:6]!r}")
        fld = lambda a, b: int(hdr[a:b], 8)
        dev, ino, mode = fld(6, 12), fld(12, 18), fld(18, 24)
        uid, gid, nlink = fld(24, 30), fld(30, 36), fld(36, 42)
        mtime, namesize, filesize = fld(48, 59), fld(59, 65), fld(65, 76)
        name = f.read(namesize).rstrip(b"\0").decode("latin-1")
        if name == "TRAILER!!!":
            break
        data = f.read(filesize)
        if len(data) != filesize:
            sys.exit(f"truncated data for {name}")

        ti = tarfile.TarInfo(name)
        ti.mtime, ti.mode, ti.uid, ti.gid = mtime, stat.S_IMODE(mode), uid, gid
        if stat.S_ISDIR(mode):
            ti.type = tarfile.DIRTYPE
            tar.addfile(ti)
        elif stat.S_ISREG(mode):
            if nlink > 1:
                key = (dev, ino)
                if key in seen:
                    print(f"note: {name} is a hard link to {seen[key]} (stored as a regular file)")
                seen.setdefault(key, name)
            ti.type, ti.size = tarfile.REGTYPE, filesize
            tar.addfile(ti, io.BytesIO(data))
        elif stat.S_ISLNK(mode):
            ti.type, ti.linkname = tarfile.SYMTYPE, data.decode("latin-1")
            tar.addfile(ti)
        else:
            sys.exit(f"unsupported entry type {oct(mode)} for {name}")
        count += 1

print(f"converted {count} entries")
