#!/usr/bin/env python3
"""
pickfix.py -- analyse and repair Pick R83-era hard disk images.

Two independent problems are handled.

1. LAYOUT
   The Pick boot record does not use the MBR partition entry.  It stores the
   ABSOLUTE LBA of itself in its own parameter block and loads the second
   stage from <that LBA>+1.  The running kernel addresses the disk absolutely
   as well, so if an image has been re-imaged or re-aligned (a recovery tool
   putting the partition at LBA 2048 instead of 63, say) nothing boots -- the
   loader reads whatever happens to live at the declared LBA and wanders off.
   Patching the declared LBA is NOT sufficient: the payload has to be moved,
   because the kernel keeps using absolute addresses after the loader is done.

2. PROTECTION
   The second stage guards itself with a prefetch-queue trick:

       xchg [d], al        ; al = 0, clobbers the jump displacement at d
       jmp  short +5       ; only reaches the real path from the prefetch queue
       ljmp 0FFFFh:0       ; ...otherwise control lands here and resets the box
       xchg [d], al        ; restore, so the image checksums still match

   Real 8086/286/386 hardware executes the stale prefetched displacement and
   carries on; emulators and single-stepping debuggers re-read memory, see the
   zeroed displacement, fall through and reset.  A pair of 16-bit additive
   checksums over the loader guards the trick, so the patch applied here is
   SUM-PRESERVING: the protection code still runs and still passes its own
   checks, it simply can no longer reach the reset vector.

Usage
    pickfix.py IMAGE                    analyse only, no writes
    pickfix.py IMAGE --fix OUT          write a repaired image to OUT
    pickfix.py IMAGE --fix-in-place     patch IMAGE directly (no relocation)

    --no-relocate        skip the layout repair
    --no-unprotect       skip the protection patch
    --repair-checksums   rewrite stored checksums that no longer match, to
                         rescue an image somebody has already hand-patched
    --deep-scan          scan every sector for the boot record
"""

import argparse
import os
import shutil
import struct
import sys

SEC = 512
VBR_RELOC = 0x800                                  # where the boot record relocates itself
RESET_VECTORS = (bytes.fromhex('ea0000ffff'),      # ljmp FFFF:0000
                 bytes.fromhex('eaf0ff00f0'))      # ljmp F000:FFF0


# --------------------------------------------------------------- boot record

def looks_like_vbr(b):
    """Cheap structural test for a Pick R8x boot record."""
    if len(b) < SEC or b[0] != 0xE9 or b[2] != 0x00:
        return False
    if b[0x1FE:0x200] != b'\x55\xAA':
        return False
    ver = b[8:0x10]
    if not (ver[:1].isalpha() and all(32 <= c < 127 for c in ver)):
        return False
    drive, spt = b[0x20], b[0x21]
    spc, = struct.unpack('<H', b[0x22:0x24])
    start, count = struct.unpack('<II', b[0x24:0x2C])
    return (drive in (0x00, 0x80, 0x81) and 1 <= spt <= 255
            and 0 < spc <= 65535 and 0 < count <= 8192 and start < (1 << 28))


def parse_vbr(b):
    p = {'version': b[8:0x10].decode('latin1').rstrip('\x00 '),
         'drive': b[0x20], 'spt': b[0x21]}
    p['spc'], = struct.unpack('<H', b[0x22:0x24])
    p['start'], p['count'] = struct.unpack('<II', b[0x24:0x2C])
    p['cyl'], = struct.unpack('<H', b[0x30:0x32])
    p['heads'], p['gspt'] = b[0x32], b[0x33]
    p['frames'], = struct.unpack('<I', b[0x38:0x3C])
    return p


def find_vbrs(fh, size, deep=False):
    """Return [(lba, sector_bytes)] for every Pick boot record found."""
    hits = []
    if not deep:
        cands = [0, 63, 2048]
        fh.seek(0)
        mbr = fh.read(SEC)
        if len(mbr) == SEC and mbr[0x1FE:] == b'\x55\xAA':
            for i in range(4):
                e = mbr[0x1BE + 16 * i:0x1CE + 16 * i]
                lba, = struct.unpack('<I', e[8:12])
                if e[4] and lba:
                    cands.append(lba)
        for lba in sorted(set(cands)):
            if (lba + 1) * SEC > size:
                continue
            fh.seek(lba * SEC)
            b = fh.read(SEC)
            if looks_like_vbr(b):
                hits.append((lba, b))
        if hits:
            return hits

    lba, chunk = 0, 1 << 22
    while True:
        fh.seek(lba * SEC)
        buf = fh.read(chunk)
        if not buf:
            break
        for off in range(0, len(buf) - SEC + 1, SEC):
            if buf[off] != 0xE9:
                continue
            b = buf[off:off + SEC]
            if looks_like_vbr(b):
                hits.append((lba + off // SEC, b))
        lba += len(buf) // SEC
    return hits


def load_base_of(vbr):
    """Address the boot code loads the second stage to (mov ax,seg / mov es,ax)."""
    for i in range(len(vbr) - 5):
        if vbr[i] == 0xB8 and vbr[i + 3:i + 5] == b'\x8E\xC0':
            seg, = struct.unpack('<H', vbr[i + 1:i + 3])
            if seg:
                return seg * 16
    return 0xA00


# ----------------------------------------------------------------- memory map

class Loaded(object):
    """Boot record plus second stage as the CPU sees them, with a reverse map."""

    def __init__(self, fh, lba, vbr, params):
        self.vbr_lba = lba
        self.base = load_base_of(vbr)
        self.s2_lba = params['start'] + 1
        self.s2_cnt = max(0, params['count'] - 1)
        fh.seek(self.s2_lba * SEC)
        raw = fh.read(self.s2_cnt * SEC)
        self.s2 = bytearray(raw.ljust(self.s2_cnt * SEC, b'\x00'))
        self.vbr = bytearray(vbr)
        self.dirty_vbr = False
        self.dirty = set()

    def __getitem__(self, a):
        if VBR_RELOC <= a < VBR_RELOC + SEC:
            return self.vbr[a - VBR_RELOC]
        i = a - self.base
        return self.s2[i] if 0 <= i < len(self.s2) else None

    def read(self, a, n):
        out = bytearray()
        for k in range(n):
            b = self[a + k]
            if b is None:
                raise IndexError('address 0x%X outside loaded image' % (a + k))
            out.append(b)
        return bytes(out)

    def word(self, a):
        lo, hi = self[a], self[a + 1]
        return None if lo is None or hi is None else lo | (hi << 8)

    def write(self, a, data):
        for k, byte in enumerate(data):
            p = a + k
            if VBR_RELOC <= p < VBR_RELOC + SEC:
                self.vbr[p - VBR_RELOC] = byte
                self.dirty_vbr = True
            else:
                i = p - self.base
                if not 0 <= i < len(self.s2):
                    raise IndexError('address 0x%X outside loaded image' % p)
                self.s2[i] = byte
                self.dirty.add(i // SEC)

    def flush(self, fh):
        if self.dirty_vbr:
            fh.seek(self.vbr_lba * SEC)
            fh.write(self.vbr)
        for s in sorted(self.dirty):
            fh.seek((self.s2_lba + s) * SEC)
            fh.write(self.s2[s * SEC:(s + 1) * SEC])
        return len(self.dirty) + (1 if self.dirty_vbr else 0)


# -------------------------------------------------------------------- scanning

def find_traps(m):
    """Locate reset-vector jumps and classify the prefetch-queue traps."""
    out = []
    for vec in RESET_VECTORS:
        i = m.s2.find(vec)
        while i != -1:
            addr = m.base + i
            rec = {'addr': addr, 'vec': vec, 'kind': 'reset-vector jump (unclassified)'}
            if i >= 2 and m.s2[i - 2] == 0xEB:
                jmp = addr - 2
                disp = m.s2[i - 1]
                if jmp + 2 + disp == addr + len(vec):
                    rec['jmp'] = jmp
                    rec['disp_at'] = jmp + 1
                    if i >= 6 and m.s2[i - 6:i - 4] == b'\x86\x06':
                        tgt, = struct.unpack('<H', m.s2[i - 4:i - 2])
                        if tgt == jmp + 1:
                            rec['kind'] = 'prefetch-queue trap'
                            rec['xchg'] = m.base + i - 6
            out.append(rec)
            i = m.s2.find(vec, i + 1)
    return out


def find_checksums(m):
    """Find 'mov si,r / mov cx,n / call sum / cmp|mov [slot],bx' checksum sites."""
    sites = []
    s2 = m.s2
    for i in range(len(s2) - 13):
        if s2[i] != 0xBE or s2[i + 3] != 0xB9 or s2[i + 6] != 0xE8:
            continue
        tail = bytes(s2[i + 9:i + 11])
        if tail == b'\x39\x1e':
            kind = 'verify'
        elif tail == b'\x89\x1e':
            kind = 'store'
        else:
            continue
        region, = struct.unpack('<H', s2[i + 1:i + 3])
        length, = struct.unpack('<H', s2[i + 4:i + 6])
        slot, = struct.unpack('<H', s2[i + 11:i + 13])
        if not length or m[region] is None or m[region + length - 1] is None:
            continue
        if m.word(slot) is None:
            continue
        branch = bytes(s2[i + 13:i + 15])
        if kind == 'store':
            live = None
        elif branch[:1] == b'\x75':
            live = True
        elif branch == b'\x90\x90':
            live = False
        else:
            live = None
        sites.append({'kind': kind, 'at': m.base + i, 'region': region,
                      'length': length, 'slot': slot, 'live': live})
    return sites


def checksum(m, addr, length):
    s = 0
    for k in range(length):
        b = m[addr + k]
        if b is None:
            return None
        s = (s + b) & 0xFFFF
    return s


# -------------------------------------------------------------------- patching

def sum_preserving(old, disp):
    """'jmp short +disp' padded so the byte sum matches the bytes replaced."""
    head = bytes([0xEB, disp])
    n = len(old) - len(head)
    rest = sum(old) - sum(head)
    if n < 0 or not 0 <= rest <= 255 * n:
        return None
    filler = []
    for _ in range(n):
        take = min(255, rest)
        filler.append(take)
        rest -= take
    return head + bytes(filler) if rest == 0 else None


def neutralise(m, trap):
    """Point the reset ljmp at wherever the prefetched path would have gone."""
    old = m.read(trap['addr'], len(trap['vec']))
    dest = trap['jmp'] + 2 + m[trap['disp_at']]
    disp = dest - (trap['addr'] + 2)
    if not 0 <= disp <= 127:
        return None, 'jump distance %d out of range' % disp
    new = sum_preserving(old, disp)
    if new is None:
        return None, 'no sum-preserving encoding exists'
    m.write(trap['addr'], new)
    return (old, new), None


# ------------------------------------------------------------------ relocation

def chs(lba, heads, spt):
    c, r = divmod(lba, heads * spt)
    h, s = divmod(r, spt)
    if c > 1023:
        return bytes([0xFE, 0xFF, 0xFF])
    return bytes([h, (s + 1) | ((c >> 8) << 6), c & 0xFF])


def relocate(src, dst, vbr_lba, p, say):
    heads = p['heads'] or 16
    spt = p['gspt'] or p['spt'] or 63
    total = p['cyl'] * heads * spt
    start = p['start']
    avail = os.path.getsize(src) // SEC - vbr_lba

    if total <= start:
        total = start + avail
        say('  declared geometry unusable; sizing the image from the source')
    plen = total - start
    if plen > avail:
        say('  WARNING: source holds only %d of %d partition sectors; tail zero filled'
            % (avail, plen))
        plen = avail

    with open(src, 'rb') as f:                      # nothing may be silently dropped
        f.seek((vbr_lba + plen) * SEC)
        lost = 0
        while True:
            buf = f.read(1 << 22)
            if not buf:
                break
            for o in range(0, len(buf), SEC):
                if any(buf[o:o + SEC]):
                    lost += 1
        if lost:
            say('  WARNING: %d non-zero sectors past the partition will be dropped' % lost)

        f.seek(0)
        mbr = bytearray(f.read(SEC))
        if mbr[0x1FE:0x200] != b'\x55\xAA':
            say('  source has no usable MBR; writing a bare partition table')
            mbr = bytearray(SEC)
            mbr[0x1FE:0x200] = b'\x55\xAA'
        slot = 0
        for i in range(4):
            e = mbr[0x1BE + 16 * i:0x1CE + 16 * i]
            elba, = struct.unpack('<I', e[8:12])
            if e[4] == 0x40 or elba == vbr_lba:
                slot = i
                break
        mbr[0x1BE + 16 * slot:0x1CE + 16 * slot] = (
            bytes([0x80]) + chs(start, heads, spt) + bytes([0x40])
            + chs(total - 1, heads, spt) + struct.pack('<II', start, plen))
        say('  MBR slot %d -> type 0x40, start LBA %d, %d sectors' % (slot, start, plen))

        with open(dst, 'wb') as o:
            o.write(mbr)
            o.write(b'\x00' * ((start - 1) * SEC))
            f.seek(vbr_lba * SEC)
            left = plen * SEC
            while left > 0:
                buf = f.read(min(1 << 22, left))
                if not buf:
                    break
                o.write(buf)
                left -= len(buf)
            if left > 0:
                o.write(b'\x00' * left)
            if total * SEC > o.tell():
                o.write(b'\x00' * (total * SEC - o.tell()))

    say('  wrote %s: %d sectors, geometry %d/%d/%d'
        % (dst, total, total // (heads * spt), heads, spt))


# ------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description='Analyse and repair Pick R83 disk images.')
    ap.add_argument('image')
    ap.add_argument('--fix', metavar='OUT', help='write a repaired image here')
    ap.add_argument('--fix-in-place', action='store_true', help='modify IMAGE directly')
    ap.add_argument('--no-relocate', action='store_true')
    ap.add_argument('--no-unprotect', action='store_true')
    ap.add_argument('--repair-checksums', action='store_true')
    ap.add_argument('--deep-scan', action='store_true')
    a = ap.parse_args()
    say = print

    size = os.path.getsize(a.image)
    say('%s  (%d bytes, %d sectors)' % (a.image, size, size // SEC))

    with open(a.image, 'rb') as f:
        vbrs = find_vbrs(f, size, a.deep_scan)
    if not vbrs:
        say('no Pick boot record found (try --deep-scan)')
        return 2
    if len(vbrs) > 1:
        say('note: %d boot records found at LBA %s; using the first'
            % (len(vbrs), ', '.join(str(l) for l, _ in vbrs)))

    lba, vbr = vbrs[0]
    p = parse_vbr(vbr)
    say('')
    say('Pick boot record at LBA %d' % lba)
    say('  version          : %s' % p['version'])
    say('  drive/spt/spc    : 0x%02X / %d / %d' % (p['drive'], p['spt'], p['spc']))
    say('  declared start   : LBA %d  (loader reads LBA %d..%d)'
        % (p['start'], p['start'] + 1, p['start'] + p['count'] - 1))
    say('  declared geometry: %d cyl x %d heads x %d spt = %d sectors'
        % (p['cyl'], p['heads'], p['gspt'], p['cyl'] * p['heads'] * p['gspt']))
    say('  filesystem frames: %d' % p['frames'])

    misplaced = (lba != p['start'])
    say('')
    if misplaced:
        say('  *** LAYOUT MISMATCH: boot record sits at LBA %d but declares LBA %d.'
            % (lba, p['start']))
        say('      The loader would read %d foreign sectors and hang.' % (p['count'] - 1))
    else:
        say('  layout OK: the boot record is where it says it is.')

    target = None
    if a.fix:
        target = a.fix
        if misplaced and not a.no_relocate:
            say('')
            say('relocating partition...')
            relocate(a.image, target, lba, p, say)
            lba = p['start']
        else:
            if misplaced:
                say('  NOTE: --no-relocate given; layout left alone (it will not boot)')
            shutil.copyfile(a.image, target)
            say('')
            say('copied to %s' % target)
    elif a.fix_in_place:
        if misplaced and not a.no_relocate:
            say('')
            say('  refusing: this image needs relocation, which cannot be done in place.')
            say('  re-run as:  pickfix.py %s --fix <newimage>' % a.image)
            return 3
        target = a.image

    path = target or a.image
    with open(path, 'r+b' if target else 'rb') as f:
        f.seek(lba * SEC)
        vbr = f.read(SEC)
        p = parse_vbr(vbr)
        eff = dict(p)
        if lba != p['start']:
            # still misplaced (analysis only, or --no-relocate): inspect the
            # second stage where it actually sits, not where the loader looks.
            eff['start'] = lba
        m = Loaded(f, lba, vbr, eff)
        say('')
        say('second stage: LBA %d..%d -> load address 0x%04X..0x%04X%s'
            % (m.s2_lba, m.s2_lba + m.s2_cnt - 1, m.base, m.base + len(m.s2) - 1,
               '  [read from its actual location, not the declared one]'
               if eff['start'] != p['start'] else ''))

        traps = find_traps(m)
        say('')
        say('protection scan:')
        if not traps:
            say('  no reset-vector jumps found (already patched, or a variant)')
        patched = 0
        for t in traps:
            say('  0x%04X  %s' % (t['addr'], t['kind']))
            if t['kind'] != 'prefetch-queue trap':
                continue
            say('          xchg [0x%04X],al at 0x%04X clobbers the displacement at 0x%04X'
                % (t['disp_at'], t['xchg'], t['disp_at']))
            if target and not a.no_unprotect:
                res, err = neutralise(m, t)
                if err:
                    say('          NOT patched: %s' % err)
                else:
                    old, new = res
                    say('          patched %s -> %s  (byte sum preserved)'
                        % (old.hex(), new.hex()))
                    patched += 1

        sites = find_checksums(m)
        say('')
        say('integrity checksums: %d site(s)' % len(sites))
        bad = []
        nopped = 0
        for s in sites:
            got = checksum(m, s['region'], s['length'])
            stored = m.word(s['slot'])
            ok = (got == stored)
            note = ''
            if s['live'] is False:
                note = '  [branch NOPped -- check disabled]'
                nopped += 1
            elif s['live'] is None and s['kind'] == 'verify':
                note = '  [branch not recognised]'
            say('  %-6s at 0x%04X: region 0x%04X+0x%04X slot 0x%04X  '
                'computed 0x%04X stored 0x%04X  %s%s'
                % (s['kind'], s['at'], s['region'], s['length'], s['slot'],
                   got, stored, 'OK' if ok else 'MISMATCH', note))
            if s['kind'] == 'verify' and not ok:
                bad.append((s, got))
        if nopped:
            say('  %d verify branch(es) already NOPped -- this image has been '
                'hand-cracked before' % nopped)
        if bad and target and a.repair_checksums:
            for s, got in bad:
                m.write(s['slot'], struct.pack('<H', got))
                say('  repaired slot 0x%04X -> 0x%04X' % (s['slot'], got))
        elif bad:
            if nopped >= len([s for s in sites if s['kind'] == 'verify']):
                say('  the mismatch is harmless here: every verify branch is disabled')
            else:
                say('  a live check would print "Protection Violation!"')
            say('  (add --repair-checksums to rewrite the stored values)')

        if target:
            n = m.flush(f)
            say('')
            say('wrote %d sector(s) back to %s' % (n, path))
            if patched:
                say('%d protection trap(s) neutralised.' % patched)
        else:
            say('')
            say('(analysis only -- pass --fix OUT or --fix-in-place to write)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
