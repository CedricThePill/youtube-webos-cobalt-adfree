#!/usr/bin/env python3
"""compare_ipk.py OURS.ipk OFFICIAL.ipk — is our build the official release, byte for byte?

Exit 0 = every file identical, except build timestamps the fdk-aac library embeds (`__TIME__`, "HH:MM:SS"),
plus at most MAX_STRAY other bytes in that library, each inside a small 32-bit offset that moved by < 256
(rodata offsets to those strings; 5 bytes in 4 offsets seen in v3.0.1).
The linker may merge equal timestamps in another order, so the strings are compared as a sorted multiset.
Known limit: a deliberate change of <= 8 small-valued bytes in libfdk-aac.so would pass (fuzz: 10/300 one-bit
flips in its small-number tables look like a moved offset). Everything else must match exactly.
Two more differences are accepted only when elf_reorder.py can explain EVERY changed byte (v3.1.0, 2026-12-27):
Cobalt's embedded web files packed in another order, and a different number of build times in libfdk-aac.so.
libfdk-aac.so also embeds one build date (`__DATE__`): a different valid date, <= 60 days apart, is accepted (v3.2.2).
Exit 1 = anything else differs (a file added/removed, changed, or any unexplained byte).
Prints a short report either way.
"""
import hashlib
import io
import re
import struct
import sys
import tarfile

import elf_reorder

ALLOWED = "libfdk-aac.so"
MAX_STRAY = 8
TIME = re.compile(rb"\d\d:\d\d:\d\d")


def ar_members(path):
    data = open(path, "rb").read()
    assert data[:8] == b"!<arch>\n", "%s is not an ipk (ar archive)" % path
    pos, out = 8, {}
    while pos < len(data):
        name = data[pos:pos + 16].decode().strip().rstrip("/")
        size = int(data[pos + 48:pos + 58].decode().strip())
        out[name] = data[pos + 60:pos + 60 + size]
        pos += 60 + size + (size % 2)
    return out


def files(path):
    data = next(v for k, v in ar_members(path).items() if k.startswith("data.tar"))
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        for m in t.getmembers():
            if m.isfile():
                out[m.name.lstrip("./")] = t.extractfile(m).read()
    return out


def strings(data):
    return sorted(re.findall(rb"[\x20-\x7e]{4,}", data))


def stray_bytes(a, b):
    """Differing bytes outside the block of HH:MM:SS strings, or None if not a timestamps-only change.

    Same size, the same strings once every time is blanked (the linker may merge equal timestamps in a
    different order, so only the multiset is compared), and the reshuffle confined to the timestamp block."""
    if len(a) != len(b):
        return None
    ma, mb = TIME.sub(b"XX:XX:XX", a), TIME.sub(b"XX:XX:XX", b)
    if strings(ma) != strings(mb):
        return None
    spots = [m.start() for d in (a, b) for m in TIME.finditer(d)]
    lo, hi = (min(spots) - 64, max(spots) + 72) if spots else (0, -1)
    stray = [i for i, (x, y) in enumerate(zip(ma, mb)) if x != y and not lo <= i <= hi]
    for i in stray:  # each must be inside a small offset (LE u32 < 1 MiB) that moved by < 256
        w = i & ~3
        u, v = int.from_bytes(a[w:w + 4], "little"), int.from_bytes(b[w:w + 4], "little")
        if max(u, v) >= 1 << 20 or abs(u - v) >= 256:
            return None
    return len(stray)


def main(ours, official):
    a, b = files(ours), files(official)
    problems, notes = [], []
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            problems.append("%s only in %s" % (name, "ours" if name in a else "official"))
        elif a[name] != b[name]:
            mine, day = a[name], ""
            if name.endswith("/" + ALLOWED) or name == ALLOWED:
                mine, day = elf_reorder.same_build_date(mine, b[name])
                n = stray_bytes(mine, b[name])
                if n is not None and n <= MAX_STRAY:
                    notes.append("%s: %sbuild timestamps only (+%d offset bytes)" % (name, day, n))
                    continue
            explain = {"cobalt": elf_reorder.same_resources, ALLOWED: elf_reorder.same_but_shifted}.get(
                name.rsplit("/", 1)[-1])
            why = ""
            if explain:
                try:
                    notes.append("%s: %s%s" % (name, day, explain(mine, b[name])))
                    continue
                except (elf_reorder.Differs, IndexError, ValueError, KeyError, struct.error) as e:
                    why = " (%s)" % e
            problems.append("%s differs%s" % (name, why))
    same = len(set(a) & set(b)) - len([p for p in problems if " differs" in p]) - len(notes)
    print("files: ours %d, official %d, byte-identical %d" % (len(a), len(b), same))
    for n in notes:
        print("ok    " + n)
    for p in problems:
        print("FAIL  " + p)
    print("sha256 ours %s" % hashlib.sha256(open(ours, "rb").read()).hexdigest())
    print("RESULT: %s" % ("IDENTICAL" if not problems else "MISMATCH"))
    return 0 if not problems else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
