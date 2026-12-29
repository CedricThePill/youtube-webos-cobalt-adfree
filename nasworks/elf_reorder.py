"""Explain the two build differences that carry no code change; refuse everything else.

1. `cobalt`: generate_data_header.py packs cobalt/loader/embedded_resources in os.walk() order, i.e. the disk's
   order on that build machine. same_resources() proves both programs hold the same files under the same names, that
   the function filling the table is the same instructions, and that nothing else changed.
2. `libfdk-aac.so`: each module embeds __TIME__. A different NUMBER of distinct seconds changes the length of the
   string block and moves what follows. same_but_shifted() rebuilds the old->new address map and checks that every
   changed word is a pointer that follows it.

   The library also embeds ONE __DATE__; same_build_date() evens it out first (v3.2.2: built one day apart).

Both return a short description, or raise Differs. Little-endian ARM32 ELF only.
"""
import bisect
import collections
import datetime
import re
import struct

TIME = re.compile(rb"\d\d:\d\d:\d\d\Z")

MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
DATE = re.compile(rb"(?<=\0)(%s) ([ 123]\d) (20\d\d)(?=\0)" % "|".join(MONTHS).encode())
MAX_DAYS = 60    # we build within hours or days of the official release


class Differs(Exception):
    pass


def need(ok, why):
    if not ok:
        raise Differs(why)


def u32(d, i):
    return struct.unpack_from("<I", d, i)[0]


def sections(d):
    """name -> (type, flags, address, offset, size), in file order"""
    need(d[:7] == b"\x7fELF\x01\x01\x01", "not a 32-bit little-endian ELF")
    shoff = u32(d, 32)
    size, count, names = struct.unpack_from("<HHH", d, 46)
    heads = [struct.unpack_from("<10I", d, shoff + i * size) for i in range(count)]
    base = heads[names][4]
    out = collections.OrderedDict()
    for h in heads:
        name = d[base + h[0]:d.index(b"\0", base + h[0])].decode()
        need(name not in out, "repeated section " + name)
        out[name] = (h[1], h[2], h[3], h[4], h[5])
    return out


def changed_words(a, b, lo, hi):
    return [i for c in range(lo, hi, 4096) if a[c:min(c + 4096, hi)] != b[c:min(c + 4096, hi)]
            for i in range(c, min(c + 4096, hi), 4) if a[i:i + 4] != b[i:i + 4]]


def constants(d, lo, hi):
    """[offset(s) of the instructions, value, is a movw+movt pair]"""
    last, out = {}, []
    for i in range(lo, hi, 4):
        w = u32(d, i)
        imm, reg = ((w >> 4) & 0xF000) | (w & 0xFFF), (w >> 12) & 15
        if w & 0xFFF00000 == 0xE3000000:
            last[reg] = len(out)
            out.append([(i,), imm, False])
        elif w & 0xFFF00000 == 0xE3400000 and reg in last:
            e = out[last.pop(reg)]
            e[0], e[1], e[2] = e[0] + (i,), e[1] | imm << 16, True
    return out


# ---------------------------------------------------------------------------------------------- cobalt

def table(d, lo, hi, text, ro):
    """Read `out_map["name"] = FileContents(data, sizeof data)` × N: name pointer, data pointer, size."""
    tdelta, rdelta = text[2] - text[3], ro[2] - ro[3]
    inside = lambda v: ro[2] <= v < ro[2] + ro[4]
    cs = constants(d, lo, hi)
    files, spans, names, masked = collections.OrderedDict(), [], [], set()
    i = 0
    while i + 2 < len(cs):
        (o1, name, p1), (o2, data, p2), (o3, size, p3) = cs[i:i + 3]
        if not (p1 and p2 and not p3 and inside(name) and inside(data) and size and inside(data + size)):
            i += 1
            continue
        s = name - rdelta
        text_name = d[s:d.index(b"\0", s)]
        if not re.match(rb"[\w./-]{3,80}\Z", text_name):
            i += 1
            continue
        need(text_name not in files, "file embedded twice")
        files[text_name] = d[data - rdelta:data - rdelta + size]
        spans.append((data - rdelta, data - rdelta + size))
        names.append((s, s + len(text_name)))
        masked.update(o1 + o2 + o3)
        i += 3
    code = collections.Counter()
    for k in range(lo, hi, 4):
        w = u32(d, k)
        if k in masked:
            w &= 0xFFF0F000                                   # the pointer/size; checked through `files`
        elif w & 0x0E000000 == 0x0A000000:                    # b/bl: where it lands, not how far
            rel = ((w & 0xFFFFFF) ^ 0x800000) - 0x800000
            land = k + 8 + rel * 4
            w = (w & 0xFF000000, land + tdelta if not lo <= land < hi else "here")
        code[w] += 1
    return files, spans, names, code


def same_resources(a, b):
    need(len(a) == len(b), "size")
    sa = sections(a)
    need(sa == sections(b), "section table")
    text, ro = sa[".text"], sa[".rodata"]
    t0, t1, r0, r1 = text[3], text[3] + text[4], ro[3], ro[3] + ro[4]
    pos = 0
    for lo, hi in sorted([(t0, t1), (r0, r1)]) + [(len(a), len(a))]:
        need(a[pos:lo] == b[pos:lo], "bytes outside .text/.rodata")
        pos = hi
    words = changed_words(a, b, t0, t1)
    need(words, "data changed but no code refers to it")
    groups = [[words[0], words[0]]]
    for w in words[1:]:
        if w - groups[-1][1] <= 256:
            groups[-1][1] = w
        else:
            groups.append([w, w])
    lo, hi = max(groups, key=lambda g: g[1] - g[0])
    # The first/last entries may be unchanged: widen to the function (push {…, lr} … next push).
    push = lambda w: w & 0xFFFF4000 == 0xE92D4000
    while lo > t0 and not push(u32(a, lo)):
        lo -= 4
    hi += 4
    while hi < t1 and not push(u32(a, hi)):
        hi += 4
    fa, da, na, ca = table(a, lo, hi, text, ro)
    fb, db, nb, cb = table(b, lo, hi, text, ro)
    need(len(fa) >= 2, "embedded file table not found")
    need(fa == fb or dict(fa) == dict(fb), "an embedded file changed")
    need(ca == cb, "the code that fills the file table changed")
    # Every other changed instruction must load the address of the same text.
    rdelta = ro[2] - ro[3]
    lohi = lambda s: (min(x for x, _ in s), max(y for _, y in s))
    (n0, n1), (m0, m1) = lohi(na), lohi(nb)
    for w in words:
        if lo <= w < hi:
            continue
        va, vb = [[v for off, v, pair in constants(d, max(t0, w - 64), min(t1, w + 68)) if pair and w in off]
                  for d in (a, b)]
        need(len(va) == len(vb) == 1, "changed instruction at 0x%x" % w)
        need(u32(a, w) & 0xFFF0F000 == u32(b, w) & 0xFFF0F000, "changed instruction at 0x%x" % w)
        pa, pb = va[0] - rdelta, vb[0] - rdelta
        need(n0 <= pa < n1 and m0 <= pb < m1, "pointer out of the name block at 0x%x" % w)
        need(a[pa:a.index(b"\0", pa)] == b[pb:b.index(b"\0", pb)], "pointer to another text at 0x%x" % w)
    # Data: only the names and the files may have moved, and between the files there is only padding.
    blocks = []
    for sp_a, sp_b in ((na, nb), (da, db)):
        (x0, x1), (y0, y1) = lohi(sp_a), lohi(sp_b)
        s, e = min(x0, y0), max(x1, y1)
        blocks.append((s, e))
        for d, spans in ((a, sp_a), (b, sp_b)):
            at = s
            for p, q in sorted(spans) + [(e, e)]:
                need(p >= at and p - at < 16 and not any(d[at:p]), "unexplained data between embedded files")
                at = q
    pos = r0
    for s, e in sorted(blocks) + [(r1, r1)]:
        for w in changed_words(a, b, pos & ~3, s):            # a pointer in a data table: to the same text?
            if w < pos:
                continue
            pa, pb = u32(a, w) - rdelta, u32(b, w) - rdelta
            need(n0 <= pa < n1 and m0 <= pb < m1 and
                 a[pa:a.index(b"\0", pa)] == b[pb:b.index(b"\0", pb)], "read-only data at 0x%x" % w)
            words.append(w)
        pos = (e + 3) & ~3
        need(a[e:pos] == b[e:pos], "read-only data at 0x%x" % e)
    return "the same %d embedded files in another order (%d pointers moved)" % (len(fa), len(words))


# ---------------------------------------------------------------------------------------------- fdk-aac

def pieces(d, lo, hi):
    out, at = [], lo
    for s in d[lo:hi].split(b"\0"):
        if s:
            out.append((at, s))
        at += len(s) + 1
    return out


def same_build_date(a, b):
    """(a with b's build date, note). Only the single __DATE__ string of each file, at the same offset, may differ;
    anything unusual leaves `a` as it is, so the comparison that follows refuses it."""
    da, db = list(DATE.finditer(a)), list(DATE.finditer(b))
    if len(da) != 1 or len(db) != 1 or da[0].start() != db[0].start() or da[0].group() == db[0].group():
        return a, ""
    try:
        x, y = [datetime.date(int(m[3]), MONTHS.index(m[1].decode()) + 1, int(m[2])) for m in (da[0], db[0])]
    except ValueError:                                         # e.g. Feb 31
        return a, ""
    # __DATE__ pads the day with a space, never a zero
    if abs((x - y).days) > MAX_DAYS or any(m[2][:1] == b"0" for m in (da[0], db[0])):
        return a, ""
    s, e = da[0].span()
    return a[:s] + db[0].group() + a[e:], "built %s, official %s; " % (x, y)


def same_but_shifted(a, b):
    sa, sb = sections(a), sections(b)
    need(list(sa) == list(sb), "section names")
    ra, rb = sa[".rodata"], sb[".rodata"]
    need(ra[:4] == rb[:4] and ra[2] == ra[3], ".rodata moved")
    base, grow = ra[3], rb[4] - ra[4]
    need(0 < abs(grow) <= 64, ".rodata grew by %d" % grow)
    A, B = a[base:base + ra[4]], b[base:base + rb[4]]
    # 1. text block with the times: same strings in the same order, except the times
    start = next(i for i, (x, y) in enumerate(zip(A, B)) if x != y)
    start = A.rfind(b"\0", 0, start) + 1
    need(TIME.match(A[start:start + 8]) and TIME.match(B[start:start + 8]), "first change is not a build time")
    pa = pieces(A, start, min(start + 4096, len(A)))
    pb = pieces(B, start, min(start + 4096, len(B)))
    clean = lambda p: [(o, s) for o, s in p if not TIME.match(s)]
    moves, times = [], [[o for o, s in p if TIME.match(s)] for p in (pa, pb)]
    need(times[0] and len(times[0]) <= 32 and len(times[1]) <= 32, "build times")
    last = max(times[0][-1], 0), max(times[1][-1], 0)
    for (o, s), (q, t) in zip(clean(pa), clean(pb)):
        if s != t:
            break
        moves.append((o, o + len(s) + 1, q - o))
    end_a, end_b = moves[-1][1], moves[-1][1] + moves[-1][2]
    need(end_a > last[0] and end_b > last[1], "a text next to the build times changed")
    # 2. the rest: whole blocks moved by a few bytes, only zero padding in between
    i, shifts, pad = end_a, [], 0
    while i < len(A):
        best = (0, 0)
        for sh in range(-64, 65):
            j = i + sh
            if not 0 <= j < len(B):
                continue
            n = min(len(A) - i, len(B) - j)
            if A[i:i + n] == B[j:j + n]:
                k = n
            else:
                l, r = 0, n
                while l < r:                                   # longest common run, by halving
                    m = (l + r + 1) // 2
                    if A[i:i + m] == B[j:j + m]:
                        l = m
                    else:
                        r = m - 1
                k = l
            if k > best[0] or (k == best[0] and k and abs(sh) < abs(best[1])):
                best = (k, sh)
        if best[0] < 16 and i + best[0] < len(A) and A[i] == 0 and pad < 15:
            i, pad = i + 1, pad + 1                            # alignment padding only ours has
            continue
        pad = 0
        need(best[0] >= 16 or i + best[0] == len(A), "read-only data changed near 0x%x" % (base + i))
        shifts.append((i, i + best[0], best[1]))
        i += best[0]
        need(len(shifts) <= 16, "too many moved blocks")
    seen = end_b
    for s, e, sh in shifts:
        need(-16 < s + sh - seen < 16 and not any(B[min(seen, s + sh):max(seen, s + sh)]), "data between moved blocks")
        seen = e + sh
    need(seen == len(B), "end of .rodata")
    moves += [m for m in shifts]
    starts = [m[0] for m in moves]

    def follows(x, y):
        """the address x of ours is the address y of the official one"""
        x, y = x - base, y - base
        if 0 <= x < start or not 0 <= x <= len(A):
            return x == y
        if x in times[0]:
            return y in times[1]
        k = bisect.bisect_right(starts, x) - 1
        if k >= 0 and x < moves[k][1] and y - x == moves[k][2]:
            return True
        return k >= 1 and x - moves[k][0] < 16 and y - x == moves[k - 1][2]   # inside the padding at a seam

    # 3. everything else is unchanged, or a pointer that follows the move
    count = 0
    text = sa[".text"]
    for name, x in sa.items():
        y = sb[name]
        if name in (".rodata", ""):
            continue
        need(x[:2] == y[:2] and x[4] == y[4], "section " + name)
        moved = y[2] - x[2]
        need(moved == 0 or (moved == grow and x[2] >= base + len(A) and x[4] <= 64), "section %s moved" % name)
        if x[0] == 8:                                          # .bss: nothing in the file
            continue
        P, Q = a[x[3]:x[3] + x[4]], b[y[3]:y[3] + y[4]]
        # a pointer that did NOT change although what it points at moved
        if name == ".text":
            for k in range(0, len(P) - 3, 4):
                ins = u32(P, k)
                if ins & 0x0F7F0000 != 0x051F0000:             # ldr rd, [pc, #±n]
                    continue
                at = k + 8 + (ins & 0xFFF if ins & 0x00800000 else -(ins & 0xFFF))
                if not 0 <= at <= len(P) - 4 or P[at:at + 4] != Q[at:at + 4]:
                    continue
                reg, u = ins >> 12 & 15, struct.unpack_from("<i", P, at)[0]
                for j in range(k + 4, min(k + 260, len(P) - 3), 4):
                    nxt = u32(P, j)
                    if nxt & 0x0FFF0FFF == 0x008F0000 | reg:   # add rd, pc, reg
                        t = u + x[2] + j + 8
                        need(not base + start <= t < base + len(A) or follows(t, t), "pointer left behind at 0x%x" % at)
                        break
                    if nxt >> 12 & 15 == reg and nxt & 0x0C000000 != 0x08000000 and not nxt & 0x0E100000 == 0x04000000:
                        break                                  # the register was reused
        elif name in (".data.rel.ro", ".dynsym"):
            for w in range(0 if name[1] == "d" and name != ".dynsym" else 4, len(P) - 3, 4 if name != ".dynsym" else 16):
                u = u32(P, w)
                if P[w:w + 4] == Q[w:w + 4] and base + start <= u < base + len(A):
                    need(follows(u, u), "pointer left behind in %s at 0x%x" % (name, w))
        if P == Q:
            continue
        need(name in (".text", ".data.rel.ro", ".dynsym"), "section %s changed" % name)
        for w in changed_words(P, Q, 0, len(P)):
            u, v = struct.unpack_from("<i", P, w)[0], struct.unpack_from("<i", Q, w)[0]
            count += 1
            if name != ".text":
                need(name != ".dynsym" or w % 16 == 4, "symbol changed")
                need(base <= u < base + len(A) and follows(u, v), "pointer in %s at 0x%x" % (name, w))
                continue
            # literal pool: target - (pc + 8); find the instruction that adds pc
            here, ok = x[2] + w, False
            for k in range(max(0, w - 4400), min(len(P) - 3, w + 4), 4):
                ins = u32(P, k)
                adds = ins & 0x0FFF0FF0 == 0x008F0000                       # add rd, pc, rm
                loads = ins & 0x0E5F0FF0 in (0x061F0000, 0x079F0000 & 0x0E5F0FF0)  # ldr rd, [pc, rm]
                if (adds or loads) and base <= u + x[2] + k + 8 < base + len(A) \
                        and follows(u + x[2] + k + 8, v + x[2] + k + 8):
                    ok = True
                    break
            need(ok, "code at 0x%x" % here)
    # between the sections there is only padding, or the same bytes in both files
    for d, table_ in ((a, sa), (b, sb)):
        at = 52 + 32 * struct.unpack_from("<H", d, 44)[0]
        for lo, size in sorted((v[3], v[4]) for v in table_.values() if v[0] not in (0, 8)):
            need(not any(d[at:lo]), "bytes between sections at 0x%x" % at)
            at = max(at, lo + size)
        shoff = u32(d, 32)
        need(not any(d[at:shoff]) and len(d) == shoff + 40 * struct.unpack_from("<H", d, 48)[0], "bytes after the sections")
    for i in range(struct.unpack_from("<H", a, 48)[0]):        # section headers: every field, not only the ones used
        p, q = [struct.unpack_from("<10I", d, u32(a, 32) + 40 * i) for d in (a, b)]
        need(all(m == n or (j in (3, 4, 5) and n - m == grow) for j, (m, n) in enumerate(zip(p, q))), "section header %d" % i)
    # program headers / file header: sizes of the first segment only
    phoff, phnum = u32(a, 28), struct.unpack_from("<H", a, 44)[0]
    need(a[:52] == b[:52], "ELF header")
    for i in range(phnum):
        p, q = [struct.unpack_from("<8I", d, phoff + 32 * i) for d in (a, b)]
        for j, (m, n) in enumerate(zip(p, q)):
            need(m == n or n - m == grow and (j in (4, 5) and p[1] == 0 or j in (1, 2, 3) and p[1] >= base + len(A)),
                 "program header %d" % i)
    return "%d distinct build times instead of %d: data moved by %d bytes, %d pointers follow it" % (
        len(times[1]), len(times[0]), grow, count)
