#!/usr/bin/python3
"""Which characters a model gets wrong: from what evalocr.py read (<test dir>/out-<langs>-<tessdata>/).

    charerr.py <test dir> <out dir> [<out dir> ...]

Per model: umlauts, shell signs, letters/digits; umlauts read where there are none; the worst characters and
what they became. Text and reading are aligned with the edit operations of the same distance evalocr.py counts.
"""

import collections
import os
import sys

from rapidfuzz.distance import Levenshtein

UML = "äöüÄÖÜß"
SIGNS = "|$#`@!{}[]~'\"<>&;*?%^\\/=_-+:,.()"


def norm(text):
    return "\n".join(" ".join(ln.split()) for ln in text.splitlines() if ln.strip())


def count(d, out):
    tot, ok, sub, invented = (collections.Counter() for _ in range(4))
    for f in sorted(os.listdir(out)):
        gt = norm(open(os.path.join(d, f)).read())
        got = norm(open(os.path.join(out, f)).read())
        for tag, i1, i2, j1, j2 in Levenshtein.opcodes(gt, got):
            for k in range(i1, i2):
                c = gt[k]
                if c in " \n":
                    continue
                tot[c] += 1
                if tag == "equal":
                    ok[c] += 1
                else:
                    sub[(c, got[j1 + k - i1] if tag == "replace" and i2 - i1 == j2 - j1 else "-")] += 1
            if tag in ("insert", "replace"):
                for j in range(j1, j2):
                    if got[j] in UML and (tag == "insert" or j - j1 >= i2 - i1 or gt[i1 + j - j1] not in UML):
                        invented[got[j]] += 1
    return tot, ok, sub, invented


def rate(tot, ok, chars):
    t = sum(tot[c] for c in chars)
    return 100 * (1 - sum(ok[c] for c in chars) / t) if t else 0.0, t


def main():
    d = sys.argv[1]
    for out in sys.argv[2:]:
        tot, ok, sub, invented = count(d, out)
        alnum = [c for c in tot if c.isalnum() and c not in UML]
        print(f"{os.path.basename(out.rstrip('/'))} on {os.path.basename(d.rstrip('/'))}:")
        for name, chars in (("umlauts", UML), ("signs", SIGNS), ("letters+digits", alnum)):
            r, t = rate(tot, ok, chars)
            print(f"  {name:15} {r:6.2f} % wrong  ({t} chars)")
        print("  per umlaut:   ", ", ".join(f"{c} {rate(tot, ok, c)[0]:.0f}%" for c in UML if tot[c]))
        print("  per sign:     ", ", ".join(f"{c} {rate(tot, ok, c)[0]:.1f}%" for c in SIGNS if tot[c]))
        print(f"  umlauts read where there are none: {sum(invented.values())}",
              ", ".join(f"{c} {n}" for c, n in invented.most_common(7)))
        worst = sorted((c for c in tot if tot[c] >= 50), key=lambda c: rate(tot, ok, c)[0], reverse=True)[:12]
        print("  worst:", "; ".join(f"{c} {rate(tot, ok, c)[0]:.1f}% (" +
                                    ", ".join(f"{r}{n}" for (a, r), n in sub.most_common() if a == c)[:28] + ")"
                                    for c in worst))


if __name__ == "__main__":
    main()
