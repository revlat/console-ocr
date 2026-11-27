#!/usr/bin/python3
"""Character error rate of a tesseract model on whole test screens (from gen.py), read like slimkvm does:
one block (psm 6), LSTM only. Whitespace inside a line counts as one space, empty lines are left out.

    evalocr.py <test dir> <tessdata dir> <langs, e.g. deu+eng> [jobs]
"""

import collections
import concurrent.futures
import json
import os
import subprocess
import sys

from rapidfuzz.distance import Levenshtein


def norm(text):
    return "\n".join(" ".join(ln.split()) for ln in text.splitlines() if ln.strip())


def one(args):
    png, tessdata, langs = args
    out = subprocess.run(["tesseract", png, "-", "--tessdata-dir", tessdata, "-l", langs, "--psm", "6", "--oem", "1"],
                         capture_output=True, text=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
    gt = norm(open(png[:-4] + ".txt").read())
    got = norm(out)
    return os.path.basename(png)[:-4], Levenshtein.distance(gt, got), len(gt), got


def main():
    d, tessdata, langs = sys.argv[1], sys.argv[2], sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    meta = {m["id"]: m for m in map(json.loads, open(os.path.join(d, "meta.jsonl")))}
    pngs = sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".png"))
    err, tot = collections.Counter(), collections.Counter()
    worst = []
    # What tesseract read, for charerr.py (which characters it gets wrong)
    outdir = os.path.join(d, f"out-{langs.replace('+', '_')}-{os.path.basename(tessdata.rstrip('/'))}")
    os.makedirs(outdir, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for sid, e, n, got in ex.map(one, [(p, tessdata, langs) for p in pngs]):
            with open(os.path.join(outdir, sid + ".txt"), "w") as f:
                f.write(got + "\n")
            m = meta.get(sid, {"kind": "?", "font": "?"})
            for key in ("all", m["kind"], m["kind"] + ":" + m["font"].split("-")[0][:22]):
                err[key] += e
                tot[key] += n
            worst.append((e / max(n, 1), sid, m["font"]))
    print(f"{langs} on {d}: {len(pngs)} screens")
    for key in sorted(tot, key=lambda k: (k.count(":"), k)):
        if key.count(":") == 0:
            print(f"  {key:10} {100 * err[key] / tot[key]:6.2f} %  ({tot[key]} chars)")
    fonts = sorted((k for k in tot if ":" in k), key=lambda k: -err[k] / tot[k])
    print("  worst fonts:", ", ".join(f"{k} {100 * err[k] / tot[k]:.1f}%" for k in fonts[:6]))
    json.dump({k: [err[k], tot[k]] for k in tot}, open(os.path.join(d, f"result-{langs.replace('+', '_')}-"
                                                                     f"{os.path.basename(tessdata.rstrip('/'))}.json"), "w"))


if __name__ == "__main__":
    main()
