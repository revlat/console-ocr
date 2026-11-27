#!/usr/bin/python3
"""Character error rate of a tesseract model on the single lines of the test screens (from gen.py, <test dir>/lines),
read one line at a time (psm 7). Against evalocr.py (whole screen, psm 6) it shows which errors come from tesseract
splitting a screen into lines: console lines have no gap, dots of umlauts touch the line above.

    evallines.py <test dir> <tessdata dir> <langs, e.g. console> [jobs]

What it read goes to <test dir>/lines-out-<langs>-<tessdata>/, for charerr.py <test dir>/lines <that dir>.
"""

import collections
import concurrent.futures
import json
import os
import subprocess
import sys

from rapidfuzz.distance import Levenshtein


def one(args):
    png, tessdata, langs = args
    out = subprocess.run(["tesseract", png, "-", "--tessdata-dir", tessdata, "-l", langs, "--psm", "7", "--oem", "1"],
                         capture_output=True, text=True, env={**os.environ, "OMP_THREAD_LIMIT": "1"}).stdout
    gt = " ".join(open(png[:-4] + ".txt").read().split())
    got = " ".join(out.split())
    return os.path.basename(png)[:-4], Levenshtein.distance(gt, got), len(gt), got


def main():
    d, tessdata, langs = sys.argv[1], sys.argv[2], sys.argv[3]
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 6
    meta = {m["id"]: m for m in map(json.loads, open(os.path.join(d, "meta.jsonl")))}
    ld = os.path.join(d, "lines")
    pngs = sorted(os.path.join(ld, f) for f in os.listdir(ld) if f.endswith(".png"))
    outdir = os.path.join(d, f"lines-out-{langs.replace('+', '_')}-{os.path.basename(tessdata.rstrip('/'))}")
    os.makedirs(outdir, exist_ok=True)
    err, tot = collections.Counter(), collections.Counter()
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for lid, e, n, got in ex.map(one, [(p, tessdata, langs) for p in pngs]):
            with open(os.path.join(outdir, lid + ".txt"), "w") as f:
                f.write(got + "\n")
            m = meta.get(lid.rsplit("-", 1)[0], {"kind": "?"})
            for key in ("all", m["kind"]):
                err[key] += e
                tot[key] += n
    print(f"{langs} on {d}, line by line: {len(pngs)} lines")
    for key in sorted(tot):
        print(f"  {key:10} {100 * err[key] / tot[key]:6.2f} %  ({tot[key]} chars)")


if __name__ == "__main__":
    main()
