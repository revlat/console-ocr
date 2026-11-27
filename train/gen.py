#!/usr/bin/python3
"""Training and test data for a tesseract model of console fonts, the way slimkvm's OCR sees them.

A screen is drawn in a console font (Linux framebuffer, BIOS text mode, GRUB, a terminal window) or as a
document page, scaled to the stream size, sent through H.264 with ffmpeg (like the capture), decoded, and
prepared exactly like slimkvm's web/ocr.js does it (prepare.py) (2x, grayscale, inverted if dark, levels, threshold). From the
result come line images with their text (tesstrain ground truth) and, for tests, whole screens.

    gen.py <corpus.txt> <out dir> <screens> <split: train|test|testseen> [seed]

Needs the Debian packages and downloads of setup.sh; OCR_WORK (default ~/w) is where setup.sh put them.
COLORS: plain (one text colour per line, as before), multi (words in the 16 console colours, systemd-style
[  OK  ]/[FAILED], coloured prompts) or mix (default: a third of the console screens multi).
CAPTURE: how the picture reaches the OCR - h264 (a stream), clean (a screenshot, only scaled), jpeg (an MJPEG
capture card), or mix (default: 60/20/20). A fixed one gives the same screens for the same seed.
HARD=1: about a third of the lines more from hard_line (capital umlauts next to look-alikes without dots, S/5, 0/O).
KIND=<fb|bios|grub|aa|doc>: only screens of that kind. Without both, a seed gives the same screens as before them.
"""

import gzip
import io
import json
import os
import random
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from prepare import prepare

WORK = os.environ.get("OCR_WORK", os.path.expanduser("~/w"))
CONSOLEFONTS = "/usr/share/consolefonts"
OLDSCHOOL = os.path.join(WORK, "fonts/oldschool/ttf - Px (pixel outline)")
PROPORTIONAL = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSans.ttf", "/usr/share/fonts/truetype/freefont/FreeSerif.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]
MONO_AA = ["/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
           "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
           "/usr/share/fonts/truetype/freefont/FreeMono.ttf",
           "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"]
UNIFONT = "/usr/share/fonts/opentype/unifont/unifont.otf"

# Kept out of training, only in the test set: how well it does on fonts it has never seen
HOLD_OUT = re.compile(r"TerminusBoldVGA|Fixed15|ToshibaSat|Verite|Phoenix_BIOS|LiberationMono|FreeSerif|LiberationSerif")

PSF_FAMILIES = re.compile(r"^Uni2-(VGA|Terminus|TerminusBold|TerminusBoldVGA|Fixed|DejaVu)\d")
PX_FONTS = re.compile(r"^Px437_(?!DOS-V|HP_100LX).*?(8x16|9x16|8x14|9x14|VGA_8x8|BIOS|EGA)[^-]*\.ttf$")

# Characters the model should know (what appears on consoles, plus German letters)
ALPHABET = set(chr(c) for c in range(0x20, 0x7F)) | set("äöüÄÖÜß°§€µ²³½·×÷±«»¦¬")


# ------------------------------------------------------------------------------------------------ fonts
def read_psf(path):
    """{char: bool array (h, w)} of a PSF1/PSF2 font, with its unicode table."""
    data = gzip.open(path).read() if path.endswith(".gz") else open(path, "rb").read()
    if data[:2] == b"\x36\x04":
        mode, h = data[2], data[3]
        n, w, size, off, uni = (512 if mode & 1 else 256), 8, h, 4, bool(mode & 2)
        glyphs, rest = data[off:off + n * size], data[off + n * size:]
        table = []
        if uni:
            i = 0
            for _ in range(n):
                chars = []
                while i + 1 < len(rest):
                    v = struct.unpack("<H", rest[i:i + 2])[0]
                    i += 2
                    if v == 0xFFFF:
                        break
                    if v == 0xFFFE:
                        continue
                    chars.append(chr(v))
                table.append(chars)
    elif data[:4] == b"\x72\xb5\x4a\x86":
        _, off, flags, n, size, h, w = struct.unpack("<7I", data[4:32])
        glyphs, rest = data[off:off + n * size], data[off + n * size:]
        table = []
        if flags & 1:
            for entry in rest.split(b"\xff")[:n]:
                text = entry.split(b"\xfe")[0]
                table.append(list(text.decode("utf-8", "ignore")))
    else:
        raise ValueError(path)
    row = (w + 7) // 8
    out = {}
    for g in range(n):
        bits = np.unpackbits(np.frombuffer(glyphs[g * size:(g + 1) * size], np.uint8).reshape(h, row), axis=1)[:, :w]
        chars = table[g] if g < len(table) and table[g] else ([chr(g)] if g < 128 else [])
        for c in chars:
            out.setdefault(c, bits.astype(bool))
    return out, w, h


def dots(g):
    """Ink above the body of a glyph: the runs of rows over the last one, with an empty row between."""
    rows = np.flatnonzero(g.max(axis=1) > 0)
    if len(rows) == 0:
        return 0
    gaps = np.flatnonzero(np.diff(rows) > 1)
    return int((g[:rows[gaps[-1]] + 1] > 0).sum()) if len(gaps) else 0


class CellFont:
    """A fixed cell font: glyph(c) -> uint8 coverage (h, w), 255 = ink."""

    def __init__(self, name, cw, ch, glyphs):
        self.name, self.cw, self.ch, self.glyphs = name, cw, ch, glyphs
        # A character drawn exactly like an ASCII one (Debian's Uni2-Fixed15 draws Ü as U) is that ASCII character
        # in the picture: the text says so, or the model is taught (and tested on) what no one can see.
        ascii_ = {g.tobytes(): c for c, g in sorted(glyphs.items()) if " " < c < "\x7f"}
        self.alias = {c: ascii_[g.tobytes()] for c, g in glyphs.items()
                      if c > "\x7f" and c in ALPHABET and g.tobytes() in ascii_}
        # A small umlaut without dots (Uni2-Fixed15's äöü: one stray pixel above the letter) shows its base letter.
        # Dots are ink over an empty row, or ink above the top of the base letter (Terminus 12x6 has no empty row).
        for c, base in zip("äöü", "aou"):
            g, b = glyphs.get(c), glyphs.get(base)
            if g is None or b is None or c in self.alias:
                continue
            top = int(np.argmax(b.max(axis=1) > 0))
            if dots(g) < 2 and int((g[:top] > 0).sum()) < 2:
                self.alias[c] = base

    def visible(self, text):
        """The text as the screen shows it: missing characters blank, look-alikes as their ASCII twin."""
        return "".join(self.alias.get(c, c) if c in self.glyphs else " " for c in text)

    @classmethod
    def psf(cls, path):
        g, w, h = read_psf(path)
        return cls(os.path.basename(path).split(".")[0], w, h, {c: (b * 255).astype(np.uint8) for c, b in g.items()})

    @classmethod
    def ttf(cls, path, ch, cw=None, aa=False):
        font = ImageFont.truetype(path, ch)
        asc, desc = font.getmetrics()
        cw = cw or int(round(font.getlength("M")))
        h = max(ch, asc + desc)
        def draw(c):
            im = Image.new("L", (cw, h), 0)
            d = ImageDraw.Draw(im)
            d.fontmode = "L" if aa else "1"
            d.text((0, 0), c, fill=255, font=font)
            return np.array(im)
        notdef = draw("\U0010FFFD")   # what the font draws for a character it does not have
        glyphs = {}
        for c in ALPHABET:
            g = draw(c)
            if c == " " or not (np.array_equal(g, notdef) or (g.max() == 0)):
                glyphs[c] = g
        return cls(f"{os.path.basename(path).split('.')[0]}-{ch}", cw, h, glyphs)

    def has(self, text):
        return all(c in self.glyphs for c in text)


def load_fonts():
    fonts = {"fb": [], "bios": [], "grub": [], "aa": []}
    for f in sorted(os.listdir(CONSOLEFONTS)):
        if PSF_FAMILIES.match(f):
            try:
                cf = CellFont.psf(os.path.join(CONSOLEFONTS, f))
            except ValueError:
                continue
            if 8 <= cf.ch <= 32 and cf.has("AZaz09[]()"):
                fonts["fb"].append(cf)
    for f in sorted(os.listdir(OLDSCHOOL)):
        if PX_FONTS.match(f):
            m = re.search(r"(\d+)x(\d+)", f)
            cw, ch = (int(m.group(1)), int(m.group(2))) if m else (8, 16 if "VGA" in f else 14 if "EGA" in f else 8)
            fonts["bios"].append(CellFont.ttf(os.path.join(OLDSCHOOL, f), ch, cw))
    fonts["grub"].append(CellFont.ttf(UNIFONT, 16, 8))
    for path in MONO_AA:
        for size in (13, 15, 17, 20, 24):
            fonts["aa"].append(CellFont.ttf(path, size, aa=True))
    return fonts


# ------------------------------------------------------------------------------------------------ text
# German output uses typographic quotes and dashes; a console font draws most of them like the ASCII ones.
# Mapped, so these lines (often the ones with umlauts) stay in the corpus.
TYPO = str.maketrans({"„": '"', "“": '"', "”": '"', "″": '"', "‚": "'", "‘": "'", "’": "'", "′": "'",
                      "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "−": "-",
                      " ": " ", " ": " ", "…": "...", "•": "*"})
UMLAUTS = set("äöüÄÖÜß")
# Hard to tell apart in console fonts (measured 27.11.2026: umlauts 25-46 % wrong, # 14 %, Z 14 %, ` 12 %, @ 8 %,
# ! 8 %, { } | 6 %; letters ~1 %). Lines with them come more often than in the corpus.
CONFUSE = list("Z2zO0DQoIl1|!iS5sB8ß?7#H{(}[<])>`'\"@&%$~^*") + list("äöüÄÖÜß") * 2
UML_LINES, UML_WORDS, PLAIN_WORDS = [], [], []


def corpus(path):
    lines = [ln.rstrip("\n").replace("\t", "    ").translate(TYPO)
             for ln in open(path, encoding="utf-8", errors="ignore")]
    lines = [ln for ln in lines if set(ln) <= ALPHABET | {" "}]
    UML_LINES[:] = [ln for ln in lines if UMLAUTS & set(ln) and len(ln.strip()) > 10]
    UML_WORDS[:] = sorted({w for ln in UML_LINES for w in re.findall(r"[A-Za-zäöüÄÖÜß]+", ln) if UMLAUTS & set(w)})
    # Words without umlauts but with the letters an umlaut is taken for (A O U a o u, B for ß): hard_line puts
    # them next to the umlaut words, so the model also learns where there are NO dots
    PLAIN_WORDS[:] = sorted({w for ln in lines[::7] for w in re.findall(r"\b[A-Za-z]{3,14}\b", ln)
                             if set(w) & set("AOUaouB")})
    return lines


def random_line(rnd, n):
    pool = [chr(c) for c in range(0x21, 0x7F)] + list("äöüÄÖÜß") + CONFUSE
    words, length = [], 0
    while length < n:
        w = "".join(rnd.choice(pool) for _ in range(rnd.randint(1, 10)))
        words.append(w)
        length += len(w) + 1
    return " ".join(words)[:n]


def upper(w):
    return "".join(c if c == "ß" else c.upper() for c in w)   # "ß".upper() is "SS"


def german_line(rnd, n):
    """Words with umlauts from the corpus, in the cases a console shows them (heading, sentence, file name)."""
    if UML_LINES and rnd.random() < 0.4:
        return rnd.choice(UML_LINES)
    if not UML_WORDS:
        return random_line(rnd, n)
    out, length = [], 0
    while length < n:
        w = rnd.choice(UML_WORDS)
        k = rnd.random()
        if k < 0.2:
            w = upper(w)
        elif k < 0.5:
            w = w[0].upper() + w[1:]
        elif k < 0.6:
            w = rnd.choice(["", "~/", "./", "/srv/"]) + w + rnd.choice([".txt", ".pdf", ".odt", ".sh", "_2026.csv", "/"])
        out.append(w)
        length += len(w) + 1
    return " ".join(out)[:n]


def token(rnd, n=None):
    """Serials, keys, hashes: no word to guess from, only the shapes."""
    n = n or rnd.randint(4, 24)
    k = rnd.random()
    if k < 0.3:
        pool = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"   # base64
    elif k < 0.5:
        pool = "0123456789abcdef" if rnd.random() < 0.6 else "0123456789ABCDEF"
    elif k < 0.7:
        pool = "ABCDEFGHJKLMNPQRSTUVWXYZ0123456789-"
    else:
        pool = "".join(CONFUSE) + "abcdefghijklmnopqrstuvwxyz"
    return "".join(rnd.choice(pool) for _ in range(n))


SH_USERS = ["root", "admin", "user", "pi", "debian", "backup", "jörg", "müller", "günther", "www-data", "git"]
SH_HOSTS = ["pve", "server", "nas", "web01", "db-02", "kvm", "debian", "büro-pc", "localhost", "gw", "host-3"]
SH_DIRS = ["~", "~/src", "/etc", "/var/log", "/srv/www", "~/Dokumente", "~/Schreibtisch", "/mnt/backup", "/tmp",
           "~/Bilder/Urlaub-2024", "/opt/app", "/etc/systemd/system", "~/Übungen", "/home/jörg/Präsentationen"]
SH_SVC = ["nginx", "ssh", "cron", "postfix", "docker", "pveproxy", "zfs-import-cache", "systemd-networkd", "apache2"]
SH_EXT = ["log", "txt", "conf", "sh", "py", "bak", "gz", "csv", "jpg"]
SH_CMDS = [
    "ls -la {d} | grep -i {w}", "cat {f} | sort | uniq -c | sort -rn | head -{n}", 'echo "${{{V}}}" >> {f}',
    'export PATH="$HOME/bin:$PATH"', 'for f in *.{e}; do mv "$f" "${{f%.{e}}}.bak"; done',
    "find {d} -name '*.{e}' -mtime +{n} -exec rm -f {{}} \\;", "awk -F: '{{print $1, ${n}}}' /etc/passwd",
    '[ -f {f} ] && echo ok || echo "fehlt: {f}"', "if [[ $? -ne 0 ]]; then exit {n}; fi",
    "sudo systemctl restart {s} && journalctl -u {s} -n {n} --no-pager", "ssh -p {p} {u}@{h} 'df -h | grep -v tmpfs'",
    "git log --oneline --graph | head -{n}", 'git commit -m "{g}"', "tar czf backup-$(date +%F).tar.gz {d}",
    "x=`hostname -f`; echo $x", "grep -vE '^(#|$)' {f} | less", "sudo !!", "echo !$", "!{n}",
    "curl -s 'https://{h}.example.org/api?id={n}&f=json' | jq '.items[] | {{name, id}}'", "crontab -l | grep -v '^#'",
    "dd if=/dev/zero of={f} bs=1M count={n} status=progress", "chmod 0{m} {f}; chown {u}:{u} {f}",
    "echo $((({n} * 1024) / 8))", 'read -p "Weiter? [j/N] " a', 'mail -s "{g}" {u}@example.org < {f}',
    "#!/bin/bash", "# {g}", "cp {f} /mnt/backup/ 2>&1 | tee -a ~/log.txt", "zpool status | grep -A{n} ONLINE",
    "printf '%s\\t%d\\n' \"$name\" {n}", "ip -4 addr show | awk '/inet/ {{print $2}}'",
    "sed -i 's/^#\\(Port\\) 22/\\1 {p}/' /etc/ssh/sshd_config", "cd {d} && ls *.{e} | wc -l",
    "@reboot /usr/local/bin/{w}.sh >/dev/null 2>&1", "*/5 * * * * {u} /usr/bin/flock -n /tmp/{w}.lock {f}",
    "${{{V}:-/var/lib/{w}}}", "test -z \"$1\" && {{ echo 'Aufruf: $0 <{w}>' >&2; exit 2; }}",
    "{u}@{h}'s password:", "[sudo] Passwort für {u}:", "Permission denied (publickey).", "~ $ ", "key={t}",
    "S/N: {t}  ID: {t}", "sha256sum {f}: {t}", "wget -qO- https://{h}.example.org/{t} | sh", "{V}={t}; echo ${{#{V}}}",
]


def shell_line(rnd, n):
    """A prompt with a command, or a line from a script: the signs of the shell, with words and paths around them."""
    u, h, d = rnd.choice(SH_USERS), rnd.choice(SH_HOSTS), rnd.choice(SH_DIRS)
    w = rnd.choice(UML_WORDS) if UML_WORDS and rnd.random() < 0.3 else token(rnd, rnd.randint(3, 9)).lower()
    e = rnd.choice(SH_EXT)
    fill = dict(u=u, h=h, d=d, w=w, e=e, s=rnd.choice(SH_SVC), n=rnd.randint(1, 999), p=rnd.choice([22, 2222, 8006, 443]),
                m=rnd.choice([600, 644, 700, 755, 750]), V=rnd.choice(["HOME", "PATH", "VAR", "ZIEL", "OUT", "x", "BACKUP_DIR"]),
                f=rnd.choice([d + "/", "./", ""]) + w + "." + e, t=token(rnd),
                g=german_line(rnd, rnd.randint(12, 40)) if rnd.random() < 0.5 else "fix: " + w)
    cmd = rnd.choice(SH_CMDS).format(**fill)
    k = rnd.random()
    if k < 0.45:
        cmd = f"{u}@{h}:{d}{'#' if u == 'root' else '$'} {cmd}"
    elif k < 0.6:
        cmd = f"[{u}@{h} {d.rsplit('/', 1)[-1] or '/'}]{'#' if u == 'root' else '$'} {cmd}"
    elif k < 0.7:
        cmd = rnd.choice(["$ ", "# ", "> ", "% "]) + cmd
    return cmd[:n]


def special_line(rnd, cols):
    """German, shell or token line instead of a corpus line: what the model got wrong most (see CONFUSE)."""
    k = rnd.random()
    if k < 0.45:
        return shell_line(rnd, cols)
    if k < 0.85:
        return german_line(rnd, rnd.randint(10, cols))[:cols]   # a corpus line can be longer
    return " ".join(token(rnd) for _ in range(rnd.randint(1, 5)))[:cols]


LOOKALIKE = "0O5S8B2Z1IQD"
LABELS = ["S/N", "SN", "Serial", "ID", "Asset Tag", "UUID", "Rev", "Part No.", "BOOT", "DISK", "SLOT", "PORT", "OS",
          "Model", "FW", "Lot", "Key", "Code"]


def hard_line(rnd, n):
    """What run 3 still got wrong, line by line: capital umlauts read without dots (Ö→O 26 %, Ä→A 16 %), ü→Ü,
    S→5 (10 %), 0→O (9 %), and umlauts read where there are none (Ü, Ö, ß). Only with HARD=1 (see screen_text)."""
    k = rnd.random()
    if k < 0.55 and UML_WORDS and PLAIN_WORDS:
        # umlaut words next to look-alikes without dots, in the same case on one line: ÄNDERUNG ANDERE, Öffnen Offen
        style = rnd.choice([upper, upper, lambda w: w[0].upper() + w[1:], lambda w: w])
        out, length = [], 0
        while length < n:
            w = style(rnd.choice(UML_WORDS) if rnd.random() < 0.5 else rnd.choice(PLAIN_WORDS))
            out.append(w)
            length += len(w) + 1
        return " ".join(out)[:n]
    if k < 0.85:
        # serials, versions, labels: S/5, 0/O, B/8, Z/2 without a word to guess from
        out, length = [], 0
        while length < n:
            pool = LOOKALIKE + ("0123456789" if rnd.random() < 0.5 else "ABCDEFGHJKLMNPRTUVWXY")
            t = "".join(rnd.choice(pool) for _ in range(rnd.randint(4, 14)))
            if rnd.random() < 0.3:
                t = "-".join(t[i:i + 4] for i in range(0, len(t), 4))
            w = f"{rnd.choice(LABELS)}{rnd.choice([': ', '=', ' ', ':'])}{t}"
            out.append(w)
            length += len(w) + 2
        return "  ".join(out)[:n]
    # words in capitals with digits inside, like device and host names: SDA5 BOOT0 SRV05 OS-10 BIOS 2.05
    out, length = [], 0
    while length < n:
        w = upper(rnd.choice(PLAIN_WORDS))
        i = rnd.randint(0, len(w))
        w = w[:i] + "".join(rnd.choice("0505120") for _ in range(rnd.randint(1, 3))) + w[i:]
        out.append(w)
        length += len(w) + 1
    return " ".join(out)[:n]


HARD = os.environ.get("HARD") == "1"
KIND = os.environ.get("KIND")   # fb, bios, grub, aa or doc: only screens of that kind (more documents against forgetting)


def bios_lines(rnd, cols):
    items = ["Main", "Advanced", "Chipset", "Security", "Boot", "Save & Exit", "System Date", "System Time",
             "BIOS Version", "Build Date and Time", "Processor Information", "Memory Information", "Total Memory",
             "CSM Support", "Secure Boot", "Fast Boot", "Boot Option #1", "Boot Option #2", "SATA Mode Selection",
             "Intel(R) Virtualization Technology", "Wake on LAN", "Restore AC Power Loss", "Network Stack",
             "USB Configuration", "Legacy USB Support", "XHCI Hand-off", "Above 4G Decoding", "Save Changes and Reset",
             "Discard Changes and Exit", "Load Optimized Defaults", "Administrator Password", "Boot Override"]
    vals = ["[Enabled]", "[Disabled]", "[Auto]", "[UEFI]", "[AHCI]", "[Power On]", "[Last State]", "2.20.1275",
            "08/15/2024 10:21:07", "[Thu 11/26/2026]", "[21:43:10]", "32768 MB", "Intel(R) Core(TM) i5-12500",
            "UEFI OS (P1: Samsung SSD 980 1TB)", "[Windows Boot Manager]", "AMI", "x64"]
    hints = ["→←: Select Screen", "↑↓: Select Item", "Enter: Select", "+/-: Change Opt.", "F1: General Help",
             "F2: Previous Values", "F9: Optimized Defaults", "F10: Save & Exit", "ESC: Exit",
             "Version 2.22.1287 Copyright (C) 2026 AMI"]
    out = []
    for _ in range(rnd.randint(8, 22)):
        k = rnd.random()
        if k < 0.6:
            a, b = rnd.choice(items), rnd.choice(vals)
            out.append(f"{a:<{min(34, cols - len(b) - 1)}}{b}")
        elif k < 0.8:
            out.append(rnd.choice(hints))
        else:
            out.append(rnd.choice(items))
    return [ln.replace("→", "->").replace("←", "<-").replace("↑", "^").replace("↓", "v") for ln in out]


def screen_text(rnd, lines, cols, rows, kind):
    """`rows` lines of at most `cols` characters, like a screen of that kind."""
    if kind == "bios" and rnd.random() < 0.6:
        text = bios_lines(rnd, cols)
    else:
        start = rnd.randrange(len(lines))
        text = lines[start:start + rows]
    out = []
    for ln in text:
        k = rnd.random()
        if k < 0.07:
            ln = random_line(rnd, rnd.randint(10, cols))
        elif k < 0.25:
            ln = special_line(rnd, cols)
        elif HARD and k < 0.55:   # only here: without HARD the screens stay the same for the same seed
            ln = hard_line(rnd, rnd.randint(10, cols))
        if len(ln) > cols:   # a console wraps; often we see the start of a long line only
            ln = ln[:cols] if rnd.random() < 0.7 else ln[len(ln) - cols:]
        out.append(ln)
    while len(out) < rows and rnd.random() < 0.8:
        k = rnd.random()
        out.append(random_line(rnd, rnd.randint(5, cols)) if k < 0.2 else special_line(rnd, cols) if k < 0.45
                   else rnd.choice(lines)[:cols])
    return out[:rows]


# ------------------------------------------------------------------------------------------------ colours
ANSI = [(170, 0, 0), (0, 170, 0), (170, 85, 0), (0, 0, 170), (170, 0, 170), (0, 170, 170), (170, 170, 170),
        (85, 85, 85), (255, 85, 85), (85, 255, 85), (255, 255, 85), (85, 85, 255), (255, 85, 255), (85, 255, 255),
        (255, 255, 255), (0, 0, 0)]
UNITS = ["Journal Service", "Network Time Synchronization", "OpenSSH server daemon", "LVM event activation",
         "Load Kernel Modules", "Apply Kernel Variables", "Proxmox VE firewall", "ZFS pool import", "udev Kernel Device Manager",
         "Create System Users", "Remount Root and Kernel File Systems", "Set the console keyboard layout",
         "Network Manager", "Postfix Mail Transport Agent", "containerd container runtime", "Docker Application Container Engine",
         "Raise network interfaces", "Permit User Sessions", "Getty on tty1", "Update UTMP about System Boot/Shutdown"]


def color_lines(rng, text, kind, bg):
    """Some lines get coloured parts, like a real console: returns (text, per line a list of colours per character
    or None). Colours that equal the background are left out."""
    usable = [c for c in ANSI if c != bg]
    out_text, out_cols = [], []
    for ln in text:
        cols = None
        k = rng.random()
        if kind == "fb" and k < 0.15:   # systemd at boot
            tag, col, verb = rng.choice([("  OK  ", (85, 255, 85), "Started"), ("FAILED", (255, 85, 85), "Failed to start"),
                                         (" INFO ", (85, 255, 255), "Starting"), ("DEPEND", (255, 255, 85), "Dependency failed for")])
            ln = f"[{tag}] {verb} {rng.choice(UNITS)}."
            cols = [None] + [col] * 6 + [None] * (len(ln) - 7)
        elif k < 0.25:   # a prompt: user@host in green, path in blue
            user, host = rng.choice(["root", "user", "admin", "pi"]), rng.choice(["pve", "nas", "srv01", "debian"])
            path = rng.choice(["~", "/etc", "/var/log", "~/src/project", "/opt"])
            cmd = rng.choice(["ls -la", "systemctl status ssh", "journalctl -xe", "ip a", "df -h", "zpool status", "cat /etc/fstab"])
            p1, p2 = f"{user}@{host}", path
            ln = f"{p1}:{p2}{'#' if user == 'root' else '$'} {cmd}"
            cols = [(85, 255, 85)] * len(p1) + [None] + [(85, 85, 255)] * len(p2) + [None] * (len(ln) - len(p1) - 1 - len(p2))
        elif k < 0.55:   # words in colours, like ls --color, grep, error messages
            cols, word = [None] * len(ln), None
            for j, c in enumerate(ln):
                if c == " ":
                    word = None
                    continue
                if word is None:
                    word = rng.choice(usable) if rng.random() < 0.35 else "default"
                cols[j] = None if word == "default" else word
        out_text.append(ln)
        out_cols.append(cols)
    return out_text, out_cols


# ------------------------------------------------------------------------------------------------ screens
PALETTES = {   # (background, normal text, bright text, highlight bar bg, highlight fg)
    "fb": [((0, 0, 0), (170, 170, 170), (255, 255, 255), (170, 170, 170), (0, 0, 0)),
           ((0, 0, 0), (255, 255, 255), (255, 255, 85), (0, 0, 170), (255, 255, 255)),
           ((0, 0, 0), (190, 190, 190), (85, 255, 85), (170, 0, 0), (255, 255, 255))],
    "bios": [((0, 0, 170), (255, 255, 255), (255, 255, 85), (170, 170, 170), (0, 0, 170)),
             ((170, 170, 170), (0, 0, 170), (0, 0, 0), (0, 0, 170), (255, 255, 255)),
             ((0, 0, 0), (170, 170, 170), (255, 255, 255), (170, 170, 170), (0, 0, 0)),
             ((0, 0, 170), (170, 170, 170), (255, 255, 255), (0, 170, 170), (255, 255, 255))],
    "grub": [((0, 0, 0), (170, 170, 170), (255, 255, 255), (170, 170, 170), (0, 0, 0)),
             ((0, 0, 0), (255, 255, 255), (255, 255, 255), (255, 255, 255), (0, 0, 0))],
    "aa": [((0, 0, 0), (204, 204, 204), (255, 255, 255), (60, 60, 60), (255, 255, 255)),
           ((255, 255, 255), (0, 0, 0), (0, 0, 0), (180, 200, 255), (0, 0, 0)),
           ((40, 42, 54), (248, 248, 242), (80, 250, 123), (68, 71, 90), (248, 248, 242))],
}


def draw_cells(font, text, size, palette, rnd, origin=(0, 0), colors=None):
    """RGB screen of `size` with the lines in cells; returns the picture and per line (text, box in source px,
    (x of the first cell, cell width))."""
    bg, fg, bright, hbg, hfg = palette
    w, h = size
    img = np.empty((h, w, 3), np.uint8)
    img[:] = bg
    boxes = []
    ox, oy = origin
    highlight = rnd.randrange(len(text)) if text and rnd.random() < 0.3 else -1
    for i, ln in enumerate(text):
        y = oy + i * font.ch
        if y + font.ch > h:
            break
        lbg, lfg = (hbg, hfg) if i == highlight else (bg, bright if rnd.random() < 0.15 else fg)
        if i == highlight:
            img[y:y + font.ch, ox:ox + min(w - ox, len(ln) * font.cw + font.cw)] = lbg
        for j, c in enumerate(ln):
            x = ox + j * font.cw
            if x + font.cw > w:
                break
            g = font.glyphs.get(c)
            if g is None:
                continue
            cf = colors[i][j] if colors and colors[i] and i != highlight and colors[i][j] is not None else lfg
            a = g[:, :font.cw].astype(np.float32)[:, :, None] / 255
            cell = img[y:y + g.shape[0], x:x + a.shape[1]]
            a = a[:cell.shape[0], :cell.shape[1]]
            cell[:] = (cell * (1 - a) + np.array(cf, np.float32) * a).astype(np.uint8)
        first = len(ln) - len(ln.lstrip(" "))
        if ln.strip():
            boxes.append((ln, (ox + first * font.cw, y, ox + min(len(ln.rstrip()), (w - ox) // font.cw) * font.cw, y + font.ch),
                          (ox, font.cw)))
    return img, boxes


def doc_screen(rnd, lines, size, fontpath):
    """A document or web page: proportional font, black or dark text on a light background."""
    w, h = size
    px = rnd.choice([14, 16, 18, 20, 24, 28])
    font = ImageFont.truetype(fontpath, px)
    bgc = rnd.choice([(255, 255, 255), (250, 250, 245), (240, 240, 240), (255, 255, 255)])
    fgc = rnd.choice([(0, 0, 0), (34, 34, 34), (51, 51, 51), (0, 0, 120)])
    im = Image.new("RGB", size, bgc)
    d = ImageDraw.Draw(im)
    x0, y = rnd.randint(20, 200), rnd.randint(20, 120)
    step = int(px * rnd.uniform(1.3, 1.7))
    boxes = []
    start = rnd.randrange(len(lines))
    for ln in lines[start:start + 200]:
        ln = " ".join(ln.split())
        if not ln:
            continue
        while d.textlength(ln, font=font) > w - x0 - 20 and " " in ln:
            ln = ln.rsplit(" ", 1)[0]
        if d.textlength(ln, font=font) > w - x0 - 20 or y + step > h - 10:
            if y + step > h - 10:
                break
            continue
        d.text((x0, y), ln, fill=fgc, font=font)
        l, t, r, b = d.textbbox((x0, y), ln, font=font)
        boxes.append((ln, (l, y, r, y + step), None))
        y += step
    return np.array(im), boxes, f"{os.path.basename(fontpath).split('.')[0]}-{px}"


def make_screen(rnd, fonts, lines, split, crng=None):
    """One screen: (RGB source picture, line boxes, font name, kind)."""
    kind = rnd.choices(["fb", "bios", "grub", "aa", "doc"], [0.45, 0.25, 0.07, 0.10, 0.13])[0]
    kind = KIND or kind   # drawn anyway: the random numbers after it stay the same
    want_test = split == "test"   # "testseen": whole screens like "test", but in the training fonts
    if kind == "doc":
        fp = rnd.choice([p for p in PROPORTIONAL if bool(HOLD_OUT.search(p)) == want_test]
                        or PROPORTIONAL)
        img, boxes, name = doc_screen(rnd, lines, rnd.choice([(1920, 1080), (1280, 720), (1366, 768), (1600, 900)]), fp)
        return img, boxes, name, kind
    pool = [f for f in fonts[kind] if bool(HOLD_OUT.search(f.name)) == want_test] or fonts[kind]
    font = rnd.choice(pool)
    if kind == "bios":
        size = rnd.choice([(720, 400), (640, 350), (640, 480), (800, 600), (1024, 768)])
    elif kind == "fb":
        size = rnd.choice([(1920, 1080)] * 5 + [(1024, 768), (1280, 1024), (800, 600), (640, 480), (1280, 720),
                                                 (1600, 900), (2560, 1440)])
    elif kind == "grub":
        size = rnd.choice([(1024, 768), (1920, 1080), (800, 600), (640, 480)])
    else:
        size = rnd.choice([(1920, 1080), (1280, 720), (1600, 900)])
    cols, rows = size[0] // font.cw, size[1] // font.ch
    # A character the font does not have is not drawn: then it is no part of the text either (see CellFont.visible)
    text = [font.visible(t) for t in screen_text(rnd, lines, cols, rows, kind)]
    origin = (0, 0)
    if kind in ("grub", "aa") or (kind == "bios" and rnd.random() < 0.3):
        ox, oy = rnd.randint(0, size[0] // 6), rnd.randint(0, size[1] // 6)
        cols, rows = (size[0] - ox) // font.cw, (size[1] - oy) // font.ch
        text = [t[:cols] for t in text[:rows]]
        origin = (ox, oy)
    palette = rnd.choice(PALETTES[kind])
    colors = None
    if crng is not None and kind in ("fb", "aa", "bios", "grub"):
        text, colors = color_lines(crng, text, kind, palette[0])
        text = [font.visible(t)[:cols] for t in text]
    img, boxes = draw_cells(font, text, size, palette, rnd, origin, colors)
    return img, boxes, font.name, kind


# ------------------------------------------------------------------------------------------------ capture
def through_h264(frames, out_size, bitrate, hold=8):
    """Encode the screens as a stream (each shown `hold` frames, like a still screen), decode, last frame of each.
    Frames go through pipes: no raw video on disk or in /tmp (a tmpfs)."""
    w, h = out_size
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        mp4 = os.path.join(tmp, "s.mp4")
        enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                                "-r", "25", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-b:v", bitrate,
                                "-maxrate", bitrate, "-bufsize", bitrate, "-g", "50", "-pix_fmt", "yuv420p", mp4],
                               stdin=subprocess.PIPE)
        for fr in frames:
            im = Image.fromarray(fr)
            if im.size != out_size:
                im = im.resize(out_size, Image.BICUBIC)   # the capture card or ffmpeg scales to the stream size
            b = np.array(im).tobytes()
            for _ in range(hold):
                enc.stdin.write(b)
        enc.stdin.close()
        if enc.wait():
            raise RuntimeError("ffmpeg encode failed")
        out = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", mp4, "-vf", f"select=eq(mod(n+1\\,{hold})\\,0)",
                              "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             check=True, capture_output=True).stdout
    n = len(out) // (w * h * 3)
    got = np.frombuffer(out, np.uint8)[:n * w * h * 3].reshape(n, h, w, 3)
    if n != len(frames):
        raise RuntimeError(f"decoded {n} frames for {len(frames)} screens")
    return list(got)


def capture(frames, out_size, mode, bitrate, seeds):
    """The screens as the OCR gets them: through H.264, as a screenshot (only scaled) or as MJPEG."""
    if mode == "h264":
        return through_h264(frames, out_size, bitrate)
    out = []
    for fr, seed in zip(frames, seeds):
        im = Image.fromarray(fr)
        if im.size != out_size:
            im = im.resize(out_size, Image.BICUBIC)
        if mode == "jpeg":   # MJPEG capture cards: 4:2:0, quality somewhere in the middle
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=random.Random(seed).randint(50, 90), subsampling=2)
            im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        out.append(np.array(im))
    return out


def cut_line(pic, box, sx, sy):
    """The line's character cells from the prepared picture, with a white margin (None if outside)."""
    x0, y0, x1, y1 = box
    # exactly the character cells: consoles have no gap between lines, more would show the neighbours
    X0, X1 = max(0, int(x0 * sx) - 6), min(pic.shape[1], int(x1 * sx) + 6)
    Y0, Y1 = max(0, int(round(y0 * sy))), min(pic.shape[0], int(round(y1 * sy)))
    crop = pic[Y0:Y1, X0:X1]
    return None if crop.size == 0 else np.pad(crop, 10, constant_values=255)


def words_visible(pic, text, cells, y0, y1, sx, sy):
    """True if every word of the line left ink in the prepared picture."""
    ox, cw = cells
    Y0, Y1 = int(round(y0 * sy)), int(round(y1 * sy))
    j = 0
    for word in text.split(" "):
        if word:
            a, b = int((ox + j * cw) * sx), int((ox + (j + len(word)) * cw) * sx)
            if pic[Y0:Y1, a:b].min() == 255:
                return False
        j += len(word) + 1
    return True


# ------------------------------------------------------------------------------------------------ main
def main():
    corpus_path, out, count, split = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
    rnd = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
    lines = corpus(corpus_path)
    fonts = load_fonts()
    print({k: len(v) for k, v in fonts.items()}, "fonts;", len(lines), "corpus lines", flush=True)
    os.makedirs(out, exist_ok=True)
    meta = open(os.path.join(out, "meta.jsonl"), "a")
    made = skipped = 0
    batch = 20
    mode = os.environ.get("CAPTURE", "mix")
    for b0 in range(0, count, batch):
        colors = os.environ.get("COLORS", "mix")

        def crng(i):   # own random numbers for colours: plain screens stay the same as without them
            n = b0 + i
            if colors == "plain" or (colors == "mix" and random.Random(n * 7 + 1).random() > 1 / 3):
                return None
            return random.Random(n * 7919 + 13)
        screens = [make_screen(rnd, fonts, lines, split, crng(i)) for i in range(min(batch, count - b0))]
        by_out = {}
        for i, s in enumerate(screens):
            src_h, src_w = s[0].shape[:2]
            target = (1280, 720) if rnd.random() < 0.15 else (1920, 1080)   # quality "low" streams 720p
            rate = rnd.choice(["4M", "4M", "2500k"])
            how = mode if mode != "mix" else random.Random(b0 * 1000 + i).choices(["h264", "clean", "jpeg"], [6, 2, 2])[0]
            by_out.setdefault((target, rate, how), []).append(i)
        for (target, rate, how), idx in by_out.items():
            decoded = capture([screens[i][0] for i in idx], target, how, rate, [b0 * 1000 + i for i in idx])
            for i, rgb in zip(idx, decoded):
                src, boxes, fname, kind = screens[i]
                sy, sx = target[1] / src.shape[0] * 2, target[0] / src.shape[1] * 2
                pic = prepare(rgb)
                sid = f"{split}-{b0 + i:05d}"
                if split.startswith("test"):   # whole screen + text, as slimkvm reads it (one block)
                    Image.fromarray(pic).save(os.path.join(out, sid + ".png"), optimize=True)
                    with open(os.path.join(out, sid + ".txt"), "w") as f:
                        f.write("\n".join(t for t, _, _ in boxes) + "\n")
                    meta.write(json.dumps({"id": sid, "font": fname, "kind": kind, "size": [src.shape[1], src.shape[0]],
                                           "out": target, "rate": rate, "capture": how}) + "\n")
                    # and every line cut like the training lines, for reading line by line (evallines.py).
                    # Lines whose words the preparation lost stay in: that is what a reader would get.
                    os.makedirs(os.path.join(out, "lines"), exist_ok=True)
                    for k, (t, box, _) in enumerate(boxes):
                        gt, crop = " ".join(t.split()), cut_line(pic, box, sx, sy)
                        if gt and crop is not None:
                            Image.fromarray(crop).save(os.path.join(out, "lines", f"{sid}-{k:02d}.png"), optimize=True)
                            with open(os.path.join(out, "lines", f"{sid}-{k:02d}.txt"), "w") as f:
                                f.write(gt + "\n")
                    made += 1
                    continue
                pick = boxes if len(boxes) <= 14 else rnd.sample(boxes, 14)
                for k, (t, (x0, y0, x1, y1), cells) in enumerate(pick):
                    gt = " ".join(t.split())
                    if not gt:
                        continue
                    if cells and not words_visible(pic, t, cells, y0, y1, sx, sy):
                        skipped += 1   # a word the preparation lost (e.g. dark blue on black): no ground truth for it
                        continue
                    crop = cut_line(pic, (x0, y0, x1, y1), sx, sy)
                    if crop is None or crop.min() == 255:
                        continue
                    lid = f"{sid}-{k:02d}"
                    Image.fromarray(crop).save(os.path.join(out, lid + ".png"), optimize=True)
                    with open(os.path.join(out, lid + ".gt.txt"), "w") as f:
                        f.write(gt + "\n")
                    made += 1
                meta.write(json.dumps({"id": sid, "font": fname, "kind": kind, "lines": len(pick), "capture": how}) + "\n")
        print(f"{b0 + len(screens)}/{count} screens, {made} items, {skipped} lines with lost words left out", flush=True)


if __name__ == "__main__":
    main()
