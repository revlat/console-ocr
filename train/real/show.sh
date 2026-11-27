#!/bin/sh
# Test on a real console. Run as root on the machine whose local console (/dev/tty1, the one on HDMI) is captured:
#   show.sh <console font> <out.gt.txt>      e.g. show.sh Lat15-Fixed16 Fixed16.gt.txt
# Puts text.txt and some real command output on tty1 in that font, cut to what fits on the screen, and writes
# exactly the text shown to <out.gt.txt>. Then capture a frame on the capture machine, e.g.
#   ffmpeg -f v4l2 -input_format yuyv422 -video_size 1920x1080 -i /dev/video0 -frames:v 90 -update 1 Fixed16.png
# (the first frames of a capture card can be black). The output shows this machine's details (addresses, units):
# keep the captures to yourself. Afterwards: setupcon (the configured font) and systemctl restart getty@tty1.
set -eu
font=$1; gt=$2; here=$(cd "$(dirname "$0")" && pwd)
setfont -C /dev/tty1 "$font"
rows=$(stty -F /dev/tty1 size | cut -d' ' -f1); cols=$(stty -F /dev/tty1 size | cut -d' ' -f2)
{ cat "$here/text.txt"
  df -h -x tmpfs -x devtmpfs | head -8
  ls -la /etc | head -10
  systemctl list-units --type=service --no-pager --no-legend | head -12
  ip -br link | head -6
  qm list 2>/dev/null | head -10
  dmesg 2>/dev/null | tail -8
} | expand | grep -v '^$' | python3 -c "
import sys
ok = set(chr(c) for c in range(32, 127)) | set('äöüÄÖÜß')   # what a Lat15 console font draws
cols, rows = int(sys.argv[1]), int(sys.argv[2])
out = []
for ln in sys.stdin.read().splitlines():
    ln = ''.join(c for c in ln if c in ok)[:cols - 1].rstrip()
    if ln:
        out.append(ln)
print('\n'.join(out[:rows - 1]))" "$cols" "$rows" > "$gt"
printf '\033[?25l\033[0m\033[2J\033[H' > /dev/tty1   # no cursor, clear
cat "$gt" > /dev/tty1
echo "$font: ${cols}x${rows}, $(wc -l < "$gt") lines"
