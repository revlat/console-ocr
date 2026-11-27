#!/bin/sh
# Text for the training screens, from this (throwaway) VM only: man pages, command output, logs, config files.
# Network details are replaced (scrub below), but run it on a machine whose logs you could show anyway.
set -u
out=${1:-corpus.txt}

# The output of this machine shows its network: addresses, MACs, SSH keys. Replaced by documentation values
# (RFC 5737 / 3849) of the same shape, so the text keeps its digits and punctuation but tells nothing about the LAN.
scrub() {
    sed -E \
        -e 's/\b(192\.168|172\.(1[6-9]|2[0-9]|3[01]))\.[0-9]{1,3}\.([0-9]{1,3})\b/192.0.2.\3/g' \
        -e 's/\b10\.[0-9]{1,3}\.[0-9]{1,3}\.([0-9]{1,3})\b/198.51.100.\1/g' \
        -e 's/\b(fe80|fd[0-9a-f]{2}|2[0-9a-f]{3}):[0-9a-f:]{3,}\b/2001:db8::1/g' \
        -e 's/\b([0-9a-f]{2}:){5}[0-9a-f]{2}\b/02:00:5e:10:00:01/g; s/\b([0-9A-F]{2}:){5}[0-9A-F]{2}\b/02:00:5E:10:00:01/g' \
        -e 's#SHA256:[A-Za-z0-9+/]{43}#SHA256:Gq3xVb7Lk2Nf9Rt5Wy1Zc8Hm4Pd6Js0Ae3Uo7Ki2Xl5#g' \
        -e 's#AAAA[A-Za-z0-9+/]{40,}={0,2}#AAAAC3NzaC1lZDI1NTE5AAAAIExampleKeyExampleKeyExampleKeyExample#g'
}
{
  for p in $(ls /usr/share/man/man1 /usr/share/man/man8 /usr/share/man/man5 | sed -n 's/\.[0-9].*gz$//p' | sort -u | head -400); do
    MANWIDTH=$(shuf -i 70-160 -n 1) man -P cat "$p" 2>/dev/null
  done
  # German: consoles show umlauts mostly in German output (man pages, --help, error messages, column heads)
  for p in $(ls /usr/share/man/de/man1 /usr/share/man/de/man5 /usr/share/man/de/man8 2>/dev/null \
             | sed -n 's/\.[0-9].*gz$//p' | sort -u | head -600); do
    MANWIDTH=$(shuf -i 70-160 -n 1) man -L de -P cat "$p" 2>/dev/null
  done
  (
    export LC_ALL=de_DE.UTF-8 LANG=de_DE.UTF-8 LANGUAGE=de
    for c in ls cp mv rm mkdir rmdir chmod chown ln touch stat df du cat sort uniq head tail wc cut tr date \
             find xargs grep sed tar gzip xz ps free kill dpkg apt apt-get apt-cache systemctl journalctl sudo \
             useradd usermod passwd mount umount wget nano bash make diff cpio su login; do
      $c --help 2>&1 | head -150
    done
    ls -la /etc /usr/bin /var/log | head -2500; ls -lh --time-style=locale /usr/share/doc | head -800
    stat /etc/* 2>&1 | head -3000; df -h; df -i; free -h; date; date -R; uptime -p
    dpkg -l | head -800; apt-cache policy bash coreutils; apt-get -s install --reinstall bash coreutils 2>&1
    apt-get -s -o Debug::NoLocking=1 upgrade 2>&1; systemctl status --no-pager --all 2>/dev/null | head -1500
    for d in Übersicht "Größe der Dateien" Änderungen Prüfsummen "Bilder/Ärger" Öffentlich Straße; do
      ls "/nicht/da/$d"; rm "/nicht/da/$d"; cp "/nicht/da/$d" /; mkdir "/proc/$d"; cat "/root/$d"; cd "/$d"
      grep -r x "/nicht/da/$d"; tar xf "/nicht/da/$d.tar"; chmod 600 "/nicht/da/$d"; touch "/proc/$d"
    done 2>&1
    ls --falsche-option; grep -Z; sort -k; dpkg -L nicht-installiert; apt-get install nicht-vorhanden-123
    sudo -n -u nobody true; su nobody -c true </dev/null; kill -9 999999; umount /nicht/da; mount /nicht/da
  ) 2>&1
  ls -la /usr/bin /usr/sbin /etc /var/log /dev | head -3000
  ls -lR /usr/share/doc 2>/dev/null | head -2000
  ps auxww; ip addr; ip route; ip -s link; df -h; df -i; lsblk -f; mount; free -m; uptime; uname -a
  sudo dmesg; sudo journalctl -b --no-pager -o short-precise | head -6000; sudo journalctl -b --no-pager | head -4000
  systemctl list-units --all --no-pager; systemctl list-unit-files --no-pager; systemctl status --no-pager --all 2>/dev/null | head -3000
  dpkg -l | head -2000; apt-cache policy | head -200; cat /etc/services /etc/protocols /etc/fstab /etc/passwd /etc/group
  find /etc -maxdepth 2 -type f -name "*.conf" 2>/dev/null | head -60 | xargs cat 2>/dev/null | head -6000
  for f in /bin/ls /bin/bash /usr/bin/python3; do xxd "$f" | shuf -n 300; od -A x -t x1z "$f" | shuf -n 200; done
  cat /proc/cpuinfo /proc/meminfo /proc/interrupts /proc/modules 2>/dev/null
  sudo lspci -vv 2>/dev/null | head -2000; lsusb 2>/dev/null; sudo ss -tunap; cat /usr/share/common-licenses/GPL-3 /usr/share/common-licenses/Apache-2.0
  python3 -c 'import this' 2>/dev/null
} 2>/dev/null | sed 's/\x1b\[[0-9;]*[a-zA-Z]//g; s/.\x08//g' | tr -d '\r' | scrub > "$out"
wc -l "$out"
