# Fonts used for the training pictures

The training pictures were drawn with these fonts. Drawing text with a font is using it, like writing a
document in it: neither the model nor this repository contains a font file or glyph outline. `setup.sh`
downloads or installs them for a rebuild. They are listed to credit their authors.

| Fonts | Source | License |
|---|---|---|
| Linux console fonts Uni2-VGA, Uni2-Fixed, Uni2-DejaVu | Debian `console-setup-linux` (from BDF fonts by Dmitry Bolkhovityanov and others, X11 fixed fonts) | public domain / MIT-style (see the package's `copyright.fonts`) |
| Uni2-Terminus, Uni2-TerminusBold, Uni2-TerminusBoldVGA | Terminus Font by Dimitar Toshkov Zhekov, via `console-setup-linux` | SIL Open Font License 1.1 |
| 80 BIOS/EGA/VGA fonts (IBM, AMI, Phoenix, ATI, Trident, Toshiba, Compaq, ...), `Px437_*` | [The Ultimate Oldschool PC Font Pack](https://int10h.org/oldschool-pc-fonts/) v2.2 by VileR | CC BY-SA 4.0 |
| Unifont (GRUB's default font) | GNU Unifont, Debian `fonts-unifont` | GPL-2.0+ with font embedding exception / OFL |
| DejaVu Sans, Serif, Sans Mono | Debian `fonts-dejavu-core` | Bitstream Vera license and public domain changes |
| Liberation Sans, Serif, Mono | Debian `fonts-liberation` | SIL Open Font License 1.1 |
| FreeSans, FreeSerif, FreeMono | GNU FreeFont, Debian `fonts-freefont-ttf` | GPL-3.0+ with font exception |

The text on the pictures (man pages, command output of a Debian VM, see `train/corpus.sh`) was used the same
way and is not published; the model contains no word list or dictionary, only the network and its character set.
