#!/bin/sh
# Everything the training needs, on Debian 13: packages, and pinned downloads checked against their sha256.
# Usage: ./setup.sh   (OCR_WORK, default ~/w: where the downloads, data and results go; needs ~25 GB)
set -eu
W=${OCR_WORK:-$HOME/w}
mkdir -p "$W/best" "$W/fonts"
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    tesseract-ocr tesseract-ocr-eng tesseract-ocr-deu ffmpeg python3-pil python3-numpy python3-rapidfuzz \
    git make wget unzip bc xxd pciutils usbutils man-db manpages manpages-de \
    console-setup-linux kbd fonts-dejavu-core fonts-liberation fonts-freefont-ttf fonts-unifont locales
# German output for the corpus (corpus.sh)
locale -a | grep -qi '^de_DE.utf8$' || { sudo sed -i 's/^# *de_DE.UTF-8 UTF-8/de_DE.UTF-8 UTF-8/' /etc/locale.gen; sudo locale-gen >/dev/null; }

get() {   # url file sha256
    [ -s "$2" ] || wget -q -O "$2" "$1"
    echo "$3  $2" | sha256sum -c --quiet || { echo "checksum mismatch: $2" >&2; exit 1; }
}
# Start model: Apache-2.0, https://github.com/tesseract-ocr/tessdata_best
get https://github.com/tesseract-ocr/tessdata_best/raw/main/eng.traineddata "$W/best/eng.traineddata" \
    8280aed0782fe27257a68ea10fe7ef324ca0f8d85bd2fd145d1c2b560bcb66ba
# BIOS/VGA fonts: The Ultimate Oldschool PC Font Pack v2.2 by VileR, CC BY-SA 4.0, https://int10h.org/oldschool-pc-fonts/
get https://int10h.org/oldschool-pc-fonts/download/oldschool_pc_font_pack_v2.2_linux.zip "$W/fonts/oldschool.zip" \
    b30dc3ecc9931ad2dd8be7517dd01813c8834a1911b582ab7643191b41a3d759
[ -d "$W/fonts/oldschool" ] || unzip -q "$W/fonts/oldschool.zip" -d "$W/fonts/oldschool"
# tesstrain (Apache-2.0), pinned
if [ ! -d "$W/tesstrain" ]; then
    git clone -q https://github.com/tesseract-ocr/tesstrain.git "$W/tesstrain"
    git -C "$W/tesstrain" checkout -q 405346a3a67d8e4e049341d1da6a4b752e0b8351
    make -C "$W/tesstrain" tesseract-langdata >/dev/null
fi
echo "ready in $W"
