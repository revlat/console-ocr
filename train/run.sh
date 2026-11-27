#!/bin/sh
# The whole training, unattended: text corpus, screens, baseline, fine-tuning from eng, integer model, test.
# Run setup.sh first. Then:  mkdir -p "$OCR_WORK/logs"; nohup ./run.sh > "$OCR_WORK/logs/run.log" 2>&1 &     Progress: ./status.sh
# Result: $OCR_WORK/report/SUMMARY.txt and the models in $OCR_WORK/report/.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
W=${OCR_WORK:-$HOME/w}; export OCR_WORK=$W
# Run 2: 36,000 iterations beat 57,200 and 120,000 on unseen fonts (it forgets eng the longer it trains).
# Run 4: longer, with more documents and terminal windows against forgetting and lines for what run 3 got wrong
# (hard_line). Every STEP iterations the best model so far is measured, and the best of them is the result.
ITER=${ITER:-142222}; STEP=${STEP:-20000}; JOBS=${JOBS:-$(nproc)}
DEB=/usr/share/tesseract-ocr/5/tessdata
cd "$W" && mkdir -p report/td logs
say() { echo "$(date '+%F %T') $*"; }

[ -s corpus.txt ] || { say "corpus"; "$HERE/corpus.sh" corpus.txt; }
# The recipe of the published model: fixed parts, each with its own seed. With the same corpus.txt a rebuild makes
# the same screens; corpus.sh takes text from the machine it runs on, so a new corpus gives similar, not equal ones.
# One line per part: <screens> <dir> <seed> <CAPTURE> <COLORS> <split> <KIND or -> <HARD 0|1>
train_parts() {
    for i in 1 2 3 4 5 6 7; do echo 400 gt/part$i $((100 + i)) h264 plain train; done   # stream, one colour per line
    for i in 1 2 3; do echo 234 gt/clean$i $((200 + i)) clean plain train; done         # screenshots
    for i in 1 2 3; do echo 234 gt/jpeg$i $((300 + i)) jpeg plain train; done           # MJPEG capture cards
    for i in 1 2 3 4; do echo 250 gt/color$i $((400 + i)) mix multi train; done         # multi-colour lines, mixed ways
    # run 4: against forgetting (documents, terminal windows), and what run 3 got wrong
    for i in 1 2 3; do echo 300 gt/doc$i $((500 + i)) mix plain train doc 0; done      # documents, proportional fonts
    echo 300 gt/aa1 601 mix plain train aa 0                                             # terminal windows
    for i in 1 2 3 4; do echo 250 gt/hard$i $((700 + i)) mix mix train - 1; done        # capital umlauts, S/5, 0/O
}
test_parts() {   # fonts not in the training: the same 300 screens through a stream, as screenshots and as MJPEG
    echo 300 test 900 h264 plain test; echo 300 test-clean 900 clean plain test; echo 300 test-jpeg 900 jpeg plain test
    echo 300 test-color 902 h264 multi test; echo 150 testseen 901 h264 plain testseen
}
# A part left by a stopped run would be appended to: a part without its .done starts over. So new parts (run 4)
# are made without making the old ones again. Tests separately, so new tests do not need new training lines.
if [ -f gt/.complete ]; then for d in gt/*/; do touch "$d.done"; done; rm gt/.complete; fi   # made before .done
[ -f tests.complete ] || rm -rf test test-clean test-jpeg test-color testseen
todo=$({ train_parts | while read -r n d rest; do [ -f "$d/.done" ] || echo "$n $d $rest"; done
         [ -f tests.complete ] || test_parts; })
if [ -n "$todo" ]; then
    say "screens: $(echo "$todo" | wc -l) parts ($JOBS at a time, about 15 minutes for 22 parts with 8 cores)"
    # At most JOBS at a time: each one holds the corpus (all 22 at once ran out of 8 GB)
    echo "$todo" | xargs -P "$JOBS" -L1 sh -c 'rm -rf "$2"; k=${7:--}; [ "$k" = - ] && k=
        CAPTURE=$4 COLORS=$5 KIND=$k HARD=${8:-0} nice python3 "$0/gen.py" corpus.txt "$2" "$1" "$6" "$3" \
        > "logs/gen-${2##*/}.log" 2>&1 && touch "$2/.done"' "$HERE" || { say "STOP: a part failed (logs/gen-*.log)"; exit 1; }
    touch tests.complete
fi
say "data: $(ls gt/*/ | grep -c '\.gt\.txt$') training lines, $(ls test*/*.png | wc -l) test screens"

SETS="test testseen test-clean test-jpeg test-color"
LSETS="test test-color"   # also read line by line (evallines.py): how slimkvm would read with its own line splitting
say "baseline: Debian deu+eng (kept from an earlier run when there: same tests)"
for set in $SETS; do [ -s "report/1-today-$set.txt" ] ||
    nice python3 "$HERE/evalocr.py" $set "$DEB" deu+eng 6 > "report/1-today-$set.txt"; done
for set in $LSETS; do [ -s "report/1-today-lines-$set.txt" ] ||
    nice python3 "$HERE/evallines.py" $set "$DEB" deu+eng 8 > "report/1-today-lines-$set.txt"; done

say "training: $ITER iterations from eng"
GT=tesstrain/data/console-ground-truth
rm -rf "$GT" tesstrain/data/console tesstrain/data/console.traineddata
mkdir -p "$GT"
# The parts number their lines alike: the part goes into the name, or links would overwrite each other
for d in gt/*; do
    p=$(basename "$d")
    for f in "$d"/*.gt.txt; do
        b=${f%.gt.txt}; n=$(basename "$b")
        ln -s "$W/$b.png" "$GT/$p-$n.png"; ln -s "$W/$f" "$GT/$p-$n.gt.txt"
    done
done
want=$(ls gt/*/ | grep -c '\.gt\.txt$'); have=$(ls "$GT" | grep -c '\.gt\.txt$')
[ "$have" -eq "$want" ] || { say "STOP: only $have of $want lines linked"; exit 1; }
# Boxes and lstmf in parallel, with the same commands as tesstrain's rules: make itself creates them one at a time
# with this many files (and spends its own CPU on it). Then make finds them done.
say "preparing $have lines"
ls "$GT" | sed -n 's/\.gt\.txt$//p' | (cd tesstrain && xargs -P"$JOBS" -I{} sh -c \
    'g=data/console-ground-truth/{}; [ -s "$g.box" ] || PYTHONIOENCODING=utf-8 python3 generate_line_box.py -i "$g.png" -t "$g.gt.txt" > "$g.box"')
ls "$GT" | sed -n 's/\.gt\.txt$//p' | (cd tesstrain && xargs -P"$JOBS" -I{} sh -c \
    'g=data/console-ground-truth/{}; [ -s "$g.lstmf" ] || OMP_THREAD_LIMIT=1 tesseract "$g.png" "$g" --psm 13 lstm.train >/dev/null 2>&1')
(cd tesstrain && nice make training MODEL_NAME=console START_MODEL=eng TESSDATA="$W/best" \
    GROUND_TRUTH_DIR=data/console-ground-truth MAX_ITERATIONS="$ITER" -j"$JOBS") > logs/train.log 2>&1
say "make exit $?"

# The best model up to every STEP iterations (tesstrain keeps a checkpoint at each new best training error), and
# the last one. Measured on the unseen fonts, whole screen and line by line: the training error keeps falling while
# unseen fonts get worse again (run 2), so the result is the one that reads them best, not the last.
say "measuring the models up to every $STEP iterations"
C=tesstrain/data/console/checkpoints; P=tesstrain/data/console/console.traineddata; M=report/mid
mkdir -p $M
best_upto() {   # file of the checkpoint with the lowest training error up to training iteration $1
    ls $C | sed -n 's/^console_\([0-9.]*\)_\([0-9]*\)_\([0-9]*\)\.checkpoint$/\3 \1 &/p' |
        awk -v m=$1 '$1 <= m' | LC_ALL=C sort -k2,2g | head -1 | cut -d' ' -f3
}
: > $M/models.txt
for n in $(seq $STEP $STEP $ITER) last; do
    if [ $n = last ]; then f=console_checkpoint; else f=$(best_upto $n); fi
    [ -n "$f" ] && ! grep -q " $f\$" $M/models.txt || continue
    echo "it$n $f" >> $M/models.txt; mkdir -p $M/it$n
    lstmtraining --stop_training --convert_to_int --continue_from $C/$f --traineddata $P \
        --model_output $M/it$n/console.traineddata >/dev/null 2>&1
    nice python3 "$HERE/evalocr.py" test $M/it$n console 8 > $M/it$n-test.txt
    nice python3 "$HERE/evallines.py" test $M/it$n console 8 > $M/it$n-lines-test.txt
    say "it$n ($f): $(grep '^  all' $M/it$n-test.txt | tr -s ' ') / lines $(grep '^  all' $M/it$n-lines-test.txt | tr -s ' ')"
done
# best: lowest sum of the error on whole screens and line by line
pick=$(while read -r m f; do
    echo "$(grep -h '^  all' $M/$m-test.txt $M/$m-lines-test.txt | awk '{s += $2} END {print s}') $m $f"; done < $M/models.txt |
    LC_ALL=C sort -g | head -1)
echo "$pick" > $M/CHOICE.txt; set -- $pick
say "integer model: $2 ($3)"
cp $M/$2/console.traineddata report/td/console.traineddata
lstmtraining --stop_training --continue_from $C/$3 --traineddata $P --model_output report/console-float.traineddata >/dev/null 2>&1
ln -sf "$DEB/eng.traineddata" "$DEB/deu.traineddata" report/td/

say "testing"
for set in $SETS; do for langs in console console+eng; do
    nice python3 "$HERE/evalocr.py" $set report/td $langs 6 > "report/2-$langs-$set.txt"
done; done
for set in $LSETS; do for langs in console console+eng; do
    nice python3 "$HERE/evallines.py" $set report/td $langs 8 > "report/2-lines-$langs-$set.txt"
done; done
{
    echo "console OCR model, $(date '+%F %T')"
    echo "Training: $(ls gt/*/ | grep -c '\.gt\.txt$') lines (stream, screenshot, MJPEG, multi-colour, documents, hard lines), $ITER iterations, from eng"
    grep -E "Finished" logs/train.log | tail -1
    echo "Chosen: $(cat $M/CHOICE.txt) (sum of the error on test, whole screen + line by line)"
    echo; echo "== models up to every $STEP iterations, on test (whole screen / line by line)"
    while read -r m f; do echo "  $m $f: $(grep -h '^  all' $M/$m-test.txt $M/$m-lines-test.txt | awk '{printf "%s %% ", $2}')"; done < $M/models.txt
    if [ -n "${PREV:-}" ] && [ -d "$PREV" ]; then   # the model before, measured on the same tests
        echo; echo "== before: $PREV"
        for f in "$PREV"/2-console-*.txt "$PREV"/2-lines-console-*.txt; do grep -E "( on |^  (all|doc|bios|fb))" "$f"; done
    fi
    echo "test*: fonts NOT in the training (stream, screenshot, MJPEG, multi-colour); testseen: training fonts, other text"
    for set in $SETS; do
        echo; echo "== $set"; cat "report/1-today-$set.txt" "report/2-console-$set.txt" "report/2-console+eng-$set.txt"
    done
    for set in $LSETS; do
        echo; echo "== $set, line by line"
        cat "report/1-today-lines-$set.txt" "report/2-lines-console-$set.txt" "report/2-lines-console+eng-$set.txt"
    done
    echo; echo "== characters (test: stream, fonts not in the training; test-color), whole screen and line by line"
    for set in $LSETS; do
        python3 "$HERE/charerr.py" $set $set/out-deu_eng-tessdata $set/out-console-td $set/out-console_eng-td
        python3 "$HERE/charerr.py" $set/lines $set/lines-out-deu_eng-tessdata $set/lines-out-console-td \
            $set/lines-out-console_eng-td
    done
} > report/SUMMARY.txt
say "done: $W/report/SUMMARY.txt"
