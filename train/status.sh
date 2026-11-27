#!/bin/sh
# Where the overnight OCR training stands: phase, progress, error rate, time left.
cd "${OCR_WORK:-$HOME/w}" || exit 1
ITER=$(sed -n 's/.*training: \([0-9]*\) iterations.*/\1/p' logs/run.log 2>/dev/null | tail -1); ITER=${ITER:-40000}
echo "== $(date '+%F %T')   load: $(cut -d' ' -f1-3 /proc/loadavg)"
echo "-- run.sh:"; tail -n 3 logs/run.log 2>/dev/null | sed 's/^/   /'
if pgrep -f "gen.py corpus" >/dev/null; then
    echo "-- phase: generating data"; tail -qn1 logs/gen*.log | sed 's/^/   /'
fi
G=tesstrain/data/console-ground-truth
if [ -d "$G" ]; then
    t=$(ls "$G" | grep -c '\.gt\.txt$'); bx=$(ls "$G" | grep -c '\.box$'); lf=$(ls "$G" | grep -c '\.lstmf$')
    [ "$lf" -lt "$t" ] && echo "-- phase: preparing lines: boxes $bx / $t, lstmf $lf / $t"
fi
last=$(grep "At iteration" logs/train.log 2>/dev/null | tail -1)
if [ -n "$last" ]; then
    # "At iteration 10338/60000/60000": learning iterations / training iterations; MAX_ITERATIONS counts the second
    it=$(echo "$last" | sed -n 's/.*At iteration [0-9]*\/\([0-9]*\)\/.*/\1/p')
    echo "-- phase: training, iteration $it / $ITER ($((100 * it / ITER)) %)"
    echo "   $(echo "$last" | grep -o 'BCER train=[0-9.]*%') (character error on training lines, falls over time)"
    best=$(grep -o "New best BCER = [0-9.]*" logs/train.log | tail -1); [ -n "$best" ] && echo "   $best"
    start=$(stat -c %Y tesstrain/data/console/list.train 2>/dev/null)
    if grep -q "^Finished" logs/train.log; then
        echo "   training finished: $(grep '^Finished' logs/train.log | tail -1)"
    elif [ -n "$start" ] && [ "$it" -gt 0 ]; then
        el=$(( $(date +%s) - start )); left=$(( el * (ITER - it) / it ))
        echo "   running $((el / 60)) min, about $((left / 60)) min left"
    fi
fi
pgrep -f "evalocr.py" >/dev/null && echo "-- phase: measuring ($(ls report/*.txt 2>/dev/null | wc -l) results so far)"
[ -s report/mid/models.txt ] && { echo "-- models up to every 20000 iterations:"; grep -E " it[0-9a-z]+ \(" logs/run.log | sed 's/^/   /'; }
[ -f report/SUMMARY.txt ] && { echo "-- DONE:"; grep -E "^(==|  all|  fb|  bios|  doc|  grub|  aa|[a-z+]+ on )" report/SUMMARY.txt | sed 's/^/   /'; }
exit 0
