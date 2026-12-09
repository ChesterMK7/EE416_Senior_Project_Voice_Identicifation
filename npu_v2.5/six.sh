#!/bin/sh
cd /usr/local/npu_v2.5 || exit 1
PY=/usr/local/npu_v2.5/venv/bin/python3
OUT=/tmp/cachetest
C=npu_cache
G=npu_cache_good

echo "=== 1. build a six-file cache ($(date +%T))"
rm -f $C/*.nb
cp $G/*.nb $C/
timeout -s KILL 150 $PY $OUT/pre_stt.py speaker > $OUT/six_a.log 2>&1
for f in $G/*.nb; do
  [ -e $C/$(basename $f) ] || cp $f $C/
done
[ -e $G/f9e2f5e02ca2f3740815cf86cd21e2dd.nb ] || cp $C/f9e2f5e02ca2f3740815cf86cd21e2dd.nb $G/ 2>/dev/null
ls -l $C
echo "files in cache: $(ls $C/*.nb | wc -l) (want 6)"
md5sum $C/*.nb > $OUT/six_before.txt

echo "=== 2. speaker + TTS + STT in one process"
timeout -s KILL 150 $PY $OUT/pre_stt.py both > $OUT/six_b.log 2>&1
echo "exit status: $? (137 = STT recompiling)"
grep -E "cache before|cache after|STT LOAD|took" $OUT/six_b.log
md5sum $C/*.nb > $OUT/six_after.txt 2>/dev/null
if cmp -s $OUT/six_before.txt $OUT/six_after.txt; then
  echo "RESULT: all six coexist, nothing rewritten"
else
  echo "RESULT: cache changed, six do not stay"
fi
ls -l $C
echo "=== DONE ($(date +%T))"
