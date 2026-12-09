#!/bin/sh
cd /usr/local/npu_v2.5 || exit 1
PY=/usr/local/npu_v2.5/venv/bin/python3
OUT=/tmp/cachetest
C=npu_cache
F='STT|clip|heard|frames|took|Error|Traceback'

echo "=== 0. model file times ($(date +%T))"
ls -l --time-style=full-iso pretrained_models/ctc/citrinet-512/
cp $C/cb85*.nb $OUT/cb85_old.nb
md5sum $OUT/cb85_old.nb

echo "=== A. fresh compile + accuracy test ($(date +%T)); about 40 min, do not interrupt"
rm -f $C/cb85*.nb
timeout -s KILL 5400 $PY $OUT/stt_cmp.py > $OUT/cmp_fresh.log 2>&1
echo "exit status: $?"
grep -E "$F" $OUT/cmp_fresh.log
ls -l $C/cb85*.nb
if [ "$(wc -c < $C/cb85948f80f418d9489f93bc88943070.nb)" -lt 15000000 ]; then
  echo "compile did not finish: restoring the old cache file"
  cp $OUT/cb85_old.nb $C/cb85948f80f418d9489f93bc88943070.nb
fi
md5sum $C/cb85*.nb
if cmp -s $OUT/cb85_old.nb $C/cb85948f80f418d9489f93bc88943070.nb; then
  echo "fresh compile produced IDENTICAL bytes to the old cache file"
else
  echo "fresh compile produced DIFFERENT bytes from the old cache file"
fi

echo "=== B. reload from the cache + accuracy test ($(date +%T))"
timeout -s KILL 600 $PY $OUT/stt_cmp.py > $OUT/cmp_reload.log 2>&1
echo "exit status: $?"
grep -E "$F" $OUT/cmp_reload.log
ls -l $C
echo "=== DONE ($(date +%T))"
