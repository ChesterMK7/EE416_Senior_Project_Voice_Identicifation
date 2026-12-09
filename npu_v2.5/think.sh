#!/bin/sh
cd /usr/local/npu_v2.5 || exit 1
PY=/usr/local/npu_v2.5/venv/bin/python3
OUT=/tmp/cachetest
C=npu_cache
ST="strace -f -tt -P /usr/local/npu_v2.5/npu_cache -e trace=openat,unlink,rename,ftruncate"
mkdir -p $OUT/backup

running() { grep -l 'stt[.]build' /proc/[0-9]*/cmdline >/dev/null 2>&1; }
total() { ls -l $C/*.nb 2>/dev/null | awk '{s+=$5} END{print s+0}'; }

echo "=== 1. make the cache ($(date +%T))"
if running; then
  echo "an STT compile is already running; waiting for it"
elif [ "$(total)" -lt 15000000 ]; then
  for f in $C/*.nb; do [ -s "$f" ] || rm -f "$f"; done
  nohup $PY -c "import stt; stt.build('citrinet-512')" > $OUT/compile.log 2>&1 &
  sleep 5
fi
while running; do
  sleep 20
  echo "  still compiling $(date +%T)"
done

echo "=== 2. confirm the cache is there"
ls -l $C
df -h . | tail -1
if [ "$(total)" -lt 15000000 ]; then
  echo "FAIL: cache missing or too small after the compile. Log tails:"
  tail -5 /tmp/stt1.log $OUT/compile.log 2>/dev/null
  exit 1
fi
rm -f $OUT/backup/*
cp $C/*.nb $OUT/backup/
md5sum $C/*.nb > $OUT/md5_before.txt
echo "cache OK, backed up to $OUT/backup"

cat > $OUT/load_stt.py <<'PYEOF'
import glob, os, sys, time
os.chdir("/usr/local/npu_v2.5")
sys.path.insert(0, ".")
import stt
def st():
    return {os.path.basename(p)[:6]: os.path.getsize(p) for p in sorted(glob.glob("npu_cache/*.nb"))}
print("cache before:", st(), flush=True)
t = time.time()
stt.build("citrinet-512")
print("LOAD SECONDS: %.1f" % (time.time() - t), flush=True)
print("cache after:", st(), flush=True)
PYEOF

echo "=== 3. reload under strace (killed after 180 s; a hit takes seconds)"
$ST -o $OUT/strace_stt.txt timeout -s KILL 180 $PY $OUT/load_stt.py > $OUT/reload.log 2>&1
echo "exit status: $?  (137 = killed by the timeout = it was recompiling)"
grep -v "^$" $OUT/reload.log | tail -15
md5sum $C/*.nb > $OUT/md5_after.txt 2>/dev/null
if cmp -s $OUT/md5_before.txt $OUT/md5_after.txt; then
  echo "cache files UNCHANGED by the reload"
else
  echo "cache files CHANGED by the reload: restoring the backup"
  rm -f $C/*.nb
  cp $OUT/backup/*.nb $C/
fi
echo "--- strace, non-ENOENT ($(grep -c ENOENT $OUT/strace_stt.txt) ENOENT lines hidden):"
grep -v ENOENT $OUT/strace_stt.txt | grep npu_cache | cut -c1-200 | head -40

echo "=== 4. whole bench under strace ($(date +%T))"
$ST -o $OUT/strace_bench.txt timeout -s KILL 1800 $PY voice_id.py bench > $OUT/bench.log 2>&1
echo "exit status: $?"
grep -E "Loading|took|compiles|Text-to-speech|Speech model|\[stt\]|\[tts\] [0-9]|\[npu\]|bench done" $OUT/bench.log
md5sum $C/*.nb > $OUT/md5_bench.txt 2>/dev/null
if cmp -s $OUT/md5_before.txt $OUT/md5_bench.txt; then
  echo "cache files UNCHANGED by bench"
else
  echo "cache files CHANGED by bench"
fi
ls -l $C
echo "--- strace, non-ENOENT:"
grep -v ENOENT $OUT/strace_bench.txt | grep npu_cache | cut -c1-200 | head -60
echo "=== DONE $(date +%T)"
