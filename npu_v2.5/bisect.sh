#!/bin/sh
cd /usr/local/npu_v2.5 || exit 1
PY=/usr/local/npu_v2.5/venv/bin/python3
OUT=/tmp/cachetest
C=npu_cache
G=npu_cache_good

restore() { rm -f $C/*.nb; cp $G/*.nb $C/; }

cat > $OUT/pre_stt.py <<'PYEOF'
import glob, os, sys, time
os.chdir("/usr/local/npu_v2.5")
sys.path.insert(0, ".")
mode = sys.argv[1]
def st():
    return {os.path.basename(p)[:6]: os.path.getsize(p) for p in sorted(glob.glob("npu_cache/*.nb"))}
keep = []
if mode in ("speaker", "both"):
    import speaker
    keep.append(speaker.load_model("npu"))
    print("speaker NPU model loaded", flush=True)
if mode in ("tts", "both"):
    import tts
    keep.append(tts.build())
    print("TTS voice loaded", flush=True)
print("cache before STT:", st(), flush=True)
import stt
t = time.time()
keep.append(stt.build("citrinet-512"))
print("STT LOAD SECONDS: %.1f" % (time.time() - t), flush=True)
print("cache after STT:", st(), flush=True)
PYEOF

for mode in speaker tts both; do
  echo "=== preload: $mode ($(date +%T))"
  restore
  timeout -s KILL 150 $PY $OUT/pre_stt.py $mode > $OUT/pre_$mode.log 2>&1
  echo "exit status: $? (137 = killed after 150 s = STT was recompiling)"
  grep -E "loaded|cache before|cache after|STT LOAD|compiles|took" $OUT/pre_$mode.log
  ls -l $C/cb85*.nb
done

restore
echo "=== DONE, good cache restored ($(date +%T))"
ls -l $C
