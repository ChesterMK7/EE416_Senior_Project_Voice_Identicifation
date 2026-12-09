#!/bin/sh
cd /usr/local/npu_v2.5 || exit 1
PY=/usr/local/npu_v2.5/venv/bin/python3
OUT=/tmp/cachetest
mkdir -p $OUT

cat > $OUT/gen_clip.py <<'PYEOF'
import os, sys, wave
os.chdir("/usr/local/npu_v2.5")
sys.path.insert(0, ".")
import numpy as np
mode = sys.argv[1]
import config
if mode == "cpu":
    config.USE_NPU_TTS = False
import tts
from config import SAMPLE_RATE
voice = tts.build()
g = voice.engine.generate("Please say: open sesame, let me in.", sid=0, speed=1.0)
samples = np.asarray(g.samples, dtype=np.float32)
ratio = SAMPLE_RATE / g.sample_rate
speech = np.interp(np.linspace(0, len(samples) - 1, int(len(samples) * ratio)),
                   np.arange(len(samples)), samples).astype(np.float32)
clip = np.concatenate([np.zeros(SAMPLE_RATE, np.float32), speech, np.zeros(SAMPLE_RATE, np.float32)])
np.save("/tmp/cachetest/clip_%s.npy" % mode, clip)
with wave.open("/tmp/cachetest/clip_%s.wav" % mode, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(SAMPLE_RATE)
    w.writeframes((np.clip(clip, -1, 1) * 32767).astype(np.int16).tobytes())
print("CLIP %s: tts rate %d, %.2f s of speech, peak %.3f, rms %.4f"
      % (mode, g.sample_rate, len(samples) / g.sample_rate, float(np.abs(samples).max()),
         float(np.sqrt((samples ** 2).mean()))), flush=True)
PYEOF

cat > $OUT/stt_cmp.py <<'PYEOF'
import os, sys
os.chdir("/usr/local/npu_v2.5")
sys.path.insert(0, ".")
import numpy as np
import stt_ctc
from config import CTC_FRAMES
from nemo_features import features, HOP
clips = {}
for m in ("npu", "cpu"):
    p = "/tmp/cachetest/clip_%s.npy" % m
    if os.path.exists(p):
        clips[m] = np.load(p)
os.environ["VOICE_ID_CTC_CPU"] = "1"
cpu = stt_ctc.build("citrinet-512")
os.environ.pop("VOICE_ID_CTC_CPU")
npu = stt_ctc.build("citrinet-512")
print("STT backends: cpu.npu=%s npu.npu=%s" % (cpu.npu, npu.npu), flush=True)
for name, clip in clips.items():
    print("clip from %s TTS:" % name, flush=True)
    print("   CPU STT heard:", repr(cpu.transcribe(clip)), flush=True)
    print("   NPU STT heard:", repr(npu.transcribe(clip)), flush=True)
    feats = features(clip[:CTC_FRAMES * HOP - 1], CTC_FRAMES)[np.newaxis]
    a = cpu.session.run(None, {cpu.input_name: feats})[0][0]
    b = npu.session.run(None, {npu.input_name: feats})[0][0]
    ia, ib = a.argmax(-1), b.argmax(-1)
    print("   frames %d, argmax agree %.0f%%, blank: CPU %.0f%% NPU %.0f%%, max |logit diff| %.2f"
          % (len(ia), 100 * (ia == ib).mean(), 100 * (ia == cpu.blank).mean(),
             100 * (ib == cpu.blank).mean(), np.abs(a - b).max()), flush=True)
PYEOF

echo "=== 1. clip from the NPU voice ($(date +%T))"
timeout -s KILL 300 $PY $OUT/gen_clip.py npu 2>&1 | grep -E "CLIP|Error|Traceback"
echo "=== 2. clip from the CPU voice ($(date +%T))"
timeout -s KILL 300 $PY $OUT/gen_clip.py cpu 2>&1 | grep -E "CLIP|Error|Traceback"
echo "=== 3. STT on both clips, CPU vs NPU ($(date +%T))"
timeout -s KILL 600 $PY $OUT/stt_cmp.py 2>&1 | grep -E "STT|clip|heard|frames|took|Error|Traceback"
echo "=== cache after"
ls -l npu_cache
echo "=== DONE ($(date +%T))"
