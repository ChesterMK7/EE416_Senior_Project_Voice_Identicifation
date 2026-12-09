#!/bin/sh
mkdir -p /tmp/cuttest /tmp/npu_scratch
cd /usr/local/npu_v2.5 || exit 1
MODEL=/usr/local/npu_v2.5/pretrained_models/ctc/citrinet-512/model_npu.onnx

cat > /tmp/cuttest/make_cuts.py <<'PYEOF'
import json, sys
from collections import Counter
import onnx
from onnx import utils
src = sys.argv[1]
m = onnx.load(src)
g = m.graph
nodes = list(g.node)
N = len(nodes)
prod = {o: n for n in nodes for o in n.output}
inits = {i.name for i in g.initializer}
def is_act_dq(n):
    if n.op_type != "DequantizeLinear":
        return False
    p = prod.get(n.input[0])
    return p is not None and p.op_type == "QuantizeLinear" and p.input[0] not in inits
cands = [(i, n) for i, n in enumerate(nodes) if is_act_dq(n)]
print("nodes: %d, activation DQ candidates: %d, input: %s" % (N, len(cands), g.input[0].name))
cuts, seen, prev = [], set(), -1
targets = [int(f * N) for f in (0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8)]
for t in targets:
    c = next(((i, n) for i, n in cands if i >= t and i not in seen), None)
    if c:
        seen.add(c[0])
        cuts.append((c[0], c[1].output[0]))
cuts.append((N - 1, g.output[0].name))
meta = {"input": g.input[0].name, "n": N, "cuts": []}
prev = -1
for k, (idx, tensor) in enumerate(cuts):
    path = "/tmp/cuttest/cut%02d.onnx" % k
    utils.extract_model(src, path, [g.input[0].name], [tensor])
    hist = Counter(n.op_type for n in nodes[prev + 1: idx + 1])
    meta["cuts"].append({"file": path, "tensor": tensor, "index": idx, "hist": dict(hist)})
    print("cut %02d at node %d of %d" % (k, idx, N), flush=True)
    prev = idx
json.dump(meta, open("/tmp/cuttest/meta.json", "w"))
PYEOF

cat > /tmp/cuttest/run_cuts.py <<'PYEOF'
import os, sys, json, time
os.environ["VIV_VX_ENABLE_CACHE_GRAPH_BINARY"] = "1"
os.environ["VIV_VX_CACHE_BINARY_GRAPH_DIR"] = "/tmp/npu_scratch"
os.chdir("/usr/local/npu_v2.5")
sys.path.insert(0, ".")
import numpy as np
import onnxruntime as ort
from config import CTC_FRAMES
from nemo_features import features, HOP
ort.set_default_logger_severity(3)
meta = json.load(open("/tmp/cuttest/meta.json"))
clip = np.load("/tmp/cachetest/clip_cpu.npy")
feats = features(clip[:CTC_FRAMES * HOP - 1], CTC_FRAMES)[np.newaxis].astype(np.float32)
prev_hist = None
for k, cut in enumerate(meta["cuts"]):
    print("== cut %02d (node %d of %d) compiling ... %s" % (k, cut["index"], meta["n"], time.strftime("%H:%M:%S")), flush=True)
    t = time.time()
    cpu = ort.InferenceSession(cut["file"], providers=["CPUExecutionProvider"])
    a = cpu.run(None, {meta["input"]: feats})[0].astype(np.float64).ravel()
    npu = ort.InferenceSession(cut["file"], providers=["VSINPUExecutionProvider", "CPUExecutionProvider"])
    b = npu.run(None, {meta["input"]: feats})[0].astype(np.float64).ravel()
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    rel = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-12))
    print("   %.0f s   cosine %.4f   relative error %.3f   (%s)" % (time.time() - t, cos, rel, npu.get_providers()[0]), flush=True)
    if cos < 0.95 or rel > 0.3:
        print("FIRST BAD CUT: %02d. Ops between the last good cut and this one:" % k)
        for op, n in sorted(cut["hist"].items(), key=lambda kv: -kv[1]):
            print("     %-22s %d" % (op, n))
        if prev_hist is not None:
            print("(last good cut was node %d)" % prev_hist)
        break
    prev_hist = cut["index"]
else:
    print("ALL CUTS MATCH the CPU: the divergence only shows in the full model or the decoder")
PYEOF

echo "=== 1. cut the model ($(date +%T))"
/usr/local/npu_v2.5/venv-quant/bin/python /tmp/cuttest/make_cuts.py $MODEL
echo "=== 2. run cuts, CPU vs NPU ($(date +%T))"
timeout -s KILL 7200 /usr/local/npu_v2.5/venv/bin/python3 /tmp/cuttest/run_cuts.py
echo "=== npu_cache untouched? ==="
ls -l npu_cache
echo "=== DONE ($(date +%T))"
