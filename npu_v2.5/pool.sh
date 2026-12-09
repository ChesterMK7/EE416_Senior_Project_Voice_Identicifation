#!/bin/sh
mkdir -p /tmp/pooltest /tmp/npu_scratch
cd /usr/local/npu_v2.5 || exit 1

cat > /tmp/pooltest/build_pool.py <<'PYEOF'
import numpy as np
from onnx import helper, TensorProto, numpy_helper
import onnx
C, T = 512, 512
SCALE = 6.0 / 255

def build(kind):
    nodes, inits = [], []
    def qdq(inp, tag, out=None):
        inits.append(numpy_helper.from_array(np.array(SCALE, np.float32), tag + "_s"))
        inits.append(numpy_helper.from_array(np.array(0, np.uint8), tag + "_z"))
        nodes.append(helper.make_node("QuantizeLinear", [inp, tag + "_s", tag + "_z"], [tag + "_q"], name=tag + "_Q"))
        o = out or (tag + "_dq")
        nodes.append(helper.make_node("DequantizeLinear", [tag + "_q", tag + "_s", tag + "_z"], [o], name=tag + "_DQ"))
        return o
    cur = qdq("x", "in")
    if kind == "gap":
        nodes.append(helper.make_node("GlobalAveragePool", [cur], ["p"], name="gap"))
        qdq("p", "o", out="y")
    else:
        ks = {"chain888": [8, 8, 8], "chain64_8": [64, 8]}[kind]
        for i, k in enumerate(ks):
            nodes.append(helper.make_node("AveragePool", [cur], ["p%d" % i],
                                          kernel_shape=[k, 1], strides=[k, 1], name="ap%d" % i))
            cur = qdq("p%d" % i, "o%d" % i, out="y" if i == len(ks) - 1 else None)
    graph = helper.make_graph(
        nodes, "t",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, T, 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, 1, 1])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model

for kind in ("gap", "chain888", "chain64_8"):
    onnx.save(build(kind), "/tmp/pooltest/%s.onnx" % kind)
    print("built", kind)
PYEOF

cat > /tmp/pooltest/run_pool.py <<'PYEOF'
import os
os.environ["VIV_VX_ENABLE_CACHE_GRAPH_BINARY"] = "1"
os.environ["VIV_VX_CACHE_BINARY_GRAPH_DIR"] = "/tmp/npu_scratch"
import time
import numpy as np
import onnxruntime as ort
SCALE = 6.0 / 255
rng = np.random.default_rng(0)
x = np.minimum(np.abs(rng.normal(0, 1, (1, 512, 512, 1))) * 0.8, 6.0).astype(np.float32)
fq = np.clip(np.round(x / SCALE), 0, 255) * SCALE
ref = fq.mean(axis=2, keepdims=True).astype(np.float32)
ort.set_default_logger_severity(3)
for kind in ("gap", "chain888", "chain64_8"):
    path = "/tmp/pooltest/%s.onnx" % kind
    print("== %s" % kind, flush=True)
    for label, providers in (("CPU", ["CPUExecutionProvider"]),
                             ("NPU", ["VSINPUExecutionProvider", "CPUExecutionProvider"])):
        t = time.time()
        s = ort.InferenceSession(path, providers=providers)
        y = s.run(None, {"x": x})[0]
        err = np.abs(y - ref) / SCALE
        print("   %s (%s, %.1f s): mean %.4f  err vs float in quant steps: max %.1f, mean %.2f  first %s"
              % (label, s.get_providers()[0], time.time() - t, y.mean(), err.max(), err.mean(),
                 np.round(y.ravel()[:4], 3)), flush=True)
    print("   float reference mean %.4f" % ref.mean(), flush=True)
PYEOF

echo "=== build ($(date +%T))"
/usr/local/npu_v2.5/venv-quant/bin/python /tmp/pooltest/build_pool.py
echo "=== run ($(date +%T))"
timeout -s KILL 600 /usr/local/npu_v2.5/venv/bin/python3 /tmp/pooltest/run_pool.py
echo "=== npu_cache untouched? ==="
ls -l npu_cache
echo "=== DONE ($(date +%T))"
