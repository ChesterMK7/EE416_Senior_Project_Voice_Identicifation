"""
Graph clean-up that lets Citrinet run as ONE piece on the NPU.

The exported NeMo model carries sequence-length handling that the NPU's onnxruntime provider
cannot run: in each of its 23 squeeze-and-excitation blocks a padding mask built from the clip
length (`Where`), a sum over time (`ReduceSum`) divided by the number of valid frames, and at the
very end a `LogSoftmax`. Every unsupported op splits the graph, so the NPU got 47 separate pieces
with the CPU in between each.

Our model has a FIXED input of CTC_FRAMES frames and `length` is a constant (quantize_stt makes
it so), so in every block the mask is all-valid and the sum-over-valid-frames / count is simply
the mean over time. This rewrites exactly that, and drops LogSoftmax (decoding only takes the
argmax of each frame, which LogSoftmax does not change):

    Where(mask, 0, x) -> ReduceSum -> Div(count)    becomes    Unsqueeze -> GlobalAveragePool -> Squeeze
    LogSoftmax                                      is removed (the graph ends on the raw scores)

`simplify(model)` edits an onnx ModelProto in place and returns what it did.
"""

import numpy as np


def _const_scalar_zero(node):
    if node is None or node.op_type != "Constant":
        return False
    from onnx import numpy_helper

    for attr in node.attribute:
        if attr.name == "value":
            value = numpy_helper.to_array(attr.t)
            return value.ndim == 0 and float(value) == 0.0
    return False


def simplify(model):
    """Rewrite the masked mean-pooling and drop LogSoftmax. Returns {'pools': n, 'logsoftmax': bool, 'nodes': (before, after)}."""
    from onnx import TensorProto, helper, numpy_helper

    graph = model.graph
    before = len(graph.node)
    nodes = list(graph.node)
    producer = {o: n for n in nodes for o in n.output}
    consumers = {}
    for n in nodes:
        for i in n.input:
            consumers.setdefault(i, []).append(n)

    drop, add, pools = set(), [], 0
    rename = {}  # tensor name -> tensor name that replaces it everywhere
    for where in nodes:
        # Where(is_padding, 0.0, x): zero the padded frames
        if where.op_type != "Where" or len(where.input) != 3 or not _const_scalar_zero(producer.get(where.input[1])):
            continue
        users = consumers.get(where.output[0], [])
        sums = [u for u in users if u.op_type == "ReduceSum"]
        if len(sums) != 1:
            continue
        reduce_sum = sums[0]
        divs = [u for u in consumers.get(reduce_sum.output[0], []) if u.op_type == "Div" and u.input[0] == reduce_sum.output[0]]
        if len(divs) != 1:
            continue
        div, x = divs[0], where.input[2]
        stem = div.name or where.name
        axes = f"{stem}/_axes_w"
        graph.initializer.append(numpy_helper.from_array(np.array([3], dtype=np.int64), axes))
        up, pooled, out4 = f"{stem}/_x4", f"{stem}/_pool", f"{stem}/_pool_out"
        add += [
            helper.make_node("Unsqueeze", [x, axes], [up], name=f"{stem}/_unsq"),
            helper.make_node("GlobalAveragePool", [up], [pooled], name=f"{stem}/_gap"),
            helper.make_node("Squeeze", [pooled, axes], [out4], name=f"{stem}/_sq"),
        ]
        rename[div.output[0]] = out4  # whoever read the Div now reads the mean
        rename[where.output[0]] = x  # the other reader of the masked x (the SE scaling) takes x itself
        drop.update({where.name, reduce_sum.name, div.name})
        pools += 1

    logsoftmax = False
    for n in nodes:
        if n.op_type == "LogSoftmax" and any(o.name == n.output[0] for o in graph.output):
            rename[n.output[0]] = n.input[0]
            for o in graph.output:
                if o.name == n.output[0]:
                    o.name = n.input[0]
            drop.add(n.name)
            logsoftmax = True

    kept = [n for n in nodes if n.name not in drop]
    for n in kept + add:
        for k, name in enumerate(n.input):
            while name in rename and rename[name] != name:
                name = rename[name]
            n.input[k] = name
    # keep only nodes the outputs still depend on (the old mask machinery is now dead)
    all_nodes = kept + add
    by_output = {o: n for n in all_nodes for o in n.output}
    needed, stack = set(), [o.name for o in graph.output]
    while stack:
        name = stack.pop()
        n = by_output.get(name)
        if n is None or id(n) in needed:
            continue
        needed.add(id(n))
        stack.extend(n.input)
    final = [n for n in all_nodes if id(n) in needed]
    del graph.node[:]
    graph.node.extend(_toposort(final, {i.name for i in graph.input} | {i.name for i in graph.initializer}))
    used = {i for n in graph.node for i in n.input}
    for init in [i for i in graph.initializer if i.name not in used]:
        graph.initializer.remove(init)
    del graph.value_info[:]
    return {"pools": pools, "logsoftmax": logsoftmax, "nodes": (before, len(graph.node))}


def _toposort(nodes, available):
    """Order nodes so each comes after the nodes that make its inputs (onnx requires it)."""
    have, done, pending = set(available), [], list(nodes)
    while pending:
        progress, rest = False, []
        for n in pending:
            if all(i == "" or i in have for i in n.input):
                done.append(n)
                have.update(n.output)
                progress = True
            else:
                rest.append(n)
        if not progress:
            raise RuntimeError("could not order the simplified graph (unexpected model layout)")
        pending = rest
    return done
