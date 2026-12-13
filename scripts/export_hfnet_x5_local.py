#!/usr/bin/env python3
"""Produce the fixed-size, pre-quantization X5 graph with two raw local outputs."""
import argparse
from pathlib import Path
import tempfile

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
import onnxruntime as ort


def export(source, target):
    graph = onnx.load(source).graph
    nodes = {n.name: n for n in graph.node}
    first = nodes["pred/MobilenetV2/Conv/Conv2D"].input[0]
    heads = [nodes[f"pred/local_head/{branch}/Conv_1/BiasAdd"].output[0]
             for branch in ("detector", "descriptor")]
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "backbone.onnx")
        onnx.utils.extract_model(str(source), path, [first], heads)
        model = onnx.load(path)
    g = model.graph
    del g.value_info[:]
    del g.input[:]
    del g.output[:]
    g.input.append(helper.make_tensor_value_info("gray", TensorProto.FLOAT, [1, 1, 200, 320]))
    g.initializer.extend([numpy_helper.from_array(np.float32(128), "mean"),
                          numpy_helper.from_array(np.float32(1 / 128), "scale")])
    g.node.insert(0, helper.make_node("Sub", ["gray", "mean"], ["centered"], name="center"))
    g.node.insert(1, helper.make_node("Mul", ["centered", "scale"], [first], name="normalize"))
    for raw, name, dim in zip(heads, ("detector", "local"), (65, 256)):
        g.node.append(helper.make_node("Identity", [raw], [name], name=name))
        g.output.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, dim, 25, 40]))
    onnx.checker.check_model(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sessions = [ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
                for m in (model, onnx.load(source))]
    for seed in range(3):
        gray = np.random.default_rng(seed).uniform(0, 255, (1, 1, 200, 320)).astype("f")
        logits, local = sessions[0].run(None, {"gray": gray})
        scores, desc = sessions[1].run(["scores_dense_nms:0", "local_descriptor_map:0"],
                                       {"image:0": gray.transpose(0, 2, 3, 1)})
        local /= np.maximum(1e-6, np.linalg.norm(local, axis=1, keepdims=True))
        np.testing.assert_allclose(local.transpose(0, 2, 3, 1), desc, atol=2e-5)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        heat = probs[:, :64].reshape(8, 8, 25, 40).transpose(2, 0, 3, 1).reshape(200, 320)
        # NMS is implemented on the host. Compare only surviving scores.
        mask = scores.squeeze() > 0
        if not np.any(mask):
            raise ValueError("no detector peaks to compare")
        np.testing.assert_allclose(heat[mask], scores.squeeze()[mask], atol=2e-5)
    onnx.save(model, target)
    print("Verified raw X5 heads before quantization. Bytes:", target.stat().st_size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("target", type=Path)
    args = p.parse_args()
    if args.source.resolve() == args.target.resolve():
        p.error("choose a separate output file")
    export(args.source, args.target)
