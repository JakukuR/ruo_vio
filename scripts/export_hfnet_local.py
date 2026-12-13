#!/usr/bin/env python3
"""Strip NetVLAD from the published HFNet-SLAM ONNX and check local outputs."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.model.resolve() == args.out.resolve():
        parser.error("choose a new output file")
    names = ["scores_dense_nms:0", "local_descriptor_map:0"]
    onnx.utils.extract_model(str(args.model), str(args.out), ["image:0"], names)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    frames = [np.random.default_rng(i).uniform(0, 255, (1, 200, 320, 1)).astype('f')
              for i in range(3)]

    def infer(path):
        session = ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])
        return [session.run(names, {'image:0': frame}) for frame in frames]

    original, local = infer(args.model), infer(args.out)
    for a, b in zip(original, local):
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6, equal_nan=False)
    print("bytes", args.model.stat().st_size, "->", args.out.stat().st_size)
    print("max abs diff", max(np.max(abs(x-y)) for a,b in zip(original,local)
                              for x,y in zip(a,b)))


if __name__ == '__main__':
    main()
