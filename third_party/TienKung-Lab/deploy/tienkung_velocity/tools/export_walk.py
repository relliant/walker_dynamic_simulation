"""Build the CPU policy from the bundled, known Lite walk weights."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != 'b9e2fcba9092f5d8689f4f5519d811d84e4aac8086133062ff98752cd78f0c6c':
        raise ValueError('Stand transitions were tuned for the bundled walk.pt. Check the weights.')
    torch.set_num_threads(1)
    policy = torch.jit.load(str(args.source), map_location='cpu').eval()
    torch.onnx.export(policy, torch.zeros(750), str(args.output), opset_version=17,
                      input_names=['obs'], output_names=['action'], dynamo=False)
    session = ort.InferenceSession(str(args.output), providers=['CPUExecutionProvider'])
    with torch.no_grad():
        torch.manual_seed(42)
        for x in torch.randn(16, 750):
            actual = session.run(None, {'obs': x.numpy()})[0]
            np.testing.assert_allclose(actual, policy(x).numpy(), atol=2e-5, rtol=1e-5)


if __name__ == '__main__':
    main()
