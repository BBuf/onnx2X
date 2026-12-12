"""Convert and check named ONNX feeds and all declared outputs on CPU."""
import argparse

import numpy as np
import onnx
import onnxruntime as ort
import torch

from onnx2pytorch import convert
from onnx2pytorch.utils import get_inputs_names
from onnxsim import simplify
from tool import Tool


def load_inputs(model, shape_arg, npz_path):
    names = get_inputs_names(model)
    if npz_path:
        with np.load(npz_path, allow_pickle=False) as archive:
            if set(archive.files) != set(names):
                raise ValueError(f"Expected input names {names}, got {archive.files}")
            return {name: archive[name] for name in names}

    if len(names) != 1:
        raise ValueError("Use --input_npz for models with multiple inputs")
    name, _, dims = shape_arg.rpartition(":")
    if name and name != names[0]:
        raise ValueError(f"Unknown input {name!r}, expected {names[0]!r}")
    info = next(x for x in model.graph.input if x.name == names[0])
    dtype = onnx.helper.tensor_dtype_to_np_dtype(info.type.tensor_type.elem_type)
    if not np.issubdtype(dtype, np.floating):
        raise ValueError("Use --input_npz to supply actual index, integer or boolean values")
    shape = tuple(map(int, dims.split(",")))
    return {names[0]: np.random.default_rng(0).standard_normal(shape).astype(dtype)}


def run_onnx(model, inputs):
    session = ort.InferenceSession(
        model.SerializeToString(), providers=["CPUExecutionProvider"]
    )
    feeds = {x.name: inputs[x.name] for x in session.get_inputs()}
    return session.run(None, feeds)


def compare_outputs(names, expected, actual):
    if len(names) != len(actual) or len(expected) != len(names):
        raise ValueError(f"Expected {len(names)} outputs, got {len(actual)}")
    for name, ref, got in zip(names, expected, actual):
        if ref.shape != got.shape or ref.dtype != got.dtype:
            raise ValueError(
                f"{name}: expected {ref.shape} {ref.dtype}, got {got.shape} {got.dtype}"
            )
        if np.issubdtype(ref.dtype, np.inexact):
            np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-3, err_msg=name)
            delta = np.subtract(got, ref, dtype=np.result_type(got.dtype, np.float64))
            mse = np.mean(np.abs(delta) ** 2) if got.size else 0.0
            print(name, got.shape, got.dtype, "mse", mse)
        else:
            np.testing.assert_array_equal(got, ref, err_msg=name)
            print(name, got.shape, got.dtype, "exact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx_path", required=True)
    parser.add_argument("--simplify_path", required=True)
    parser.add_argument("--pytorch_path", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input_shape", help="Single floating input, e.g. data:1,3,224,224")
    group.add_argument("--input_npz", help="Named NumPy arrays for every required input")
    args = parser.parse_args()

    tool = Tool(args.onnx_path)
    inputs = load_inputs(tool.model, args.input_shape, args.input_npz)
    names = [x.name for x in tool.model.graph.output]
    reference = run_onnx(tool.model, inputs)
    for node in list(tool.model.graph.node):
        if node.op_type == "Dropout":
            tool.remove_node(node)

    simplified, ok = simplify(
        tool.model, input_data=inputs, dynamic_input_shape=bool(args.input_npz)
    )
    if not ok or [x.name for x in simplified.graph.output] != names:
        raise ValueError("Simplification failed or changed the output names")
    print("Simplified ONNX vs original ONNX")
    compare_outputs(names, reference, run_onnx(simplified, inputs))

    converted = convert.ConvertModel(simplified, debug=False).eval().cpu()
    tensors = [torch.from_numpy(inputs[name]) for name in converted.input_names]
    with torch.no_grad():
        outputs = converted(*tensors)
    if not isinstance(outputs, (tuple, list)):
        outputs = [outputs]
    print("PyTorch vs original ONNX")
    compare_outputs(names, reference, [x.cpu().numpy() for x in outputs])
    onnx.save(simplified, args.simplify_path)
    torch.save(converted, args.pytorch_path)


if __name__ == "__main__":
    main()
