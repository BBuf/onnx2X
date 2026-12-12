"""Exercise the real CLI on typed dynamic inputs and two outputs."""
import runpy
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
import pytest
import torch

from onnx2pytorch.operations.gather import Gather

DRIVER = Path(__file__).resolve().parents[1] / "onnx2pytorch.py"
driver = runpy.run_path(str(DRIVER))


def gather_model():
    table = helper.make_tensor_value_info("table", TensorProto.FLOAT, [4, 2])
    ids = helper.make_tensor_value_info("ids", TensorProto.INT64, ["batch", 2])
    values = helper.make_tensor_value_info("values", TensorProto.FLOAT, ["batch", 2, 2])
    positive = helper.make_tensor_value_info("positive", TensorProto.FLOAT, ["batch", 2, 2])
    graph = helper.make_graph(
        [helper.make_node("Gather", ["table", "ids"], ["values"], axis=0),
         helper.make_node("Relu", ["values"], ["positive"])],
        "lookup", [table, ids], [values, positive]
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])


def test_dynamic_lookup(tmp_path):
    original = tmp_path / "lookup.onnx"
    onnx.save(gather_model(), original)
    table = np.arange(-4, 4, dtype=np.float32).reshape(4, 2)
    ids = np.array([[0, -1], [1, 2], [2, 2]], dtype=np.int64)
    archive = tmp_path / "feeds.npz"
    np.savez(archive, ids=ids, table=table)  # Opposite of graph input order.
    slim = tmp_path / "slim.onnx"
    converted = tmp_path / "converted.pth"
    subprocess.run([sys.executable, str(DRIVER), "--onnx_path", str(original),
                    "--input_npz", str(archive), "--simplify_path", str(slim),
                    "--pytorch_path", str(converted)], check=True)
    session = ort.InferenceSession(str(slim), providers=["CPUExecutionProvider"])
    # Only load the artifact this test just generated.
    model = torch.load(converted, weights_only=False)
    for batch in (1, 3):
        expected = table[ids[:batch]]
        results = session.run(None, {"table": table, "ids": ids[:batch]})
        outputs = model(torch.from_numpy(table), torch.from_numpy(ids[:batch]))
        for result in (results, outputs):
            assert len(result) == 2
            np.testing.assert_array_equal(result[0], expected)
            np.testing.assert_array_equal(result[1], np.maximum(expected, 0))


def test_output_gate():
    v = np.array([1, 2], dtype=np.int64)
    compare = driver["compare_outputs"]
    with pytest.raises(ValueError, match="outputs"):
        compare(["one", "two"], [v, v], [v])
    with pytest.raises(AssertionError, match="two"):
        compare(["one", "two"], [v, v], [v, v + 1])
    with pytest.raises(ValueError, match="one"):
        compare(["one"], [v], [v[None, :]])
    with pytest.raises(ValueError, match="one"):
        compare(["one"], [v], [v.astype(np.float32)])


def test_gather_negative_axis():
    x = torch.arange(6).reshape(2, 3)
    torch.testing.assert_close(Gather(-1)(x, torch.tensor(-1, dtype=torch.int32)), x[:, 2])
    with pytest.raises(IndexError):
        Gather(-1)(x, torch.tensor(-4))


def test_single_input_shape(tmp_path):
    x = helper.make_tensor_value_info("input:0", TensorProto.FLOAT, ["batch", 4])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 4])
    graph = helper.make_graph([helper.make_node("Relu", ["input:0"], ["output"])],
                              "single", [x], [y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, tmp_path / "single.onnx")
    subprocess.run([sys.executable, str(DRIVER), "--onnx_path", "single.onnx",
                    "--input_shape", "input:0:2,4", "--simplify_path", "slim.onnx",
                    "--pytorch_path", "converted.pth"], cwd=tmp_path, check=True)
    session = ort.InferenceSession(str(tmp_path / "slim.onnx"), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == [2, 4]
    assert driver["load_inputs"](model, "2,4", None)["input:0"].shape == (2, 4)


def test_missing_input(tmp_path):
    path = tmp_path / "incomplete.npz"
    np.savez(path, ids=np.zeros((2, 2), dtype=np.int64))
    with pytest.raises(ValueError, match="table"):
        driver["load_inputs"](gather_model(), None, path)
