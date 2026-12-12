# ONNX to PyTorch, checked against ONNX Runtime

This historical conversion project adapts [onnx2pytorch](https://github.com/ToriML/onnx2pytorch) and [ONNX Simplifier](https://github.com/daquexian/onnx-simplifier). The repository combines graph cleanup, conversion and CPU output checks into a [single driver](onnx2pytorch.py). Its [conversion log](convert_models.md) preserves commands and results for 12 model cases.

## Reproduce a typed lookup with two outputs

Run the [small CPU models](tests/test_conversion.py) from the repository root. The tests build the ONNX graphs locally, pass them through the same command-line converter as the ResNet example, then reload the saved models.

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==2.5.5 onnx==1.23.2 onnxruntime==1.32.0 onnxoptimizer==0.4.2 pytest
python -m pytest -qs tests/test_conversion.py
```

The example uses a float table of shape `[4, 2]` and int64 indices of shape `[batch, 2]`. The first dimension of the table is its vocabulary size. [ONNX Gather](https://onnx.ai/onnx/operators/onnx__Gather.html) replaces that axis with the entire index shape. One index can select a whole row, and `-1` selects the last row.

| Input indices | First output, Gather | Second output, ReLU |
| --- | --- | --- |
| `[[0, -1]]` | `[[[-4, -3], [2, 3]]]` | `[[[0, 0], [2, 3]]]` |
| Three pairs, including repeated indices | Shape `[3, 2, 2]` | Shape `[3, 2, 2]` |

The same saved lookup runs at batch sizes 1 and 3. Other operators may have their own shape constraints. The CLI checks the supplied sample, so repeat the check with representative inputs when changing shapes.

For a graph with those input names, save `np.savez("feeds.npz", ids=ids, table=table)` and supply the archive. Input order in the archive is irrelevant. The driver loads arrays by graph name, preserves the ONNX type and checks both the simplified graph and PyTorch against **every output of the original ONNX graph**. An incorrect output count, shape or dtype fails before saving. Integer and boolean outputs must match exactly. The example deliberately breaks the second output to exercise that check.

```sh
python onnx2pytorch.py --onnx_path lookup.onnx --input_npz feeds.npz \
  --simplify_path lookup-slim.onnx --pytorch_path lookup.pth
```

## Follow a ResNet-50 conversion

1. Supply a local copy of the ONNX Model Zoo model `resnet50-v2-7.onnx`. Its input is named `data` with shape `1 × 3 × 224 × 224`. Run the command below from the repository root with the model in an existing `models/` directory.
2. The driver removes dropout nodes, uses the [bundled simplifier](onnxsim/onnx_simplifier.py), and constructs a PyTorch module from the resulting graph with the [converter](onnx2pytorch/convert/model.py).
3. For a single floating input, `--input_shape` supplies concrete dimensions and generates a reproducible random sample. Both conversions are checked against the original ONNX outputs with `atol=1e-5` and `rtol=1e-3` before saving.

```sh
python onnx2pytorch.py \
  --onnx_path models/resnet50-v2-7.onnx \
  --simplify_path models/resnet50-v2-7-simplify.onnx \
  --pytorch_path models/resnet50-v2-7.pth \
  --input_shape data:1,3,224,224
```

| Case | Recorded result |
| --- | --- |
| [ResNet-50 v2](convert_models.md#1-resnet50-v2-7onnx) | The historical run reported an MSE of `4.643172069052071e-12`. |
| [VGG-19 Caffe2](convert_models.md#10-vgg19-caffe2-9onnx) | Conversion produced an MSE of `8.932564880980331e-19`. The process later ran out of memory during `torch.save`. |

## Environment and scope

The driver uses PyTorch, ONNX, ONNX Runtime, NumPy and ONNX Optimizer with the bundled converter and simplifier. The [original notes](https://github.com/BBuf/onnx2X/blob/edf1a6634d1057a72aae8a20348cbc8600750da7/README.md) list the historical dependencies and operator coverage. This repository is preserved as an implementation study. For a new deployment, consult the maintained runtime or exporter for the target framework.
