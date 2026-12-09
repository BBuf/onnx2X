# ONNX to PyTorch, checked against ONNX Runtime

This historical conversion project adapts [onnx2pytorch](https://github.com/ToriML/onnx2pytorch) and [ONNX Simplifier](https://github.com/daquexian/onnx-simplifier). The repository combines graph cleanup, conversion and CPU output checks into a [single driver](onnx2pytorch.py). Its [conversion log](convert_models.md) preserves commands and results for 12 model cases.

## Follow a ResNet-50 conversion

1. Supply a local copy of the ONNX Model Zoo model `resnet50-v2-7.onnx`. Its input is named `data` with shape `1 × 3 × 224 × 224`. Run the command below from the repository root with the model in an existing `models/` directory.
2. The driver removes dropout nodes, uses the [bundled simplifier](onnxsim/onnx_simplifier.py), and constructs a PyTorch module from the resulting graph with the [converter](onnx2pytorch/convert/model.py).
3. It runs the simplified ONNX graph and PyTorch module on the same random CPU input, prints the output MSE, checks `atol=1e-5` and `rtol=1e-3`, and saves the converted model.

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
