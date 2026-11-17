#!/usr/bin/env python3
"""D-05 read-only flatbuffer metadata probe for the pinned TFLite model.

Self-authored probe script under version control. Outputs stay in
artifacts/E-20261025-15/; the model binary and license text are not committed.
Pinned hashes and layer parameters are enforced; mismatches exit non-zero.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tflite.BuiltinOperator import BuiltinOperator
from tflite.FullyConnectedOptions import FullyConnectedOptions
from tflite.Model import Model
from tflite.TensorType import TensorType

from probe_common import (
    DEFAULT_ARTIFACT_DIR,
    EXPECTED_BIAS_SHA256,
    EXPECTED_INPUT_SCALE,
    EXPECTED_INPUT_ZERO_POINT,
    EXPECTED_MULTIPLIER,
    EXPECTED_OUTPUT_SCALE,
    EXPECTED_OUTPUT_ZERO_POINT,
    EXPECTED_SHIFT,
    EXPECTED_WEIGHT_SCALE,
    EXPECTED_WEIGHT_SHA256,
    EXPECTED_WEIGHT_ZERO_POINT,
    LICENSE_ID,
    SOURCE_COMMIT,
    SOURCE_PATH,
    SOURCE_REPO,
    ProbeFailure,
    check_environment,
    compare_required,
    load_json,
    quantize_multiplier,
    require_equal,
    require_f32,
    require_license,
    require_model,
    sha256_hex,
)

TYPE_NAMES = {
    TensorType.FLOAT32: "FLOAT32",
    TensorType.INT32: "INT32",
    TensorType.INT8: "INT8",
}

VERIFY_FIELDS = (
    ("model_sha256",),
    ("model_bytes",),
    ("license_sha256",),
    ("layer", "weight_sha256"),
    ("layer", "bias_sha256"),
    ("layer", "input_scale"),
    ("layer", "input_zero_point"),
    ("layer", "weight_scale"),
    ("layer", "weight_zero_point"),
    ("layer", "output_scale"),
    ("layer", "output_zero_point"),
    ("layer", "quantized_multiplier"),
    ("layer", "quantized_shift"),
    ("operators",),
    ("tensors",),
)


def build_result(model_path: Path, license_path: Path) -> dict:
    raw = require_model(model_path)
    license_bytes = require_license(license_path)
    model = Model.GetRootAsModel(raw, 0)
    subgraph = model.Subgraphs(0)
    codes = [
        model.OperatorCodes(i).BuiltinCode()
        for i in range(model.OperatorCodesLength())
    ]

    tensors = []
    for index in range(subgraph.TensorsLength()):
        tensor = subgraph.Tensors(index)
        quantization = tensor.Quantization()
        buffer = model.Buffers(tensor.Buffer())
        data = bytes(buffer.Data(i) for i in range(buffer.DataLength()))
        tensors.append(
            {
                "index": index,
                "name": tensor.Name().decode(),
                "shape": [tensor.Shape(i) for i in range(tensor.ShapeLength())],
                "type": TYPE_NAMES.get(tensor.Type(), str(tensor.Type())),
                "scale": [
                    quantization.Scale(i)
                    for i in range(quantization.ScaleLength())
                ],
                "zero_point": [
                    quantization.ZeroPoint(i)
                    for i in range(quantization.ZeroPointLength())
                ],
                "quantized_dimension": quantization.QuantizedDimension(),
                "buffer_bytes": len(data),
                "data_sha256": sha256_hex(data) if data else None,
            }
        )

    operators = []
    for index in range(subgraph.OperatorsLength()):
        operator = subgraph.Operators(index)
        builtin = codes[operator.OpcodeIndex()]
        fused = None
        if builtin == BuiltinOperator.FULLY_CONNECTED:
            options = FullyConnectedOptions()
            options.Init(
                operator.BuiltinOptions().Bytes, operator.BuiltinOptions().Pos
            )
            fused = options.FusedActivationFunction()
        operators.append(
            {
                "index": index,
                "builtin_code": builtin,
                "inputs": [
                    operator.Inputs(i) for i in range(operator.InputsLength())
                ],
                "outputs": [
                    operator.Outputs(i) for i in range(operator.OutputsLength())
                ],
                "fused_activation": fused,
            }
        )

    require_equal(len(tensors), 10, "tensor_count")
    require_equal(len(operators), 3, "operator_count")
    require_equal(
        [operator["builtin_code"] for operator in operators],
        [BuiltinOperator.FULLY_CONNECTED] * 3,
        "operator_builtin_codes",
    )
    require_equal(
        [operator["fused_activation"] for operator in operators],
        [1, 1, 0],
        "operator_fused_activations",
    )
    require_equal(model.Version(), 3, "schema_version")
    require_equal(model.Description().decode(), "MLIR Converted.", "description")

    weights = [
        tensor
        for tensor in tensors
        if tensor["name"].startswith("sequential/dense_1/MatMul")
        and tensor["shape"] == [16, 16]
    ]
    biases = [
        tensor
        for tensor in tensors
        if tensor["name"].startswith("sequential/dense_1/BiasAdd")
        and tensor["shape"] == [16]
    ]
    require_equal(len(weights), 1, "weight_tensor_count")
    require_equal(len(biases), 1, "bias_tensor_count")
    weight = weights[0]
    bias = biases[0]
    require_equal(weight["type"], "INT8", "weight_type")
    require_equal(bias["type"], "INT32", "bias_type")
    require_equal(weight["data_sha256"], EXPECTED_WEIGHT_SHA256, "weight_sha256")
    require_equal(bias["data_sha256"], EXPECTED_BIAS_SHA256, "bias_sha256")

    s_w = float(weight["scale"][0])
    z_w = int(weight["zero_point"][0])
    layer_outputs = [
        tensor
        for tensor in tensors
        if tensor["name"].startswith("sequential/dense_1/MatMul")
        and tensor["shape"] == [1, 16]
    ]
    require_equal(len(layer_outputs), 1, "layer_output_tensor_count")
    output = layer_outputs[0]
    s_y = float(output["scale"][0])
    z_y = int(output["zero_point"][0])

    activation_tensor = [
        tensor
        for tensor in tensors
        if tensor["name"].startswith("sequential/dense/MatMul")
        and tensor["shape"] == [1, 16]
    ]
    require_equal(len(activation_tensor), 1, "layer_input_tensor_count")
    s_act = float(activation_tensor[0]["scale"][0])
    z_act = int(activation_tensor[0]["zero_point"][0])

    require_f32(s_act, EXPECTED_INPUT_SCALE, "input_scale")
    require_equal(z_act, EXPECTED_INPUT_ZERO_POINT, "input_zero_point")
    require_f32(s_w, EXPECTED_WEIGHT_SCALE, "weight_scale")
    require_equal(z_w, EXPECTED_WEIGHT_ZERO_POINT, "weight_zero_point")
    require_f32(s_y, EXPECTED_OUTPUT_SCALE, "output_scale")
    require_equal(z_y, EXPECTED_OUTPUT_ZERO_POINT, "output_zero_point")
    multiplier, shift = quantize_multiplier(s_act * s_w / s_y)
    require_equal(multiplier, EXPECTED_MULTIPLIER, "quantized_multiplier")
    require_equal(shift, EXPECTED_SHIFT, "quantized_shift")

    return {
        "probe_script": "scripts/probe_metadata.py",
        "source_repo": SOURCE_REPO,
        "source_commit": SOURCE_COMMIT,
        "source_path": SOURCE_PATH,
        "license": LICENSE_ID,
        "license_sha256": sha256_hex(license_bytes),
        "model_sha256": sha256_hex(raw),
        "model_bytes": len(raw),
        "schema_version": model.Version(),
        "description": model.Description().decode(),
        "layer": {
            "weight_tensor": weight["name"],
            "bias_tensor": bias["name"],
            "weight_sha256": weight["data_sha256"],
            "bias_sha256": bias["data_sha256"],
            "input_scale": s_act,
            "input_zero_point": z_act,
            "weight_scale": s_w,
            "weight_zero_point": z_w,
            "output_scale": s_y,
            "output_zero_point": z_y,
            "quantized_multiplier": multiplier,
            "quantized_shift": shift,
            "fused_activation": "RELU",
        },
        "operators": operators,
        "tensors": tensors,
    }


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "hello_world_int8.tflite",
    )
    parser.add_argument(
        "--license", type=Path, default=DEFAULT_ARTIFACT_DIR / "LICENSE"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR / "model_metadata.json",
    )
    parser.add_argument(
        "--verify-result",
        type=Path,
        help="compare a stored JSON result against a fresh probe run",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        check_environment(("tflite", "flatbuffers"))
        result = build_result(args.model, args.license)
        if args.verify_result is not None:
            stored = load_json(args.verify_result)
            compare_required(stored, result, VERIFY_FIELDS)
            print(f"METADATA_VERIFY_OK path={args.verify_result}")
        else:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(
                json.dumps(result, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"METADATA_OK output={args.output} "
                f"model_sha256={result['model_sha256']} "
                f"tensors={len(result['tensors'])} "
                f"operators={len(result['operators'])}"
            )
        return 0
    except ProbeFailure as exc:
        print(f"METADATA_FAIL reason={exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
