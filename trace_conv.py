"""Trace one spatial axis through sequential convolution or pooling layers."""
import argparse
import json
import sys
from pathlib import Path


def integer(value, minimum):
    if type(value) is not int or value < minimum:
        raise ValueError(f"expected integer >= {minimum}, got {value!r}")
    return value


def trace(model):
    length = integer(model["length"], 1)
    field = jump = 1
    left = 0
    rows = []
    if not isinstance(model["layers"], list):
        raise ValueError("layers must be an array")
    for index, layer in enumerate(model["layers"], 1):
        if not isinstance(layer, dict) or layer.keys() - {"kernel", "stride", "dilation", "padding"}:
            raise ValueError(f"invalid layer {index}")
        kernel = integer(layer["kernel"], 1)
        stride = integer(layer.get("stride", 1), 1)
        dilation = integer(layer.get("dilation", 1), 1)
        padding = integer(layer.get("padding", 0), 0)
        extent = dilation * (kernel - 1)
        length = (length + 2 * padding - extent - 1) // stride + 1
        if length < 1:
            raise ValueError(f"layer {index} produces no output")
        left -= padding * jump
        field += extent * jump
        jump *= stride
        rows.append(dict(layer=index, length=length, field=field, jump=jump, left=left))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(trace(json.loads(args.model.read_text(encoding="utf8"))), indent=2))
    except (OSError, ValueError, TypeError, KeyError) as error:
        sys.exit(f"Invalid model: {error}")
