"""Run the restoration model without the detours of its published file.

The file writes every Fourier transform out as hundreds of steps, 17,000 in
all, which take longer to open than a page takes to translate. Here the same
weights run with each transform as two matrix products: on the CPU through ONNX
Runtime, and on an NVIDIA card through Paddle, which the page reader has loaded
already. Nothing is added to the installation or written to the disk.
"""
from __future__ import annotations

import struct
import threading
from collections.abc import Iterator
from dataclasses import dataclass, field

import numpy as np


TILE_SIZE = 512
# The transforms work on an eighth of the picture, in this many channels.
SIDE, CHANNELS = TILE_SIZE // 8, 192
HALF = SIDE // 2 + 1
# Names inside the file.
FOURIER = "/fu/"
SPECTRAL_CONVOLUTION = "conv_layer/Conv_output_0"
MASKED_PICTURE = "/Concat_output_0"
BLENDED = "/Add_output_0"

_TYPES = {1: "<f4", 6: "<i4", 7: "<i8", 9: "?"}
_COPIED = {"Conv", "ConvTranspose", "BatchNormalization", "Relu", "Add", "Sub", "Mul", "Sigmoid", "Clip"}
_ATTRIBUTES = {"pads", "strides", "kernel_shape", "axis", "epsilon", "output_padding"}


# --- Reading and writing the few parts of the ONNX format that are needed ---

def _number(data: memoryview, at: int) -> tuple[int, int]:
    value = shift = 0
    while True:
        byte = data[at]
        at += 1
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            return value, at


def _fields(data: memoryview) -> Iterator[tuple[int, int, object]]:
    at = 0
    while at < len(data):
        key, at = _number(data, at)
        kind = key & 7
        if kind == 0:
            value, at = _number(data, at)
        elif kind in (1, 5):
            size = 8 if kind == 1 else 4
            value, at = data[at:at + size], at + size
        elif kind == 2:
            size, at = _number(data, at)
            value, at = data[at:at + size], at + size
        else:
            raise ValueError("unknown field")
        yield key >> 3, kind, value


def _signed(value: int) -> int:
    return value - (1 << 64) if value >> 63 else value


def _integers(kind: int, value) -> list[int]:
    if kind == 0:
        return [_signed(value)]
    found, at = [], 0
    while at < len(value):
        number, at = _number(value, at)
        found.append(_signed(number))
    return found


def _text(value) -> str:
    return bytes(value).decode("utf-8")


def _tensor(data: memoryview) -> tuple[str, np.ndarray]:
    shape, kind, name, raw, floats, integers = [], 1, "", None, [], []
    for number, wire, value in _fields(data):
        if number == 1:
            shape += _integers(wire, value)
        elif number == 2:
            kind = value
        elif number == 4:
            floats.append(np.frombuffer(value, "<f4"))
        elif number in (5, 7):
            integers += _integers(wire, value)
        elif number == 8:
            name = _text(value)
        elif number == 9:
            raw = value
    if raw is not None:
        values = np.frombuffer(raw, _TYPES[kind])
    else:
        values = np.concatenate(floats) if floats else np.array(integers, _TYPES[kind])
    return name, values.reshape(shape)


def _attribute(data: memoryview) -> tuple[str, object]:
    name, single, several = "", None, []
    for number, wire, value in _fields(data):
        if number == 1:
            name = _text(value)
        elif number == 2:
            single = struct.unpack("<f", value)[0]
        elif number == 3:
            single = _signed(value)
        elif number == 4:
            single = bytes(value)
        elif number == 5:
            single = _tensor(value)[1]
        elif number == 8:
            several += _integers(wire, value)
    return name, several or single


@dataclass
class _Node:
    kind: str = ""
    inputs: list[str] = field(default_factory=list)
    outputs: list[str] = field(default_factory=list)
    attributes: dict[str, object] = field(default_factory=dict)


def _read(data: bytes) -> tuple[list[_Node], dict[str, np.ndarray]]:
    graph = next(value for number, _, value in _fields(memoryview(data)) if number == 7)
    nodes, values = [], {}
    for number, _, value in _fields(graph):
        if number == 5:
            name, tensor = _tensor(value)
            values[name] = tensor
        elif number == 1:
            node = _Node()
            for part, _, content in _fields(value):
                if part == 1:
                    node.inputs.append(_text(content))
                elif part == 2:
                    node.outputs.append(_text(content))
                elif part == 4:
                    node.kind = _text(content)
                elif part == 5:
                    name, content = _attribute(content)
                    node.attributes[name] = content
            if node.kind == "Constant":
                values[node.outputs[0]] = np.asarray(node.attributes["value"])
            else:
                nodes.append(node)
    return nodes, values


def _varint(value: int) -> bytes:
    value &= (1 << 64) - 1
    written = bytearray()
    while value > 127:
        written.append(value & 127 | 128)
        value >>= 7
    written.append(value)
    return bytes(written)


def _part(number: int, content: bytes | str) -> bytes:
    content = content.encode() if isinstance(content, str) else content
    return _varint(number << 3 | 2) + _varint(len(content)) + content


def _value(number: int, value: int) -> bytes:
    return _varint(number << 3) + _varint(value)


def _written_tensor(name: str, values: np.ndarray) -> bytes:
    values = np.ascontiguousarray(values)
    kind = 1 if values.dtype.kind == "f" else 7
    return (b"".join(_value(1, size) for size in values.shape) + _value(2, kind) + _part(8, name)
            + _part(9, values.astype(_TYPES[kind]).tobytes()))


def _written_attribute(name: str, value) -> bytes:
    start = _part(1, name)
    if isinstance(value, int):
        return start + _value(3, value) + _value(20, 2)
    if isinstance(value, float):
        return start + _varint(2 << 3 | 5) + struct.pack("<f", value) + _value(20, 1)
    if isinstance(value, str):
        return start + _part(4, value) + _value(20, 3)
    return start + b"".join(_value(8, int(item)) for item in value) + _value(20, 7)


def _written_node(kind: str, inputs: list[str], output: str, **attributes) -> bytes:
    return (b"".join(_part(1, name) for name in inputs) + _part(2, output) + _part(4, kind)
            + b"".join(_part(5, _written_attribute(name, value)) for name, value in attributes.items()))


def _declared(name: str, channels: int) -> bytes:
    shape = b"".join(_part(1, _value(1, size)) for size in (1, channels, TILE_SIZE, TILE_SIZE))
    return _part(1, name) + _part(2, _part(1, _value(1, 1) + _part(2, shape)))


# --- The model ---

def _transforms() -> list[np.ndarray]:
    """Matrices of the real Fourier transform of a square and its inverse.

    Real and imaginary parts stand side by side (rows) or above each other
    (columns), so that each complex step is one ordinary product.
    """
    turns = np.arange(SIDE)[:, None] * np.arange(SIDE)[None] * 2 * np.pi / SIDE
    cosine, sine, scale = np.cos(turns), np.sin(turns), 1 / np.sqrt(SIDE)
    # The half that is left out mirrors the rest, apart from its first and last column.
    twice = np.full(HALF, 2.0)
    twice[[0, -1]] = 1
    return [np.float32(matrix * scale) for matrix in (
        np.hstack([cosine[:, :HALF], -sine[:, :HALF]]),
        np.block([[cosine, sine], [-sine, cosine]]),
        np.block([[cosine, -sine], [sine, cosine]]),
        np.vstack([cosine[:HALF] * twice[:, None], -sine[:HALF] * twice[:, None]]),
    )]


def _margin(node: _Node, inputs_of: dict[str, _Node], weights: dict[str, np.ndarray]) -> int:
    """How far a picture is mirrored outwards: as the next convolution needs, unless that was done before it."""
    if node.outputs[0].endswith("/ffc/convl2l/Pad_output_0") and inputs_of[node.inputs[0]].kind == "Pad":
        return 0
    following = next(other for other in inputs_of.values() if other.inputs and other.inputs[0] == node.outputs[0])
    if following.kind == "Pad":
        following = next(other for other in inputs_of.values() if other.inputs and other.inputs[0] == following.outputs[0])
    return weights[following.inputs[1]].shape[2] // 2


@dataclass(frozen=True)
class _Step:
    kind: str
    inputs: list[str]
    output: str
    weights: list[str]
    attributes: dict[str, object]


class RestorationModel:
    """The steps of the model with every transform as a single step."""

    def __init__(self, data: bytes) -> None:
        nodes, self.weights = _read(data)
        made_by = {node.outputs[0]: node for node in nodes}
        self.steps: list[_Step] = []
        for node in nodes:
            output = node.outputs[0]
            if FOURIER in output:
                if output.endswith(FOURIER + SPECTRAL_CONVOLUTION):
                    unit = output[:-len(SPECTRAL_CONVOLUTION)]
                    before = unit[:-len(FOURIER)] + "/conv1/conv1.2/Relu_output_0"
                    self.steps.append(_Step("Fourier", [before], unit + "Transpose_10_output_0", node.inputs[1:], {}))
            elif node.kind == "Pad":
                self.steps.append(_Step("Pad", node.inputs[:1], output, [], {"margin": _margin(node, made_by, self.weights)}))
            elif node.kind in _COPIED or node.kind == "Concat" and node.attributes["axis"] == 1:
                known = [name for name in node.inputs if name in self.weights]
                self.steps.append(_Step(node.kind, [name for name in node.inputs if name not in self.weights], output, known, {
                    name: value for name, value in node.attributes.items() if name in _ATTRIBUTES}))
        self._order = {node.outputs[0]: node.inputs for node in nodes}

    def for_onnx_runtime(self) -> bytes:
        """The model as a file in memory."""
        tensors = dict(zip(("rows", "columns", "columns_back", "rows_back"), _transforms()))
        shapes = {
            "planes": (CHANNELS, SIDE, SIDE), "split": (CHANNELS, SIDE, 2, HALF), "above": (CHANNELS, 2 * SIDE, HALF),
            "parts": (1, 2 * CHANNELS, SIDE, HALF), "apart": (CHANNELS, 2, SIDE, HALF),
            "beside": (CHANNELS, SIDE, 2 * HALF), "picture": (1, CHANNELS, SIDE, SIDE),
        }
        tensors |= {name: np.array(shape, dtype=np.int64) for name, shape in shapes.items()}
        nodes: list[bytes] = []
        for step in self.steps:
            tensors |= {name: self.weights[name] for name in step.weights}
            if step.kind == "Fourier":
                current = step.inputs[0]
                chain = [
                    ("Reshape", ["", "planes"], {}), ("MatMul", ["", "rows"], {}), ("Reshape", ["", "split"], {}),
                    ("Transpose", [""], {"perm": [0, 2, 1, 3]}), ("Reshape", ["", "above"], {}), ("MatMul", ["columns", ""], {}),
                    ("Reshape", ["", "parts"], {}), ("Conv", ["", *step.weights], {"kernel_shape": [1, 1]}), ("Relu", [""], {}),
                    ("Reshape", ["", "above"], {}), ("MatMul", ["columns_back", ""], {}), ("Reshape", ["", "apart"], {}),
                    ("Transpose", [""], {"perm": [0, 2, 1, 3]}), ("Reshape", ["", "beside"], {}), ("MatMul", ["", "rows_back"], {}),
                    ("Reshape", ["", "picture"], {}),
                ]
                for position, (kind, inputs, attributes) in enumerate(chain):
                    output = step.output if position + 1 == len(chain) else f"{step.output}/{position}"
                    nodes.append(_written_node(kind, [name or current for name in inputs], output, **attributes))
                    current = output
            elif step.kind == "Pad":
                margin = step.attributes["margin"]
                tensors[f"margin{margin}"] = np.array([0, 0, margin, margin] * 2, dtype=np.int64)
                nodes.append(_written_node("Pad", [step.inputs[0], f"margin{margin}"], step.output, mode="reflect"))
            else:
                nodes.append(_written_node(step.kind, self._order[step.output], step.output, **step.attributes))
        graph = (b"".join(_part(1, node) for node in nodes) + _part(2, "restoration")
                 + b"".join(_part(5, _written_tensor(name, values)) for name, values in tensors.items())
                 + _part(11, _declared("image", 3)) + _part(11, _declared("mask", 1)) + _part(12, _declared("output", 3)))
        return _value(1, 8) + _part(7, graph) + _part(8, _value(2, 17))


# With half precision the weights take 100 MB and a prediction 150 more. What it
# draws differs in places from the CPU, but is as close to the real picture.
GPU_MIB = 300
# Half precision ends at 65,504, which the convolutions pass on real pages. They
# work on this much smaller numbers, and the normalization after them undoes it.
SMALLER = 256


def _before_normalization(steps: list[_Step]) -> set[str]:
    """The convolutions whose results, added up or not, go into a normalization and nowhere else."""
    made_by = {step.output: step for step in steps}
    found: set[str] = set()
    for step in steps:
        waiting = list(step.inputs) if step.kind == "BatchNormalization" else []
        while waiting:
            source = made_by[waiting.pop()]
            if source.kind == "Add":
                waiting += source.inputs
            elif source.kind in {"Conv", "ConvTranspose"}:
                found.add(source.output)
            else:
                raise ValueError("a normalization after an unknown step")
    return found


def return_graphics_memory() -> None:
    import paddle

    paddle.device.cuda.empty_cache()


class GraphicsCardSession:
    """Predicts on the graphics card. Used like a session of ONNX Runtime."""

    def __init__(self, model: RestorationModel) -> None:
        import paddle

        self._paddle = paddle
        self._lock = threading.Lock()
        paddle.set_device("gpu:0")
        half = paddle.float16

        def loaded(values: np.ndarray, kind=half):
            return paddle.to_tensor(np.ascontiguousarray(values), dtype=kind)

        self._transforms = [loaded(matrix) for matrix in _transforms()]
        self._steps = []
        # The picture is masked before and put together after the network, in full precision.
        own = [step for step in model.steps if step.output != MASKED_PICTURE
               and (step.kind in {"Fourier", "Pad", "Conv", "ConvTranspose", "BatchNormalization", "Relu", "Sigmoid", "Concat"}
                    or step.kind == "Add" and step.output != BLENDED)]
        normalized = _before_normalization(own)
        for step in own:
            weights = [model.weights[name] for name in step.weights]
            if step.kind == "BatchNormalization":
                scale, offset, mean, variance = weights
                weights = [scale, offset, mean / SMALLER, variance / SMALLER ** 2]
            elif step.output in normalized:
                weights = [values / SMALLER for values in weights]
            kind = paddle.float32 if step.kind == "BatchNormalization" else half
            self._steps.append((step, [loaded(values, kind) for values in weights]))
        self._last_use = {name: position for position, step in enumerate(own) for name in step.inputs}

    def run(self, names: list[str], inputs: dict[str, np.ndarray]) -> list[np.ndarray]:
        paddle = self._paddle
        with self._lock:
            try:
                with paddle.no_grad():
                    return [self._predict(inputs["image"], inputs["mask"])]
            finally:
                # The scratch memory is worth more to the translation model.
                return_graphics_memory()

    def _predict(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        paddle, half = self._paddle, self._paddle.float16
        picture = np.concatenate([image * (1 - mask), mask], axis=1)
        values = {MASKED_PICTURE: paddle.to_tensor(picture, dtype=half, place=paddle.CUDAPlace(0))}
        result = None
        for position, (step, weights) in enumerate(self._steps):
            result = values[step.output] = self._apply(step, [values[name] for name in step.inputs], weights)
            for name in step.inputs:
                if self._last_use[name] == position:
                    values.pop(name, None)
        drawn = result.astype(paddle.float32).numpy()
        return np.clip((drawn * mask + image * (1 - mask)) * 255, 0, 255)

    def _apply(self, step: _Step, inputs: list, weights: list):
        functional, first = self._paddle.nn.functional, inputs[0]
        match step.kind:
            case "Fourier":
                return self._fourier(first, weights)
            case "Pad":
                margin = step.attributes["margin"]
                return functional.pad(first, [margin] * 4, mode="reflect") if margin else first
            case "Conv":
                return functional.conv2d(first, *weights, stride=step.attributes["strides"])
            case "ConvTranspose":
                return functional.conv2d_transpose(first, *weights, stride=2, padding=1, output_padding=1)
            case "BatchNormalization":
                scale, offset, mean, variance = weights
                return functional.batch_norm(first, mean, variance, scale, offset, training=False, epsilon=step.attributes["epsilon"] / SMALLER ** 2)
            case "Relu":
                return functional.relu(first)
            case "Sigmoid":
                return functional.sigmoid(first)
            case "Add":
                return first + inputs[1]
            case _:
                return self._paddle.concat(inputs, axis=1)

    def _fourier(self, planes, weights: list):
        matmul, functional = self._paddle.matmul, self._paddle.nn.functional
        rows, columns, columns_back, rows_back = self._transforms
        parts = matmul(planes.reshape([CHANNELS, SIDE, SIDE]), rows).reshape([CHANNELS, SIDE, 2, HALF]).transpose([0, 2, 1, 3])
        parts = matmul(columns, parts.reshape([CHANNELS, 2 * SIDE, HALF])).reshape([1, 2 * CHANNELS, SIDE, HALF])
        parts = functional.relu(functional.conv2d(parts, *weights)).reshape([CHANNELS, 2 * SIDE, HALF])
        parts = matmul(columns_back, parts).reshape([CHANNELS, 2, SIDE, HALF]).transpose([0, 2, 1, 3])
        return matmul(parts.reshape([CHANNELS, SIDE, 2 * HALF]), rows_back).reshape([1, CHANNELS, SIDE, SIDE])
