"""Content-addressed snapshots of supported PyTorch affine computations."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from importlib.resources import files

import numpy as np
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import nn

Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]
MAX_MODES = 64
LIMIT = 1e-10


def _matrix(array: np.ndarray) -> Matrix:
    return tuple(tuple(row) for row in array.tolist())


def identity(record: object) -> str:
    """Hash the v1 canonical Python JSON encoding of a record."""
    raw = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class LinearComputation:
    """Owned weight and bias snapshots with y = Wx + b semantics."""

    weight: Matrix
    bias: Vector
    source_dtype: str
    operation: str

    def __post_init__(self) -> None:
        rows, columns = self.output_size, self.input_size
        if not (1 <= rows <= MAX_MODES and 1 <= columns <= MAX_MODES):
            raise ValueError("Optical examples support 1–64 input and output modes")
        if any(len(row) != columns for row in self.weight) or len(self.bias) != rows:
            raise ValueError("Invalid affine shape")
        if not np.isfinite(self.weight).all() or not np.isfinite(self.bias).all():
            raise ValueError("Weight and bias must be finite")
        if not isinstance(self.operation, str) or not self.operation or self.source_dtype not in ("torch.float32", "torch.float64"):
            raise ValueError("Expected a named float32 or float64 operation")

    @property
    def input_size(self) -> int:
        return len(self.weight[0]) if self.weight else 0

    @property
    def output_size(self) -> int:
        return len(self.weight)

    def source(self) -> dict:
        return {
            "schema": "visuaml.computation.affine.v1",
            "operation": self.operation,
            "source_dtype": self.source_dtype,
            "input_size": self.input_size,
            "output_size": self.output_size,
            "weight": self.weight,
            "bias": self.bias,
        }

    @property
    def computation_id(self) -> str:
        return identity(self.source())

    def semantic_graph(self) -> dict:
        """Return the typed one-operation graph adapter for this frozen source."""
        source_id = self.computation_id
        return {
            "schema": "visuaml.semantic-affine-graph.v1",
            "computation_id": source_id,
            "values": [
                {"name": "x", "shape": [self.input_size], "dtype": self.source_dtype},
                {"name": "weight", "shape": [self.output_size, self.input_size], "dtype": self.source_dtype},
                {"name": "bias", "shape": [self.output_size], "dtype": self.source_dtype},
                {"name": "y", "shape": [self.output_size], "dtype": self.source_dtype},
            ],
            "operations": [{
                "id": identity([source_id, self.operation]),
                "name": self.operation,
                "kind": "affine",
                "inputs": ["x", "weight", "bias"],
                "output": "y",
            }],
        }

    def compile_optical(self) -> OpticalPlan:
        left, singular, right = _factor(self.weight)
        return OpticalPlan(self, left, singular, right)

    def reference(self, inputs: Vector) -> Vector:
        import torch

        x = _input(inputs, self.input_size)
        weight = torch.tensor(self.weight, dtype=torch.float64)
        bias = torch.tensor(self.bias, dtype=torch.float64)
        with torch.no_grad():
            values = torch.nn.functional.linear(torch.from_numpy(x), weight, bias)
        return tuple(values.tolist())


def import_linear(layer: nn.Linear, operation: str = "linear") -> LinearComputation:
    """Import a plain linear layer with CPU snapshots of its actual parameters."""
    import torch
    from torch import nn

    if type(layer) is not nn.Linear or layer.weight.dtype not in (torch.float32, torch.float64):
        raise TypeError("Expected a plain torch.nn.Linear with float32 or float64 parameters")
    with torch.no_grad():
        weight = layer.weight.detach().to(device="cpu", dtype=torch.float64).numpy()
        bias = (torch.zeros(weight.shape[0], dtype=torch.float64) if layer.bias is None
                else layer.bias.detach().to(device="cpu", dtype=torch.float64))
        return LinearComputation(_matrix(weight), tuple(bias.tolist()), str(layer.weight.dtype), operation)


def _factor(weight: Matrix) -> tuple[Matrix, Vector, Matrix]:
    # A square embedding gives both unitary stages the same optical interface.
    rows, columns = len(weight), len(weight[0])
    width = max(rows, columns)
    padded = np.zeros((width, width))
    padded[:rows, :columns] = weight
    left, singular, right = np.linalg.svd(padded)
    reconstructed = left @ (singular[:, None] * right)
    if not np.isfinite(reconstructed).all() or not np.allclose(reconstructed, padded, rtol=LIMIT, atol=LIMIT):
        raise ValueError("SVD failed the finite reconstruction contract")
    return _matrix(left), tuple(singular.tolist()), _matrix(right)


def _input(inputs: Vector, width: int) -> np.ndarray:
    array = np.asarray(inputs)
    if array.dtype.kind not in "iuf" or array.shape != (width,) or not np.isfinite(array).all():
        raise ValueError("Expected a finite real input vector matching the layer input")
    return array.astype(np.float64)


@dataclass(frozen=True)
class OpticalPlan:
    computation: LinearComputation
    output_unitary: Matrix
    scales: Vector
    input_unitary: Matrix

    @property
    def modes(self) -> int:
        return len(self.scales)

    def handoff(self) -> dict:
        source = self.computation
        record = {
            "schema": "visuaml.optical-affine.v2",
            "computation_id": source.computation_id,
            "source": source.source(),
            "modes": self.modes,
            "input_unitary": self.input_unitary,
            "scales": self.scales,
            "output_unitary": self.output_unitary,
        }
        return {**record, "plan_id": identity(record)}

    def with_bias(self, bias: Vector) -> OpticalPlan:
        """Reuse the unitary/scaling factorization with a new electronic bias."""
        source = self.computation
        updated = LinearComputation(source.weight, tuple(bias), source.source_dtype, source.operation)
        return OpticalPlan(updated, self.output_unitary, self.scales, self.input_unitary)

    def compare(self, inputs: Vector, gain_error: float = 0.0) -> dict:
        """Record each simulated stage and compare it with independent Torch evaluation."""
        if not np.isfinite(gain_error) or abs(gain_error) > 0.25:
            raise ValueError("Expected a finite common gain error in [-0.25, 0.25]")
        source = self.computation
        x = _input(inputs, source.input_size)
        padded = np.pad(x, (0, self.modes - x.size))
        rotated = np.asarray(self.input_unitary) @ padded
        scaled = np.asarray(self.scales) * (1 + gain_error) * rotated
        recombined = np.asarray(self.output_unitary) @ scaled
        cropped = recombined[:source.output_size]
        output = cropped + source.bias
        reference = np.array(source.reference(tuple(x.tolist())))
        if not np.isfinite(output).all() or not np.isfinite(reference).all():
            raise ValueError("Input exceeded the finite execution contract")
        delta = float(np.linalg.norm(output - reference))
        bound = float(abs(gain_error) * max(self.scales) * np.linalg.norm(x))
        if not np.isfinite(delta) or not np.isfinite(bound):
            raise ValueError("Input exceeded the finite error contract")
        return {
            "input": x.tolist(), "gain_error": gain_error,
            "reference": reference.tolist(), "output": output.tolist(),
            "observed_l2_error": delta, "gain_l2_bound": bound,
            "events": [
                {"kind": kind, "values": values.tolist()} for kind, values in (
                    ("pad", padded), ("rotate-input", rotated), ("scale", scaled),
                    ("rotate-output", recombined), ("crop", cropped), ("bias", output),
                )
            ],
        }

    def verify_basis(self) -> dict:
        source = self.computation
        inputs = np.vstack((np.zeros(source.input_size), np.eye(source.input_size)))
        cases = [self.compare(tuple(row.tolist())) for row in inputs]
        passed = all(np.allclose(case["output"], case["reference"], atol=LIMIT, rtol=LIMIT)
                     for case in cases)
        return {
            "kind": "numerical", "passed": passed, "cases": len(cases),
            "max_l2_error": max(case["observed_l2_error"] for case in cases),
            "atol": LIMIT, "rtol": LIMIT,
            "scope": "Zero and every input basis vector, compared with Torch float64 affine execution.",
        }


def read_handoff(document: dict) -> OpticalPlan:
    """Validate a v2 request before passing its unitary stages to a backend."""
    if not isinstance(document, dict) or document.get("schema") != "visuaml.optical-affine.v2":
        raise ValueError("Unsupported optical handoff")
    source = document.get("source")
    if not isinstance(source, dict):
        raise ValueError("Missing affine source")
    try:
        def numeric(name: str, value: object, shape: tuple[int, ...]) -> np.ndarray:
            result = np.asarray(value)
            if result.shape != shape or result.dtype.kind not in "iuf" or not np.isfinite(result).all():
                raise ValueError(f"Invalid {name} in optical handoff")
            return result.astype(np.float64)

        rows, columns = source["output_size"], source["input_size"]
        if any(type(size) is not int or not 1 <= size <= MAX_MODES for size in (rows, columns)):
            raise ValueError("Unsupported affine dimensions")
        weight = numeric("weight", source["weight"], (rows, columns))
        bias = numeric("bias", source["bias"], (rows,))
        computation = LinearComputation(_matrix(weight), tuple(bias.tolist()), source["source_dtype"], source["operation"])
        width = max(rows, columns)
        if type(document.get("modes")) is not int or document["modes"] != width:
            raise ValueError("Invalid optical mode count")
        right = numeric("input unitary", document["input_unitary"], (width, width))
        left = numeric("output unitary", document["output_unitary"], (width, width))
        scales = numeric("scales", document["scales"], (width,))
    except (TypeError, KeyError, OverflowError) as exc:
        raise ValueError("Malformed optical handoff") from exc

    plan = OpticalPlan(computation, _matrix(left), tuple(scales.tolist()), _matrix(right))
    canonical = plan.handoff()
    if identity(canonical) != identity(document):
        raise ValueError("Optical handoff identities or source fields differ")
    padded = np.zeros((width, width))
    padded[:rows, :columns] = weight
    unit = np.eye(width)
    if (any(scales < 0) or not np.allclose(left.T @ left, unit, atol=LIMIT, rtol=LIMIT)
            or not np.allclose(right.T @ right, unit, atol=LIMIT, rtol=LIMIT)
            or not np.allclose(left @ (scales[:, None] * right), padded, atol=LIMIT, rtol=LIMIT)):
        raise ValueError("Optical handoff fails the nominal matrix contract")
    return plan


def affine_example() -> LinearComputation:
    """A fixed rectangular PyTorch layer with a reproducible state dict."""
    import torch
    from torch import nn

    layer = nn.Linear(4, 3, dtype=torch.float64)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([
            [0.50, -0.25, 0.125, 0.375],
            [0.25, 0.625, -0.25, 0.125],
            [-0.50, 0.125, 0.375, 0.50],
        ], dtype=torch.float64))
        layer.bias.copy_(torch.tensor([0.125, -0.25, 0.375], dtype=torch.float64))
    return import_linear(layer, "projection")


def export_example() -> dict:
    plan = affine_example().compile_optical()
    receipt = plan.verify_basis()
    if not receipt["passed"]:
        raise RuntimeError("Example failed basis comparison")
    cases = [(0.75, -0.5, 0.25, 1.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)]
    return {
        "schema": "visuaml.affine-scene.v1",
        "graph": plan.computation.semantic_graph(),
        "handoff": plan.handoff(),
        "receipt": receipt,
        "cases": [{"label": label, "nominal": plan.compare(vector), "perturbed": plan.compare(vector, 0.05)}
                  for label, vector in zip(("Mixed input", "First basis vector", "Zero input"), cases, strict=True)],
    }


def capability_registry() -> dict:
    """Return the packaged registry of supported examples."""
    return json.loads(files("visuaml").joinpath("capabilities.v1.json").read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the reproducible affine example JSON")
    parser.add_argument("--list", action="store_true", help="List discoverable computation examples")
    args = parser.parse_args()
    data = json.dumps(capability_registry() if args.list else export_example(), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_bytes(data.encode())
    else:
        print(data, end="")


if __name__ == "__main__":
    main()
