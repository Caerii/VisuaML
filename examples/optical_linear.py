"""Example of nominal unitary–diagonal–unitary interoperability."""
import argparse
import json

import numpy as np

SCHEMA = "visuaml.optical-linear.v1"
TOLERANCE = 1e-12


def lower(matrix):
    matrix = np.asarray(matrix)
    if np.iscomplexobj(matrix):
        raise ValueError("v1 requires a real matrix")
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not 1 <= len(matrix) <= 64:
        raise ValueError("v1 requires a square matrix of 1–64 modes")
    if not np.isfinite(matrix).all():
        raise ValueError("matrix entries must be finite")
    left, singular, right = np.linalg.svd(matrix)
    return {
        "schema": SCHEMA,
        "width": len(matrix),
        "input_unitary": right.tolist(),
        "amplitude_scales": singular.tolist(),
        "output_unitary": left.tolist(),
    }


def verify(matrix, plan, input_operator, output_operator):
    """Check the nominal implementation on every port basis vector."""
    identity = np.eye(plan["width"])
    errors = {
        "input_unitarity_max_error": float(np.max(np.abs(input_operator.conj().T @ input_operator - identity))),
        "output_unitarity_max_error": float(np.max(np.abs(output_operator.conj().T @ output_operator - identity))),
        "reconstruction_max_error": float(np.max(np.abs(
            output_operator @ (np.asarray(plan["amplitude_scales"])[:, None] * input_operator) - matrix
        ))),
    }
    if not all(np.isfinite(error) and error <= TOLERANCE for error in errors.values()):
        raise ValueError(f"nominal verification failed: {errors}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true", help="Emit the versioned handoff for an optional backend")
    args = parser.parse_args()
    matrix = np.array([[0.5, 0.25], [-0.125, 0.5]])
    plan = lower(matrix)
    if args.plan_only:
        result = {"source_matrix": matrix.tolist(), "plan": plan}
    else:
        result = {"scope": "nominal real two-mode matrix", "tolerance": TOLERANCE, "errors": verify(
            matrix, plan, np.array(plan["input_unitary"]), np.array(plan["output_unitary"])
        )}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
