"""VisuaML fast-weight synthetic pipeline example.

Pure NumPy, CPU only: no GPU device, no accelerator runtime, no autograd.

What is demonstrated
--------------------
1. protected write : add a new key -> value association to a fast-weight
                     matrix while pinning a set of protected associations,
                     via the minimum-Frobenius-norm update dW = B @ pinv(A).
2. counterexample  : the protection is *layer-local*. Changing a later
                     operator in the pipeline breaks end-to-end agreement on
                     protected keys even though the reads at the write layer
                     are still exact.
3. impossible edit : a deliberately inconsistent write request (same key,
                     two different target values) for which no update matrix
                     exists at all; the solver returns a least-squares
                     compromise that satisfies neither constraint.
4. go / no-go      : one explicit threshold-based verdict table over all of
                     the above, with the expected verdict stated up front so
                     the intentional failures are not mistaken for bugs.

Run with:  python synthetic_pipeline_example.py
"""

import numpy as np

from visuaml.fast_weights import multi_query_edit

TOL = 1e-8
D_KEY, D_VAL, D_OUT = 6, 4, 3
N_PROTECTED = 3


# --------------------------------------------------------------------------
# operators (local stand-ins for the fast-weight primitives)
# --------------------------------------------------------------------------
def protected_write(W, A, B):
    """Minimum-norm fast-weight edit.

    Solves   min ||dW||_F   subject to   dW @ A = B
    with dW = B @ pinv(A), the unique minimum-Frobenius-norm solution when
    the system is consistent. Returns (W_new, dW, residual), where residual
    is ||dW @ A - B||_F: it is ~0 exactly when the request was feasible, and
    strictly positive when the constraints contradict each other.
    """
    update, _, residual = multi_query_edit(A.T, B.T)
    if update is None:
        # Show the size of the contradiction using an independent numerical
        # least-squares witness. This edit has no exact certificate.
        update = np.linalg.lstsq(A.T, B.T, rcond=1e-9)[0]
    dW = update.T
    return W + dW, dW, residual


def build_constraints(W, K_keep, V_keep, k_new, v_new):
    """Stack 'keep these associations' and 'store this one' into (A, B)."""
    A = np.column_stack([K_keep, k_new])
    B = np.column_stack([V_keep - W @ K_keep, v_new - W @ k_new])
    return A, B


def readout(R, W, keys):
    """Later pipeline stage: project the fast-weight read through R."""
    return R @ (W @ keys)


def max_abs(x):
    return float(np.max(np.abs(x))) if x.size else 0.0


# --------------------------------------------------------------------------
# synthetic state
# --------------------------------------------------------------------------
rng = np.random.default_rng(20261202)

W0 = 0.1 * rng.normal(size=(D_VAL, D_KEY))
K_keep = rng.normal(size=(D_KEY, N_PROTECTED))
V_keep = W0 @ K_keep                      # protect what the memory already says

# A new key with no component in span(K_keep) -> the request is feasible.
k_raw = rng.normal(size=(D_KEY, 1))
k_new = k_raw - K_keep @ (np.linalg.pinv(K_keep) @ k_raw)
v_new = rng.normal(size=(D_VAL, 1))

R = rng.normal(size=(D_OUT, D_VAL))       # the "later operator"

results = []  # (name, verdict, expected, detail)


# --------------------------------------------------------------------------
# 1. feasible protected write, minimum-norm solution
# --------------------------------------------------------------------------
A, B = build_constraints(W0, K_keep, V_keep, k_new, v_new)
W1, dW, res1 = protected_write(W0, A, B)

drift1 = max_abs(W1 @ K_keep - V_keep)
store1 = max_abs(W1 @ k_new - v_new)

# Minimality check: every other solution is dW + Z @ (I - A pinv(A)), which
# leaves dW @ A untouched but can only add norm.
P_perp = np.eye(D_KEY) - A @ np.linalg.pinv(A)
dW_alt = dW + rng.normal(size=dW.shape) @ P_perp
alt_feasible = max_abs(dW_alt @ A - B)
norm_min, norm_alt = np.linalg.norm(dW), np.linalg.norm(dW_alt)

ok1 = res1 <= TOL and drift1 <= TOL and store1 <= TOL and norm_min <= norm_alt
results.append(("1 feasible protected write", ok1, True,
                f"residual={res1:.2e} drift={drift1:.2e} store_err={store1:.2e} "
                f"||dW||={norm_min:.4f} <= ||dW_alt||={norm_alt:.4f}"))

print("[1] protected write (minimum-norm)")
print(f"    constraint residual ||dW A - B||_F : {res1:.3e}")
print(f"    protected reads drift              : {drift1:.3e}  (pinned)")
print(f"    new association error              : {store1:.3e}  (written)")
print(f"    ||dW||_F minimum / alternative     : {norm_min:.6f} / {norm_alt:.6f}")
print(f"    alternative still feasible         : {alt_feasible:.3e} "
      f"(same constraints, strictly larger norm)")


# --------------------------------------------------------------------------
# 2. counterexample: the guarantee does not survive a changed later operator
# --------------------------------------------------------------------------
same_layer = max_abs(readout(R, W1, K_keep) - readout(R, W0, K_keep))

R_later = R.copy()
R_later[0, 0] += 0.5                      # someone edits a downstream operator
end_to_end = max_abs(readout(R_later, W1, K_keep) - readout(R, W0, K_keep))

# End-to-end agreement is expected to BREAK here; that is the counterexample.
ok2 = end_to_end <= TOL
results.append(("2 end-to-end after later-operator edit", ok2, False,
                f"same_R_drift={same_layer:.2e} changed_R_drift={end_to_end:.2e}"))

print("\n[2] counterexample: later operator changed")
print(f"    protected drift, same R            : {same_layer:.3e}  (still exact)")
print(f"    protected drift, R -> R_later      : {end_to_end:.3e}  (BROKEN)")
print("    reading: protected_write pins reads at the write layer only; it")
print("    carries no promise about any operator applied after it.")


# --------------------------------------------------------------------------
# 3. deliberate impossible edit: one key, two incompatible target values
# --------------------------------------------------------------------------
k_bad = K_keep[:, [0]]                    # exactly a protected key ...
v_bad = V_keep[:, [0]] + 1.0              # ... demanded to map somewhere else
A_bad, B_bad = build_constraints(W0, K_keep, V_keep, k_bad, v_bad)
W_bad, dW_bad, res3 = protected_write(W0, A_bad, B_bad)

drift3 = max_abs(W_bad @ K_keep - V_keep)
store3 = max_abs(W_bad @ k_bad - v_bad)
rank_A = int(np.linalg.matrix_rank(A_bad))
rank_AB = int(np.linalg.matrix_rank(np.vstack([A_bad, B_bad])))

ok3 = res3 <= TOL
results.append(("3 impossible edit (expected infeasible)", ok3, False,
                f"residual={res3:.2e} drift={drift3:.2e} store_err={store3:.2e} "
                f"rank(A)={rank_A} rank([A;B])={rank_AB}"))

print("\n[3] deliberate impossible edit")
print(f"    rank(A)={rank_A}, rank([A;B])={rank_AB} -> inconsistent system")
print(f"    constraint residual                : {res3:.3e}  (> 0, infeasible)")
print(f"    protected reads drift              : {drift3:.3e}  (protection lost)")
print(f"    requested association error        : {store3:.3e}  (write lost)")
print("    reading: pinv() never raises here; it silently returns the")
print("    least-squares compromise, so the residual must be checked.")


# --------------------------------------------------------------------------
# 4. explicit go / no-go report
# --------------------------------------------------------------------------
print("\n" + "=" * 78)
print("GO / NO-GO REPORT    (threshold = {:.0e})".format(TOL))
print("=" * 78)
print(f"{'check':<42}{'verdict':<10}{'expected':<10}detail")
all_as_expected = True
for name, verdict, expected, detail in results:
    all_as_expected &= (verdict == expected)
    print(f"{name:<42}{'GO' if verdict else 'NO-GO':<10}"
          f"{'GO' if expected else 'NO-GO':<10}{detail}")
print("-" * 78)
print(f"{'checks matched expectation':<42}{str(all_as_expected)}")
print("overall: GO for the feasible minimum-norm write only. Check 2 is a")
print("NO-GO by construction (layer-local guarantee) and check 3 is a NO-GO")
print("by construction (infeasible request); both are intended outcomes.")
print("=" * 78)
