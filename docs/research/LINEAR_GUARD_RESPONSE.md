# How much can an edit change one answer while preserving another?

In an orthonormal edit coordinate system, let $t$ and $g$ be local
response rows for a target and a guard. An edit $x$ predicts changes
$t^\mathsf{T}x$ and $g^\mathsf{T}x$. We can calculate the largest
predicted target gain attainable with edit norm at most $r$ and
absolute guard drift at most $\epsilon$.

If the unconstrained edit $rt/\|t\|$ satisfies the guard, it is optimal
by Cauchy–Schwarz. Otherwise normalize $u=g/\|g\|$, write
$a=t^\mathsf{T}u$ and $v=t-au$, and put $c=\epsilon/\|g\|$.
For any fixed axial coordinate $z=u^\mathsf{T}x$, the best perpendicular
edit points along $v$ and contributes $\|v\|\sqrt{r^2-z^2}$.
Maximizing the resulting concave function over $-c\le z\le c$ uses the
boundary with the sign of $a$. The resulting maximum is

$$
|a|c+\|v\|\sqrt{r^2-c^2}.
$$

At zero guard drift the maximum is $r\|v\|$. For nonzero target and guard
rows, the fraction of the unrestricted gain that survives is
$\sqrt{1-\cos^2(t,g)}$. Two rows can look very different in tensor
coordinates and still conflict if the permitted edit directions make their
responses nearly parallel. The expression is invariant under an orthogonal
change of edit coordinates.

An exactly zero guard row places no restriction on the edit. A tiny but
nonzero row still defines a hyperplane when the permitted drift is zero,
so a noisy estimate near zero can make the strict nullspace diagnostic
unstable. With a fixed positive tolerance, the guard becomes inactive
once its maximum possible drift is below that tolerance.

For two orthogonal edit directions, the zero-drift gain per unit norm is
$|t_1g_2-t_2g_1|/\sqrt{g_1^2+g_2^2}$ when the denominator is nonzero.
Adding a write direction helps when it changes the target and the guard
in a different proportion from the existing directions. Adding copies
of the same target-to-guard response ratio can increase unprotected
gain while leaving the exactly protected gain at zero. This suggests
testing independently addressable write and read sites by their joint
responses, even when one of the sites has a weak target effect on its own.

For many linear target and guard rows, let $P$ project onto the guard
nullspace. The norm-constrained reachable target changes form the
ellipsoid given by the image of the radius-$r$ ball under $TP$.
Its nonzero semiaxes are $r$ times the nonzero singular values of $TP$.
A requested vector outside the range is impossible in the linear model.
For a vector $b$ in the range, the minimum required edit norm is
$\|(TP)^+b\|$. This is the link between the protected spectrum and the
cost of changing several outputs together. The result assumes fixed
linear rows and an orthonormal edit coordinate system.

The [implementation](../../visuaml-client/backend/visuaml/fast_weights/constraints.py)
returns both the one-target limit and a maximizing edit. Independent
tests check the bounded optimum against a dense angular search. In a
frozen model, estimated rows and finite-radius effects introduce additional
error. For example, if a bound $\eta$ on the absolute target linearization
error holds over the whole feasible ball, a starting margin more negative
than the maximum linear gain plus $\eta$ cannot flip within that ball
**under the specified linear guard constraint**. Extending this certificate
to a native guard constraint also requires a bound on guard approximation
error. An empirical finite-difference residual at a few candidates supplies
neither uniform bound.
