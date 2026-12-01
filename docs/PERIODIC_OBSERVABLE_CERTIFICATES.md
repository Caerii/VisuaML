# Certifying periodic linear behavior

This checker answers a narrower question than replay similarity. Given two periodic linear systems and a paired set of initial states, do the systems expose exactly the same observable trace for every subsequent step and every linear combination of those states? The systems may use different hidden dimensions, periods, and starting phases. Arithmetic is in a prime field, such as the switching study's field of order 17 or the recurrence study's field of order 65,521. Each phase reads the current state before applying the transition.

## Why the check ends

Take the least common multiple of the two periods. Pair the source and target states in one vector. Let $M$ advance this vector through a whole common period and let $O$ return all the differences visible during that period. Let $S$ contain the paired initial states as columns. The differences in period $k$ are $OM^k S$.

Starting from $S$, add each new column of $M^k S$ to a basis until a period contributes no new direction. At that point the span is closed under $M$. If $B$ is the resulting basis, a positive certificate gives matrices $X$ and $Y$ satisfying

$$
S = BX,\quad MB=BY,\quad OB=0.
$$

An independent verification path checks those three identities directly. Every later state is a combination of columns of $B$, so every later observation difference is zero. If the joint hidden dimension is $d$, at most $d$ periods can increase the rank. A mismatch comes with its earliest step, input column, output coordinate, and both field values. Verifying this witness requires only jumping to that period and checking the reported coordinate.

The checker certifies the specified linear span, phase alignment, readout, and exact arithmetic. A fitting window alone gives no guarantee when the transition law is unknown. Nonlinear attention or real-valued learned circuits need their own evidence.

## Local checks

The positive test pairs a three-coordinate system with a five-coordinate system containing two extra hidden coordinates. Native periods are two and six. The proof covers all starting directions in a paired three-dimensional span at the stated phase alignment. An additional direct execution checks two non-basis starts for 97 steps. Deliberately aligning the phases incorrectly produces a counterexample at step one.

The delayed-divergence test has identical observables for steps 0 through 23. At step 24 its second input produces 0 in the source and 1 in the target. Other checks reject corrupted receipts and compare the earliest recorded mismatch with direct execution on 40 generated pairs.

```powershell
python visuaml-client/voxel-replay/tools/test_periodic_observable_certificate.py
```
