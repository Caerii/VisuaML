# Planar tensor price as a search filter

A single common label at several sites and several independent wire labels can use the same sites and have different prices. The type of the shared information matters along with the coordinates. Theorems 1.1 and 5.3 supply the mathematical rule for a shared label and the monotonicity under linear restriction at each site. [Euclidean geometry in the asymptotic spectrum of tensors](https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/paper.pdf)

The calculator accepts integer coordinates in a plane and label alphabets that are positive powers of two. For each shared factor it computes half the convex hull perimeter times the number of label bits. A singleton has price zero and a segment uses its length. Independent factors add. A wire contributes its length times its bit count. Equal coordinates belong to one site, including multiple legs grouped there.

To check a candidate, enclose every square root using integer square root at a specified binary precision. Lower and upper prices are integer numerators with denominator $2^{p+1}$. Discard the candidate only when its upper resource price is strictly below the lower target price. A verifier recomputes those enclosures from the supplied declarations before accepting the rejection. A tie or overlapping bounds is inconclusive. The declarations must describe the actual placed tensors and the entire permitted wire resource, since the assertion is conditional on the per-site restriction model.

## Controls at the same locations

Four corners of a square with side length four share one bit at price eight. Adding a copy of that bit at the center leaves the price eight. Four independent boundary wires cost sixteen. Two disjoint sides have resource price eight, so the filter leaves them in the search. Across the cut separating those sides they carry zero bits, while the target needs one common bit across that cut. The all-cuts condition implies the price inequality for these wire resources and one shared label, since the geometric prices integrate cut capacity. The filter is offered as a scoped necessary test alongside those geometric identities.

## Independent checks

The graph benchmark enumerates 5,823 candidates across three six-site fixtures. An independent oracle decides whether a single common bit can be supplied. A spanning tree gives a constructive copy when the target sites are connected. A cut separating two demanded sites prevents the copy when they are disconnected. The benchmark independently rejected 4,444 candidates, of which the spectral-price filter caught 112. It pruned zero feasible candidates. An explicit binary-label contraction checks the constructive rule on a star. A separate supporting-edge calculation checks the price enclosures on 154 small point sets.

This computes resource inequalities for these declared algebraic tensors. Operator execution time, hardware communication, arbitrary learned attention, and changes to tensor placement require separate models or evidence.

```powershell
python visuaml-client/voxel-replay/tools/test_planar_tensor_price.py --write
python visuaml-client/voxel-replay/tools/test_planar_tensor_price.py --reload
```

[Search receipt and example rejections](../visuaml-client/voxel-replay/evidence/planar-tensor-price.json)
