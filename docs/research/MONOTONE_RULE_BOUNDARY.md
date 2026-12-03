# Exact boundary checks for rules with declared input directions

An arbitrary six-input Boolean rule has 64 possible input combinations. Checking fewer can miss an error. This experiment tests a narrower class with an independently stated constraint. Each input has a fixed direction. For example, a prerequisite becoming satisfied can only help, while a veto becoming active can only hurt.

## Why the certificate works

Reverse the veto bits so that moving upward always means adding support. In the resulting subset order, a minimal true input is a passing case whose immediate predecessors all fail. A maximal false input is a failing case whose immediate successors all pass.

Every passing input has a minimal passing input below it. Agreement there forces the same passing answer above it. Every failing input has a maximal failing input above it. Agreement there forces the same failing answer below it. Lean verifies the covering argument for any relation with the required witnesses. It also proves that, within the unrestricted monotone class, flipping an individual boundary point can preserve monotonicity. Thus each boundary point is necessary for exact verification when the only promise about the unknown target is its monotonicity.

The local implementation checks the candidate’s declared directions using adjacent vertices and returns the minimal true and maximal false rows. The target’s directions are a separate premise, supplied here by an independently defined reference rule. Typechecking the candidate alone cannot establish that premise. Across the twelve reference policies, every one of 646 single-bit changes outside the boundary escaped the boundary labels and violated the declared directions. This is a control for the cost of assuming the wrong class.

## Local model results

Qwen3-4B Instruct 2507 Q4_K_S and Empero Qwen3.8-9B Distill Q4_K_M authored twelve six-input rules each, with six structures and two scenarios or phrasings. Each rule has a declared direction for every input. The model sees the same variable names and source prose. The auditor gets the declarations from the fixture and consults the reference only when it asks for a label.

The first pass required the existing infix spelling. In a second offline pass, the parser accepts additional exact spellings for conjunction, disjunction, and negation. It gives those spellings the same precedence and rejects comparison syntax, unsupported operators, and trailing syntax errors. No model call changed between passes.

| Model and parser | Well-typed | Correct | Exhaustive labels on correct programs | Boundary labels on correct programs |
| --- | ---: | ---: | ---: | ---: |
| 4B, strict | 1/12 | 1/12 | 64 | 7 |
| 4B, equivalent spellings | 11/12 | 5/12 | 320 | 51 |
| 9B, strict or equivalent spellings | 9/12 | 5/12 | 320 | 48 |

With the alias parser, both audits accepted the same ten correct programs. Across all typeable candidates, including those rejected early by a label or direction violation, exhaustive audit used **772** decision labels and signed audit used **133**. On the ten accepted programs alone, the counts were **640 and 99**. The reduction measures reference labels, with no estimate of the cost of writing the direction contract or acquiring a label. The boundary routine itself still enumerates the Boolean domain. Reducing labels and reducing computation are separate results.

## Where the savings generalize

The boundary size depends on the rule, not just its number of inputs. A conjunction has one minimal pass and one maximal failure per input. A strict majority has a large frontier near the middle of the Boolean lattice.

| Inputs | Full table | Conjunction boundary | Strict-majority boundary |
| --- | ---: | ---: | ---: |
| 3 | 8 | 4 | 6 |
| 6 | 64 | 7 | 35 |
| 9 | 512 | 10 | 252 |
| 12 | 4,096 | 13 | 1,716 |

Every count is checked against the implementation. Larger audits will need symbolic boundary generation, rule factorizations, or stronger structural contracts. A rule containing an isolated exception can defeat the signed-monotone certificate unless the exception is represented as a separate domain or the full comparison can prove it is absent.

The library now constructs signed conjunction boundaries directly from the required-input mask. A 100-input conjunction yields 101 boundary rows without enumerating its 2¹⁰⁰ inputs. Exhaustive comparisons cover every conjunction and polarity assignment through five inputs, including irrelevant inputs and the empty conjunction. This routine assumes the candidate really is the supplied conjunction and the target satisfies the independently established direction contract.

Complete boundaries can also be composed for AND and OR when both operands use the same input directions. The operation combines input sets and removes redundant rows. This works with overlapping inputs and constant functions. All pairs of the 20 monotone three-input functions were checked under every polarity against exhaustive enumeration. In a 100-input example, two 50-condition conjunctions sharing 25 conditions produce 76 boundary rows when combined with AND and 652 with OR. The size difference illustrates how a composed rule's structure can dominate its audit cost. Boundary composition can itself generate a large intermediate product, and its inputs must be complete boundaries under the shared polarity contract.

For a 20-input example, adding one prerequisite to one of two overlapping conjunctions left 15 of 17 AND-boundary rows and 31 of 37 OR-boundary rows with the same candidate answer as before. This is potential reuse, not a reduction in authoritative checks. The old external answer can be reused only if an independent account of the update establishes that it remains valid at that row. Candidate agreement alone does not establish that condition. [Local overlap receipt](../../visuaml-client/voxel-replay/evidence/local-boundary-update-overlap.json)

One such account is available when the unchanged authoritative component masks the updated component. In an AND, a verified false unchanged component fixes the whole result to false. In an OR, a verified true unchanged component fixes it to true. Lean checks both identities. Assuming the component's authoritative value and the composition remain valid across the revision, this witness covers 10 of the 17 new AND-boundary checks and one of the 37 OR-boundary checks in the same example. Seven and 36 checks remain respectively. The calculation does not charge for establishing or maintaining the component-level witness, and it cannot justify reuse on other rows. [Masking receipt](../../visuaml-client/voxel-replay/evidence/local-boundary-update-masking.json)

## Reproduce

From `visuaml-client/voxel-replay`, load the required local model into LM Studio and put the backend on the Python path.

```powershell
python tools/bench_monotone_rule_audit.py $model monotone-strict.json
python tools/bench_monotone_rule_audit.py $model monotone-aliases.json --replay monotone-strict.json --aliases
python -m unittest discover -s tools -p test_monotone_audit.py
lean proofs/MonotoneRuleBoundary.lean
```

[Local authoring outputs, audit receipts, and scaling counts](../../visuaml-client/voxel-replay/evidence/local-monotone-rule-audit.json)
