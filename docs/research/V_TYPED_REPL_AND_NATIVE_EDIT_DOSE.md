# Typed model REPL and attention-edit dose

## Native Qwen attention sweep

Qwen3.5-0.8B Base read an archive code, a notebook code, a country, and a distractor. The experiment requested a different notebook code while protecting the archive and country answers. The eight prompts, code pairs, and distractor were fresh relative to the attention localization and initial synthesis experiments. All eight passed the clean-recall screen.

The editable coordinates stayed fixed at the twelve attention-cache records selected during localization. The donor-free arm used one local Jacobian at the original cache to find a direction that favored both requested notebook tokens and was locally orthogonal to the protected margins. The sweep scaled that direction to requested L2 norms of 5, 15, 30, and 46 before cache quantization. It used the same doses on a random direction and a direction from a donor cache. The donor run occurred after scoring the donor-free direction. Its median unrestricted norm was 47.89. Constructing the donor-free direction took a median 4.36 seconds, excluding the subsequent generation probes.

| Requested norm | Donor-free exact notebook | Donor-free both old answers | Donor-free all three | Matched donor all three |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 0/8 | 8/8 | 0/8 | 0/8 |
| 15 | 0/8 | 8/8 | 0/8 | 0/8 |
| 30 | 0/8 | 0/8 | 0/8 | 0/8 |
| 46 | 1/8 | 0/8 | 0/8 | 4/8 |

Random writes preserved both protected answers in every condition and returned no exact new code. The unrestricted donor edit passed all three reads in five cases, and complete reconstruction passed all eight. This isolates a constraint on scaling one local direction. The linear approximation stopped preserving the protected reads at larger doses, while some selective directions existed at the same norm. A stronger donor-free optimizer would need to check protected outputs along the path and revise its direction. Reliable persistence across independently worded requests is still downstream of finding such an edit.

## Policy REPL with a guest typechecker

The REPL distinguishes calendar days, durations, scope, authority, and truth values even though all five are encoded as integers. Compiling source into a small postfix instruction list leaves semantic checking to the import-free WebAssembly guest. The guest checks the whole expression before it evaluates it. For instance, adding a duration to a date is allowed, while adding two dates is rejected at the offending instruction. The guest also checks integer overflow when evaluating a well-typed expression.

A hypernetwork trained on synthetic precedence examples proposes a duration from the three permitted weights. The guest accepts the update only for the duration type, an allowed value, and the current version. The model can receive the checker diagnostic and propose a repair. An independent behavioral check still tests date boundaries, because both the correct inclusive check and a reversed comparison are well typed.

Qwen’s first program contained two result-type errors and two behavior errors. Free-form repair runs exhausted their retry budgets. The successful run used a constrained repair grammar that supplied typed operands and asked Qwen to select the operator or destination scope. Qwen repaired all four cells, and the repaired program passed all 648 reference checks. In a separate repair, it responded to the guest's rejection of adding two calendar dates with a valid date-plus-duration expression. All 30 generated weights matched the check episodes and produced all 90 expected ranks.

## Execution inside the frozen tensor machine

The complete policy-expression checker runs in Wasmtime. Two smaller programs also run inside VisuaML’s existing frozen TorchScript tensor machine. One checks the result type of addition. The other admits a hypernetwork weight update and publishes the new version and weight together in a single store. Its persistent word encodes the version and one of three weight classes. The tensor replay checks old version, weight type, and the permitted classes before performing any write.

Both programs are compared against Wasmtime on the same program images and inputs. The arithmetic checker tests all 25 pairs of value types. The weight gate tests each of the 30 emitted hypernetwork weights and 90 invalid variants. The invalid variants leave the whole page byte-identical. Fuel cutoffs bracketing the first accepted write confirm that it changes from one complete state to the next in a single instruction. This is an executable typed admission rule inside a synthetic tensor runtime. The natural-language Qwen controller communicates with the checker through the tool interface.

## Reproduce

Run from `visuaml-client/voxel-replay`, with that directory and the backend on the Python path. The run used local PyTorch, Wasmtime, and Rust with the `wasm32-unknown-unknown` target. The second command uses the Qwen3-4B-Instruct-2507 Q4_K_S model loaded in LM Studio as `visuaml-typed-repl`. Omitting the model flag tests the host-authored program and the same trained weight generator offline.

```powershell
python tools/qwen_attention_dose_sweep.py $checkpoint evidence/local-s-attention-code-edit.json dose.json
python tools/typed_policy_repl.py repl.json --model visuaml-typed-repl
python tools/replay_tensor_weight_gate.py repl.json tensor-gate.json
```

[Native dose receipt](../../visuaml-client/voxel-replay/evidence/local-v-attention-dose.json) · [REPL authoring and updates](../../visuaml-client/voxel-replay/evidence/local-v-typed-repl.json) · [Frozen tensor execution receipt](../../visuaml-client/voxel-replay/evidence/local-v-tensor-weight-gate.json)
