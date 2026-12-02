# Semantic compilation and intervention diagnosis protocol

The frozen addressing confirmation at commit `ec23f23` supplies historical context only. This study uses different policy names, new prompt constructions, separate training and development fixtures, and a fixed random seed. It scores native GPT-2 and Qwen2.5-0.5B first tokens on 54 genuine requests per model.

## Intervention localization

Force the intended module for each genuine request. Separate the learned code preference from the native winner among the three codes and the unrestricted vocabulary winner. Record the effect of a same-region disagreeing module. Perturb one variable at a time. Sweep the development-selected gain by fixed multiples, substitute the correct code preference while leaving the gain and hidden-state intervention fixed, and apply the increment just to the three output logits. This last control removes the lift's effect on other logits. Compare a frozen model prompted with the relevant explicit codebook and a direct symbolic lookup. The oracle and symbolic controls receive true task arguments. They are localization controls, with no claim about extracting those arguments from unconstrained text.

## Semantic compilation

A request consists of a named policy, a category, and zero to three wrappers in outermost-first order. Quotation, negation, comparison, explanation, and hypothetical scopes wrap an apply expression. Only a bare apply authorizes an edit. The confirmation fixture mixes prefix wrappers, alternating prefix and suffix wrappers, explicitly supported commands, and unfamiliar direct wording. Train with separate prefixes, leaves and wrapper combinations. Bind the policy and category from a common literal registry for all arms. The learned methods fit a linear authorization probe and linear and nonlinear typed-tree scorers on frozen activations. The tree decoder selects from the finite grammar and calibrates the execute margin against protected development prompts at three fixed operating points. The strict symbolic parser recognizes a frozen subset of the syntax, and the hybrid requires agreement to authorize. Score exact trees, execution authorization, nested false activations, and preservation of earlier prompts separately.

These controls are local readout and parsing experiments. They do not implement incremental language-model decoding or semantic program pruning as in PICARD and ChopChop. [PICARD](https://aclanthology.org/2021.emnlp-main.779/) · [ChopChop](https://doi.org/10.1145/3776708)

## Read-only diagnosis of the older crossed confirmation

The new six-policy fixture changes the input distribution. To explain the measured failures of the earlier crossed confirmation, audit every wrongly generated forced token in both saved 18-policy banks and the first six successful requests per bank. Select rows using the immutable prior receipt. Recreate the original training, re-run the original forced path, and require the native tokens to match before analyzing the perturbations. Apply the same fixed gain, argument and head controls as in the new fixture. This is a post-hoc diagnosis of historical failures. No audit result alters the archived thresholds or is used to fit a new intervention.
