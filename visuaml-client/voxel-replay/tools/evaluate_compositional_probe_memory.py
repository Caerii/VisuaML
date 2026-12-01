"""Test a causal transformer with persistent, exact recurrence evidence."""
from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import evaluate_adaptive_abstractions as base

P = base.P
OUT = base.OUT.parent / "compositional-probe-memory"
MEMORY_WIDTH = 6


def join_rules(rules):
    """Find the shortest monic polynomial divisible by every observed rule."""
    rules = tuple(dict.fromkeys(rules))
    if len(rules) < 2:
        return rules[0] if rules else None
    blocks = []
    for rule in rules:
        terms = np.zeros((base.MAX_ORDER+1, len(rule)), dtype=np.int64)
        terms[0, 0] = 1
        for degree in range(1, len(terms)):
            terms[degree, 1:] = terms[degree-1, :-1]
            terms[degree] = (terms[degree] + terms[degree-1, -1]*np.asarray(rule)) % P
        blocks.append(terms)
    reduced = np.concatenate(blocks, axis=1)
    for order in range(max(map(len, rules)), base.MAX_ORDER+1):
        joined = base.solve_unique(reduced[:order], reduced[order])
        if joined is not None:
            return joined
    return None


class ComposingSession(base.Session):
    """Persist proved trajectory facts even if the witness slot is reused."""

    def __init__(self, matrix, seed):
        super().__init__(matrix, seed)
        self.fits = [[], [], []]
        self.source_steps = [[], [], []]
        self.evidence = {}
        self.joined = None
        self.candidate_sources = ()

    def _fit(self, which):
        return iter(self.fits[which])

    def act(self, action, proposals):
        step = len(self.trace)
        if action == 2 and self.witness is not None:
            self.source_steps[2] = []
        result = super().act(action, proposals)
        if action < 3:
            self.source_steps[action].append(step)
            self.fits[action] = list(super()._fit(action))
            for _, item in self.fits[action]:
                if item.data not in self.evidence:
                    self.evidence[item.data] = tuple(self.source_steps[action])
                    self.joined = join_rules(self.evidence)
                    self.trace[-1]["new_rule"] = list(item.data)
        elif action == 5 and self.candidate_sources:
            self.trace[-1]["evidence_steps"] = list(self.candidate_sources)
        return result

    def options(self):
        proposals, enabled = super().options()
        self.candidate_sources = ()
        if self.joined and all(self.joined != rule for rule in self.evidence):
            item = base.Shortcut("recurrence", self.joined)
            if item not in self.attempted:
                proposals[5] = item
                enabled = enabled[:5] + (True,)
                self.candidate_sources = tuple(steps[-1] for steps in self.evidence.values())
        return proposals, enabled

    def memory_features(self):
        return [
            min(len(self.evidence), 5)/5,
            float(bool(self.candidate_sources)),
            len(self.joined or ())/base.MAX_ORDER,
            *(len(fit[0][1].data)/base.MAX_ORDER if fit else 0. for fit in self.fits),
        ]


class MemoryPolicy(base.Policy):
    """Give exact facts their own learned projection into each decision token."""

    def __init__(self, features):
        super().__init__(features)
        self.evidence = nn.Linear(MEMORY_WIDTH, features, bias=False)

    def forward(self, history):
        return super().forward(history[..., :-MEMORY_WIDTH] + self.evidence(history[..., -MEMORY_WIDTH:]))

    def projected_weights(self):
        first, *remaining = self.cache_weights()
        combined = torch.cat((first, first @ self.evidence.weight), dim=1)
        return (combined, *remaining)


def observations(session, proposals, enabled, memory):
    return session.features(proposals, enabled) + (session.memory_features() if memory else [0.]*MEMORY_WIDTH)


def split_modes(n, seed, rng, label_modes, contrast_modes):
    """Disjoint spectra for the two initial probes, in a hidden paired basis."""
    labels = np.arange(1, n+1, dtype=np.int64)
    contrast = np.random.default_rng(seed).integers(1, P, size=n, dtype=np.int64)
    roots = rng.choice(np.arange(2, 300), size=label_modes+contrast_modes, replace=False)
    order = rng.permutation(n)
    matrix = np.zeros((n, n), dtype=np.int64)
    for pair, (i, j) in enumerate(order.reshape(-1, 2)):
        left, right = labels[[i, j]]
        top, bottom = contrast[[i, j]]
        det = (int(left)*int(bottom)-int(right)*int(top)) % P
        if not det:
            raise ValueError("fixture probe vectors are dependent")
        coordinates = np.array([[left, top], [right, bottom]]) % P
        inverse = np.array([[bottom, -top], [-right, left]])*pow(det, -1, P) % P
        modes = [roots[pair % label_modes], roots[label_modes + pair % contrast_modes]]
        matrix[np.ix_([i, j], [i, j])] = ((coordinates*modes) @ inverse) % P
    return matrix


def training_examples():
    rng = np.random.default_rng(721561)
    for task in range(150):
        seed = task+4100
        if task % 2:
            modes = (1 + (task // 2) % 2, 1 + task % 3)
            matrix = split_modes(12, seed, rng, *modes)
        else:
            matrix = base.training_matrix(task % 5, 12, rng, task % 3 == 0)
        session = ComposingSession(matrix, seed)
        session.act(0, {})
        history, masks, targets = [], [], []
        for step in range(base.BUDGET):
            proposals, enabled = session.options()
            if not any(enabled):
                break
            history.append(observations(session, proposals, enabled, True))
            masks.append(enabled)
            action = base.oracle_teacher(session, proposals, enabled)
            targets.append(action)
            if task % 5 == 0 and step == 0 and 3 in proposals:
                action = 3
            if session.act(action, proposals):
                break
        yield history, masks, targets


def train():
    examples = list(training_examples())
    width = len(examples[0][0][0])
    x = torch.zeros((len(examples), base.BUDGET, width))
    masks = torch.ones((len(examples), base.BUDGET, len(base.ACTIONS)), dtype=torch.bool)
    targets = torch.full((len(examples), base.BUDGET), -100, dtype=torch.long)
    for i, (history, enabled, actions) in enumerate(examples):
        x[i, :len(history)] = torch.tensor(history)
        masks[i, :len(history)] = torch.tensor(enabled)
        targets[i, :len(history)] = torch.tensor(actions)
    artifacts = {}
    for memory in (False, True):
        torch.manual_seed(14413)
        features = x.clone()
        if not memory:
            features[..., -MEMORY_WIDTH:] = 0
        policy = MemoryPolicy(width-MEMORY_WIDTH)
        optimizer = torch.optim.AdamW(policy.parameters(), lr=.003)
        for _ in range(30):
            for batch in torch.randperm(len(examples)).split(25):
                logits = policy(features[batch]).masked_fill(~masks[batch], -1e9)
                loss = F.cross_entropy(logits.flatten(0, 1), targets[batch].flatten())
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        artifact = BytesIO()
        # Tracing preserves the changing sequence length and causal mask.
        traced = torch.jit.trace_module(policy.eval(), {
            "forward": (features[:1, :3],), "projected_weights": (),
        }, check_trace=False)
        frozen = torch.jit.freeze(traced, preserved_attrs=["projected_weights"])
        torch.jit.save(frozen, artifact)
        artifacts["memory" if memory else "plain"] = artifact.getvalue()
    return artifacts


def composition_first(session, proposals, enabled):
    """A competitive symbolic policy that actively completes both probe paths."""
    if 4 in proposals:
        return 4
    if session.candidate_sources:
        return 5
    for action in (0, 1):
        if enabled[action]:
            return action
    if 5 in proposals:
        return 5
    return base.symbolic(session, proposals, enabled)


def run(matrix, seed, arm, policy, weights, audit=False):
    session = (base.Session if arm.startswith("previous") else ComposingSession)(matrix, seed)
    session.act(0, {})
    tape = []
    cache = base.CachedPolicy(weights) if arm == "cached_memory" else None
    start = perf_counter_ns()
    policy_time = 0
    result = None
    for _ in range(base.BUDGET):
        proposals, enabled = session.options()
        if not any(enabled):
            break
        policy_start = perf_counter_ns()
        if arm == "composition_first":
            action = composition_first(session, proposals, enabled)
        elif arm.endswith("symbolic"):
            if getattr(session, "candidate_sources", ()):
                action = 5
            else:
                action = base.symbolic(session, proposals, enabled)
        elif cache is not None:
            features = observations(session, proposals, enabled, True)
            logits = cache.step(features)
            action = int(np.where(enabled, logits, -np.inf).argmax())
            if audit:
                tape.append(features)
                reference = policy(torch.tensor([tape], dtype=torch.float32))[0, -1].numpy()
                assert np.allclose(logits, reference, atol=3e-5, rtol=3e-5)
                assert action == int(np.where(enabled, reference, -np.inf).argmax())
        else:
            if arm == "previous_transformer":
                tape.append(session.features(proposals, enabled))
            else:
                tape.append(observations(session, proposals, enabled, arm == "memory"))
            logits = policy(torch.tensor([tape], dtype=torch.float32))[0, -1]
            action = int(logits.masked_fill(~torch.tensor(enabled), -1e9).argmax())
        policy_time += perf_counter_ns()-policy_start
        result = session.act(action, proposals)
        if result:
            break
    return result, {
        "trace": session.trace, "probes": session.probes, "certificates": session.certificates,
        "dense_products": session.matrix_products, "elapsed_ns": perf_counter_ns()-start,
        "policy_ns": policy_time,
    }


def intervention(matrix, seed, trace):
    """Remove one fact at a time and independently verify the edited proposal."""
    session = ComposingSession(matrix, seed)
    values = {}
    for move in trace:
        proposals, _ = session.options()
        action = base.ACTIONS.index(move["action"])
        if move.get("evidence_steps") and move["certificate"]["accepted"]:
            nodes, edges, edits = [], [], []
            rules = tuple(session.evidence)
            for index, rule in enumerate(rules):
                steps = session.evidence[rule]
                source = f"input-{steps[0]}"
                nodes.append({"id": source, "label": "Starting state", "tensor": values[steps[0]][0]})
                for step in steps:
                    output = f"observation-{step}"
                    nodes.append({"id": output, "label": f"Probe {step}", "step": step,
                                  "tensor": values[step][1]})
                    edges.append({"operation": "Apply the opaque system", "inputs": [source], "outputs": [output]})
                    source = output
                nodes.append({"id": f"rule-{index}", "label": f"Trajectory rule {index+1}", "coefficients": rule})
                edges.append({"operation": "Fit recurrence", "inputs": [f"input-{steps[0]}", *(f"observation-{step}" for step in steps)],
                              "outputs": [f"rule-{index}"]})
                revised = join_rules(rules[:index] + rules[index+1:])
                check = base.certify(matrix, revised) if revised else None
                edits.append({"removed_rule": f"rule-{index}", "result": revised, "certificate": check})
            nodes.extend([
                {"id": "joined", "label": "Combined recurrence", "coefficients": session.joined},
                {"id": "certificate", "label": "Exact verification", "result": move["certificate"]},
            ])
            edges.extend([
                {"operation": "Combine rules", "inputs": [f"rule-{i}" for i in range(len(rules))], "outputs": ["joined"]},
                {"operation": "Verify all starting states", "inputs": ["joined"], "outputs": ["certificate"]},
            ])
            unique_nodes = {node["id"]: node for node in nodes}
            return {
                "nodes": list(unique_nodes.values()),
                "hyperedges": [dict(edge, id=i) for i, edge in enumerate(edges)],
                "interventions": edits,
            }
        session.act(action, proposals)
        if action < 3:
            values[len(session.trace)-1] = [state.tolist() for state in session.paths[action][-2:]]
    return None


def heldout_cases():
    rng = np.random.default_rng(58172)
    shifted = []
    for i, (label, contrast) in enumerate(((1, 2), (2, 2), (3, 1), (2, 3), (1, 4), (3, 2))*5):
        seed = i+21030
        matrix = split_modes(18+2*(i % 8), seed, rng, label, contrast)
        yield f"split-{i}", matrix, True, seed
        if i < 12:
            shifted.append((f"shifted-probe-{i}", matrix, True, seed+70914))
    for i, (name, matrix, supported) in enumerate(base.heldouts()):
        yield name, matrix, supported, 9160+i
    yield from shifted


def evaluate(artifacts):
    policies = {name: torch.jit.load(BytesIO(data)) for name, data in artifacts.items()}
    policies["previous_transformer"] = torch.jit.load(str(base.OUT / "policy.pt"))
    arms = ("previous_symbolic", "previous_transformer", "pooled_symbolic", "composition_first", "plain", "memory", "cached_memory", "memory_patch")
    records = []
    graph = None
    with torch.inference_mode():
        weights = tuple(tensor.numpy() for tensor in policies["memory"].projected_weights())
        for i, (name, matrix, supported, seed) in enumerate(heldout_cases()):
            starts = np.random.default_rng(seed+31971).integers(0, P, size=(2, len(matrix)))
            offset = i % len(arms)
            runs = {}
            for arm in arms[offset:] + arms[:offset]:
                policy = policies.get("memory" if arm in ("cached_memory", "memory_patch") else arm)
                result, run_record = run(matrix, seed, arm, policy, weights)
                run_record["solved"] = result is not None
                if result:
                    assert supported
                    module = base.freeze(result.data)[0] if result.kind == "recurrence" else None
                    base.execute(matrix, result, starts, base.HORIZONS, module)
                    if graph is None and arm == "memory":
                        candidate = intervention(matrix, seed, run_record["trace"])
                        if candidate and all(edit["certificate"] and not edit["certificate"]["accepted"]
                                             for edit in candidate["interventions"]):
                            graph = dict(candidate, system=name)
                runs[arm] = run_record
            _, audited = run(matrix, seed, "cached_memory", policies["memory"], weights, audit=True)
            assert audited["trace"] == runs["cached_memory"]["trace"] == runs["memory"]["trace"]
            records.append({"system": name, "supported": supported, "arms": runs})
    assert graph is not None
    groups = {
        "original_suite": [r for r in records if not r["system"].startswith(("split-", "shifted-probe-"))],
        "split": [r for r in records if r["system"].startswith("split-")],
        "shifted_probe": [r for r in records if r["system"].startswith("shifted-probe-")],
    }
    summary = {
        group: {
            arm: {
                "certified": sum(r["arms"][arm]["solved"] for r in cases),
                "probes": sum(r["arms"][arm]["probes"] for r in cases),
                "certificates": sum(r["arms"][arm]["certificates"] for r in cases),
                "dense_products": sum(r["arms"][arm]["dense_products"] for r in cases),
                "median_ns": median(r["arms"][arm]["elapsed_ns"] for r in cases),
            }
            for arm in arms
        }
        for group, cases in groups.items()
    }
    patch_divergences = {}
    for record in records:
        left = record["arms"]["memory"]["trace"]
        right = record["arms"]["memory_patch"]["trace"]
        for step, (original, patched) in enumerate(zip(left, right)):
            if original != patched:
                assert original["action"] != patched["action"]
                patch_divergences[record["system"]] = {"step": step, "original": original["action"],
                                                       "patched": patched["action"]}
                break
    return {"summary": summary, "cases": records, "intervention_graph": graph,
            "first_action_changed_by_memory_patch": patch_divergences,
            "audited_cached_decisions": sum(len(row["arms"]["cached_memory"]["trace"])-1 for row in records),
            "artifacts": {name: sha256(artifact).hexdigest() for name, artifact in artifacts.items()}}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--reload", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    artifacts = {arm: (OUT / f"{arm}.pt").read_bytes() for arm in ("plain", "memory")} if options.reload else train()
    receipt = evaluate(artifacts)
    if options.reload and not options.write:
        saved = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
        for key in ("artifacts", "intervention_graph", "first_action_changed_by_memory_patch"):
            assert json.loads(json.dumps(receipt[key])) == saved[key], key
        for observed, expected in zip(receipt["cases"], saved["cases"], strict=True):
            assert observed["system"] == expected["system"]
            for arm, run in observed["arms"].items():
                assert run["trace"] == expected["arms"][arm]["trace"], (observed["system"], arm)
    if options.write:
        OUT.mkdir(parents=True, exist_ok=True)
        for name, artifact in artifacts.items():
            (OUT / f"{name}.pt").write_bytes(artifact)
        (OUT / "results.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8", newline="\n")
    print(json.dumps(receipt["summary"], indent=2))


if __name__ == "__main__":
    main()
