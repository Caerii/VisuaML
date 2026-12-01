"""Compare ways to probe, explain, and reuse rules for switched tensor programs."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from itertools import combinations, product
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
from torch import nn

P = 17
PHASES = 16
ACTIONS = 3*PHASES+2
VERIFY = ACTIONS-2
TRACE = ACTIONS-1
BUDGET = 64
VERIFY_COST = 13
TRACE_COST = 42
OUT = Path(__file__).resolve().parents[1] / "evidence" / "switched-programs"
MAPS = tuple((shift, scale, bias) for shift in (-1, 0, 1) for scale, bias in ((1, 0), (1, 1), (-1, 0)))
GUARDS = tuple((kind, bits) for kind, width in (("bit", 1), ("xor", 2), ("and", 2))
               for bits in combinations(range(4), width))
RULES = tuple((guard, low, high) for guard, (low, high) in product(range(len(GUARDS)), product(range(len(MAPS)), repeat=2))
              if low != high)
INDEX = {rule: i for i, rule in enumerate(RULES)}


def active(guard, phase):
    kind, bits = guard
    values = [(phase >> bit) & 1 for bit in bits]
    if kind == "majority":
        return sum(values) >= 2
    return all(values) if kind == "and" else sum(values) % 2 != 0


def transform(spec, state):
    shift, scale, bias = spec
    return (scale*np.roll(state, -shift)+bias) % P


def candidate_switch(guard, phase):
    kind, bits = guard
    mask = sum(1 << bit for bit in bits)
    set_bits = phase & mask
    return set_bits == mask if kind == "and" else set_bits.bit_count() == 1


# The candidate evaluator uses a bit mask. The target reads flags individually.
MODES = np.array([[high if candidate_switch(GUARDS[g], phase) else low for g, low, high in RULES]
                  for phase in range(PHASES)], dtype=np.int64)
BIN_INDEX = MODES + len(MAPS)*np.arange(PHASES)[:, None]


def template(rule):
    guard, low, high = rule
    return (GUARDS[guard][0], low, high)


TEMPLATES = tuple(template(rule) for rule in RULES)
MULTIPLICITY = Counter(TEMPLATES)
MOTIFS = (("bit", 0, 4), ("bit", 2, 7), ("xor", 3, 8), ("xor", 5, 0),
          ("and", 2, 6), ("and", 8, 1))


@dataclass(frozen=True)
class Program:
    width: int
    guard: tuple
    low: tuple
    high: tuple
    lane_bias: bool = False

    def step(self, phase, state):
        # Direct tensor evaluation of the target. It does not use MODES.
        shift, scale, bias = self.high if active(self.guard, phase) else self.low
        indexes = (np.arange(self.width)+shift) % self.width
        offset = bias + (np.arange(self.width) % 2 if self.lane_bias else 0)
        return (phase+1) % PHASES, (state[indexes]*scale+offset) % P


class Instrument:
    """Expose priced observations and exact equivalence for this affine family."""

    def __init__(self, program, seed):
        self._program = program
        self.width = program.width
        rng = np.random.default_rng(seed)
        self.lanes = rng.integers(0, self.width, size=PHASES)
        self.zeros = np.zeros(self.width, dtype=np.int64)
        self.inputs = []
        for _ in range(PHASES):
            while True:
                state = rng.integers(0, P, size=self.width)
                outputs = [transform(spec, state) for spec in MAPS]
                if len({tuple(out) for out in outputs}) == len(MAPS):
                    self.inputs.append(state)
                    break
        self.outputs = [[transform(spec, state) for spec in MAPS] for state in self.inputs]
        self.codes = np.zeros((ACTIONS-2, len(MAPS)), dtype=np.int64)
        self.costs = np.concatenate((np.stack((rng.integers(1, 6, PHASES), rng.integers(2, 11, PHASES),
                                               rng.integers(8, 20, PHASES)), axis=1).ravel(),
                                     [VERIFY_COST, TRACE_COST]))
        for phase in range(PHASES):
            self.codes[3*phase] = [spec[2] for spec in MAPS]
            self.codes[3*phase+1] = [output[self.lanes[phase]] for output in self.outputs[phase]]
            self.codes[3*phase+2] = np.arange(len(MAPS))

    def observe(self, action):
        if action == TRACE:
            codes = [self.observe(3*phase+2)["code"] for phase in range(PHASES)]
            return {"codes": codes}
        phase, kind = divmod(action, 3)
        state = self.zeros if kind == 0 else self.inputs[phase]
        next_phase, value = self._program.step(phase, state)
        assert next_phase == (phase+1) % PHASES
        lane = int(self.lanes[phase])
        if kind < 2:
            return {"phase": phase, "lane": lane, "code": int(value[lane])}
        code = next((i for i, output in enumerate(self.outputs[phase]) if np.array_equal(value, output)), -1)
        return {"phase": phase, "code": code, "output": value.tolist()}

    def certificate(self, candidate):
        basis = np.vstack((self.zeros, np.eye(self.width, dtype=np.int64)))
        for phase in range(PHASES):
            spec = MAPS[MODES[phase, candidate]]
            for index, state in enumerate(basis):
                next_phase, actual = self._program.step(phase, state)
                assert next_phase == (phase+1) % PHASES
                expected = transform(spec, state)
                mismatch = np.flatnonzero(actual != expected)
                if mismatch.size:
                    lane = int(mismatch[0])
                    return {"accepted": False, "phase": phase, "basis_index": index, "lane": lane,
                            "observed": int(actual[lane]), "predicted": int(expected[lane])}
        return {"accepted": True, "phase_count": PHASES, "affine_basis_size": len(basis)}

    def counterexample_mask(self, check):
        coordinate = check["lane"]
        phase = check["phase"]
        predictions = []
        for shift, scale, bias in MAPS:
            value = scale*(check["basis_index"] == (coordinate+shift) % self.width+1)+bias
            predictions.append(value % P)
        return np.asarray(predictions)[MODES[phase]] == check["observed"]


class Search:
    def __init__(self, instrument, library, budget, adaptive_prior=False, certificate_guard=False):
        self.instrument = instrument
        self.adaptive_prior = adaptive_prior
        self.certificate_guard = certificate_guard
        self.template_mass = np.zeros(len(RULES))
        self.prior = np.ones(len(RULES))
        if library:
            # Leave support on the entire grammar when prior mechanisms are wrong.
            learned = np.array([library[entry]/MULTIPLICITY[entry] for entry in TEMPLATES])
            self.template_mass = learned/learned.sum()
            self.prior = .30 + .70*len(RULES)*self.template_mass
        self.alive = np.ones(len(RULES), dtype=bool)
        self.used = set()
        self.remaining = budget
        self.events = []

    def options(self):
        size = int(self.alive.sum())
        self.prior_engaged = not self.adaptive_prior or self.template_mass[self.alive].sum() >= (2*size/len(RULES))
        mass = self.prior*self.alive if self.prior_engaged else self.alive.astype(np.float64)
        total = mass.sum()
        if not total:
            return None
        probabilities = mass/total
        top = int(probabilities.argmax())
        information = -np.sum(probabilities[self.alive]*np.log(probabilities[self.alive]))
        flat = np.bincount(BIN_INDEX.ravel(), weights=np.tile(probabilities, PHASES),
                           minlength=PHASES*len(MAPS)).reshape(PHASES, -1)
        features = np.zeros((ACTIONS, 13), dtype=np.float32)
        enabled = self.instrument.costs <= self.remaining
        for action, row in enumerate(features):
            cost = self.instrument.costs[action]
            row[0] = cost/TRACE_COST
            row[1] = self.remaining/BUDGET
            row[2] = probabilities[top]
            row[3] = np.log(size)/np.log(len(RULES))
            if action == VERIFY:
                gain = -np.log(probabilities[top])
                row[4:8] = (min(gain, information), 0., probabilities[top], 1.)
                row[11] = 1.
                continue
            if action == TRACE:
                row[4:8] = (information, 1-probabilities[top], probabilities[top], size/len(RULES))
                row[12] = 1.
                continue
            phase, kind = divmod(action, 3)
            counts = np.bincount(self.instrument.codes[action], weights=flat[phase])
            counts = counts[counts > 1e-12]
            row[4:8] = (-np.sum(counts*np.log(counts)), 1-counts.max(), counts.max(), len(counts)/len(MAPS))
            row[8+kind] = 1.
            enabled[action] &= len(counts) > 1 and action not in self.used
        enabled[TRACE] &= TRACE not in self.used and size > 1
        if self.certificate_guard:
            probe_indices = np.arange(ACTIONS) != VERIFY
            enabled[probe_indices] &= self.instrument.costs[probe_indices] + VERIFY_COST <= self.remaining
            if size > 1 and enabled[probe_indices].any():
                enabled[VERIFY] = False
        return features, enabled, top

    def mask_for(self, action, observation):
        if action == TRACE:
            return np.all(MODES == np.array(observation["codes"])[:, None], axis=0)
        phase = action//3
        return self.instrument.codes[action][MODES[phase]] == observation["code"]

    def act(self, action, candidate, substitute=None):
        self.remaining -= int(self.instrument.costs[action])
        self.used.add(action)
        event = {"action": action, "price": int(self.instrument.costs[action]),
                 "before": int(self.alive.sum())}
        if self.adaptive_prior:
            event["prior_engaged"] = bool(self.prior_engaged)
        self.events.append(event)
        if action == VERIFY:
            check = self.instrument.certificate(candidate)
            event.update(candidate=candidate, certificate=check)
            if check["accepted"]:
                event["after"] = event["before"]
                return candidate
            self.alive &= self.instrument.counterexample_mask(check)
            self.alive[candidate] = False
        else:
            observation = substitute if substitute is not None else self.instrument.observe(action)
            event["observation"] = observation
            self.alive &= self.mask_for(action, observation)
        event["after"] = int(self.alive.sum())
        return None


def symbolic(features, enabled):
    # Exact posterior information per unit of price, with a verifier action
    # once its expected cost is competitive or no separating probe is affordable.
    prices = features[:, 0]*TRACE_COST
    score = features[:, 4]/prices
    score[VERIFY] = features[VERIFY, 2]/prices[VERIFY]
    return int(np.where(enabled, score, -np.inf).argmax())


class Policy(nn.Module):
    """Causal attention over previous choices, with a shared scorer for probes."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(13, 32)
        self.history_embed = nn.Linear(15, 32)
        self.attention = nn.MultiheadAttention(32, 4, batch_first=True)
        self.norm = nn.LayerNorm(32)
        self.rank = nn.Sequential(nn.Linear(32, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, probes, past):
        memory = self.history_embed(past)
        current = memory[:, -1:]
        read, _ = self.attention(current, memory, memory, need_weights=False)
        context = self.norm(current + read)
        return self.rank(self.embed(probes) + context).squeeze(-1)


def history_row(features, action, event):
    return [*map(float, features[action]), event["after"]/len(RULES),
            float(event.get("certificate", {}).get("accepted", False))]


def act_policy(options, policy, tape):
    features, enabled, candidate = options
    if policy is None:
        return symbolic(features, enabled)
    past = torch.tensor(tape, dtype=torch.float32)[None]
    scores = policy(torch.from_numpy(features[None]), past)[0].numpy()
    return int(np.where(enabled, scores, -np.inf).argmax())


def run(instrument, library, budget, policy, patch=None, adaptive_prior=False, certificate_guard=False):
    search = Search(instrument, library, budget, adaptive_prior, certificate_guard)
    tape = [[0.]*15]
    started = perf_counter_ns()
    accepted = None
    for step in range(budget):
        options = search.options()
        if options is None or not options[1].any():
            break
        features, enabled, candidate = options
        action = act_policy(options, policy, tape)
        substitute = patch[1] if patch is not None and step == patch[0] else None
        accepted = search.act(action, candidate, substitute)
        tape.append(history_row(features, action, search.events[-1]))
        if accepted is not None:
            break
    elapsed = perf_counter_ns()-started
    return accepted, {"cost": budget-search.remaining, "ns": elapsed, "events": search.events,
                      "accepted": accepted, "remaining_hypotheses": int(search.alive.sum())}


def make_program(motif, width, rng):
    kind, low, high = motif
    bits = tuple(sorted(map(int, rng.choice(4, 1 if kind == "bit" else 2, replace=False))))
    return Program(width, (kind, bits), MAPS[low], MAPS[high])


def build_library():
    rng = np.random.default_rng(521106)
    entries = []
    library = Counter()
    for i in range(36):
        system = make_program(MOTIFS[(i*5+i//9) % len(MOTIFS)], 7+i%3, rng)
        accepted, receipt = run(Instrument(system, i+1900), Counter(), BUDGET, None)
        assert accepted is not None
        key = template(RULES[accepted])
        library[key] += 1
        entries.append({"source": f"source-{i}", "width": system.width, "rule": RULES[accepted], "template": key,
                        "discovery_cost": receipt["cost"], "certificate": receipt["events"][-1]["certificate"]})
    return library, entries


def teacher(search, options, truth):
    """Use hindsight on training systems to label a useful next experiment."""
    features, enabled, candidate = options
    if enabled[VERIFY] and candidate == truth:
        return VERIFY
    mass = search.prior*search.alive
    instrument = search.instrument
    scores = np.full(ACTIONS, -np.inf)
    for action in np.flatnonzero(enabled[:VERIFY]):
        phase = action//3
        codes = instrument.codes[action][MODES[phase]]
        survivors = codes == codes[truth]
        # Reward how much the actual outcome promotes the true mechanism.
        posterior_mass = max(mass[survivors].sum(), 1e-9)
        scores[action] = np.log(mass.sum()/posterior_mass)/instrument.costs[action]
        rivals = survivors & (mass > mass[truth])
        if not rivals.any() and np.flatnonzero(survivors & (mass == mass[truth]))[0] == truth:
            scores[action] += .10
    if np.isfinite(scores).any():
        return int(scores.argmax())
    return symbolic(features, enabled)


def training_data(library):
    rng = np.random.default_rng(74601)
    examples = []
    for i in range(220):
        if i % 4:
            motif = MOTIFS[int(rng.integers(len(MOTIFS)))]
        else:
            low, high = map(int, rng.choice(len(MAPS), 2, replace=False))
            motif = (("bit", "and", "xor")[i % 3], low, high)
        system = make_program(motif, 7+i%4, rng)
        truth = INDEX[GUARDS.index(system.guard), MAPS.index(system.low), MAPS.index(system.high)]
        search = Search(Instrument(system, i+10181), library if i%2 else Counter(), BUDGET)
        tape = [[0.]*15]
        for step in range(12):
            options = search.options()
            if options is None or not options[1].any():
                break
            features, enabled, candidate = options
            target = teacher(search, options, truth)
            examples.append((features, enabled, tape[:], target))
            action = symbolic(features, enabled) if i%3 == 0 and step%2 == 0 else target
            accepted = search.act(action, candidate)
            tape.append(history_row(features, action, search.events[-1]))
            if accepted is not None:
                break
    return examples


def train(library):
    torch.manual_seed(43151)
    examples = training_data(library)
    policy = Policy()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=.002)
    # Bucket by history length to avoid padding the attention context.
    buckets = {}
    for features, enabled, history, target in examples:
        buckets.setdefault(len(history), []).append((features, enabled, history, target))
    batches = []
    for group in buckets.values():
        features, enabled, history, target = zip(*group, strict=True)
        batches.append((torch.from_numpy(np.stack(features)), torch.from_numpy(np.stack(enabled)),
                        torch.tensor(history, dtype=torch.float32), torch.tensor(target)))
    for _ in range(18):
        for index in torch.randperm(len(batches)).tolist():
            features, enabled, history, target = batches[index]
            for positions in torch.randperm(len(target)).split(48):
                logits = policy(features[positions], history[positions]).masked_fill(~enabled[positions], -1e9)
                loss = nn.functional.cross_entropy(logits, target[positions])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
    frozen = torch.jit.freeze(torch.jit.script(policy.eval()))
    data = BytesIO()
    torch.jit.save(frozen, data)
    return data.getvalue(), len(examples)


def heldouts(seed=941314, width_offset=0):
    rng = np.random.default_rng(seed)
    for i in range(24):
        yield "known-motif", make_program(MOTIFS[i%len(MOTIFS)], width_offset+12+i%12, rng), True
    for i in range(24):
        known = MOTIFS[i%len(MOTIFS)]
        # Change either the switch predicate family or one branch transformation.
        kind, low, high = (("bit", "xor", "and")[(("bit", "xor", "and").index(known[0])+1)%3],
                           known[1], known[2]) if i%2 else (known[0], known[1], (known[2]+1)%len(MAPS))
        while low == high or (kind, low, high) in MOTIFS:
            high = (high+1)%len(MAPS)
        yield "changed-motif", make_program((kind, low, high), width_offset+13+i%12, rng), True
    for i in range(4):
        if i%2:
            yield "outside-grammar", Program(13+i, ("bit", (2,)), MAPS[0], MAPS[5], lane_bias=True), False
        else:
            yield "outside-grammar", Program(13+i, ("majority", (0, 1, 2)), MAPS[2], MAPS[7]), False


def verify_rollouts(program, candidate, seed):
    rng = np.random.default_rng(seed)
    for starting_phase in (0, 3, 15):
        actual = rng.integers(0, P, size=program.width)
        predicted = actual.copy()
        phase = starting_phase
        for step in range(37):
            phase, actual = program.step(phase, actual)
            old_phase = (starting_phase+step) % PHASES
            assert phase == (old_phase+1) % PHASES
            predicted = transform(MAPS[MODES[old_phase, candidate]], predicted)
            assert np.array_equal(actual, predicted)


def runtime_patch(instrument, library, policy, original):
    """Replace one reading with a reading supported by an alternate program."""
    search = Search(instrument, library, BUDGET)
    for step, event in enumerate(original["events"][:-1]):
        action = event["action"]
        if action < VERIFY:
            for candidate in np.flatnonzero(search.alive):
                phase = action//3
                code = int(instrument.codes[action][MODES[phase, candidate]])
                observed = event["observation"]
                if code == observed["code"]:
                    continue
                guard, low, high = RULES[candidate]
                alternate = Program(instrument.width, GUARDS[guard], MAPS[low], MAPS[high])
                probe_kind = action % 3
                state = instrument.zeros if probe_kind == 0 else instrument.inputs[phase]
                _, output = alternate.step(phase, state)
                checked_code = int(output[observed["lane"]]) if probe_kind < 2 else int(MODES[phase, candidate])
                assert code == checked_code
                substitute = dict(observed, code=code)
                if probe_kind == 2:
                    substitute["output"] = output.tolist()
                _, patched = run(instrument, library, BUDGET, policy, (step, substitute))
                assert patched["events"][:step] == original["events"][:step]
                if len(patched["events"]) <= step+1:
                    continue
                baseline_next = original["events"][step+1]
                patched_next = patched["events"][step+1]
                if (baseline_next["action"], baseline_next.get("candidate")) == (
                    patched_next["action"], patched_next.get("candidate")
                ):
                    continue
                variables = {
                    "phase": phase, "input": state.tolist(), "original_read": observed,
                    "prefix": original["events"][:step], "prior_candidates": np.flatnonzero(search.alive).tolist(),
                    "patched_read": substitute, "original_survivors": event["after"],
                    "patched_survivors": patched["events"][step]["after"],
                    "original_next": baseline_next, "patched_next": patched_next,
                }
                operations = (
                    ("Measure the chosen tensor value", ("phase", "input"), ("original_read",)),
                    ("Substitute a real alternate reading", ("phase", "input"), ("patched_read",)),
                    ("Filter hypotheses", ("prior_candidates", "original_read"), ("original_survivors",)),
                    ("Filter hypotheses", ("prior_candidates", "patched_read"), ("patched_survivors",)),
                    ("Choose next action", ("prefix", "original_survivors"), ("original_next",)),
                    ("Choose next action", ("prefix", "patched_survivors"), ("patched_next",)),
                )
                return {
                    "step": step, "alternate_rule": RULES[candidate], "instrument": action,
                    "nodes": [{"id": key, "value": value} for key, value in variables.items()],
                    "hyperedges": [{"id": index, "operation": op, "inputs": inputs, "outputs": outputs}
                                   for index, (op, inputs, outputs) in enumerate(operations)],
                    "patched_events": patched["events"], "original_exact": original["accepted"],
                    "patched_exact": patched["accepted"],
                }
        search.act(action, event.get("candidate"))
    return None


def stream_systems():
    rng = np.random.default_rng(74053)
    new = (("bit", 6, 4), ("and", 1, 5), ("xor", 7, 2))
    for i in range(24):
        motif = new[i % len(new)]
        yield make_program(motif, 13+i%9, rng)


def summary(runs):
    solved = [run for run in runs if run["accepted"] is not None]
    return {
        "episodes": len(runs), "certified": len(solved),
        "charged_total": sum(run["cost"] for run in runs),
        "mean_cost_when_certified": sum(run["cost"] for run in solved)/len(solved) if solved else None,
        "median_local_ms": median(run["ns"] for run in runs)/1e6,
        "failed_certificates": sum(not event["certificate"]["accepted"] for run in runs for event in run["events"]
                                   if "certificate" in event),
    }


def evaluation(policy, library):
    arms = {
        "symbolic": (None, Counter()),
        "symbolic_library": (None, library),
        "transformer": (policy, Counter()),
        "transformer_library": (policy, library),
    }
    records = []
    patch = None
    with torch.inference_mode():
        policy(torch.zeros(1, ACTIONS, 13), torch.zeros(1, 1, 15))
        for i, (family, program, supported) in enumerate(heldouts()):
            seed = 74300+i
            instrument = Instrument(program, seed)
            record = {"system": f"{family}-{i}", "family": family, "width": program.width,
                      "costs": instrument.costs.tolist(), "arms": {}}
            order = tuple(arms)
            for budget in (BUDGET, 34):
                for arm in order[i%len(order):]+order[:i%len(order)]:
                    chooser, knowledge = arms[arm]
                    accepted, receipt = run(instrument, knowledge, budget, chooser)
                    if accepted is not None:
                        assert supported
                        verify_rollouts(program, accepted, seed+3400)
                    record["arms"].setdefault(arm, {})[str(budget)] = receipt
                    if patch is None and accepted is not None and arm == "transformer_library" and budget == BUDGET:
                        outcome = runtime_patch(instrument, knowledge, chooser, receipt)
                        if outcome is not None:
                            patch = dict(outcome, system=record["system"])
            records.append(record)
        stream = []
        for arm, (chooser, _) in arms.items():
            if not arm.endswith("_library"):
                continue
            for grow in (False, True):
                knowledge = library.copy()
                for i, system in enumerate(stream_systems()):
                    accepted, receipt = run(Instrument(system, 7219+i), knowledge, BUDGET, chooser)
                    if accepted is not None:
                        verify_rollouts(system, accepted, 39214+i)
                        if grow:
                            knowledge[template(RULES[accepted])] += 1
                    stream.append(dict(receipt, episode=i, arm=arm, grows=grow,
                                       added_template=template(RULES[accepted]) if grow and accepted is not None else None))
    assert patch is not None
    family_stats = {
        family: {
            arm: {str(b): summary([record["arms"][arm][str(b)] for record in records if record["family"] == family])
                  for b in (BUDGET, 34)}
            for arm in arms
        }
        for family in ("known-motif", "changed-motif", "outside-grammar")
    }
    stream_stats = {
        f"{arm}_{label}": summary([row for row in stream if row["arm"] == arm and row["grows"] == grow])
        for arm in arms if arm.endswith("_library") for label, grow in (("frozen", False), ("growing", True))
    }
    return {"holdouts": records, "stream": stream, "summary": family_stats, "stream_summary": stream_stats,
            "intervention_graph": patch}


def evidence_gate_evaluation(policy, library):
    arms = {
        "symbolic": (None, Counter(), False, False),
        "symbolic_fixed_prior": (None, library, False, False),
        "symbolic_evidence_gate": (None, library, True, True),
        "transformer": (policy, Counter(), False, False),
        "transformer_fixed_prior": (policy, library, False, False),
        "transformer_certificate_guard": (policy, library, False, True),
        "transformer_evidence_gate": (policy, library, True, True),
    }
    records = []
    with torch.inference_mode():
        for i, (family, program, supported) in enumerate(heldouts(seed=3172367, width_offset=14)):
            if family == "outside-grammar":
                continue
            instrument = Instrument(program, 526781+i)
            runs = {}
            order = tuple(arms)
            for budget in (BUDGET, 34):
                for arm in order[i%len(order):]+order[:i%len(order)]:
                    chooser, bank, adaptive, guard = arms[arm]
                    candidate, receipt = run(instrument, bank, budget, chooser,
                                             adaptive_prior=adaptive, certificate_guard=guard)
                    if candidate is not None:
                        assert supported
                        verify_rollouts(program, candidate, 12728+i)
                    runs.setdefault(arm, {})[str(budget)] = receipt
            records.append({"system": f"{family}-{i}", "family": family, "width": program.width, "arms": runs})
    return records, {
        family: {arm: {str(b): summary([case["arms"][arm][str(b)] for case in records if case["family"] == family])
                       for b in (BUDGET, 34)} for arm in arms}
        for family in ("known-motif", "changed-motif")
    }


def replay_check(checked, saved):
    for group in ("holdouts", "stream", "evidence_gate", "intervention_graph"):
        if group == "intervention_graph":
            assert checked[group] == saved[group]
            continue
        for observed, expected in zip(checked[group], saved[group], strict=True):
            if group in ("holdouts", "evidence_gate"):
                for arm, budgets in observed["arms"].items():
                    for budget, receipt in budgets.items():
                        assert receipt["events"] == expected["arms"][arm][budget]["events"], (observed["system"], arm, budget)
            else:
                assert observed["events"] == expected["events"], (observed["episode"], observed["arm"])


def main():
    parser = ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true")
    action.add_argument("--reload", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(1)
    with torch.inference_mode():
        library, entries = build_library()
    if options.reload:
        prior = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
        artifact = (OUT / "policy.pt").read_bytes()
        assert sha256(artifact).hexdigest() == prior["policy_sha256"]
        decisions = prior["training_decisions"]
    else:
        artifact, decisions = train(library)
    policy = torch.jit.load(BytesIO(artifact))
    receipt = evaluation(policy, library)
    receipt["evidence_gate"], receipt["evidence_gate_summary"] = evidence_gate_evaluation(policy, library)
    receipt.update(library=entries, training_decisions=decisions, policy_sha256=sha256(artifact).hexdigest())
    # Use JSON representation for comparing tuple-valued records after reload.
    if options.reload:
        serialized = json.loads(json.dumps(receipt))
        assert serialized["library"] == prior["library"]
        replay_check(serialized, prior)
        count = sum(len(runs) for key in ("holdouts", "evidence_gate") for case in receipt[key]
                    for runs in case["arms"].values()) + len(receipt["stream"])
        print("Reproduced all", count, "decision traces and the intervention.")
    if options.write:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "policy.pt").write_bytes(artifact)
        compact = {
            key: ("[\n"+",\n".join(json.dumps(row) for row in value)+"\n]" if key in ("holdouts", "stream", "evidence_gate")
                  else json.dumps(value, indent=2))
            for key, value in receipt.items()
        }
        (OUT / "results.json").write_text("{\n"+",\n".join(f'"{key}": {value}' for key, value in compact.items())+"\n}\n",
                                          encoding="utf-8", newline="\n")
    for key in ("summary", "stream_summary", "evidence_gate_summary"):
        print(key, json.dumps(receipt[key], separators=(",", ":")))


if __name__ == "__main__":
    main()
