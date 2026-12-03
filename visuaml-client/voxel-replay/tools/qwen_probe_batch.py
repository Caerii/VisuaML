"""Group independent exact-token probes without padding a recurrent cache."""

from collections import defaultdict

import torch

from qwen_attention_code_edit import generate_batch


def serial_probes(exp, cache, probes, candidates):
    return {label: generate_batch(exp, query, exp.repeat_cache(cache, 1), expected, candidates)
            for label, query, expected in probes}


def grouped_probes(exp, cache, probes, candidates):
    """Return screening results with an explicit batch-geometry change.

    Cache rows are ordered candidate-major. Only probes with matching query
    and answer lengths share a batch, which avoids padding the state.
    """
    groups = defaultdict(list)
    for label, query, expected in probes:
        if not query or not expected:
            raise ValueError("Grouped probes require nonempty query and target tokens.")
        groups[len(query), len(expected)].append((label, query, expected))
    results = {}
    for (query_length, answer_length), group in groups.items():
        width = len(group)
        if width == 1:
            label, query, expected = group[0]
            results[label] = generate_batch(exp, query, exp.repeat_cache(cache, 1), expected, candidates)
            continue
        current = exp.repeat_cache(cache, width)
        queries = torch.tensor([query for _, query, _ in group], device=exp.device).repeat(candidates, 1)
        expected = torch.tensor([answer[0] for _, _, answer in group], device=exp.device).repeat(candidates)
        for position in range(query_length):
            output = exp.step(queries[:, position:position + 1], current)
            current = output.past_key_values
        logits = output.logits[:, -1].float()
        values, indices = logits.topk(2, dim=-1)
        margins = logits.gather(1, expected[:, None]).squeeze(1) - torch.where(
            indices[:, 0] == expected, values[:, 1], values[:, 0]
        )
        token = logits.argmax(dim=-1, keepdim=True)
        generated = [token]
        for _ in range(answer_length - 1):
            output = exp.step(token, current)
            current = output.past_key_values
            token = output.logits[:, -1].argmax(dim=-1, keepdim=True)
            generated.append(token)
        tokens = torch.cat(generated, dim=1).tolist()
        scores = margins.tolist()
        for offset, (label, _, answer) in enumerate(group):
            results[label] = [{"tokens": tokens[i], "first_margin": scores[i], "exact": tokens[i] == answer}
                              for i in range(offset, candidates * width, width)]
    return {label: results[label] for label, _, _ in probes}


def verified_candidates(exp, cache, targets, guards, candidates, eligible, required_guards):
    """Check exact outputs in original batch shape, stopping when no edit survives."""
    remaining = set(eligible)
    executed = 0
    for label, query, expected in (*targets, *guards):
        if not remaining:
            break
        if label in required_guards and not remaining.intersection(required_guards[label]):
            continue
        reads = generate_batch(exp, query, exp.repeat_cache(cache, 1), expected, candidates)
        executed += 1
        remaining = {i for i in remaining if reads[i]["exact"]
                     or (label in required_guards and i not in required_guards[label])}
    return tuple(sorted(remaining)), executed
