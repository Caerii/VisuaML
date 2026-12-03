"""Replay the verified refinement gate with selectively refreshed seeds."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import torch

from bench_factual_acquisition import joint
from bench_prospective_factual_refinement import HELD, SENTINEL, clock, evaluate, probe, refine, verified
from bench_selective_guard_refresh import fit
from qwen_attention_code_edit import Site, code_records
from qwen_attention_write_transfer import CONTEXTS, context, unchanged
from qwen_reversible_attention import selected_cache
from trace_qwen_memory_edit import Experiment


def run(a):
    torch.set_num_threads(2)
    original = a.reference.read_bytes()
    baseline = json.loads(original)
    frozen = a.footprint.read_bytes()
    layout = json.loads(frozen)
    tokenizer = sha256((a.checkpoint / "tokenizer.json").read_bytes()).hexdigest()
    if any((x["checkpoint"],x["tokenizer_sha256"]) != (a.checkpoint.name,tokenizer)
           for x in (baseline,layout)):
        raise ValueError("Inputs use a different checkpoint or tokenizer.")
    if (baseline["footprint_sha256"] != sha256(frozen).hexdigest()
            or tuple(baseline["heldout_texts"]) != HELD or baseline["sentinel"] != SENTINEL):
        raise ValueError("Pipeline comparison must match the reference probes and footprint.")
    sites = tuple(Site(x["layer"],x["head"],x["region"],tuple(x["fields"]))
                  for x in layout["selected_before_pruning"])
    records = code_records(sites)
    exp = Experiment(a.checkpoint,a.device)
    exp.model.set_attn_implementation("eager")
    exp.model.requires_grad_(False)
    positions = [(s.layer,s.head) for s in sites]
    watched = {exp.layers[layer].self_attn:(i,head) for i,(layer,head) in enumerate(positions)}
    acquisition_raw = a.acquisition.read_bytes()
    acquisition = json.loads(acquisition_raw)
    if (acquisition["checkpoint"],acquisition["tokenizer_sha256"]) != (a.checkpoint.name,tokenizer):
        raise ValueError("Diagnostic case uses a different checkpoint or tokenizer.")
    if acquisition["footprint_sha256"] != sha256(frozen).hexdigest():
        raise ValueError("Diagnostic case uses a different footprint.")
    cases = [(ref["fixture"],ref) for ref in baseline["rows"]
             if ref["fixture"][0] in ("Norway","Portugal")]
    italy = next(row["fixture"] for row in acquisition["rows"] if row["fixture"][0] == "Italy")
    cases.append((italy,None))
    rows = []
    for fixture,ref in cases:
        case,old = context(exp,fixture,*CONTEXTS[0][1:])
        started = clock(exp)
        with torch.no_grad():
            base = exp.prefill(case[1][0])
        if not unchanged(probe(exp,base,case)["reads"],old):
            raise ValueError("The direct clean read changed since the reference.")
        point,fit_receipt = fit(exp,base,records,case,"selective_refresh")
        stage = selected_cache(exp,base,records,case,point)
        direct = probe(exp,stage,case)
        acquire = clock(exp)-started
        selected = base
        sentinel = None
        refit = None
        if joint(direct):
            selected = stage
            sentinel = probe(exp,stage,case,SENTINEL)
            if not verified(sentinel):
                selected,refit = refine(exp,stage,case,positions,watched,direct,sentinel)
        elapsed = clock(exp)-started
        held = evaluate(exp,case,{"pipeline":selected,"seed":stage if joint(direct) else base})
        row = {"fixture":fixture,"acquisition":fit_receipt,"seed_direct":direct,
               "sentinel":sentinel,"refinement":refit,"time_to_seed":acquire,
               "pipeline_seconds":elapsed,"holdout":held}
        if ref is not None:
            row.update(reference_seconds=ref["policy_seconds"]["exact_gate"],
                       reference_holdout_joint=sum(joint(x["exact_gate"]) for x in ref["holdout"]))
        rows.append(row)
        print(fixture[0],joint(direct),round(elapsed,2),
              [sum(joint(x[policy]) for x in held) for policy in ("seed","pipeline")],
              "reference",row.get("reference_holdout_joint"),flush=True)
    return {"checkpoint":a.checkpoint.name,"source_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
            "reference_sha256":sha256(original).hexdigest(),
            "acquisition_sha256":sha256(acquisition_raw).hexdigest(),"sentinel":SENTINEL,"heldout":HELD,"rows":rows}


if __name__ == "__main__":
    p=ArgumentParser(description=__doc__)
    for part in ("checkpoint","footprint","reference","acquisition","output"):
        p.add_argument(part,type=Path)
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    a.output.write_text(json.dumps(run(a),indent=2,allow_nan=False)+"\n",encoding="utf8")
