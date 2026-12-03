"""Replay protected fast-weight writes and diagnose exact-read norm costs."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import bench_hybrid_long_version_stream as stream
import bench_protected_hybrid_stream as previous
from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import DOSES,SEEDS,HybridMemory,episode
from visuaml.fast_weights.algebra import protected_edit


def classify(correct,slot):
    """Separate the intended target and all other guards across two charts."""
    keep=torch.arange(correct.shape[-1])!=slot
    return {'source_target':bool(correct[0,slot]),'calibration_target':bool(correct[1,slot]),
            'source_guards':bool(correct[0,keep].all()),'calibration_guards':bool(correct[1,keep].all())}


@torch.no_grad()
def run(checkpoint,prior_path):
    torch.set_num_threads(1);prior=json.loads(prior_path.read_text(encoding='utf8'))
    if prior['checkpoint_sha256']!=sha256(checkpoint.read_bytes()).hexdigest():raise ValueError('checkpoint differs from prior')
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    old_patch=stream.patch;old_writes=stream.WRITES;old_touched=stream.TOUCHED
    stream.WRITES=previous.WRITES;stream.TOUCHED=previous.TOUCHED
    records=[];summaries=[];max_identity_error=0.
    try:
        for seed in SEEDS:
            model=HybridMemory().eval();model.load_state_dict(weights[f'{seed}:cross_context'])
            rng=torch.Generator().manual_seed(seed+previous.SEED_OFFSET)
            totals={'joint':0,'prefills':0,'committed_latent':0,'failed_patch':0,'verification_reads':0}
            for trial in range(previous.STREAMS):
                item=episode(rng,previous.RECORDS,.65,batch=1)
                initial,events,store=stream.fixture(item,rng)
                def audited(model,source,offset,slot,wanted,calibration,counts):
                    nonlocal max_identity_error
                    address=source.address[0];q=address[slot];guards=address[torch.arange(len(address))!=slot]
                    residual=F.one_hot(wanted[slot],source.facts.shape[-1]).float()-(q@(source.recurrent[0]+offset[0]))
                    edit=protected_edit(q.double().numpy(),residual.double().numpy(),guards.double().numpy())
                    counts['protected_solves']+=1
                    if edit.matrix is None:
                        counts['protected_infeasible']+=1
                        records.append({'seed':seed,'trial':trial,'slot':slot,'infeasible':True})
                        return None
                    exact_norm=float(np.linalg.norm(edit.matrix));formula=float(np.linalg.norm(residual.double().numpy())/edit.residual_address) if edit.residual_address else 0.
                    max_identity_error=max(max_identity_error,abs(exact_norm-formula))
                    cal=torch.cat((source.address,calibration));candidates=[];first=None
                    for i,dose in enumerate(DOSES):
                        delta=torch.from_numpy(edit.matrix*(min(1.,dose/exact_norm) if exact_norm else 1.)).to(offset.dtype).unsqueeze(0)
                        candidate=offset+delta
                        score=logits(model,source,cal,candidate[0]).argmax(-1)
                        correct=score.eq(wanted);parts=classify(correct,slot)
                        passed=bool(correct.all())
                        candidates.append({'dose':dose,'passed':passed,**parts})
                        if first is None:
                            counts['candidate_doses']+=1;counts['verification_reads']+=len(cal)*previous.RECORDS
                            if passed:first=(i,candidate)
                    records.append({'seed':seed,'trial':trial,'slot':slot,'infeasible':False,
                      'protected_rank':edit.protected_rank,'free_address_norm':edit.residual_address,
                      'desired_residual_norm':float(residual.norm()),'exact_min_norm':exact_norm,
                      'minimum_exceeds_max_cap':exact_norm>max(DOSES)+1e-6,
                      'first_accepted_index':None if first is None else first[0],'candidates':candidates})
                    return None if first is None else first[1]
                stream.patch=audited
                counts=stream.read_stream(model,item,initial,events,store,'repair_rebuild')
                for key in totals:totals[key]+=int(counts.get(key,0))
            original=next(r for r in prior['per_seed'] if r['seed']==seed and r['policy']=='protected')
            for key,value in totals.items():
                if value!=int(original.get(key,0)):raise RuntimeError(f'prior replay differs for seed {seed}, {key}: {value} vs {original.get(key,0)}')
            summaries.append({'seed':seed,**totals});print(f'Reproduced checkpoint {seed}',flush=True)
    finally:
        stream.patch=old_patch;stream.WRITES=old_writes;stream.TOUCHED=old_touched
    if max_identity_error>1e-7:raise RuntimeError('minimum norm identity mismatch')
    return {'checkpoint_sha256':sha256(checkpoint.read_bytes()).hexdigest(),'prior_sha256':sha256(prior_path.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'torch':torch.__version__,'numpy':np.__version__,
      'device':'cpu','doses':DOSES,'max_minimum_norm_identity_error':max_identity_error,
      'per_seed':summaries,'records':records}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('prior',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint,a.prior),indent=2,allow_nan=False)+'\n',encoding='utf8')
