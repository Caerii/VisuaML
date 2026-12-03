"""Compare protected-address writes with the existing verified fast-weight repair."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
import bench_hybrid_long_version_stream as stream
from bench_hybrid_refinement_gate import logits
from train_hybrid_editable_memory import DOSES,SEEDS,HybridMemory,episode
from visuaml.fast_weights.algebra import protected_edit

STREAMS=24; WRITES=8; TOUCHED=3; RECORDS=14; SEED_OFFSET=6381275


def clipped_protected_matrix(query,residual,guards,dose):
    edit=protected_edit(query,residual,guards)
    if edit.matrix is None:return None,edit
    norm=float(np.linalg.norm(edit.matrix))
    return edit.matrix*min(1.,dose/norm) if norm else edit.matrix,edit


@torch.no_grad()
def protected_patch(model,source,offset,slot,wanted,calibration,counts):
    started=perf_counter()
    address=source.address[0];q=address[slot]
    guards=address[torch.arange(len(address))!=slot]
    current=(q@(source.recurrent[0]+offset[0]))
    target=F.one_hot(wanted[slot],source.facts.shape[-1]).float()
    residual=target-current
    q_np=q.double().numpy();g_np=guards.double().numpy();res_np=residual.double().numpy()
    exact=protected_edit(q_np,res_np,g_np)
    counts['protected_solves']+=1
    counts['solver_seconds']+=perf_counter()-started
    if exact.matrix is None:
        counts['protected_infeasible']+=1
        return None
    norm=float(np.linalg.norm(exact.matrix));cal=torch.cat((source.address,calibration))
    for dose in DOSES:
        scaled=exact.matrix*(min(1.,dose/norm) if norm else 1.)
        delta=torch.from_numpy(scaled).to(dtype=offset.dtype).unsqueeze(0)
        if float(delta.norm())>dose+1e-5:raise RuntimeError('protected edit exceeded cap')
        guard_error=float((guards@delta[0]).abs().max())
        counts['max_guard_error']=max(counts['max_guard_error'],guard_error)
        if guard_error>1e-5:raise RuntimeError('source protected reads changed')
        candidate=offset+delta
        native=logits(model,source,cal,candidate[0]).argmax(-1)
        counts['candidate_doses']+=1;counts['verification_reads']+=len(cal)*RECORDS
        if bool(native.eq(wanted).all()):return candidate
    return None


@torch.no_grad()
def run(checkpoint):
    torch.set_num_threads(1)
    weights=torch.load(checkpoint,map_location='cpu',weights_only=True)
    old_patch=stream.patch;old_writes=stream.WRITES;old_touched=stream.TOUCHED
    stream.WRITES=WRITES;stream.TOUCHED=TOUCHED
    aggregate={name:Counter() for name in ('rank_one','protected','rebuild','retrieval')};per_seed=[]
    try:
        for seed in SEEDS:
            model=HybridMemory().eval();model.load_state_dict(weights[f'{seed}:cross_context'])
            rng=torch.Generator().manual_seed(seed+SEED_OFFSET)
            summaries={name:Counter() for name in aggregate}
            for trial in range(STREAMS):
                item=episode(rng,RECORDS,.65,batch=1)
                initial,events,store=stream.fixture(item,rng)
                names=list(aggregate);names=names[trial%len(names):]+names[:trial%len(names)]
                for name in names:
                    stream.patch=protected_patch if name=='protected' else old_patch
                    policy='repair_rebuild' if name in ('rank_one','protected') else name
                    row=stream.read_stream(model,item,initial,events,store,policy)
                    for field in ('max_offset_norm','max_guard_error'):
                        value=row.pop(field,0.)
                        summaries[name][field]=max(summaries[name][field],value)
                    summaries[name].update(row)
            for name,counts in summaries.items():
                record={'seed':seed,'policy':name,**dict(counts)};per_seed.append(record)
                for k,v in counts.items():
                    if k in ('max_offset_norm','max_guard_error'):aggregate[name][k]=max(aggregate[name][k],v)
                    else:aggregate[name][k]+=v
            print(f'Completed checkpoint {seed}',flush=True)
    finally:
        stream.patch=old_patch;stream.WRITES=old_writes;stream.TOUCHED=old_touched
    return {'checkpoint_sha256':sha256(checkpoint.read_bytes()).hexdigest(),
      'source_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
      'stream_source_sha256':sha256(Path(stream.__file__).read_bytes()).hexdigest(),
      'torch':torch.__version__,'numpy':np.__version__,'device':'cpu','seed_offset':SEED_OFFSET,
      'streams_per_seed':STREAMS,'seeds':SEEDS,'writes':WRITES,'touched_records':TOUCHED,
      'records':RECORDS,'doses':DOSES,'aggregate':{k:dict(v) for k,v in aggregate.items()},'per_seed':per_seed}

if __name__=='__main__':
    p=ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path);p.add_argument('output',type=Path)
    a=p.parse_args();a.output.write_text(json.dumps(run(a.checkpoint),indent=2,allow_nan=False)+'\n',encoding='utf8')
