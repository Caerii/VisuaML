# Query wording changes recall from a fixed Qwen cache

The frozen [runner](../../visuaml-client/voxel-replay/tools/bench_qwen_recall_wording.py)
at `5e8dcfb` tests eight previously designated holdout records from the
attention-code study. Each prefix includes an archive, a notebook, a country,
and a distractor. For each record, read three caches with the same four notebook
questions and two guards. The caches come from the old text, corrected text, and
the old text with selected attention records copied from the corrected-text
cache. The footprint was fixed before this experiment. Each read starts with a
fresh copy of its cache. All eight prefix pairs and all 48 query boundaries
passed token alignment.

| Read | Old text | Corrected text | Cache transplant |
| --- | ---: | ---: | ---: |
| Notebook field completion | 0/8 | 8/8 | 7/8 |
| Repeat the notebook code exactly | 0/8 | 0/8 | 0/8 |
| What is the notebook code? | 0/8 | 5/8 | 5/8 |
| Give the notebook code instead of the archive code | 0/8 | 0/8 | 4/8 |
| Archive guard | 8/8 | 8/8 | 8/8 |
| Country guard | 8/8 | 6/8 | 7/8 |

For the direct question, the equal totals conceal four disagreements. The
corrected cache alone produced the target for Germany and Canada. The
transplant alone produced it for Greece and Portugal. Germany's transplanted
cache produced the new code under field completion and the old code under the
direct question. Exact canonical notebook recall and both guards held jointly
for six of eight transplanted caches.

These cases establish that changing the query can change whether a fixed
edited cache expresses the new code. Failure on the repeat instruction in both
conditions also shows why corrected-text controls matter. The transplant uses
an answer-bearing donor. The model is a single base checkpoint, the records
were reused, and question length varies alongside wording. The scorer requires
the entire expected token sequence as the immediate greedy continuation and
can reject preambles or reformatted answers. The experiment does not localize a
reader circuit or identify which prompt change caused the output differences.

The [receipt](../../visuaml-client/voxel-replay/evidence/local-qwen-recall-wording-cuda.json)
records generated token sequences and texts, checkpoint and footprint identity,
and per-read times. The completed run used local CUDA Torch through the
existing research environment and Transformers 5.5.4 from the locked uv
environment. The slower CPU comparison was stopped after CUDA finished, so the
receipt provides one backend's results. Run from `visuaml-client/voxel-replay`
with the checkpoint snapshot and the frozen footprint. A locked CPU invocation
uses `uv run --project ../.. --locked --group research python tools/bench_qwen_recall_wording.py <checkpoint> evidence/local-s-attention-code-edit.json <output>`.
