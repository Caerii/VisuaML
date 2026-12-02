# VisuaML × Brain-Score on Natural Stories

**Result.** The pilot reproduced a native context intervention. The reading-time endpoint remains inconclusive in both checkpoints because clean surprisal did not meet the primary held-out prediction prerequisite.

## Official compatibility and alignment

The pinned public `Futrell2018-pearsonr` benchmark completed with distilgpt2 revision `2290a62682d06624634c1f46a6ad5be0f47f38aa`. The printed raw Pearson score was **0.35291977**, the ceiling **0.85804302**, and the normalized score **0.41130777**. This is a local compatibility result for the pinned package assembly. The injected clean helper exactly matched the default helper on an eight-position repeated-word fixture.

The official Windows sequence needed Python 3.11 for the pinned xarray, a local BrainIO cache seeded with the published SHA-1-verified HTTPS payload, and Torch imported before the benchmark packages. Initial runs produced a 404 in the boto fetch path and a Torch DLL initialization error. The unmodified benchmark calculation then ran. The custom subject adapter returned 64 presentation-indexed bit-surprisal scores on one story and rejected reordered IDs.

The packaged assembly matches the corrected displayed word strings at **10,256/10,256** positions. Its trial values differ. Of **848,768** nonmissing packaged RTs, **110,496** join the corrected release at the same story, reader, and position with exactly the same RT. Shifting the packaged position forward by one yields **778,521** exact matches. Story 3 showed a mixture of same-position and shifted matches. The scientific run uses the corrected source, independently reproduced from both raw batches with **848,875** retained trials. The May 2025 release moves the ordinary raw offset to one and the late Story 3 offset to two while dropping the blank raw token at position 231. Applying the archived R source verbatim would have used the older offsets. [Natural Stories correction](https://github.com/languageMIT/naturalstories/tree/4700daad696e942f5aba23c957a7423d0de66612) · [Official benchmark](https://www.brain-score.org/benchmark/language/132)

## Corrected-data benchmark

The frozen protocol sampled 640 words, 64 from each story. It scored 52,723 quality-filtered trials from 180 readers. Qwen2.5‑0.5B is primary. GPT‑2 is the prespecified model check. SVD, output-aware directions, and context cutoffs are re-fit on nine stories before each test on the tenth. Every arm uses the same reading-time coefficients. [Protocol](NATURAL_STORIES_PROTOCOL.md)

| Paired effect, 95% interval | Qwen primary | GPT-2 cross-check |
| --- | ---: | ---: |
| Clean incremental RT gain, log-ms MSE | 0.0000421 [−0.0001376, 0.0002217] | 0.0000799 [−0.0000996, 0.0002594] |
| Output-aware minus structured RT impairment, after the 10% threshold | −0.00000546 [−0.00002206, 0.00001114] | −0.00000722 [−0.00002735, 0.00001291] |
| Output-aware minus clean, native context subset, bits | 0.1058 [−0.0153, 0.2269] | 0.1475 [0.0829, 0.2120] |
| Output-aware minus structured, native context subset, bits | 0.0680 [−0.0462, 0.1823] | 0.1302 [0.0699, 0.1905] |
| Output-aware minus isotropic, native context subset, bits | 0.0815 [−0.0431, 0.2062] | 0.1386 [0.0730, 0.2041] |

Both models passed the manipulation prerequisite. Donor context raised surprisal on the cross-fitted context-sensitive subset. Full interchange reduced donor KL. GPT‑2 cleared the matched native word-prediction gates. Qwen did not clear them. The change at the donor seam was substantial, averaging 12.94 bits for Qwen and 10.88 for GPT‑2, which leaves altered coherence as a plausible contributor. The native rescue, alternate RT bounds, joint reader/story resampling and damage-dose controls are retained in the receipt. The human gate is inconclusive under the prespecified protocol. The human readers received the original stimuli.

All 640 items per checkpoint passed the two identity shams, earlier-context invariance and cleanup checks. The edit changed later-subtoken outputs on 96 Qwen words and 101 GPT‑2 words. All matched draws use the same SVD norm on each row. A second CUDA run of Qwen was byte-identical. The GPT‑2 replay stayed within the prespecified numerical tolerance, with maximum difference 0.0000434 bits and unchanged gate decisions. The independent loss audit reconstructed per-story MSE from private reader totals.

## Local reproduction

The public corpus is licensed CC BY-NC-SA 4.0. The private stimulus/token manifests, native trial predictions, reader-level summaries, and exclusion ledgers stay outside Git. The committed receipt contains hashes and aggregate evidence. Pin the corpus and the two Brain-Score repos to the receipt IDs and use `natural_stories/locks/` from the research worktree. Use PyTorch's cu128 index for the research lock and CPU index for the official lock. Seed `BRAINIO_HOME/381ccc8038fbdb31235b5f3e1d350f359b5e287f/assy_Futrell2018.nc` with the checksum-verified public payload. Set `HF_HUB_OFFLINE=1` after caching checkpoint contents. The official documented CLI was tried. The successful route used the public benchmark API, with an early Torch import. From `visuaml-client/voxel-replay`:

```powershell
python -m natural_stories.prepare DATA/naturalstories DATA/run
python -m natural_stories.predict DATA/run qwen
python -m natural_stories.predict DATA/run gpt2
python -m natural_stories.score DATA/run
python -m natural_stories.seam DATA/run
python -m natural_stories.prepare DATA/naturalstories DATA/replay
python -m natural_stories.predict DATA/replay qwen
python -m natural_stories.predict DATA/replay gpt2
python -m natural_stories.score DATA/replay
python -m natural_stories.audit DATA/run DATA/replay
# From the official environment
python -m natural_stories.audit_packaged DATA/naturalstories DATA/futrell-packaged.nc DATA/run/packaged-audit.json
python -m natural_stories.smoke DATA/run/official.json
```

The native output and instruction-subspace receipts cited at `a070387` were unchanged at the experiment base `99212c3`. The present endpoint extends those first-token tests to observed whole words. A confirmatory full-corpus run, independent Provo replication and Pereira neural pilot are separate studies. [Aggregate evidence](../visuaml-client/voxel-replay/evidence/local-natural-stories-reading.json)
