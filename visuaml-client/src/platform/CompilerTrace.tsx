import { useState } from 'react';
import archive from '../../voxel-replay/evidence/dependent-synthesis-v65/outcomes.json';

const evidenceUrl = new URL('../../voxel-replay/evidence/dependent-synthesis-v65/outcomes.json', import.meta.url).href;
const proofsUrl = new URL('../../voxel-replay/evidence/dependent-synthesis-v65/proofs.json', import.meta.url).href;
const stages = ['Staged program', 'Fused program', 'Fault injection'];

export function CompilerTrace() {
  const [example, setExample] = useState(0);
  const [step, setStep] = useState(0);
  const record = archive.examples[example];
  const witness = record.checks.find((check) => check.n === 1);
  if (!witness) return <p role="alert">This example is missing its one-record check.</p>;
  return <section className="vm-card">
    <div className="vm-controls">
      <label>Recorded case <select value={example} onChange={(event) => setExample(Number(event.target.value))}>
        {archive.examples.map((entry, index) => (
          <option key={index} value={index}>{entry.task.replace(/_/g, ' ')} · {entry.keys.length} lanes · case {entry.case + 1}</option>
        ))}
      </select></label>
      <label>Stage <select value={step} onChange={(event) => setStep(Number(event.target.value))}>
        {stages.map((name, index) => <option key={name} value={index}>{name}</option>)}
      </select></label>
    </div>
    <div className="vm-actions" aria-label="Recorded lane coefficients">{record.keys.map((key, index) => (
      <code key={index} className="vm-lane">Lane {index + 1} · {key}</code>
    ))}</div>
    <p aria-live="polite">{step === 2
      ? `Rejected. First changed output byte at offset ${record.incorrect_first_byte}.`
      : `One input record retired ${witness.steps[step]} source instructions and matched the archived output page.`}</p>
    <p className="vm-hash">Program SHA-256 <code>{record.hashes[step]}</code></p>
    {step < 2 && <p className="vm-hash">Output page SHA-256 <code>{witness.page}</code></p>}
    <p><a href={evidenceUrl}>Replay outcomes</a> · <a href={proofsUrl}>Proof records</a></p>
  </section>;
}
