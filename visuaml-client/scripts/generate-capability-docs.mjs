import { readFile, readdir, writeFile } from 'node:fs/promises';

const root = new URL('../../', import.meta.url);
const registry = JSON.parse(await readFile(new URL('visuaml-client/backend/visuaml/capabilities.v1.json', root), 'utf8'));
const inventory = [];
for (const [label, path] of [
  ['Replay release examples', 'visuaml-client/voxel-replay/release/examples/'],
  ['Voxel replay evidence', 'visuaml-client/voxel-replay/evidence/'],
  ['Backend examples', 'visuaml-client/backend/examples/'],
]) {
  const entries = await readdir(new URL(path, root), { withFileTypes: true });
  const names = entries.filter((entry) => !entry.name.startsWith('.') && entry.name !== '__pycache__')
    .map((entry) => entry.name).sort();
  inventory.push(`### ${label}`, '', ...names.map((name) => `- [${name}](../${path}${name})`), '');
}
const sections = registry.examples.flatMap((example) => [
  `### ${example.title}`, '', example.question, '', example.scope, '',
  `[Source](../${example.source})`, '',
  '~~~bash', example.recipe, '~~~', '',
]);
const doc = ['# Executable examples', '', 'Generated from the capability registry and research fixture directories.', '',
  '## Promoted recipes', '', ...sections, '## Fixture inventory', '',
  'These source paths form the candidate inventory for future promotion into the executable catalog.', '', ...inventory].join('\n');
const target = new URL('docs/EXECUTABLE_EXAMPLES.md', root);
if (process.argv.includes('--check')) {
  if (await readFile(target, 'utf8') !== doc) throw new Error('Executable example documentation is stale');
} else {
  await writeFile(target, doc);
}
