import { writeFile } from 'node:fs/promises';
import { scenes } from '../src/platform/scenes.ts';

const rows = scenes.map((scene) => `| [${scene.title}](http://127.0.0.1:4173/tour/${scene.id}) | ${scene.question} | ${scene.scope} |`);
const text = [
  '# Tour and example registry',
  '',
  'Generated from the web scene registry. Run `pnpm --filter visuaml-client run docs:scenes` after editing it.',
  '',
  '| Chapter | Question | Scope |',
  '| --- | --- | --- |',
  ...rows,
  '',
].join('\n');
await writeFile(new URL('../../docs/unified-platform-scenes.md', import.meta.url), text);
