import { mkdirSync, readFileSync, readdirSync, writeFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

// Keep the published Rust blocks executable without changing the root workspace.
const website = fileURLToPath(new URL('../', import.meta.url));
const dir = resolve(website, '.astro/snippets');
const docs = resolve(website, 'src/content/docs');
mkdirSync(resolve(dir, 'src'), { recursive: true });
writeFileSync(resolve(dir, 'Cargo.toml'), [
  '[package]', 'name = "baryx-tutorials"', 'version = "0.0.0"', 'edition = "2024"',
  '[workspace]', '[dependencies]',
  'baryx = { path = "../../..", features = ["character", "vehicle", "ragdoll", "softbody", "vhacd", "articulation", "f64-world"] }',
  'verim = { path = "../../../crates/verim" }',
].join('\n'));
const modules = ['#![allow(dead_code)]'];
const seen = new Set();
const collect = (file, label) => {
  if (seen.has(file)) return;
  seen.add(file);
  const text = readFileSync(file, 'utf8');
  for (const [, code] of text.matchAll(/```rust\r?\n([\s\S]*?)```/g)) {
    modules.push('mod ' + label + '_' + modules.length + ' {\n' +
      code.replace(/^fn main\(/m, '#[test]\nfn example(') + '\n}');
  }
  for (const [, rel] of text.matchAll(/^\s*import\b[^'"]*from\s+['"](\.[^'"]+\.md)['"]/gm)) {
    const target = resolve(file, '..', rel);
    collect(target, label + '_inc');
  }
};
for (const name of readdirSync(docs, { recursive: true }).sort()) {
  if (!name.endsWith('.mdx')) continue;
  const label = name.slice(0, -4).replace(/[^a-z0-9]/g, '_');
  collect(resolve(docs, name), label);
}
if (modules.length < 2) throw Error('No Rust examples found');
writeFileSync(resolve(dir, 'src/lib.rs'), modules.join('\n'));
console.log('Checking ' + (modules.length-1) + ' Rust snippets');
execFileSync('cargo', ['test', '--lib', '--manifest-path', resolve(dir, 'Cargo.toml')], {
  cwd: website, stdio: 'inherit',
});
