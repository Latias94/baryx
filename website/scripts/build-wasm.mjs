import { execFileSync } from 'node:child_process';
import { copyFileSync, existsSync, mkdirSync, readdirSync, rmSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
import { resolve } from 'node:path';

const root = resolve(fileURLToPath(new URL('../../', import.meta.url)));
const target = resolve(process.env.CARGO_TARGET_DIR || resolve(root, 'website/wasm-demo/target'));
const triple = 'wasm32-unknown-unknown';
// Stripping symbols alone leaves absolute source locations in panic messages.
const flags = process.env.CARGO_ENCODED_RUSTFLAGS?.split('\x1f')
  ?? process.env.RUSTFLAGS?.split(/\s+/).filter(Boolean) ?? [];
flags.push('--remap-path-prefix=' + homedir() + '=/home',
  '--remap-path-prefix=' + (process.env.CARGO_HOME || resolve(homedir(), '.cargo')) + '=/cargo',
  '--remap-path-prefix=' + root + '=/baryx');
execFileSync('cargo', ['build', '--locked', '--manifest-path', 'website/wasm-demo/Cargo.toml',
  '--target', triple, '--target-dir', target, '--release'], {
  cwd: root, stdio: 'inherit', env: { ...process.env, CARGO_ENCODED_RUSTFLAGS: flags.join('\x1f') },
});
const output = resolve(root, 'website/public');
mkdirSync(resolve(output, 'wasm'), { recursive: true });
copyFileSync(resolve(target, triple, 'release/baryx_demo.wasm'), resolve(output, 'wasm/baryx_demo.wasm'));

const source = resolve(root, 'docs/assets/gifs');
const dest = resolve(output, 'gifs');
mkdirSync(dest, { recursive: true });
const gifs = (dir) => readdirSync(dir).filter(name => name.endsWith('.gif'));
for (const name of gifs(dest)) rmSync(resolve(dest, name));
if (existsSync(source)) {
  for (const name of gifs(source)) copyFileSync(resolve(source, name), resolve(dest, name));
}
