# Baryx documentation

Use Node 22, npm and the repository's pinned Rust toolchain. Run these commands in this directory.

```sh
rustup target add wasm32-unknown-unknown
npm ci
npm run build
npm run test:wasm
npm run test:docs
npm run preview
```

Open the preview at the printed origin under `/baryx/`. Use `npm run dev` while editing MDX. Both the dev and production commands build the isolated Rust crate and sync optional GIFs. After editing Rust, run `npm run build:wasm` again and reload. Cargo uses `CARGO_TARGET_DIR` when set and otherwise builds in `wasm-demo/target`. The copied module, GIFs, generated tutorial tests and Astro output are ignored.

The Pages workflow adds the workspace Rustdoc tree to `dist/api/` after the static build. To preview the API locally, run `cargo doc --locked --workspace --no-deps --all-features` from the repository root and copy the contents of the Cargo output's `doc` directory into `website/dist/api/`. A reusable workflow call defaults to `ci_only: true` and skips all publishing steps.

## Browser boundary

The module has no imports. One instance owns one scene. Calls that change simulation state return 1 for success or 0 for rejection. A step advances 1/60 s. Capture and restore include the simulation tick, world and controller state. The camera stays in the renderer. The two digest words represent the first eight bytes of the exact BLAKE3 fingerprint in big-endian display order.

`render_debug(flags, yaw, pitch, distance)` emits world coordinates. Bits 0, 1 and 2 add contacts, AABBs and the BVH. Read the pointers as byte offsets into exported memory. Each line has six f32 coordinates followed by a packed RGBA u32. A point has three f32 coordinates, an f32 pixel diameter and a packed RGBA u32. Counts refer to records. Recreate typed-array views after any call that can grow memory.

`spawn_object(x, y)` uses offsets from the viewport center divided by focal length, positive Y upward. The 2D scene constrains the insertion point to the container. The 3D scenes aim along the last rendered camera direction. The playground limits each scene to 160 rigid bodies.

## Content checks

`npm run test:docs` extracts Rust blocks into an isolated test package under `.astro/`. It type-checks helper functions and runs blocks containing `fn main()` as tests against the checkout. Use one self-contained example per Rust block. The gallery checks for example source files during the build, and the preview component substitutes an inline SVG when a GIF is absent.
