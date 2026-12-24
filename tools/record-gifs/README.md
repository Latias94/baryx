# Record the Baryx showcase

Use the pinned Rust toolchain, Python 3.9+ and Pillow 11 or newer. From the repository root, run

```sh
python -m pip install "Pillow>=11"
python tools/record-gifs/render.py
```

Pass one or more scene names to regenerate a subset, for example
`python tools/record-gifs/render.py character-stairs rollback-replay`.
The script replaces the matching files in `docs/assets/gifs/`. Cargo uses the recorder's
own workspace and lockfile. No window, GPU, display server or video encoder is required.

## How the recording works

- Rust advances the real worlds at 60 Hz (120 Hz for ragdolls), sampling at 20 Hz.
  `DebugDraw2d` and `DebugDraw3d` emit lines and markers in world units. Output goes
  directly to Python. The frame header carries the simulated tick, body count and status.
- The virtual character drives a kinematic capsule proxy. The ragdoll view draws joint
  anchors and adds a host balance spring to the right pelvis after the fall. Coral dots
  mark contact witnesses. The precision view submits the same absolute target to two
  kinematic boxes, then subtracts a 50 km camera origin before converting to pixels.
- The replay captures at tick 24, records a reference impulse, restores and reverses
  the impulse, then restores and repeats the reference input. Full exact-state hashes
  must diverge and then match at each sample. Only the prefixes appear in the GIF.
- Pillow projects the geometry onto a 3× canvas and downsamples to 480 × 300 using
  area averaging. A shared palette and delta frames keep the files compact. Fonts
  fall back from Arial Bold to DejaVu Sans Bold and then Pillow's default font.
  Consequently, byte sizes can vary by environment.

To inspect the primitive stream, run
`cargo run --locked --release --manifest-path tools/record-gifs/Cargo.toml -- pyramid-3d`.
The scene-specific coloring assumes the current box, circle and capsule edge counts
and the parent-first order of the humanoid preset.
