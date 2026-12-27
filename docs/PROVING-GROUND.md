# Proving ground — plato-fleet-graph 0.2.0

Measured 2026-12-26 (Crew D math-crate sweep), fresh clone of the default branch.

- Host: ProArt (eileen, WSL2),AMD Ryzen AI 9 HX 370 w/ Radeon 890M, RTX 4050 present (CPU crate; GPU unused)
- Toolchain: cargo 1.93.1 (083ac5135 2025-12-15) (built from a source tarball), CARGO_BUILD_JOBS=2
- `cargo test`: 18 tests passed, 10.1s wall (shared target dir, deps warm)
- `cargo clippy --all-targets -- -D warnings`: clean
- `cargo fmt --check`: clean
- CI on the default branch: green at merge time (see repo Actions)

Reproduce: `cargo test && cargo clippy --all-targets -- -D warnings && cargo fmt --check`
