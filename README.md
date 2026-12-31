# checkpoint-plan-dsl

Strict, deterministic, offline Rust compiler and independent layout verifier for checkpoint shard, cast, and byte-alignment planning.

- **Edition:** Rust 2021 (`rust-version = "1.85"`, oldest verified offline Rust toolchain; raised from `1.80` in `v0.1.0`)
- **Zero external crates:** `[dependencies]` and `[dev-dependencies]` are empty (`std` only)
- **Memory safety:** `#![forbid(unsafe_code)]` in library and binary crate roots
- **Checked arithmetic:** Checked 64-bit layout math (`u64::checked_add`/`checked_mul`) and `[profile.release] overflow-checks = true`; independent `u128` verifier oracle

## CLI Usage

```text
checkpoint-plan-dsl compile --plan <path|-> --inventory <path|-> [--inventory-format <json|tsv>] [-o <path>]
checkpoint-plan-dsl verify  --plan <path|-> --inventory <path|-> --compiled <path|-> [--inventory-format <json|tsv>]
```

- Exit `0`: success (`compile` emits canonical 2-space JSON plan; `verify` emits verification receipt JSON).
- Exit `1`: semantic, bijection, cast, arithmetic-overflow, budget-overflow, or verification mismatch error (empty `stdout`, canonical JSON error on `stderr`).
- Exit `2`: CLI usage (including non-UTF-8 arguments via `args_os()`), I/O, resource-limit, syntax/parse, or unsupported-version error (empty `stdout`, canonical JSON error on `stderr`).
- At most one input flag may be `-` (`stdin`). `--inventory -` requires explicit `--inventory-format`.
- `-o <path>` writes via an exclusively created sibling temp file (`OpenOptions::create_new`) and atomically renames into place, refusing directories, special files, and paths aliasing an input file.

## `.shardplan` Grammar Summary (Version 1)

Strict 4-section ordering with `#` comments (standalone or inline) and LF / CRLF line endings:

```text
version 1
default align=4096 end_align=4096 header=0 budget=40960 order=name_asc
shard shard-000 header=512
shard shard-001 header=4096
assign exact:embed.weight shard=shard-000 cast=bf16
assign prefix:layers.1.mlp. shard=shard-001 cast=i8
assign glob:layers.1.*.weight shard=shard-001 cast=f16
```

- Built-in defaults: `align = 4096`, `header = 0`, `order = name_asc`, `budget = None` (required via `default` or `shard`), `end_align = None` (inherits resolved shard `align`).
- Selectors: `exact:<name>`, `prefix:<prefix>`, `glob:<pattern>` (anchored at both ends, `?` single-byte, at most 4 `*` wildcards, iterative two-pointer matcher with no exponential backtracking, bounded by `|P|*|S| + 2*|P| + |S|` steps).
- Strict disjoint partition: every inventory tensor must match exactly one `assign` rule; every `assign` rule must match at least one tensor; every declared shard must receive at least one tensor.

## DType Sizes & 26/38 Cast Policy

Element sizes: `f64 = 8`, `f32 = 4`, `bf16 = 2`, `f16 = 2`, `i32 = 4`, `i16 = 2`, `i8 = 1`, `u8 = 1`.

- **Legal casts (26 = 8 identity + 18 converting):**
  - Float conversions: `f64 -> {f32, bf16, f16}`, `f32 -> {f64, bf16, f16}`, `bf16 -> {f64, f32}`, `f16 -> {f64, f32}`.
  - Layout-reservation quantization casts: `f32 -> i8`, `bf16 -> i8`, `f16 -> i8` (permitted to reserve 1-byte post-training quantized weight storage slots during offline layout planning; auxiliary scale/zero-point synthesis is out of scope for v1).
  - Lossless integer widenings: `i16 -> i32`, `i8 -> {i16, i32}`, `u8 -> {i16, i32}`.
- **Illegal casts (38):** peer 16-bit cross-casts (`bf16 <-> f16`, 2), disallowed float-to-integer casts (`f64 -> i8` and all `float -> {i32, i16, u8}`, 13), unscaled integer-to-float dequantization (`i*/u* -> float`, 16), narrowing integer casts (`i32 -> {i16, i8, u8}` and `i16 -> {i8, u8}`, 5), and sign flips (`i8 <-> u8`, 2).

## Resource Caps & Memory Ceiling

- `.shardplan`: `<= 1 MiB` bytes, `<= 32_768` lines, `<= 1_024` shards, `<= 16_384` rules, `<= 64` `glob:` rules (`<= 4` `*` each).
- Inventory: `<= 16 MiB` bytes, `<= 65_536` tensors, `<= 8` valid shape dims (at most `9` retained during inventory and compiled-JSON parsing before semantic rank validation).
- Compiled JSON (`verify`): `<= 64 MiB` bytes.
- Strict AST-free RFC 8259 JSON parser over bounded in-memory buffers (Pass 1 full syntax/limit/duplicate-key validation, root `schema_version` pre-scan, then direct-to-struct decode): nesting depth `<= 16`, retained nodes `<= 2_500_000`, per-object keys `<= 32` (caps distinct keys per object; Pass 1 borrows unescaped keys zero-copy while worst-case escaped-key heap retention is bounded by the input byte cap, keeping observed cap-boundary `verify` peak RSS `< 256 MiB`), strict duplicate-key rejection at every nesting level.

## Verification Commands

```bash
cargo fmt --check
cargo clippy --offline --locked --all-targets -- -D warnings
cargo clippy --offline --locked --all-targets --features mutants -- -D warnings
cargo test --offline --locked
cargo test --offline --locked --features mutants
cargo test --offline --locked --release
cargo build --offline --locked --release
```
