# checkpoint-plan-dsl

Strict, deterministic, offline Rust compiler and independent layout verifier for checkpoint shard, cast, resharding, quantization, diff, and binary-artifact planning (`v0.2.0`).

- **Edition:** Rust 2021 (`rust-version = "1.85"`, oldest verified offline Rust toolchain; raised from `1.80` in `v0.1.0`)
- **Zero external crates:** `[dependencies]` and `[dev-dependencies]` are empty (`std` only)
- **Memory safety:** `#![forbid(unsafe_code)]` across library, binary, tests, and examples
- **Checked arithmetic:** Checked 64-bit layout math (`u64::checked_add`/`checked_mul`) and `[profile.release] overflow-checks = true`; independent `u128` verifier and self-audit oracles; zero floating-point non-determinism

![Architecture Pipeline](docs/assets/architecture-pipeline.svg)

## CLI Surface (`v0.2.0`)

```text
checkpoint-plan-dsl compile           --plan <path|-> --inventory <path|-> [--inventory-format <json|tsv>] [--format <json|binary>] [-o <path>]
checkpoint-plan-dsl verify            --plan <path|-> --inventory <path|-> --compiled <path|-> [--inventory-format <json|tsv>] [--compiled-format <json|binary>] [--expect-sha256 <64-hex>]
checkpoint-plan-dsl reshard           --spec <path|-> --inventory <path|-> [--inventory-format <json|tsv>] [-o <path>]
checkpoint-plan-dsl verify-reshard    --spec <path|-> --inventory <path|-> --compiled <path|-> [--inventory-format <json|tsv>]
checkpoint-plan-dsl cast-graph        --graph <path|-> --inventory <path|-> [--inventory-format <json|tsv>] [-o <path>]
checkpoint-plan-dsl verify-cast-graph --graph <path|-> --inventory <path|-> --compiled <path|-> [--inventory-format <json|tsv>]
checkpoint-plan-dsl diff              --old <path|-> --new <path|-> [--old-format <json|binary>] [--new-format <json|binary>] [--require-same-tensors] [--block-size <u64>] [--read-cost-per-kib <u64>] [--write-cost-per-kib <u64>] [--cast-cost-per-kib <u64>] [--cross-shard-cost-per-kib <u64>] [-o <path>]
checkpoint-plan-dsl convert           --input <path|-> [--from <json|binary>] --to <json|binary> [--expect-sha256 <64-hex>] [-o <path>]
checkpoint-plan-dsl inspect           --input <path|-> [--format <json|binary>] [--expect-sha256 <64-hex>]
checkpoint-plan-dsl audit             --compiled <path|-> [--compiled-format <json|binary>] [--expect-sha256 <64-hex>]
```

- Exit `0`: success (canonical 2-space JSON with trailing LF, or canonical `.cpd` binary for `--format binary` / `--to binary`).
- Exit `1`: semantic, bijection, topology, cast/DAG, arithmetic-overflow, budget-overflow, digest-mismatch, or verification/audit mismatch error (empty `stdout`, canonical JSON error on `stderr`).
- Exit `2`: CLI usage (including non-UTF-8 arguments via `args_os()`), I/O, resource-limit, syntax/parse, or unsupported-version error (empty `stdout`, canonical JSON error on `stderr`).
- At most one input flag may be `-` (`stdin`). `--inventory -` requires explicit `--inventory-format`.
- `-o <path>` writes via an exclusively created sibling temp file (`OpenOptions::create_new`) and atomically renames into place, refusing directories, special files, and paths aliasing any input file.
- File reads inspect metadata before opening, use architecture-gated `O_NONBLOCK` on Unix to avoid blocking on swapped-in FIFOs, and re-verify `(dev, ino)` equality after opening.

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
  - Layout-reservation quantization casts: `f32 -> i8`, `bf16 -> i8`, `f16 -> i8` (permitted in v1 `.shardplan` to reserve 1-byte post-training quantized weight storage slots; full auxiliary scale/zero-point synthesis is provided by `cast-graph`).
  - Lossless integer widenings: `i16 -> i32`, `i8 -> {i16, i32}`, `u8 -> {i16, i32}`.
- **Illegal casts (38):** peer 16-bit cross-casts (`bf16 <-> f16`, 2), disallowed float-to-integer casts (`f64 -> i8` and all `float -> {i32, i16, u8}`, 13), unscaled integer-to-float dequantization (`i*/u* -> float`, 16), narrowing integer casts (`i32 -> {i16, i8, u8}` and `i16 -> {i8, u8}`, 5), and sign flips (`i8 <-> u8`, 2).

## TP / PP / MoE Resharding (`reshard` & `verify-reshard`)

![Resharding Topology](docs/assets/reshard-topology.svg)

```text
version 1
topology pp=2 tp=2 ep=2
default align=4096 end_align=4096 header=128 budget=1048576 order=name_asc
rank pp=0 tp=0 ep=0 header=256
reshard exact:embed.weight pp=0 strategy=replicate cast=bf16
reshard exact:layer0.attn.qkv pp=0 strategy=tp_split axis=0 div=balanced
reshard glob:layer1.moe.*.gate pp=1 strategy=moe_expert experts=4 expert_segment=2
reshard prefix:layer1.moe.w. pp=1 strategy=moe_split axis=0 div=balanced experts=4 expert_segment=3 cast=i8
```

- Generates canonical 4-digit zero-padded shard IDs `pp{p:04}-tp{t:04}-ep{e:04}` (`1 <= pp*tp*ep <= 1,024`) so lexicographic order equals numeric `(pp, tp, ep)` order across the full `0..=1023` domain.
- Counts total slices with checked arithmetic **before** allocating any slice (`<= 32,768` `MAX_RESHARD_SLICES`), guaranteeing closure under consumer parse caps (`<= 64 MiB` JSON, `<= 2,500,000` JSON nodes, `< 256 MiB` Linux `VmHWM`).
- `verify-reshard` independently proves exact `[0, dim)` interval partitions (zero gaps/overlaps), expert-rank routing `ep_rank == expert_id / (experts / ep)`, and `u128` element conservation `sum(slice.elem_count) == src_elem_count * replica_factor`.

## Mixed-Precision Quantization Cast Graph (`cast-graph` & `verify-cast-graph`)

![Cast Graph Layout](docs/assets/cast-graph-layout.svg)

```text
version 1
default align=4096 end_align=4096 header=128 budget=2097152 order=name_asc
node n_f32 repr=f32
node n_bf16 repr=bf16
node n_q4 repr=int4_sym block_size=128 scale_dtype=bf16
node n_q8a repr=int8_asym block_size=64 scale_dtype=f32 zp_dtype=u8
edge n_f32 -> n_bf16 kind=narrow
edge n_bf16 -> n_q4 kind=quantize
edge n_f32 -> n_q8a kind=quantize
shard s0
bind exact:w1 from=n_f32 to=n_q4 shard=s0
bind exact:w2 from=n_f32 to=n_q8a shard=s0
```

- Supports 7 quantization schemes: `fp8_e4m3`, `fp8_e5m2`, `int8_sym`, `int8_asym`, `int4_sym`, `int4_asym`, and `nf4` (`block_size = 0` for per-tensor, or power of two in `16..=4096`).
- Verifies DAG acyclicity via Kahn's algorithm with deterministic cycle witnesses, enforces strict edge legality (rejecting direct `quant -> quant`, `f64 -> quant`, and same-dtype distinct-node edges), and resolves unique paths via memoized `O(V + E)` saturating DP (`<= 16` nodes per path, deduplicated into root `cast_paths`).
- Synthesizes `<name>.__scale` (and `<name>.__zp` for asymmetric schemes) inheriting parent alignment, rejects inventory name collisions (`E_SYNTH_NAME_COLLISION`), and emits analytical padding upper-bound proofs (`total_pad_bytes <= sum(align_i - 1) + (end_align - 1)`) plus checked pure-integer `effective_millibits_per_elem` and `compression_bps`.

## Incremental Plan Diff & Block-Aligned Migration Cost (`diff`)

- Compares two compiled plans (`--old` and `--new`, supporting both JSON and `.cpd` via `CPD\x01` magic sniffing or explicit `--old-format`/`--new-format`) using a sequential read-decode-drop pipeline.
- Detects byte-identical reusable shards (`status = "unchanged"`, comparing layout and dtype provenance including `src_dtype` and `cast_applied`).
- Classifies every tensor via a total, precedence-ordered 8-row table (`added`, `removed`, `reshaped`, `moved_and_recasted`, `moved_shard`, `recasted_in_shard`, `offset_shifted`, `identical`), estimates block-aligned I/O extents `[floor(offset/bs)*bs, ceil(end/bs)*bs)` using checked `u64` arithmetic, and satisfies exact `u128` byte-delta conservation `old_total_plan_bytes + sum(growth) == new_total_plan_bytes + sum(shrink)`.

## Canonical `.cpd` Binary Format, SHA-256 & Security Model (`convert`, `inspect`, `audit`)

- Big-endian `CPD1` wire format (`<= 32 MiB`) with a 44-byte header (`CPD\x01` magic, format version `1`, reserved flags `0`, `u32` `body_len`, 32-byte `body_sha256`), `u64` wire indices, 100% checked `try_from` narrowing (`#![deny(clippy::as_conversions)]`), pre-allocation anti-DoS count checks, and exact 1:1 semantic domain parity with compiled JSON.
- **Integrity vs. Tamper Evidence:** The embedded `body_sha256` inside a `.cpd` header detects **accidental corruption only** — an attacker modifying the file can recompute `body_sha256`. Cryptographic **tamper evidence** requires passing an out-of-band `--expect-sha256 <64-hex>` pin (verified in constant time over the complete raw bounded artifact bytes before parsing).
- `audit` performs standalone intrinsic structural verification (`A1..A8`) in `u128` over any JSON or `.cpd` compiled plan without needing `.shardplan` or inventory files.

## Resource Caps & Memory Ceiling

- `.shardplan` / `.reshard` / `.castgraph`: `<= 1 MiB` bytes, `<= 32_768` lines, `<= 1_024` shards, `<= 16_384` rules, `<= 64` `glob:` rules (`<= 4` `*` each).
- Inventory: `<= 16 MiB` bytes, `<= 65_536` tensors, `<= 8` valid shape dims (at most `9` retained during inventory and compiled-JSON parsing before semantic rank validation).
- Compiled JSON (`verify`, `verify-reshard`, `verify-cast-graph`, `diff`, `convert`, `inspect`, `audit`): `<= 64 MiB` bytes; `.cpd` binary: `<= 32 MiB` bytes.
- Derived closure caps: `MAX_RESHARD_SLICES = 32_768`, `MAX_CAST_PLACEMENTS = 49_152`, `MAX_CAST_PATHS = 1_024`, `MAX_CAST_PATH_LEN = 16`, plus pre-materialization byte/node output guards (`output_bytes`, `output_json_nodes`).
- Strict AST-free RFC 8259 JSON parser over bounded in-memory buffers (Pass 1 full syntax/limit/duplicate-key validation, root `schema_version` pre-scan, then direct-to-struct decode): nesting depth `<= 16`, retained nodes `<= 2_500_000`, per-object keys `<= 32` (caps distinct keys per object; Pass 1 borrows unescaped keys zero-copy while worst-case escaped-key heap retention is bounded by the input byte cap, keeping observed cap-boundary `verify` peak RSS `< 256 MiB`), strict duplicate-key rejection at every nesting level.

## Offline Verification & Benchmark Runner

Run the full offline verification suite (zero network calls, non-installing MSRV `1.85.0` probe):

```bash
./scripts/verify.sh
```

Optional environment toggles:
- `STRICT_TREE=1` — enforce the strict top-level repository file allowlist (`CPD_STRICT_TREE=1`).
- `SKIP_MSRV=1` / `MSRV_TOOLCHAIN=1.85.0` — control offline MSRV toolchain verification.
- `RUN_BENCH=1` / `BENCH_SCALE=small|medium|large` / `BENCH_MAX_MS=<ms>` — run `examples/bench_large_plan.rs` (wall-clock timing ceilings are strictly opt-in).
- `CPD_FUZZ_ITERS=<N>` — raise the deterministic adversarial mutation-fuzz iteration count in `tests/adversarial_properties.rs` (default `5000`).

Direct benchmark invocation:

```bash
cargo run --release --offline --locked --example bench_large_plan -- --scale small --json
```
