#![forbid(unsafe_code)]

mod common;

use std::fs;

use checkpoint_plan_dsl::{
    aligned_extent_bytes_checked, compile_plan, diff_compiled_plans, render_error_json,
    render_plan_diff_json_checked, render_plan_json, DType, ErrorCode, ErrorStage, InventoryFormat,
    MigrationCostParams, ShardDiffStatus, TensorDiffKind,
};
use common::{
    assert_cli_error, assert_closed_error_schema, load_fixtures_json, parse_test_json, run_cli,
    TempWorkDir, TestJson,
};

fn assert_lib_error(
    err: &checkpoint_plan_dsl::CompileError,
    expected_code: ErrorCode,
    expected_stage: ErrorStage,
) {
    let rendered = render_error_json(err);
    let doc = parse_test_json(&rendered).expect("valid error JSON");
    assert_closed_error_schema(&doc);
    assert_eq!(err.code, expected_code, "error: {rendered}");
    assert_eq!(err.stage, expected_stage, "error: {rendered}");
}

#[test]
fn aligned_extent_helper_validates_inputs_and_block_alignment() {
    // Non-power-of-two block_size and offset > end return None without panicking
    assert_eq!(aligned_extent_bytes_checked(0, 16, 0), None);
    assert_eq!(aligned_extent_bytes_checked(0, 16, 3), None);
    assert_eq!(aligned_extent_bytes_checked(0, 16, 4095), None);
    assert_eq!(aligned_extent_bytes_checked(17, 16, 4096), None);
    // Overflow rounding end up returns None
    assert_eq!(aligned_extent_bytes_checked(0, u64::MAX, 4096), None);
    // Empty interval returns Some(0)
    assert_eq!(aligned_extent_bytes_checked(4096, 4096, 4096), Some(0));
    // Partial-block and multi-block extents
    assert_eq!(aligned_extent_bytes_checked(10, 20, 1), Some(10));
    assert_eq!(aligned_extent_bytes_checked(10, 20, 64), Some(64));
    assert_eq!(aligned_extent_bytes_checked(10, 20, 4096), Some(4096));
    assert_eq!(aligned_extent_bytes_checked(4095, 4097, 4096), Some(8192));
}

#[test]
fn diff_identity_shard_reuse_provenance_and_v01_cli() {
    let fixtures = load_fixtures_json();
    let v01 = &fixtures.get("valid_vectors").unwrap().as_array().unwrap()[0];
    let plan_src = v01.get("plan_text").unwrap().as_str().unwrap();
    let inv_src = v01.get("inventory_text").unwrap().as_str().unwrap();
    let v01_plan = compile_plan(plan_src, inv_src, InventoryFormat::Json).unwrap();
    let v01_json = render_plan_json(&v01_plan);

    // Identity law: diff(P, P) == 0 cost, all shards reusable, all tensors identical
    let d_self =
        diff_compiled_plans(&v01_plan, &v01_plan, &MigrationCostParams::default(), true).unwrap();
    assert_eq!(d_self.summary.estimated_cost_units, 0);
    assert_eq!(d_self.summary.reusable_shards, 2);
    assert_eq!(d_self.summary.rewritten_shards, 0);
    assert_eq!(d_self.summary.identical_tensors, 6);
    assert_eq!(d_self.summary.total_aligned_read_bytes, 0);
    assert_eq!(d_self.summary.total_aligned_write_bytes, 0);

    // Source dtype provenance change (even with identical dst_dtype & bytes!) invalidates unchanged
    let mut prov_plan = v01_plan.clone();
    prov_plan.shards[0].tensors[0].src_dtype = DType::F16;
    prov_plan.shards[0].tensors[0].cast_applied = true;
    let d_prov =
        diff_compiled_plans(&v01_plan, &prov_plan, &MigrationCostParams::default(), true).unwrap();
    assert_eq!(d_prov.shards[0].status, ShardDiffStatus::Modified);
    assert!(!d_prov.shards[0].reusable);
    assert_eq!(d_prov.shards[1].status, ShardDiffStatus::Unchanged);
    assert!(d_prov.shards[1].reusable);

    // CLI round-trip, -o write, dual-stdin & aliasing against both --old and --new
    let tmp = TempWorkDir::new("diff_cli");
    let old_p = tmp.write_file("old.json", v01_json.as_bytes());
    let new_p = tmp.write_file("new.json", v01_json.as_bytes());
    let out_p = tmp.path().join("diff.json");

    let out = run_cli(&[
        "diff",
        "--old",
        old_p.to_str().unwrap(),
        "--new",
        new_p.to_str().unwrap(),
        "--require-same-tensors",
        "-o",
        out_p.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stdout.is_empty());
    assert!(out.stderr.is_empty());
    let written = fs::read_to_string(&out_p).unwrap();
    let doc = parse_test_json(&written).unwrap();
    assert_eq!(
        doc.get("summary")
            .unwrap()
            .get("estimated_cost_units")
            .and_then(TestJson::as_u64),
        Some(0)
    );

    // Dual stdin rejected
    let dual = run_cli(&["diff", "--old", "-", "--new", "-"]);
    assert_cli_error(
        &dual,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![(
            "reason".into(),
            TestJson::Str("dual_stdin".into()),
        )])),
    );

    // -o aliasing --old and --new both rejected
    for alias in [&old_p, &new_p] {
        let aliased = run_cli(&[
            "diff",
            "--old",
            old_p.to_str().unwrap(),
            "--new",
            new_p.to_str().unwrap(),
            "-o",
            alias.to_str().unwrap(),
        ]);
        assert_cli_error(&aliased, 2, "E_IO_ERROR", "emit", None);
    }
}

#[test]
fn diff_all_eight_tensor_kinds_precedence_block_size_conservation_and_symmetry() {
    let old_plan_src = "\
version 1
default align=64 end_align=64 header=0 budget=1048576 order=name_asc
shard s0
shard s1
shard s2
assign exact:t_ident shard=s0
assign exact:t_shift shard=s1
assign exact:t_moved shard=s1
assign exact:t_recast shard=s1
assign exact:t_move_recast shard=s1
assign exact:t_reshape shard=s1
assign exact:t_removed shard=s2
";
    let old_inv = "\
name\tdtype\tshape
t_ident\tu8\t16
t_shift\tu8\t16
t_moved\tu8\t16
t_recast\tf32\t8
t_move_recast\tf32\t8
t_reshape\tf32\t4x4
t_removed\tu8\t32
";
    // In new:
    // - s0 unchanged (t_ident stays identical and shard s0 is reusable!)
    // - t_shift stays in s1 with align=128 (alignment/offset change only -> OffsetShifted)
    // - t_moved moves s1 -> s2 (same dtype -> MovedShard)
    // - t_recast stays in s1, cast bf16 -> RecastedInShard
    // - t_move_recast moves s1 -> s2 AND cast bf16 -> MovedAndRecasted
    // - t_reshape moves s1 -> s2 AND changes shape [4,4] -> [2,8] AND cast bf16 -> Reshaped wins precedence!
    // - t_removed dropped -> Removed
    // - t_added added to s2 -> Added
    let new_plan_src = "\
version 1
default align=64 end_align=64 header=0 budget=1048576 order=name_asc
shard s0
shard s1
shard s2
assign exact:t_ident shard=s0
assign exact:t_shift shard=s1 align=128
assign exact:t_moved shard=s2
assign exact:t_recast shard=s1 cast=bf16
assign exact:t_move_recast shard=s2 cast=bf16
assign exact:t_reshape shard=s2 cast=bf16
assign exact:t_added shard=s2
";
    let new_inv = "\
name\tdtype\tshape
t_ident\tu8\t16
t_shift\tu8\t16
t_moved\tu8\t16
t_recast\tf32\t8
t_move_recast\tf32\t8
t_reshape\tf32\t2x8
t_added\tu8\t24
";

    let old_p = compile_plan(old_plan_src, old_inv, InventoryFormat::Tsv).unwrap();
    let new_p = compile_plan(new_plan_src, new_inv, InventoryFormat::Tsv).unwrap();

    // --require-same-tensors must reject due to Added/Removed
    let err =
        diff_compiled_plans(&old_p, &new_p, &MigrationCostParams::default(), true).unwrap_err();
    assert_lib_error(&err, ErrorCode::DiffTensorSetMismatch, ErrorStage::Diff);

    let d1 = diff_compiled_plans(
        &old_p,
        &new_p,
        &MigrationCostParams {
            block_size: 1,
            ..MigrationCostParams::default()
        },
        false,
    )
    .unwrap();
    let d64 = diff_compiled_plans(
        &old_p,
        &new_p,
        &MigrationCostParams {
            block_size: 64,
            ..MigrationCostParams::default()
        },
        false,
    )
    .unwrap();
    let d4096 = diff_compiled_plans(
        &old_p,
        &new_p,
        &MigrationCostParams {
            block_size: 4096,
            ..MigrationCostParams::default()
        },
        false,
    )
    .unwrap();

    let kind_of = |name: &str| d4096.tensors.iter().find(|t| t.name == name).unwrap().kind;
    assert_eq!(kind_of("t_ident"), TensorDiffKind::Identical);
    assert_eq!(kind_of("t_shift"), TensorDiffKind::OffsetShifted);
    assert_eq!(kind_of("t_moved"), TensorDiffKind::MovedShard);
    assert_eq!(kind_of("t_recast"), TensorDiffKind::RecastedInShard);
    assert_eq!(kind_of("t_move_recast"), TensorDiffKind::MovedAndRecasted);
    assert_eq!(kind_of("t_reshape"), TensorDiffKind::Reshaped);
    assert_eq!(kind_of("t_added"), TensorDiffKind::Added);
    assert_eq!(kind_of("t_removed"), TensorDiffKind::Removed);

    // Reshaped entry still accounts for simultaneous cast & cross-shard bytes
    let reshaped = d4096
        .tensors
        .iter()
        .find(|t| t.name == "t_reshape")
        .unwrap();
    assert_eq!(reshaped.cast_in_bytes, 64);
    assert_eq!(reshaped.cast_out_bytes, 32);
    assert_eq!(reshaped.cross_shard_bytes, 32);

    // Block-size monotonicity: block_size=1 < 64 < 4096 aligned I/O bytes
    assert!(d1.summary.total_aligned_read_bytes < d64.summary.total_aligned_read_bytes);
    assert!(d64.summary.total_aligned_read_bytes < d4096.summary.total_aligned_read_bytes);
    assert!(d1.summary.total_aligned_write_bytes < d64.summary.total_aligned_write_bytes);
    assert!(d64.summary.total_aligned_write_bytes < d4096.summary.total_aligned_write_bytes);

    // Summary estimated_cost_units equals exact sum of per-tensor costs across all block sizes
    for d in [&d1, &d64, &d4096] {
        let sum_entries: u64 = d.tensors.iter().map(|t| t.estimated_cost_units).sum();
        assert_eq!(d.summary.estimated_cost_units, sum_entries);
    }

    // Exact u128 byte-delta conservation law
    let lhs =
        (d4096.summary.old_total_plan_bytes as u128) + (d4096.summary.total_growth_bytes as u128);
    let rhs =
        (d4096.summary.new_total_plan_bytes as u128) + (d4096.summary.total_shrink_bytes as u128);
    assert_eq!(lhs, rhs);

    // Symmetry law: diff(A, B) <-> diff(B, A) swaps growth/shrink, added/removed, read/write
    let rev = diff_compiled_plans(&new_p, &old_p, &MigrationCostParams::default(), false).unwrap();
    assert_eq!(
        d4096.summary.total_growth_bytes,
        rev.summary.total_shrink_bytes
    );
    assert_eq!(
        d4096.summary.total_shrink_bytes,
        rev.summary.total_growth_bytes
    );
    assert_eq!(d4096.summary.added_tensors, rev.summary.removed_tensors);
    assert_eq!(d4096.summary.removed_tensors, rev.summary.added_tensors);
    assert_eq!(d4096.summary.reusable_shards, rev.summary.reusable_shards);

    let json = render_plan_diff_json_checked(&d4096).unwrap();
    assert!(json.ends_with('\n'));
}

#[test]
fn diff_rejects_invalid_block_size_overflow_and_sanity_violations() {
    let plan_src = "version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n";
    let inv = "name\tdtype\tshape\na\tu8\t8\n";
    let p = compile_plan(plan_src, inv, InventoryFormat::Tsv).unwrap();

    // Non-power-of-two block_size -> E_INVALID_COST_PARAM
    let err = diff_compiled_plans(
        &p,
        &p,
        &MigrationCostParams {
            block_size: 3000,
            ..MigrationCostParams::default()
        },
        false,
    )
    .unwrap_err();
    assert_lib_error(&err, ErrorCode::InvalidCostParam, ErrorStage::Diff);

    // Checked cost overflow -> E_INT_OVERFLOW (diff_cost_units)
    let mut p2 = p.clone();
    p2.shards[0].tensors[0].dst_bytes = 2048;
    p2.shards[0].tensors[0].end_bytes = p2.shards[0].tensors[0].offset_bytes + 2048;
    let err_cost = diff_compiled_plans(
        &p,
        &p2,
        &MigrationCostParams {
            block_size: 4096,
            read_cost_per_kib: u64::MAX,
            ..MigrationCostParams::default()
        },
        false,
    )
    .unwrap_err();
    assert_lib_error(&err_cost, ErrorCode::IntOverflow, ErrorStage::Diff);

    // Checked aligned extent overflow -> E_INT_OVERFLOW (aligned_io_extent)
    let mut p_ovf = p.clone();
    p_ovf.shards[0].tensors[0].offset_bytes = u64::MAX - 8;
    p_ovf.shards[0].tensors[0].end_bytes = u64::MAX;
    let err_ext =
        diff_compiled_plans(&p, &p_ovf, &MigrationCostParams::default(), false).unwrap_err();
    assert_lib_error(&err_ext, ErrorCode::IntOverflow, ErrorStage::Diff);

    // Duplicate shard_id -> E_DUPLICATE_SHARD
    let mut p_dup_sh = p.clone();
    p_dup_sh.shards.push(p.shards[0].clone());
    let err_sh =
        diff_compiled_plans(&p_dup_sh, &p, &MigrationCostParams::default(), false).unwrap_err();
    assert_lib_error(&err_sh, ErrorCode::DuplicateShard, ErrorStage::Diff);

    // > MAX_SHARDS -> E_LIMIT_EXCEEDED (stage="diff", resource="shards")
    let mut p_many = p.clone();
    p_many.shards.clear();
    for i in 0..1025usize {
        let mut sh = p.shards[0].clone();
        sh.shard_index = i;
        sh.shard_id = format!("s{i:04}");
        sh.tensors.clear();
        p_many.shards.push(sh);
    }
    let err_many =
        diff_compiled_plans(&p_many, &p, &MigrationCostParams::default(), false).unwrap_err();
    assert_lib_error(&err_many, ErrorCode::LimitExceeded, ErrorStage::Diff);
}

#[test]
fn diff_summary_cost_equals_checked_sum_of_per_tensor_costs() {
    // Move three u8[100] tensors from s0 to s1 with --block-size 1.
    // Default weights (read=1, write=2, cast=4, cross_shard=3): each moved 100B tensor
    // rounds up to 1 KiB for read, write, and cross-shard -> 1 + 2 + 3 = 6 units each.
    // Summary must equal 6 + 6 + 6 = 18 (not 6 from rounding aggregate 300B).
    let old_src = "\
version 1
default align=64 end_align=64 header=0 budget=65536 order=name_asc
shard s0
shard s1
assign prefix:m shard=s0
assign exact:keep shard=s1
";
    let new_src = "\
version 1
default align=64 end_align=64 header=0 budget=65536 order=name_asc
shard s0
shard s1
assign prefix:m shard=s1
assign exact:keep shard=s0
";
    let inv = "\
name\tdtype\tshape
m0\tu8\t100
m1\tu8\t100
m2\tu8\t100
keep\tu8\t100
";
    let old_p = compile_plan(old_src, inv, InventoryFormat::Tsv).unwrap();
    let new_p = compile_plan(new_src, inv, InventoryFormat::Tsv).unwrap();
    let params = MigrationCostParams {
        block_size: 1,
        ..MigrationCostParams::default()
    };
    let d = diff_compiled_plans(&old_p, &new_p, &params, true).unwrap();

    for name in ["m0", "m1", "m2", "keep"] {
        let entry = d.tensors.iter().find(|t| t.name == name).unwrap();
        assert_eq!(entry.kind, TensorDiffKind::MovedShard);
        assert_eq!(entry.estimated_cost_units, 6);
    }
    let sum_entries: u64 = d.tensors.iter().map(|t| t.estimated_cost_units).sum();
    assert_eq!(sum_entries, 24);
    assert_eq!(d.summary.estimated_cost_units, sum_entries);

    // Also test the exact 3-moved-tensor case with an unchanged anchor shard (6 + 6 + 6 = 18)
    let old_anchor_src = "\
version 1
default align=64 end_align=64 header=0 budget=65536 order=name_asc
shard s0
shard s1
assign prefix:m shard=s0
assign exact:anchor shard=s0
assign exact:pin shard=s1
";
    let new_anchor_src = "\
version 1
default align=64 end_align=64 header=0 budget=65536 order=name_asc
shard s0
shard s1
assign prefix:m shard=s1
assign exact:anchor shard=s0
assign exact:pin shard=s1
";
    let inv_anchor = "\
name\tdtype\tshape
anchor\tu8\t100
m0\tu8\t100
m1\tu8\t100
m2\tu8\t100
pin\tu8\t100
";
    let old_anchored = compile_plan(old_anchor_src, inv_anchor, InventoryFormat::Tsv).unwrap();
    let new_anchored = compile_plan(new_anchor_src, inv_anchor, InventoryFormat::Tsv).unwrap();
    let diff_anchored = diff_compiled_plans(&old_anchored, &new_anchored, &params, true).unwrap();
    for name in ["m0", "m1", "m2"] {
        let entry = diff_anchored
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap();
        assert_eq!(entry.estimated_cost_units, 6);
    }
    let sum_anchored: u64 = diff_anchored
        .tensors
        .iter()
        .map(|t| t.estimated_cost_units)
        .sum();
    assert_eq!(diff_anchored.summary.estimated_cost_units, sum_anchored);
    assert!(diff_anchored.summary.estimated_cost_units >= 18);

    // Pure 3-tensor move (old has s0 with m0,m1,m2; new has s1 with m0,m1,m2) -> exact 18
    let old_pure = "version 1\nshard s0 align=64 budget=65536\nassign prefix:m shard=s0\n";
    let new_pure = "version 1\nshard s1 align=64 budget=65536\nassign prefix:m shard=s1\n";
    let inv_pure = "name\tdtype\tshape\nm0\tu8\t100\nm1\tu8\t100\nm2\tu8\t100\n";
    let op = compile_plan(old_pure, inv_pure, InventoryFormat::Tsv).unwrap();
    let np = compile_plan(new_pure, inv_pure, InventoryFormat::Tsv).unwrap();
    let dp = diff_compiled_plans(&op, &np, &params, true).unwrap();
    assert_eq!(dp.summary.estimated_cost_units, 18);
    assert_eq!(
        dp.tensors
            .iter()
            .map(|t| t.estimated_cost_units)
            .sum::<u64>(),
        18
    );
}
