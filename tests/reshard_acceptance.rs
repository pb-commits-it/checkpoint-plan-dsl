#![forbid(unsafe_code)]

mod common;

use std::fmt::Write as _;
use std::fs;

use checkpoint_plan_dsl::limits::MAX_RESHARD_SLICES;
use checkpoint_plan_dsl::{
    compile_reshard, render_error_json, render_reshard_plan_json_checked,
    verify_compiled_reshard_json, ErrorCode, ErrorStage, InventoryFormat, ReshardStrategy,
};
use common::{
    assert_cli_error, assert_closed_error_schema, parse_test_json, run_cli, run_cli_with_stdin,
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
fn reshard_full_tp_pp_moe_strategies_and_cli_round_trip() {
    let spec = "\
version 1
topology pp=2 tp=2 ep=2
default align=4096 end_align=4096 header=128 budget=1048576 order=name_asc
rank pp=0 tp=0 ep=0 header=256 order=size_desc_name_asc
rank pp=1 tp=1 ep=1 align=8192 order=rule_order_name_asc
reshard exact:embed.weight pp=0 strategy=replicate cast=bf16
reshard exact:layer0.attn.qkv pp=0 strategy=tp_split axis=0 div=even
reshard exact:layer0.mlp.up pp=0 strategy=tp_split axis=1 div=balanced cast=bf16
reshard glob:layer1.moe.*.gate pp=1 strategy=moe_expert experts=4 expert_segment=2
reshard prefix:layer1.moe.w. pp=1 strategy=moe_split axis=0 div=balanced experts=4 expert_segment=3 cast=i8
";
    let inv = "\
name\tdtype\tshape
embed.weight\tf32\t16x8
layer0.attn.qkv\tf32\t12x8
layer0.mlp.up\tf32\t4x7
layer1.moe.0.gate\tf32\t4x4
layer1.moe.1.gate\tf32\t4x4
layer1.moe.2.gate\tf32\t4x4
layer1.moe.3.gate\tf32\t4x4
layer1.moe.w.0\tbf16\t5x4
layer1.moe.w.1\tbf16\t5x4
layer1.moe.w.2\tbf16\t5x4
layer1.moe.w.3\tbf16\t5x4
";

    let compiled = compile_reshard(spec, inv, InventoryFormat::Tsv).expect("compile reshard");
    assert_eq!(compiled.shards.len(), 8);
    assert_eq!(compiled.shards[0].shard_id, "pp0000-tp0000-ep0000");
    assert_eq!(compiled.shards[7].shard_id, "pp0001-tp0001-ep0001");

    // Check balanced split widths for layer0.mlp.up (dim=7 across tp=2 -> 4 and 3)
    let tp0_mlp = compiled.shards[0]
        .slices
        .iter()
        .find(|s| s.source_tensor == "layer0.mlp.up")
        .unwrap();
    let tp1_mlp = compiled.shards[2]
        .slices
        .iter()
        .find(|s| s.source_tensor == "layer0.mlp.up")
        .unwrap();
    assert_eq!(tp0_mlp.slice_start, Some(0));
    assert_eq!(tp0_mlp.slice_end, Some(4));
    assert_eq!(tp0_mlp.slice_shape, vec![4, 4]);
    assert_eq!(tp1_mlp.slice_start, Some(4));
    assert_eq!(tp1_mlp.slice_end, Some(7));
    assert_eq!(tp1_mlp.slice_shape, vec![4, 3]);
    assert_eq!(tp0_mlp.replica_factor, 2);

    // Check moe_split exact 1:1 element conservation for layer1.moe.w.2 (expert 2 -> ep_rank 1)
    let mut w2_elems = 0u64;
    let mut w2_count = 0usize;
    for shard in &compiled.shards {
        for s in &shard.slices {
            if s.source_tensor == "layer1.moe.w.2" {
                assert_eq!(shard.pp_rank, 1);
                assert_eq!(shard.ep_rank, 1);
                assert_eq!(s.expert_id, Some(2));
                assert_eq!(s.strategy, ReshardStrategy::MoeSplit);
                assert_eq!(s.replica_factor, 1);
                w2_elems += s.elem_count;
                w2_count += 1;
            }
        }
    }
    assert_eq!(w2_count, 2);
    assert_eq!(w2_elems, 20);

    let json = render_reshard_plan_json_checked(&compiled).expect("render reshard");
    let receipt = verify_compiled_reshard_json(spec, inv, InventoryFormat::Tsv, &json)
        .expect("verify reshard");
    assert_eq!(receipt.status, "ok");
    assert_eq!(receipt.verified_shards, 8);
    assert_eq!(receipt.verified_source_tensors, 11);

    // CLI round-trip including -o and verify-reshard via stdin
    let tmp = TempWorkDir::new("reshard_cli");
    let spec_path = tmp.write_file("m.reshard", spec.as_bytes());
    let inv_path = tmp.write_file("m.tsv", inv.as_bytes());
    let out_path = tmp.path().join("out.reshard.json");

    let out = run_cli(&[
        "reshard",
        "--spec",
        spec_path.to_str().unwrap(),
        "--inventory",
        inv_path.to_str().unwrap(),
        "-o",
        out_path.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(0));
    assert!(out.stdout.is_empty());
    assert!(out.stderr.is_empty());
    let written = fs::read_to_string(&out_path).unwrap();
    assert_eq!(written, json);

    let ver = run_cli_with_stdin(
        &[
            "verify-reshard",
            "--spec",
            spec_path.to_str().unwrap(),
            "--inventory",
            inv_path.to_str().unwrap(),
            "--compiled",
            "-",
        ],
        written.as_bytes(),
    );
    assert_eq!(ver.status.code(), Some(0));
    assert!(ver.stderr.is_empty());
    let ver_doc = parse_test_json(std::str::from_utf8(&ver.stdout).unwrap()).unwrap();
    assert_eq!(
        ver_doc.keys(),
        vec![
            "schema_version",
            "status",
            "verified_shards",
            "verified_source_tensors",
            "verified_slices",
            "total_plan_bytes",
        ]
    );
    assert_eq!(ver_doc.get("status").and_then(TestJson::as_str), Some("ok"));
}

#[test]
fn reshard_pure_tp_pure_pp_tp_pp_and_static_expert_id() {
    // Pure TP
    let spec_tp = "\
version 1
topology pp=1 tp=4 ep=1
default budget=65536
reshard exact:w pp=0 strategy=tp_split axis=0 div=even
";
    let inv_tp = "name\tdtype\tshape\nw\tf32\t8x2\n";
    let p_tp = compile_reshard(spec_tp, inv_tp, InventoryFormat::Tsv).unwrap();
    assert_eq!(p_tp.shards.len(), 4);
    assert_eq!(p_tp.summary.replication_overhead_bytes, 0);

    // Pure PP
    let spec_pp = "\
version 1
topology pp=3 tp=1 ep=1
default budget=65536
reshard exact:a pp=0 strategy=replicate
reshard exact:b pp=1 strategy=replicate
reshard exact:c pp=2 strategy=replicate
";
    let inv_pp = "name\tdtype\tshape\na\tu8\t4\nb\tu8\t4\nc\tu8\t4\n";
    let p_pp = compile_reshard(spec_pp, inv_pp, InventoryFormat::Tsv).unwrap();
    assert_eq!(p_pp.shards.len(), 3);
    assert_eq!(p_pp.summary.slice_count, 3);

    // TP + PP + static expert=<id>
    let spec_static = "\
version 1
topology pp=2 tp=2 ep=2
default budget=65536
reshard exact:s0 pp=0 strategy=tp_split axis=0
reshard exact:e0 pp=1 strategy=moe_expert experts=2 expert=0
reshard exact:e1 pp=1 strategy=moe_expert experts=2 expert=1
";
    let inv_static = "name\tdtype\tshape\ns0\tu8\t4\ne0\tu8\t4\ne1\tu8\t4\n";
    let p_st = compile_reshard(spec_static, inv_static, InventoryFormat::Tsv).unwrap();
    let j_st = render_reshard_plan_json_checked(&p_st).unwrap();
    verify_compiled_reshard_json(spec_static, inv_static, InventoryFormat::Tsv, &j_st).unwrap();
}

#[test]
fn reshard_four_digit_rank_ids_preserve_lexicographic_order_across_1024() {
    let mut spec =
        String::from("version 1\ntopology pp=1024 tp=1 ep=1\ndefault align=16 budget=65536\n");
    let mut inv = String::from("name\tdtype\tshape\n");
    for p in 0..1024u64 {
        let _ = writeln!(spec, "reshard exact:t{p:04} pp={p} strategy=replicate");
        let _ = writeln!(inv, "t{p:04}\tu8\t4");
    }
    let plan = compile_reshard(&spec, &inv, InventoryFormat::Tsv).unwrap();
    assert_eq!(plan.shards.len(), 1024);
    assert_eq!(plan.shards[0].shard_id, "pp0000-tp0000-ep0000");
    assert_eq!(plan.shards[999].shard_id, "pp0999-tp0000-ep0000");
    assert_eq!(plan.shards[1000].shard_id, "pp1000-tp0000-ep0000");
    assert_eq!(plan.shards[1023].shard_id, "pp1023-tp0000-ep0000");
    for (idx, shard) in plan.shards.iter().enumerate() {
        assert_eq!(shard.shard_index, idx);
        assert_eq!(shard.pp_rank, idx as u64);
        if idx > 0 {
            assert!(plan.shards[idx - 1].shard_id < shard.shard_id);
        }
    }
    let json = render_reshard_plan_json_checked(&plan).unwrap();
    verify_compiled_reshard_json(&spec, &inv, InventoryFormat::Tsv, &json).unwrap();
}

#[test]
fn reshard_topology_precedence_and_strategy_key_matrix_rejections() {
    let inv = "name\tdtype\tshape\na\tf32\t8x8\n";

    // 1. Zero degree takes precedence over product > MAX_SHARDS
    let zero_deg = "version 1\ntopology pp=0 tp=2000 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=replicate\n";
    let err = compile_reshard(zero_deg, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::InvalidTopology, ErrorStage::Reshard);

    // 2. Product overflow -> E_INT_OVERFLOW (reshard_topology_product)
    let ovf = "version 1\ntopology pp=18446744073709551615 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=replicate\n";
    let err = compile_reshard(ovf, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::IntOverflow, ErrorStage::Reshard);
    assert!(err.context.iter().any(|(k, v)| *k == "operation"
        && *v == checkpoint_plan_dsl::ContextValue::Str("reshard_topology_product".into())));

    // 3. Product > MAX_SHARDS -> E_LIMIT_EXCEEDED (shards)
    let over_max = "version 1\ntopology pp=16 tp=16 ep=8\ndefault budget=65536\nreshard exact:a pp=0 strategy=replicate\n";
    let err = compile_reshard(over_max, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::LimitExceeded, ErrorStage::Reshard);

    // 4. Out-of-range pp on reshard rule -> E_INVALID_TOPOLOGY
    let bad_pp = "version 1\ntopology pp=1 tp=1 ep=1\ndefault budget=65536\nreshard exact:a pp=1 strategy=replicate\n";
    let err = compile_reshard(bad_pp, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::InvalidTopology, ErrorStage::Reshard);

    // 5. Out-of-range rank override & duplicate rank override
    let bad_rank = "version 1\ntopology pp=1 tp=1 ep=1\ndefault budget=65536\nrank pp=0 tp=1 ep=0 header=64\nreshard exact:a pp=0 strategy=replicate\n";
    let err = compile_reshard(bad_rank, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::InvalidTopology, ErrorStage::Reshard);

    let dup_rank = "version 1\ntopology pp=1 tp=1 ep=1\ndefault budget=65536\nrank pp=0 tp=0 ep=0 header=64\nrank pp=0 tp=0 ep=0 header=128\nreshard exact:a pp=0 strategy=replicate\n";
    let err = compile_reshard(dup_rank, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::DuplicateShard, ErrorStage::Reshard);

    // 6. Strategy key matrix rejections
    let bad_specs = [
        // replicate forbids axis
        "version 1\ntopology pp=1 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=replicate axis=0\n",
        // replicate forbids experts
        "version 1\ntopology pp=1 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=replicate experts=2\n",
        // tp_split requires axis
        "version 1\ntopology pp=1 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=tp_split\n",
        // tp_split forbids experts
        "version 1\ntopology pp=1 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=tp_split axis=0 experts=2\n",
        // moe_expert forbids axis
        "version 1\ntopology pp=1 tp=1 ep=2\ndefault budget=65536\nreshard exact:a pp=0 strategy=moe_expert axis=0 experts=2 expert=0\n",
        // moe_expert requires expert or expert_segment
        "version 1\ntopology pp=1 tp=1 ep=2\ndefault budget=65536\nreshard exact:a pp=0 strategy=moe_expert experts=2\n",
        // moe_expert forbids both expert and expert_segment
        "version 1\ntopology pp=1 tp=1 ep=2\ndefault budget=65536\nreshard exact:a pp=0 strategy=moe_expert experts=2 expert=0 expert_segment=0\n",
        // moe_split requires axis
        "version 1\ntopology pp=1 tp=2 ep=2\ndefault budget=65536\nreshard exact:a pp=0 strategy=moe_split experts=2 expert=0\n",
        // moe_split forbids both expert and expert_segment
        "version 1\ntopology pp=1 tp=2 ep=2\ndefault budget=65536\nreshard exact:a pp=0 strategy=moe_split axis=0 experts=2 expert=0 expert_segment=0\n",
    ];
    for s in bad_specs {
        let err = compile_reshard(s, inv, InventoryFormat::Tsv).unwrap_err();
        assert_lib_error(&err, ErrorCode::PlanSyntax, ErrorStage::ParseReshard);
    }

    // 7. Split axis, divisibility, expert_id, slice cap
    let bad_axis = "version 1\ntopology pp=1 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=tp_split axis=2\n";
    let err = compile_reshard(bad_axis, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::InvalidSplitAxis, ErrorStage::Reshard);

    let inv_odd = "name\tdtype\tshape\na\tf32\t3x2\n";
    let bad_div_even = "version 1\ntopology pp=1 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=tp_split axis=0 div=even\n";
    let err = compile_reshard(bad_div_even, inv_odd, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::ReshardDivisibility, ErrorStage::Reshard);

    let bad_div_bal = "version 1\ntopology pp=1 tp=4 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=tp_split axis=0 div=balanced\n";
    let err = compile_reshard(bad_div_bal, inv_odd, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::ReshardDivisibility, ErrorStage::Reshard);

    let bad_exp_div = "version 1\ntopology pp=1 tp=1 ep=2\ndefault budget=65536\nreshard exact:a pp=0 strategy=moe_expert experts=3 expert=0\n";
    let err = compile_reshard(bad_exp_div, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::InvalidExpertId, ErrorStage::Reshard);

    let bad_exp_seg = "version 1\ntopology pp=1 tp=1 ep=2\ndefault budget=65536\nreshard exact:a pp=0 strategy=moe_expert experts=2 expert_segment=1\n";
    let err = compile_reshard(bad_exp_seg, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::InvalidExpertId, ErrorStage::Reshard);
}

#[test]
fn reshard_exceeding_max_reshard_slices_fails_closed() {
    // 16,385 tensors replicated across tp=2 -> 32,770 > MAX_RESHARD_SLICES (32,768)
    let count = (MAX_RESHARD_SLICES / 2) + 1;
    let spec = "\
version 1
topology pp=1 tp=2 ep=1
default align=16 budget=18446744073709551615
reshard prefix:t pp=0 strategy=replicate
";
    let mut inv = String::from("name\tdtype\tshape\n");
    for i in 0..count {
        let _ = writeln!(inv, "t{i:05}\tu8\t1");
    }
    let err = compile_reshard(spec, &inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::LimitExceeded, ErrorStage::Reshard);
    assert!(err.context.iter().any(|(k, v)| {
        *k == "resource" && *v == checkpoint_plan_dsl::ContextValue::Str("reshard_slices".into())
    }));
}

#[test]
fn verify_reshard_rejects_tampered_gap_overlap_routing_replica_alignment_and_budget() {
    let spec = "\
version 1
topology pp=1 tp=2 ep=2
default align=64 end_align=64 header=0 budget=65536 order=name_asc
reshard exact:dense.w pp=0 strategy=tp_split axis=0 div=even
reshard exact:rep.b pp=0 strategy=replicate
reshard glob:moe.*.w pp=0 strategy=moe_expert experts=2 expert_segment=1
";
    let inv = "\
name\tdtype\tshape
dense.w\tu8\t8x2
rep.b\tu8\t4
moe.0.w\tu8\t4
moe.1.w\tu8\t4
";
    let plan = compile_reshard(spec, inv, InventoryFormat::Tsv).unwrap();
    let base_json = render_reshard_plan_json_checked(&plan).unwrap();
    verify_compiled_reshard_json(spec, inv, InventoryFormat::Tsv, &base_json).unwrap();

    let tmp = TempWorkDir::new("reshard_tamper");
    let spec_p = tmp.write_file("t.reshard", spec.as_bytes());
    let inv_p = tmp.write_file("t.tsv", inv.as_bytes());

    let run_tampered = |doc: &TestJson, expected_check: &str| {
        let bytes = format!("{}\n", doc.to_json_string());
        let out = run_cli_with_stdin(
            &[
                "verify-reshard",
                "--spec",
                spec_p.to_str().unwrap(),
                "--inventory",
                inv_p.to_str().unwrap(),
                "--compiled",
                "-",
            ],
            bytes.as_bytes(),
        );
        let err_doc = assert_cli_error(&out, 1, "E_VERIFY_MISMATCH", "verify", None);
        let got_check = err_doc
            .get("error")
            .unwrap()
            .get("context")
            .unwrap()
            .get("check")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(got_check, expected_check, "tampered check mismatch");
    };

    // 1. Slice gap (1 element gap in dense.w on tp=0, ep=0)
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let shard0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
        let slices = shard0.get_mut("slices").unwrap().as_array_mut().unwrap();
        let dense = slices
            .iter_mut()
            .find(|s| s.get("source_tensor").unwrap().as_str() == Some("dense.w"))
            .unwrap();
        *dense.get_mut("slice_end").unwrap() = TestJson::U64(3);
        run_tampered(&doc, "reshard_conservation");
    }

    // 2. Slice overlap (tp=1 starts at 3 instead of 4)
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let shard2 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[2];
        let slices = shard2.get_mut("slices").unwrap().as_array_mut().unwrap();
        let dense = slices
            .iter_mut()
            .find(|s| s.get("source_tensor").unwrap().as_str() == Some("dense.w"))
            .unwrap();
        *dense.get_mut("slice_start").unwrap() = TestJson::U64(3);
        run_tampered(&doc, "reshard_conservation");
    }

    // 3. Wrong EP rank (tamper expert_id on moe.0.w at ep=0)
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let shard0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
        let slices = shard0.get_mut("slices").unwrap().as_array_mut().unwrap();
        let moe = slices
            .iter_mut()
            .find(|s| s.get("source_tensor").unwrap().as_str() == Some("moe.0.w"))
            .unwrap();
        *moe.get_mut("expert_id").unwrap() = TestJson::U64(1);
        run_tampered(&doc, "reshard_expert_routing");
    }

    // 4. Dropped replica (remove rep.b from shard 0 and adjust slice_count)
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let shard0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
        let slices = shard0.get_mut("slices").unwrap().as_array_mut().unwrap();
        slices.retain(|s| s.get("source_tensor").unwrap().as_str() != Some("rep.b"));
        let new_len = slices.len() as u64;
        *shard0.get_mut("slice_count").unwrap() = TestJson::U64(new_len);
        run_tampered(&doc, "reshard_conservation");
    }

    // 5. Misaligned offset
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let shard0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
        let slice0 = &mut shard0.get_mut("slices").unwrap().as_array_mut().unwrap()[0];
        *slice0.get_mut("offset_bytes").unwrap() = TestJson::U64(1);
        run_tampered(&doc, "alignment");
    }
}
