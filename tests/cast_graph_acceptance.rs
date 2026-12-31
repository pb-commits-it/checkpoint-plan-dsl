#![forbid(unsafe_code)]

mod common;

use std::fmt::Write as _;
use std::fs;

use checkpoint_plan_dsl::limits::{MAX_CAST_PATH_LEN, MAX_CAST_PLACEMENTS};
use checkpoint_plan_dsl::{
    compile_cast_graph, render_cast_graph_plan_json_checked, render_error_json,
    verify_compiled_cast_graph_json, CastTensorRole, ErrorCode, ErrorStage, InventoryFormat,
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
fn cast_graph_multihop_quant_dequant_odd_4bit_aux_align_and_cli_round_trip() {
    let graph = "\
version 1
default align=4096 end_align=4096 header=128 budget=2097152 order=name_asc
node n_f64 repr=f64
node n_f32 repr=f32
node n_bf16 repr=bf16
node n_f16 repr=f16
node n_q4s repr=int4_sym block_size=128 scale_dtype=bf16
node n_nf4 repr=nf4 block_size=64 scale_dtype=f16
node n_fp8 repr=fp8_e4m3 block_size=0 scale_dtype=f32
node n_q8a repr=int8_asym block_size=32 scale_dtype=f32 zp_dtype=u8
node n_f32_mid repr=f32
node n_q4a repr=int4_asym block_size=16 scale_dtype=bf16 zp_dtype=i8
edge n_f64 -> n_f32 kind=narrow
edge n_f32 -> n_bf16 kind=narrow
edge n_bf16 -> n_q4s kind=quantize
edge n_f32 -> n_f16 kind=narrow
edge n_f16 -> n_nf4 kind=quantize
edge n_f32 -> n_fp8 kind=quantize
edge n_f32 -> n_q8a kind=quantize
edge n_q8a -> n_f32_mid kind=dequantize
edge n_f32_mid -> n_q4a kind=quantize
shard s0 header=64 align=4096
shard s1 header=256 align=4096 order=size_desc_name_asc
bind exact:w_f64 from=n_f64 to=n_q4s shard=s0 align=8192
bind exact:w_odd from=n_f32 to=n_nf4 shard=s0
bind exact:w_fp8 from=n_f32 to=n_fp8 shard=s0
bind exact:w_requant from=n_f32 to=n_q4a shard=s1
bind exact:w_id from=n_f32 to=n_f32 shard=s1
";
    let inv = "\
name\tdtype\tshape
w_f64\tf64\t257
w_odd\tf32\t13
w_fp8\tf32\t64
w_requant\tf32\t33
w_id\tf32\t16
";

    let compiled =
        compile_cast_graph(graph, inv, InventoryFormat::Tsv).expect("compile cast-graph");
    assert_eq!(compiled.cast_paths.len(), 5);
    assert_eq!(compiled.shards.len(), 2);

    // Odd 4-bit packing: 257 elems -> ((257 - 1)/2) + 1 = 129 bytes; blocks = ((257-1)/128)+1 = 3 -> 3*2 = 6 scale bytes
    let s0 = &compiled.shards[0];
    let p_f64 = s0.placements.iter().find(|p| p.name == "w_f64").unwrap();
    let p_f64_scale = s0
        .placements
        .iter()
        .find(|p| p.name == "w_f64.__scale")
        .unwrap();
    assert_eq!(p_f64.dst_bytes, 129);
    assert_eq!(p_f64.align_bytes, 8192);
    assert_eq!(p_f64_scale.role, CastTensorRole::AuxScale);
    assert_eq!(p_f64_scale.shape, vec![3]);
    assert_eq!(p_f64_scale.dst_bytes, 6);
    assert_eq!(
        p_f64_scale.align_bytes, 8192,
        "aux scale must inherit rule alignment"
    );

    // Odd 13-elem nf4 -> 7 bytes, 1 block -> 2 scale bytes
    let p_odd = s0.placements.iter().find(|p| p.name == "w_odd").unwrap();
    assert_eq!(p_odd.dst_bytes, 7);

    // Multi-hop dequantize requantization chain: n_f32 -> n_q8a -> n_f32_mid -> n_q4a
    let req_path = compiled
        .cast_paths
        .iter()
        .find(|cp| cp.from_node == "n_f32" && cp.to_node == "n_q4a")
        .unwrap();
    assert_eq!(req_path.nodes, vec!["n_f32", "n_q8a", "n_f32_mid", "n_q4a"]);

    // Analytical padding upper bound holds on every shard
    for shard in &compiled.shards {
        assert!(shard.total_pad_bytes <= shard.pad_upper_bound_bytes);
    }

    let json = render_cast_graph_plan_json_checked(&compiled).unwrap();
    let receipt = verify_compiled_cast_graph_json(graph, inv, InventoryFormat::Tsv, &json).unwrap();
    assert_eq!(receipt.status, "ok");

    // CLI round-trip with -o and verify-cast-graph via stdin
    let tmp = TempWorkDir::new("cast_graph_cli");
    let graph_path = tmp.write_file("g.castgraph", graph.as_bytes());
    let inv_path = tmp.write_file("g.tsv", inv.as_bytes());
    let out_path = tmp.path().join("out.cg.json");

    let out = run_cli(&[
        "cast-graph",
        "--graph",
        graph_path.to_str().unwrap(),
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
            "verify-cast-graph",
            "--graph",
            graph_path.to_str().unwrap(),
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
    assert_eq!(ver_doc.get("status").and_then(TestJson::as_str), Some("ok"));
}

#[test]
fn cast_graph_cycles_diamond_unreachable_illegal_edges_and_caps() {
    let inv = "name\tdtype\tshape\na\tf32\t16\n";

    // 1. Self-loop -> E_CAST_GRAPH_CYCLE (never races with illegal edge)
    let self_loop = "\
version 1
node a repr=f32
edge a -> a kind=narrow
shard s0 budget=65536
bind exact:a from=a to=a shard=s0
";
    let err = compile_cast_graph(self_loop, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::CastGraphCycle, ErrorStage::CastGraph);

    // 2. 2-cycle & 5-cycle
    let two_cycle = "\
version 1
node a repr=f32
node b repr=bf16
edge a -> b kind=narrow
edge b -> a kind=promote
shard s0 budget=65536
bind exact:a from=a to=b shard=s0
";
    let err = compile_cast_graph(two_cycle, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::CastGraphCycle, ErrorStage::CastGraph);

    let five_cycle = "\
version 1
node n0 repr=f32
node n1 repr=bf16
node n2 repr=f32
node n3 repr=f16
node n4 repr=f32
node n5 repr=bf16
edge n0 -> n1 kind=narrow
edge n1 -> n2 kind=promote
edge n2 -> n3 kind=narrow
edge n3 -> n4 kind=promote
edge n4 -> n5 kind=narrow
edge n5 -> n1 kind=promote
shard s0 budget=65536
bind exact:a from=n0 to=n1 shard=s0
";
    let err = compile_cast_graph(five_cycle, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::CastGraphCycle, ErrorStage::CastGraph);

    // 3. Diamond ambiguity -> E_AMBIGUOUS_CAST_PATH
    let diamond = "\
version 1
node a repr=f32
node b repr=bf16
node c repr=f16
node d repr=f64
edge a -> b kind=narrow
edge a -> c kind=narrow
edge b -> d kind=promote
edge c -> d kind=promote
shard s0 budget=65536
bind exact:a from=a to=d shard=s0
";
    let err = compile_cast_graph(diamond, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::AmbiguousCastPath, ErrorStage::CastGraph);

    // 4. Unreachable path -> E_UNREACHABLE_CAST_PATH
    let unreachable = "\
version 1
node a repr=f32
node b repr=bf16
shard s0 budget=65536
bind exact:a from=a to=b shard=s0
";
    let err = compile_cast_graph(unreachable, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::UnreachableCastPath, ErrorStage::CastGraph);

    // 5. Forbidden edges: quant->quant, f64->quant, same-dtype distinct nodes, wrong promote/narrow direction
    let illegal_edges = [
        // quant -> quant
        "version 1\nnode a repr=f32\nnode q1 repr=int8_sym block_size=32 scale_dtype=f32\nnode q2 repr=int4_sym block_size=32 scale_dtype=f32\nedge a -> q1 kind=quantize\nedge q1 -> q2 kind=quantize\nshard s0 budget=65536\nbind exact:a from=a to=q1 shard=s0\n",
        // f64 -> quant
        "version 1\nnode a repr=f64\nnode q1 repr=int8_sym block_size=32 scale_dtype=f32\nedge a -> q1 kind=quantize\nshard s0 budget=65536\nbind exact:a from=a to=q1 shard=s0\n",
        // same-dtype distinct nodes
        "version 1\nnode a repr=f32\nnode b repr=f32\nedge a -> b kind=promote\nshard s0 budget=65536\nbind exact:a from=a to=b shard=s0\n",
        // wrong direction: f32 -> bf16 labeled promote
        "version 1\nnode a repr=f32\nnode b repr=bf16\nedge a -> b kind=promote\nshard s0 budget=65536\nbind exact:a from=a to=b shard=s0\n",
    ];
    for g in illegal_edges {
        let err = compile_cast_graph(g, inv, InventoryFormat::Tsv).unwrap_err();
        assert_lib_error(&err, ErrorCode::IllegalCastEdge, ErrorStage::CastGraph);
    }

    // 6. Alternating 17-node chain exceeds MAX_CAST_PATH_LEN (16)
    let mut long_chain = String::from("version 1\n");
    let chain_len = MAX_CAST_PATH_LEN + 1;
    for i in 0..chain_len {
        let repr = if i % 2 == 0 { "f32" } else { "bf16" };
        let _ = writeln!(long_chain, "node n{i} repr={repr}");
    }
    for i in 0..(chain_len - 1) {
        let kind = if i % 2 == 0 { "narrow" } else { "promote" };
        let _ = writeln!(long_chain, "edge n{i} -> n{} kind={kind}", i + 1);
    }
    let _ = writeln!(long_chain, "shard s0 budget=65536");
    let _ = writeln!(
        long_chain,
        "bind exact:a from=n0 to=n{} shard=s0",
        chain_len - 1
    );
    let err = compile_cast_graph(&long_chain, inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::LimitExceeded, ErrorStage::CastGraph);

    // 7. Exceeding MAX_CAST_PLACEMENTS fails closed before allocation
    let over_tensors = (MAX_CAST_PLACEMENTS / 3) + 1;
    let over_graph = "\
version 1
default align=16 budget=18446744073709551615
node n_f32 repr=f32
node n_q4a repr=int4_asym block_size=16 scale_dtype=bf16 zp_dtype=u8
edge n_f32 -> n_q4a kind=quantize
shard s0
bind prefix:t from=n_f32 to=n_q4a shard=s0
";
    let mut over_inv = String::from("name\tdtype\tshape\n");
    for i in 0..over_tensors {
        let _ = writeln!(over_inv, "t{i:05}\tf32\t16");
    }
    let err = compile_cast_graph(over_graph, &over_inv, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::LimitExceeded, ErrorStage::CastGraph);
}

#[test]
fn cast_graph_aux_name_collision_and_non_collision_cases() {
    let graph = "\
version 1
default align=64 budget=1048576
node n_f32 repr=f32
node n_q8a repr=int8_asym block_size=16 scale_dtype=f32 zp_dtype=u8
edge n_f32 -> n_q8a kind=quantize
shard s0
bind prefix:w from=n_f32 to=n_q8a shard=s0
";
    // {w, w.__scale} both quantized -> E_SYNTH_NAME_COLLISION
    let inv_scale_col = "name\tdtype\tshape\nw\tf32\t32\nw.__scale\tf32\t32\n";
    let err = compile_cast_graph(graph, inv_scale_col, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::SynthNameCollision, ErrorStage::CastGraph);

    // {w, w.__zp} both quantized -> E_SYNTH_NAME_COLLISION
    let inv_zp_col = "name\tdtype\tshape\nw\tf32\t32\nw.__zp\tf32\t32\n";
    let err = compile_cast_graph(graph, inv_zp_col, InventoryFormat::Tsv).unwrap_err();
    assert_lib_error(&err, ErrorCode::SynthNameCollision, ErrorStage::CastGraph);

    // {w.__scale} alone quantized -> accepted as w.__scale.__scale & w.__scale.__zp
    let inv_alone = "name\tdtype\tshape\nw.__scale\tf32\t32\n";
    let plan = compile_cast_graph(graph, inv_alone, InventoryFormat::Tsv).unwrap();
    let names: Vec<&str> = plan.shards[0]
        .placements
        .iter()
        .map(|p| p.name.as_str())
        .collect();
    assert_eq!(
        names,
        vec!["w.__scale", "w.__scale.__scale", "w.__scale.__zp"]
    );
    let json = render_cast_graph_plan_json_checked(&plan).unwrap();
    verify_compiled_cast_graph_json(graph, inv_alone, InventoryFormat::Tsv, &json).unwrap();
}

#[test]
fn verify_cast_graph_rejects_tampered_dag_synthesis_and_overhead_proof() {
    let graph = "\
version 1
default align=64 end_align=64 header=0 budget=65536 order=name_asc
node n_f32 repr=f32
node n_q4a repr=int4_asym block_size=16 scale_dtype=bf16 zp_dtype=u8
edge n_f32 -> n_q4a kind=quantize
shard s0
bind exact:w from=n_f32 to=n_q4a shard=s0
";
    let inv = "name\tdtype\tshape\nw\tf32\t32\n";
    let plan = compile_cast_graph(graph, inv, InventoryFormat::Tsv).unwrap();
    let base_json = render_cast_graph_plan_json_checked(&plan).unwrap();

    let tmp = TempWorkDir::new("cg_tamper");
    let g_p = tmp.write_file("t.castgraph", graph.as_bytes());
    let i_p = tmp.write_file("t.tsv", inv.as_bytes());

    let run_tampered = |doc: &TestJson, expected_check: &str| {
        let bytes = format!("{}\n", doc.to_json_string());
        let out = run_cli_with_stdin(
            &[
                "verify-cast-graph",
                "--graph",
                g_p.to_str().unwrap(),
                "--inventory",
                i_p.to_str().unwrap(),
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
        assert_eq!(got_check, expected_check);
    };

    // 1. Tamper cast_paths -> cast_graph_dag
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let cp = &mut doc.get_mut("cast_paths").unwrap().as_array_mut().unwrap()[0];
        *cp.get_mut("to_node").unwrap() = TestJson::Str("n_f32".into());
        run_tampered(&doc, "cast_graph_dag");
    }

    // 2. Tamper aux synthesis (drop w.__zp) -> cast_graph_synthesis
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let s0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
        let placements = s0.get_mut("placements").unwrap().as_array_mut().unwrap();
        placements.retain(|p| p.get("name").unwrap().as_str() != Some("w.__zp"));
        let new_len = placements.len() as u64;
        *s0.get_mut("placement_count").unwrap() = TestJson::U64(new_len);
        run_tampered(&doc, "cast_graph_synthesis");
    }

    // 3. Tamper pad_upper_bound_bytes -> cast_graph_overhead_proof
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let s0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
        *s0.get_mut("pad_upper_bound_bytes").unwrap() = TestJson::U64(0);
        run_tampered(&doc, "cast_graph_overhead_proof");
    }

    // 4. Tamper compression_bps -> cast_graph_overhead_proof
    {
        let mut doc = parse_test_json(&base_json).unwrap();
        let sum = doc.get_mut("summary").unwrap();
        let cur = sum.get("compression_bps").unwrap().as_u64().unwrap();
        *sum.get_mut("compression_bps").unwrap() = TestJson::U64(cur + 1);
        run_tampered(&doc, "cast_graph_overhead_proof");
    }
}

#[test]
fn verify_cast_graph_rejects_bind_from_dtype_mismatch_even_with_edited_src_dtype() {
    let cases: [(&str, &str, &str, &str); 4] = [
        // 1. Identity f32 -> f32 with i32 tensor (cast_applied = false)
        (
            "identity_f32_with_i32",
            "version 1\ndefault align=64 end_align=64 header=0 budget=65536 order=name_asc\nnode n_f32 repr=f32\nshard s0\nbind exact:w from=n_f32 to=n_f32 shard=s0\n",
            "f32",
            "i32",
        ),
        // 2. Narrow f32 -> bf16 with i32 tensor (int -> float forbidden)
        (
            "narrow_f32_bf16_with_i32",
            "version 1\ndefault align=64 end_align=64 header=0 budget=65536 order=name_asc\nnode n_f32 repr=f32\nnode n_bf16 repr=bf16\nedge n_f32 -> n_bf16 kind=narrow\nshard s0\nbind exact:w from=n_f32 to=n_bf16 shard=s0\n",
            "f32",
            "i32",
        ),
        // 3. Quantize f32 -> int8_sym with i32 tensor (int quantize source forbidden)
        (
            "quantize_f32_int8_with_i32",
            "version 1\ndefault align=64 end_align=64 header=0 budget=65536 order=name_asc\nnode n_f32 repr=f32\nnode n_q8 repr=int8_sym block_size=16 scale_dtype=f32\nedge n_f32 -> n_q8 kind=quantize\nshard s0\nbind exact:w from=n_f32 to=n_q8 shard=s0\n",
            "f32",
            "i32",
        ),
        // 4. Quantize f16 -> int4_sym with bf16 tensor (peer 16-bit mismatch forbidden)
        (
            "quantize_f16_int4_with_bf16",
            "version 1\ndefault align=64 end_align=64 header=0 budget=65536 order=name_asc\nnode n_f16 repr=f16\nnode n_q4 repr=int4_sym block_size=16 scale_dtype=f16\nedge n_f16 -> n_q4 kind=quantize\nshard s0\nbind exact:w from=n_f16 to=n_q4 shard=s0\n",
            "f16",
            "bf16",
        ),
    ];

    let tmp = TempWorkDir::new("cg_from_dtype_mismatch");
    for (label, graph, good_dt, bad_dt) in cases {
        let good_inv = format!("name\tdtype\tshape\nw\t{good_dt}\t32\n");
        let bad_inv = format!("name\tdtype\tshape\nw\t{bad_dt}\t32\n");

        // Compiler accepts good_inv and rejects bad_inv with E_ILLEGAL_CAST
        let plan = compile_cast_graph(graph, &good_inv, InventoryFormat::Tsv)
            .unwrap_or_else(|e| panic!("{label}: good_inv failed: {e}"));
        let base_json = render_cast_graph_plan_json_checked(&plan).unwrap();

        let err = compile_cast_graph(graph, &bad_inv, InventoryFormat::Tsv)
            .expect_err("cast-graph must reject mismatched inventory dtype");
        assert_lib_error(&err, ErrorCode::IllegalCast, ErrorStage::Cast);

        // Edit every placement's src_dtype to bad_dt so placement.src_dtype matches bad_inv
        let mut doc = parse_test_json(&base_json).unwrap();
        for sh in doc.get_mut("shards").unwrap().as_array_mut().unwrap() {
            for pl in sh.get_mut("placements").unwrap().as_array_mut().unwrap() {
                *pl.get_mut("src_dtype").unwrap() = TestJson::Str(bad_dt.to_string());
            }
        }
        let edited_json = format!("{}\n", doc.to_json_string());
        assert_ne!(edited_json, base_json);

        let g_p = tmp.write_file(&format!("{label}.castgraph"), graph.as_bytes());
        let bad_i_p = tmp.write_file(&format!("{label}.bad.tsv"), bad_inv.as_bytes());

        // CLI verify-cast-graph MUST reject with exit 1, E_VERIFY_MISMATCH, check="cast_legality"
        let out = run_cli_with_stdin(
            &[
                "verify-cast-graph",
                "--graph",
                g_p.to_str().unwrap(),
                "--inventory",
                bad_i_p.to_str().unwrap(),
                "--compiled",
                "-",
            ],
            edited_json.as_bytes(),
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
        assert_eq!(
            got_check, "cast_legality",
            "{label}: unexpected verify check"
        );
    }
}
