#![forbid(unsafe_code)]

mod common;

use std::collections::BTreeSet;
use std::fmt::Write as _;

use checkpoint_plan_dsl::limits::MAX_HEADER_BYTES;
use checkpoint_plan_dsl::{
    audit_compiled_plan_bytes, compile_cast_graph_bytes, compile_plan_bytes, compile_reshard_bytes,
    decode_plan_binary, diff_compiled_plans, encode_plan_binary,
    render_cast_graph_plan_json_checked, render_error_json, render_plan_json,
    render_reshard_plan_json_checked, sha256_bytes, sha256_hex, verify_compiled_cast_graph_bytes,
    verify_compiled_plan_bytes, verify_compiled_reshard_bytes, ArtifactFormat, CompileError,
    ContextValue, DType, ErrorCode, ErrorStage, InventoryFormat, MigrationCostParams, OrderMode,
    QuantScheme, ShardDiffStatus, TensorDiffKind, VerifyCheck,
};
use common::{
    assert_cli_error, assert_closed_error_schema, external_oracle_verify, parse_test_json,
    run_cli_with_stdin, TestJson,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn gen_range(&mut self, upper: usize) -> usize {
        (self.next_u64() as usize) % upper
    }
}

fn check_closed_err(err: &CompileError) -> TestJson {
    let rendered = render_error_json(err);
    let doc = parse_test_json(&rendered).expect("valid error JSON");
    assert_closed_error_schema(&doc);
    doc
}

fn err_check_str(err: &CompileError) -> Option<&str> {
    err.context.iter().find_map(|(k, v)| match (*k, v) {
        ("check", ContextValue::Str(s)) => Some(s.as_str()),
        _ => None,
    })
}

fn err_reason_str(err: &CompileError) -> Option<&str> {
    err.context.iter().find_map(|(k, v)| match (*k, v) {
        ("reason", ContextValue::Str(s)) => Some(s.as_str()),
        _ => None,
    })
}

fn err_operation_str(err: &CompileError) -> Option<&str> {
    err.context.iter().find_map(|(k, v)| match (*k, v) {
        ("operation", ContextValue::Str(s)) => Some(s.as_str()),
        _ => None,
    })
}

fn legal_cast_for(rng: &mut SplitMix64, src: DType) -> DType {
    let legal: Vec<DType> = DType::ALL
        .iter()
        .copied()
        .filter(|&d| src.is_legal_cast(d))
        .collect();
    legal[rng.gen_range(legal.len())]
}

// ===========================================================================
// Family 1: Compiled Plan Differential & Binary Round-Trip Property (200 plans)
// ===========================================================================

#[test]
fn family1_compiled_plan_differential_and_binary_roundtrip_property() {
    let mut rng = SplitMix64::new(0xC0D1_0001_0000_0001);
    let orders = [
        OrderMode::NameAsc,
        OrderMode::SizeDescNameAsc,
        OrderMode::RuleOrderNameAsc,
    ];
    let aligns = [16u64, 64, 256, 4096];

    let mut accepted_plans = 0usize;
    let mut seen_dtypes: BTreeSet<DType> = BTreeSet::new();
    let mut order_shard_counts = [0usize; 3];
    let mut rank0_count = 0usize;
    let mut rank8_count = 0usize;
    let mut pad_zero_count = 0usize;
    let mut pad_nonzero_count = 0usize;

    for case in 0..200usize {
        let num_shards = 1 + (case % 3);
        let mut plan_src = String::from("version 1\ndefault budget=1073741824\n");
        for s in 0..num_shards {
            let ord_idx = (case + s) % 3;
            order_shard_counts[ord_idx] += 1;
            let align = aligns[rng.gen_range(aligns.len())];
            let end_align = aligns[rng.gen_range(aligns.len())];
            let header = if case % 4 == 0 {
                0
            } else {
                1 + (rng.gen_range(127) as u64)
            };
            let _ = writeln!(
                plan_src,
                "shard s{s} align={align} end_align={end_align} header={header} order={}",
                orders[ord_idx].as_str()
            );
        }

        let num_tensors = num_shards + 1 + rng.gen_range(5);
        let mut inv_tsv = String::from("name\tdtype\tshape\n");
        let mut inv_json = String::from("{\"schema_version\":1,\"tensors\":[");

        for t in 0..num_tensors {
            let shard_idx = t % num_shards;
            let src_dt = DType::ALL[(case + t) % DType::ALL.len()];
            seen_dtypes.insert(src_dt);
            let dst_dt = legal_cast_for(&mut rng, src_dt);
            let name = format!("t_{case:03}_{t:02}");

            // Force rank-0 and rank-8 coverage deterministically plus random ranks
            let shape: Vec<u64> = if t == 0 && case % 5 == 0 {
                rank0_count += 1;
                vec![]
            } else if t == 0 && case % 5 == 1 {
                rank8_count += 1;
                vec![2, 1, 2, 1, 2, 1, 2, 1]
            } else {
                let rank = 1 + rng.gen_range(3);
                (0..rank).map(|_| 1 + (rng.gen_range(13) as u64)).collect()
            };

            let shape_tsv = if shape.is_empty() {
                "scalar".to_string()
            } else {
                shape
                    .iter()
                    .map(u64::to_string)
                    .collect::<Vec<_>>()
                    .join("x")
            };
            let _ = writeln!(inv_tsv, "{name}\t{}\t{shape_tsv}", src_dt.as_str());

            if t > 0 {
                inv_json.push(',');
            }
            let shape_json = shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join(",");
            let _ = write!(
                inv_json,
                "{{\"name\":\"{name}\",\"dtype\":\"{}\",\"shape\":[{shape_json}]}}",
                src_dt.as_str()
            );

            let _ = writeln!(
                plan_src,
                "assign exact:{name} shard=s{shard_idx} cast={}",
                dst_dt.as_str()
            );
        }
        inv_json.push_str("]}\n");

        let p_tsv = compile_plan_bytes(
            plan_src.as_bytes(),
            inv_tsv.as_bytes(),
            InventoryFormat::Tsv,
        )
        .expect("generated plan TSV must compile");
        let p_json = compile_plan_bytes(
            plan_src.as_bytes(),
            inv_json.as_bytes(),
            InventoryFormat::Json,
        )
        .expect("generated plan JSON must compile");
        assert_eq!(
            p_tsv, p_json,
            "JSON vs TSV invariance failed at case {case}"
        );
        accepted_plans += 1;

        for sh in &p_tsv.shards {
            for pl in &sh.tensors {
                if pl.pad_before_bytes == 0 {
                    pad_zero_count += 1;
                } else {
                    pad_nonzero_count += 1;
                }
            }
        }

        let json_str = render_plan_json(&p_tsv);
        let receipt = verify_compiled_plan_bytes(
            plan_src.as_bytes(),
            inv_tsv.as_bytes(),
            InventoryFormat::Tsv,
            json_str.as_bytes(),
        )
        .expect("verifier must accept compiled plan");
        assert_eq!(receipt.status, "ok");

        // Standalone audit on both JSON and .cpd
        let audit_json =
            audit_compiled_plan_bytes(json_str.as_bytes(), Some(ArtifactFormat::Json), None)
                .expect("audit must accept valid JSON plan");
        assert_eq!(audit_json.status, "ok");

        let cpd_bytes = encode_plan_binary(&p_tsv).expect("binary encode");
        assert_eq!(
            decode_plan_binary(&cpd_bytes).expect("binary decode"),
            p_tsv,
            "binary round-trip mismatch at case {case}"
        );
        let audit_bin = audit_compiled_plan_bytes(&cpd_bytes, Some(ArtifactFormat::Binary), None)
            .expect("audit must accept valid .cpd plan");
        assert_eq!(audit_bin.status, "ok");

        // Independent external u128 oracle
        let parsed = parse_test_json(&json_str).expect("parse rendered JSON");
        external_oracle_verify(&plan_src, &inv_tsv, "tsv", &parsed)
            .unwrap_or_else(|e| panic!("external oracle failed at case {case}: {e}"));
    }

    // Hard non-vacuity assertions
    assert!(
        accepted_plans >= 190,
        "accepted_plans={accepted_plans} < 190"
    );
    assert_eq!(seen_dtypes.len(), 8, "all 8 DTypes must be covered");
    for (idx, &cnt) in order_shard_counts.iter().enumerate() {
        assert!(cnt >= 30, "OrderMode[{idx}] shard count {cnt} < 30");
    }
    assert!(rank0_count >= 10, "rank0_count={rank0_count} < 10");
    assert!(rank8_count >= 10, "rank8_count={rank8_count} < 10");
    assert!(pad_zero_count >= 10, "pad_zero_count={pad_zero_count} < 10");
    assert!(
        pad_nonzero_count >= 10,
        "pad_nonzero_count={pad_nonzero_count} < 10"
    );
}

// ===========================================================================
// Family 2: Reshard Conservation & Adversarial Tamper Property (150 topologies)
// ===========================================================================

#[test]
fn family2_reshard_conservation_and_adversarial_tamper_property() {
    let mut rng = SplitMix64::new(0xC0D1_0002_0000_0002);
    let mut accepted = 0usize;
    let mut strategy_hits = [0usize; 4]; // replicate, tp_split, moe_expert, moe_split
    let mut div_even_hits = 0usize;
    let mut div_balanced_hits = 0usize;
    let mut tamper_hits = [0usize; 6];

    for case in 0..150usize {
        let pp = 1 + (case % 2) as u64;
        let tp = 2 + (rng.gen_range(2) as u64); // 2 or 3
        let ep = 2 + (rng.gen_range(2) as u64); // 2 or 3
        let experts = ep * 2;
        let div_str = if case % 2 == 0 {
            div_even_hits += 1;
            "even"
        } else {
            div_balanced_hits += 1;
            "balanced"
        };
        let split_dim = if div_str == "even" {
            tp * (2 + (rng.gen_range(3) as u64))
        } else {
            tp * 2 + 1 // balanced remainder
        };

        let mut spec = format!(
            "version 1\ntopology pp={pp} tp={tp} ep={ep}\ndefault align=64 end_align=64 header=0 budget=1048576 order=name_asc\n"
        );
        let mut inv = String::from("name\tdtype\tshape\n");

        // Stage 0: replicate + tp_split + moe_expert + moe_split
        spec.push_str("reshard exact:rep.w pp=0 strategy=replicate\n");
        let _ = writeln!(inv, "rep.w\tu8\t8x4");
        strategy_hits[0] += 1;

        let _ = writeln!(
            spec,
            "reshard exact:dense.w pp=0 strategy=tp_split axis=0 div={div_str}"
        );
        let _ = writeln!(inv, "dense.w\tu8\t{split_dim}x4");
        strategy_hits[1] += 1;

        let _ = writeln!(
            spec,
            "reshard glob:moe.*.gate pp=0 strategy=moe_expert experts={experts} expert_segment=1"
        );
        for e in 0..experts {
            let _ = writeln!(inv, "moe.{e}.gate\tu8\t4x4");
        }
        strategy_hits[2] += 1;

        let moe_pp = if pp > 1 { 1 } else { 0 };
        let _ = writeln!(
            spec,
            "reshard prefix:exp.w. pp={moe_pp} strategy=moe_split axis=0 div={div_str} experts={experts} expert_segment=2"
        );
        for e in 0..experts {
            let _ = writeln!(inv, "exp.w.{e}\tu8\t{split_dim}x2");
        }
        strategy_hits[3] += 1;

        if pp > 1 {
            spec.push_str("reshard exact:stage1.rep pp=1 strategy=replicate\n");
            let _ = writeln!(inv, "stage1.rep\tu8\t8");
        }

        let compiled = compile_reshard_bytes(spec.as_bytes(), inv.as_bytes(), InventoryFormat::Tsv)
            .unwrap_or_else(|e| panic!("reshard case {case} failed: {e}"));
        let valid_json = render_reshard_plan_json_checked(&compiled).unwrap();
        verify_compiled_reshard_bytes(
            spec.as_bytes(),
            inv.as_bytes(),
            InventoryFormat::Tsv,
            valid_json.as_bytes(),
        )
        .expect("valid reshard plan must verify");
        accepted += 1;

        // Deterministic tamper application (25 per kind across 150 cases)
        let tamper_kind = case % 6;
        let mut doc = parse_test_json(&valid_json).unwrap();
        let expected_check = match tamper_kind {
            // 0: slice_gap_1 -> ReshardConservation
            0 => {
                let sh0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                let dense = sh0
                    .get_mut("slices")
                    .unwrap()
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|s| s.get("source_tensor").unwrap().as_str() == Some("dense.w"))
                    .unwrap();
                let cur = dense.get("slice_end").unwrap().as_u64().unwrap();
                *dense.get_mut("slice_end").unwrap() = TestJson::U64(cur - 1);
                VerifyCheck::ReshardConservation
            }
            // 1: slice_overlap_1 -> ReshardConservation
            1 => {
                let tp1_idx = ep as usize; // pp=0, tp=1, ep=0
                let sh = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[tp1_idx];
                let dense = sh
                    .get_mut("slices")
                    .unwrap()
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|s| s.get("source_tensor").unwrap().as_str() == Some("dense.w"))
                    .unwrap();
                let cur = dense.get("slice_start").unwrap().as_u64().unwrap();
                *dense.get_mut("slice_start").unwrap() = TestJson::U64(cur - 1);
                VerifyCheck::ReshardConservation
            }
            // 2: wrong_ep_rank -> ReshardExpertRouting
            2 => {
                let sh0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                let moe = sh0
                    .get_mut("slices")
                    .unwrap()
                    .as_array_mut()
                    .unwrap()
                    .iter_mut()
                    .find(|s| s.get("source_tensor").unwrap().as_str() == Some("moe.0.gate"))
                    .unwrap();
                *moe.get_mut("expert_id").unwrap() = TestJson::U64(experts - 1);
                VerifyCheck::ReshardExpertRouting
            }
            // 3: dropped_replica -> ReshardConservation
            3 => {
                let sh0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                let slices = sh0.get_mut("slices").unwrap().as_array_mut().unwrap();
                slices.retain(|s| s.get("source_tensor").unwrap().as_str() != Some("rep.w"));
                let n = slices.len() as u64;
                *sh0.get_mut("slice_count").unwrap() = TestJson::U64(n);
                VerifyCheck::ReshardConservation
            }
            // 4: over_budget_shard (tampered headroom conservation) -> ShardConservation
            4 => {
                let sh0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                let hr = sh0.get("budget_headroom_bytes").unwrap().as_u64().unwrap();
                *sh0.get_mut("budget_headroom_bytes").unwrap() = TestJson::U64(hr.wrapping_add(1));
                VerifyCheck::ShardConservation
            }
            // 5: misaligned_offset -> Alignment
            _ => {
                let sh0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                let s0 = &mut sh0.get_mut("slices").unwrap().as_array_mut().unwrap()[0];
                let off = s0.get("offset_bytes").unwrap().as_u64().unwrap();
                *s0.get_mut("offset_bytes").unwrap() = TestJson::U64(off + 1);
                VerifyCheck::Alignment
            }
        };

        let tampered_bytes = format!("{}\n", doc.to_json_string());
        assert_ne!(tampered_bytes.as_bytes(), valid_json.as_bytes());
        let err = verify_compiled_reshard_bytes(
            spec.as_bytes(),
            inv.as_bytes(),
            InventoryFormat::Tsv,
            tampered_bytes.as_bytes(),
        )
        .expect_err("tampered reshard artifact must fail verification");
        check_closed_err(&err);
        assert_eq!(err.code, ErrorCode::VerifyMismatch);
        assert_eq!(err.stage, ErrorStage::Verify);
        assert_eq!(err_check_str(&err), Some(expected_check.as_str()));
        tamper_hits[tamper_kind] += 1;
    }

    assert!(accepted >= 145, "accepted={accepted} < 145");
    for (i, &h) in strategy_hits.iter().enumerate() {
        assert!(h >= 20, "strategy[{i}] hits {h} < 20");
    }
    assert!(div_even_hits >= 20);
    assert!(div_balanced_hits >= 20);
    for (i, &h) in tamper_hits.iter().enumerate() {
        assert!(h >= 25, "reshard tamper[{i}] hits {h} < 25");
    }
}

// ===========================================================================
// Family 3: Cast Graph Cycle / Diamond / Legality / Padding-Bound Property
// ===========================================================================

#[test]
fn family3_cast_graph_dag_legality_padding_bound_and_tamper_property() {
    let mut rng = SplitMix64::new(0xC0D1_0003_0000_0003);
    let block_sizes = [0u64, 16, 32, 64, 128, 256, 4096];
    let scale_dts = [DType::F32, DType::Bf16, DType::F16];
    let zp_dts = [DType::I8, DType::U8];

    let mut accepted_dags = 0usize;
    let mut quant_hits = [0usize; 7];
    let mut dequant_chain_hits = 0usize;
    let mut nonzero_pad_hits = 0usize;
    let mut tamper_hits = [0usize; 4]; // OverheadProof, Synthesis, Dag, from_dtype_mismatch (CastLegality)

    for case in 0..150usize {
        let q_idx = case % QuantScheme::ALL.len();
        let scheme = QuantScheme::ALL[q_idx];
        quant_hits[q_idx] += 1;
        let bs = block_sizes[rng.gen_range(block_sizes.len())];
        let sd = scale_dts[rng.gen_range(scale_dts.len())];
        let zp_clause = if scheme.is_asymmetric() {
            format!(" zp_dtype={}", zp_dts[rng.gen_range(zp_dts.len())].as_str())
        } else {
            String::new()
        };

        let use_dequant_chain = case % 5 == 0;
        let header = if case % 2 == 0 { 17 } else { 0 };
        let mut graph = format!(
            "version 1\ndefault align=64 end_align=64 header={header} budget=1048576 order=name_asc\n"
        );
        graph.push_str("node n_f32 repr=f32\n");
        graph.push_str("node n_bf16 repr=bf16\n");
        let _ = writeln!(
            graph,
            "node n_q repr={} block_size={bs} scale_dtype={}{zp_clause}",
            scheme.as_str(),
            sd.as_str()
        );
        if use_dequant_chain {
            dequant_chain_hits += 1;
            graph.push_str("node n_f16_mid repr=f16\n");
            graph.push_str("node n_q2 repr=int4_sym block_size=32 scale_dtype=bf16\n");
            graph.push_str("edge n_f32 -> n_bf16 kind=narrow\n");
            graph.push_str("edge n_bf16 -> n_q kind=quantize\n");
            graph.push_str("edge n_q -> n_f16_mid kind=dequantize\n");
            graph.push_str("edge n_f16_mid -> n_q2 kind=quantize\n");
            graph.push_str("shard s0\n");
            graph.push_str("bind exact:w0 from=n_f32 to=n_q shard=s0\n");
            graph.push_str("bind exact:w1 from=n_f32 to=n_q2 shard=s0\n");
        } else {
            graph.push_str("edge n_f32 -> n_bf16 kind=narrow\n");
            graph.push_str("edge n_bf16 -> n_q kind=quantize\n");
            graph.push_str("shard s0\n");
            graph.push_str("bind exact:w0 from=n_f32 to=n_q shard=s0\n");
            graph.push_str("bind exact:w1 from=n_f32 to=n_bf16 shard=s0\n");
        }

        let dim0 = 17 + (rng.gen_range(200) as u64);
        let dim1 = 13 + (rng.gen_range(100) as u64);
        let inv = format!("name\tdtype\tshape\nw0\tf32\t{dim0}\nw1\tf32\t{dim1}\n");

        let plan = compile_cast_graph_bytes(graph.as_bytes(), inv.as_bytes(), InventoryFormat::Tsv)
            .unwrap_or_else(|e| panic!("valid DAG case {case} failed: {e}"));
        accepted_dags += 1;

        for sh in &plan.shards {
            assert!(sh.total_pad_bytes <= sh.pad_upper_bound_bytes);
        }
        if plan.summary.total_pad_bytes > 0 {
            nonzero_pad_hits += 1;
        }

        let valid_json = render_cast_graph_plan_json_checked(&plan).unwrap();
        verify_compiled_cast_graph_bytes(
            graph.as_bytes(),
            inv.as_bytes(),
            InventoryFormat::Tsv,
            valid_json.as_bytes(),
        )
        .expect("valid cast-graph must verify");

        // Tamper 100 cases (25 each of 4 checks including from_dtype_mismatch)
        if case < 100 {
            let tk = case % 4;
            let mut doc = parse_test_json(&valid_json).unwrap();
            let mut check_inv = inv.clone();
            let expected_check = match tk {
                0 => {
                    let s0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                    *s0.get_mut("pad_upper_bound_bytes").unwrap() = TestJson::U64(0);
                    VerifyCheck::CastGraphOverheadProof
                }
                1 => {
                    let s0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                    let pl = s0
                        .get_mut("placements")
                        .unwrap()
                        .as_array_mut()
                        .unwrap()
                        .iter_mut()
                        .find(|p| p.get("name").unwrap().as_str() == Some("w0.__scale"))
                        .unwrap();
                    let cur = pl.get("dst_bytes").unwrap().as_u64().unwrap();
                    *pl.get_mut("dst_bytes").unwrap() = TestJson::U64(cur + 1);
                    VerifyCheck::CastGraphSynthesis
                }
                2 => {
                    let cp = &mut doc.get_mut("cast_paths").unwrap().as_array_mut().unwrap()[0];
                    *cp.get_mut("nodes").unwrap() =
                        TestJson::Array(vec![TestJson::Str("n_f32".into())]);
                    VerifyCheck::CastGraphDag
                }
                _ => {
                    // from_dtype_mismatch: replace w0 dtype f32 -> i32 in both inventory and compiled placements
                    check_inv = inv.replacen("w0\tf32\t", "w0\ti32\t", 1);
                    assert_ne!(check_inv, inv);
                    let comp_err = compile_cast_graph_bytes(
                        graph.as_bytes(),
                        check_inv.as_bytes(),
                        InventoryFormat::Tsv,
                    )
                    .expect_err("compiler must reject mismatched from_dtype inventory");
                    assert_eq!(comp_err.code, ErrorCode::IllegalCast);

                    let s0 = &mut doc.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
                    for pl in s0.get_mut("placements").unwrap().as_array_mut().unwrap() {
                        if pl.get("parent_tensor").unwrap().as_str() == Some("w0") {
                            *pl.get_mut("src_dtype").unwrap() = TestJson::Str("i32".into());
                        }
                    }
                    VerifyCheck::CastLegality
                }
            };
            let tampered = format!("{}\n", doc.to_json_string());
            assert_ne!(tampered.as_bytes(), valid_json.as_bytes());
            let err = verify_compiled_cast_graph_bytes(
                graph.as_bytes(),
                check_inv.as_bytes(),
                InventoryFormat::Tsv,
                tampered.as_bytes(),
            )
            .expect_err("tampered cast-graph must fail");
            check_closed_err(&err);
            assert_eq!(err.code, ErrorCode::VerifyMismatch);
            assert_eq!(err_check_str(&err), Some(expected_check.as_str()));
            tamper_hits[tk] += 1;
        }
    }

    // 100 hostile graphs: 30 cycles + 20 diamonds + 20 illegal edges + 15 unreachable + 15 collisions
    let inv_h = "name\tdtype\tshape\na\tf32\t32\n";
    let mut cycle_hits = 0usize;
    let mut ambig_hits = 0usize;
    let mut illegal_edge_hits = 0usize;
    let mut unreach_hits = 0usize;
    let mut collision_hits = 0usize;

    // 30 cycles (self-loop, 2-cycle, 3..=12-cycle with disconnected acyclic components)
    for c in 0..30usize {
        let len = 1 + (c % 12); // 1..=12
        let mut g = String::from("version 1\nnode acyc0 repr=f32\nnode acyc1 repr=bf16\n");
        for i in 0..len {
            let repr = if i % 2 == 0 { "f32" } else { "bf16" };
            let _ = writeln!(g, "node c{i} repr={repr}");
        }
        g.push_str("edge acyc0 -> acyc1 kind=narrow\n");
        for i in 0..len {
            let next = (i + 1) % len;
            let kind = if i % 2 == 0 { "narrow" } else { "promote" };
            let _ = writeln!(g, "edge c{i} -> c{next} kind={kind}");
        }
        g.push_str("shard s0 budget=65536\nbind exact:a from=acyc0 to=acyc1 shard=s0\n");
        let err = compile_cast_graph_bytes(g.as_bytes(), inv_h.as_bytes(), InventoryFormat::Tsv)
            .expect_err("cyclic graph must fail");
        check_closed_err(&err);
        assert_eq!(err.code, ErrorCode::CastGraphCycle);
        cycle_hits += 1;
    }

    // 20 diamonds -> E_AMBIGUOUS_CAST_PATH
    for d in 0..20usize {
        let g = format!(
            "version 1\nnode n0 repr=f32\nnode b{d} repr=bf16\nnode c{d} repr=f16\nnode end repr=f64\n\
             edge n0 -> b{d} kind=narrow\nedge n0 -> c{d} kind=narrow\n\
             edge b{d} -> end kind=promote\nedge c{d} -> end kind=promote\n\
             shard s0 budget=65536\nbind exact:a from=n0 to=end shard=s0\n"
        );
        let err = compile_cast_graph_bytes(g.as_bytes(), inv_h.as_bytes(), InventoryFormat::Tsv)
            .expect_err("diamond must fail");
        check_closed_err(&err);
        assert_eq!(err.code, ErrorCode::AmbiguousCastPath);
        ambig_hits += 1;
    }

    // 20 illegal edges -> E_ILLEGAL_CAST_EDGE
    for idx in 0..20usize {
        let g = match idx % 4 {
            0 => "version 1\nnode a repr=f32\nnode q1 repr=int8_sym block_size=16 scale_dtype=f32\nnode q2 repr=nf4 block_size=16 scale_dtype=f32\nedge a -> q1 kind=quantize\nedge q1 -> q2 kind=quantize\nshard s0 budget=65536\nbind exact:a from=a to=q1 shard=s0\n",
            1 => "version 1\nnode a repr=f64\nnode q1 repr=fp8_e4m3 block_size=16 scale_dtype=f32\nedge a -> q1 kind=quantize\nshard s0 budget=65536\nbind exact:a from=a to=q1 shard=s0\n",
            2 => "version 1\nnode a repr=f32\nnode b repr=f32\nedge a -> b kind=promote\nshard s0 budget=65536\nbind exact:a from=a to=b shard=s0\n",
            _ => "version 1\nnode a repr=bf16\nnode b repr=f16\nedge a -> b kind=narrow\nshard s0 budget=65536\nbind exact:a from=a to=b shard=s0\n",
        };
        let err = compile_cast_graph_bytes(g.as_bytes(), inv_h.as_bytes(), InventoryFormat::Tsv)
            .expect_err("illegal edge must fail");
        check_closed_err(&err);
        assert_eq!(err.code, ErrorCode::IllegalCastEdge);
        illegal_edge_hits += 1;
    }

    // 15 unreachable paths -> E_UNREACHABLE_CAST_PATH
    for u in 0..15usize {
        let g = format!(
            "version 1\nnode a{u} repr=f32\nnode b{u} repr=bf16\nshard s0 budget=65536\nbind exact:a from=a{u} to=b{u} shard=s0\n"
        );
        let err = compile_cast_graph_bytes(g.as_bytes(), inv_h.as_bytes(), InventoryFormat::Tsv)
            .expect_err("unreachable path must fail");
        check_closed_err(&err);
        assert_eq!(err.code, ErrorCode::UnreachableCastPath);
        unreach_hits += 1;
    }

    // 15 synth name collisions -> E_SYNTH_NAME_COLLISION
    for c in 0..15usize {
        let suffix = if c % 2 == 0 { ".__scale" } else { ".__zp" };
        let g = "version 1\nnode n0 repr=f32\nnode q0 repr=int4_asym block_size=16 scale_dtype=bf16 zp_dtype=u8\nedge n0 -> q0 kind=quantize\nshard s0 budget=65536\nbind prefix:w from=n0 to=q0 shard=s0\n";
        let inv_col = format!("name\tdtype\tshape\nw{c}\tf32\t32\nw{c}{suffix}\tf32\t32\n");
        let err = compile_cast_graph_bytes(g.as_bytes(), inv_col.as_bytes(), InventoryFormat::Tsv)
            .expect_err("synth collision must fail");
        check_closed_err(&err);
        assert_eq!(err.code, ErrorCode::SynthNameCollision);
        collision_hits += 1;
    }

    assert!(accepted_dags >= 145);
    for (i, &h) in quant_hits.iter().enumerate() {
        assert!(h >= 15, "QuantScheme[{i}] hits {h} < 15");
    }
    assert!(dequant_chain_hits >= 15);
    assert!(nonzero_pad_hits >= 20);
    assert!(cycle_hits >= 30);
    assert!(ambig_hits >= 20);
    assert!(illegal_edge_hits >= 20);
    assert!(unreach_hits >= 15);
    assert!(collision_hits >= 15);
    for (i, &h) in tamper_hits.iter().enumerate() {
        assert!(h >= 20, "cast_graph tamper[{i}] hits {h} < 20");
    }
}

// ===========================================================================
// Family 4: Diff Algebraic Laws Property (120 pairs)
// ===========================================================================

#[test]
fn family4_diff_algebraic_laws_property() {
    let mut rng = SplitMix64::new(0xC0D1_0004_0000_0004);
    let mut executed_pairs = 0usize;
    let mut kind_counts = [0usize; 8];
    let mut unchanged_shards = 0usize;
    let mut modified_shards = 0usize;
    let mut block_size_strictly_larger = 0usize;

    for pair in 0..120usize {
        let sz_base = 8 + (rng.gen_range(24) as u64);
        let old_plan_src = "\
version 1
default align=64 end_align=64 header=0 budget=1048576 order=name_asc
shard s0
shard s1
shard s2
assign exact:t_id shard=s0
assign exact:t_shift shard=s1
assign exact:t_move shard=s1
assign exact:t_recast shard=s1
assign exact:t_mr shard=s1
assign exact:t_shape shard=s1
assign exact:t_rem shard=s2
";
        let old_inv = format!(
            "name\tdtype\tshape\nt_id\tu8\t{sz_base}\nt_shift\tu8\t{sz_base}\nt_move\tu8\t{sz_base}\nt_recast\tf32\t{sz_base}\nt_mr\tf32\t{sz_base}\nt_shape\tf32\t2x{sz_base}\nt_rem\tu8\t{sz_base}\n"
        );
        let new_align = if pair % 2 == 0 { 128 } else { 256 };
        let new_plan_src = format!(
            "version 1\ndefault align=64 end_align=64 header=0 budget=1048576 order=name_asc\n\
             shard s0\nshard s1\nshard s2\n\
             assign exact:t_id shard=s0\n\
             assign exact:t_shift shard=s1 align={new_align}\n\
             assign exact:t_move shard=s2\n\
             assign exact:t_recast shard=s1 cast=bf16\n\
             assign exact:t_mr shard=s2 cast=bf16\n\
             assign exact:t_shape shard=s2 cast=bf16\n\
             assign exact:t_add shard=s2\n"
        );
        let new_inv = format!(
            "name\tdtype\tshape\nt_id\tu8\t{sz_base}\nt_shift\tu8\t{sz_base}\nt_move\tu8\t{sz_base}\nt_recast\tf32\t{sz_base}\nt_mr\tf32\t{sz_base}\nt_shape\tf32\t{sz_base}x2\nt_add\tu8\t{}\n",
            sz_base + 4
        );

        let a = compile_plan_bytes(
            old_plan_src.as_bytes(),
            old_inv.as_bytes(),
            InventoryFormat::Tsv,
        )
        .unwrap();
        let b = compile_plan_bytes(
            new_plan_src.as_bytes(),
            new_inv.as_bytes(),
            InventoryFormat::Tsv,
        )
        .unwrap();

        let p4096 = MigrationCostParams::default();
        let p1 = MigrationCostParams {
            block_size: 1,
            ..MigrationCostParams::default()
        };

        // Identity law
        let d_aa = diff_compiled_plans(&a, &a, &p4096, true).unwrap();
        assert_eq!(d_aa.summary.estimated_cost_units, 0);
        assert_eq!(d_aa.summary.rewritten_shards, 0);

        let d_ab = diff_compiled_plans(&a, &b, &p4096, false).unwrap();
        let d_ab_1 = diff_compiled_plans(&a, &b, &p1, false).unwrap();
        let d_ba = diff_compiled_plans(&b, &a, &p4096, false).unwrap();

        // Summary cost additivity law: summary.estimated_cost_units == sum(entry.estimated_cost_units)
        for d in [&d_ab, &d_ab_1, &d_ba] {
            let sum_entries: u64 = d.tensors.iter().map(|t| t.estimated_cost_units).sum();
            assert_eq!(d.summary.estimated_cost_units, sum_entries);
        }

        // u128 byte-delta conservation law
        assert_eq!(
            (d_ab.summary.old_total_plan_bytes as u128) + (d_ab.summary.total_growth_bytes as u128),
            (d_ab.summary.new_total_plan_bytes as u128) + (d_ab.summary.total_shrink_bytes as u128),
        );
        // Symmetry law
        assert_eq!(
            d_ab.summary.total_growth_bytes,
            d_ba.summary.total_shrink_bytes
        );
        assert_eq!(
            d_ab.summary.total_shrink_bytes,
            d_ba.summary.total_growth_bytes
        );
        assert_eq!(d_ab.summary.added_tensors, d_ba.summary.removed_tensors);
        assert_eq!(d_ab.summary.removed_tensors, d_ba.summary.added_tensors);
        assert_eq!(d_ab.summary.reusable_shards, d_ba.summary.reusable_shards);

        if d_ab.summary.total_aligned_read_bytes > d_ab_1.summary.total_aligned_read_bytes
            && d_ab.summary.total_aligned_write_bytes > d_ab_1.summary.total_aligned_write_bytes
        {
            block_size_strictly_larger += 1;
        }

        for sh in &d_ab.shards {
            match sh.status {
                ShardDiffStatus::Unchanged => unchanged_shards += 1,
                ShardDiffStatus::Modified => modified_shards += 1,
                _ => {}
            }
        }
        for t in &d_ab.tensors {
            let idx = TensorDiffKind::ALL
                .iter()
                .position(|&k| k == t.kind)
                .unwrap();
            kind_counts[idx] += 1;
        }

        executed_pairs += 1;
    }

    assert_eq!(executed_pairs, 120);
    for (i, &c) in kind_counts.iter().enumerate() {
        assert!(
            c >= 10,
            "TensorDiffKind[{}] count {c} < 10",
            TensorDiffKind::ALL[i].as_str()
        );
    }
    assert!(unchanged_shards >= 20);
    assert!(modified_shards >= 20);
    assert!(block_size_strictly_larger >= 20);
}

// ===========================================================================
// Family 5: Near-u64::MAX Overflow Boundary Sweep (all 13 API-reachable ops)
// (Remaining 9 cap/invariant-bounded defensive ops are covered by unit tests
//  in src/compiler.rs and src/cast_graph.rs without loosening any cap.)
// ===========================================================================

#[test]
fn family5_near_u64_max_overflow_boundary_sweep() {
    let mut reached: BTreeSet<String> = BTreeSet::new();
    let mut record = |err: CompileError, expected_op: &str| {
        check_closed_err(&err);
        assert_eq!(
            err.code,
            ErrorCode::IntOverflow,
            "expected E_INT_OVERFLOW for {expected_op}, got {err}"
        );
        let op = err_operation_str(&err).expect("operation context");
        assert_eq!(op, expected_op, "wrong operation name");
        reached.insert(op.to_string());
    };

    // 1. elem_count
    let p_basic = "version 1\nshard s0 align=1 end_align=1 header=0 budget=18446744073709551615\nassign prefix:t shard=s0\n";
    let e = compile_plan_bytes(
        p_basic.as_bytes(),
        b"name\tdtype\tshape\nt0\tu8\t18446744073709551615x2\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "elem_count");

    // 2. src_bytes
    let e = compile_plan_bytes(
        p_basic.as_bytes(),
        b"name\tdtype\tshape\nt0\tf32\t9223372036854775808\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "src_bytes");

    // 3. dst_bytes
    let p_widen = "version 1\nshard s0 align=1 end_align=1 header=0 budget=18446744073709551615\nassign exact:t0 shard=s0 cast=i32\n";
    let e = compile_plan_bytes(
        p_widen.as_bytes(),
        b"name\tdtype\tshape\nt0\ti8\t9223372036854775808\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "dst_bytes");

    // 4. align_offset
    let p_align = "version 1\nshard s0 align=4096 end_align=4096 header=0 budget=18446744073709551615\nassign prefix:t shard=s0\n";
    let e = compile_plan_bytes(
        p_align.as_bytes(),
        b"name\tdtype\tshape\nt0\tu8\t18446744073709551600\nt1\tu8\t1\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "align_offset");

    // 5. end_bytes
    let p_end = "version 1\nshard s0 align=64 end_align=64 header=64 budget=18446744073709551615\nassign exact:t0 shard=s0\n";
    let e = compile_plan_bytes(
        p_end.as_bytes(),
        b"name\tdtype\tshape\nt0\tu8\t18446744073709551615\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "end_bytes");

    // 6. src_sum (two huge f64 tensors narrowed to bf16 so end_bytes fits while src_sum overflows)
    let p_src_sum = "version 1\nshard s0 align=1 end_align=1 header=0 budget=18446744073709551615\nassign prefix:t shard=s0 cast=bf16\n";
    let e = compile_plan_bytes(
        p_src_sum.as_bytes(),
        b"name\tdtype\tshape\nt0\tf64\t2000000000000000000\nt1\tf64\t2000000000000000000\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "src_sum");

    // 7. tail_align
    let p_tail = "version 1\nshard s0 align=1 end_align=4096 header=0 budget=18446744073709551615\nassign exact:t0 shard=s0\n";
    let e = compile_plan_bytes(
        p_tail.as_bytes(),
        b"name\tdtype\tshape\nt0\tu8\t18446744073709551600\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "tail_align");

    // 8. summary_total_src_bytes
    let p_sum_src = "\
version 1
default align=1 end_align=1 header=0 budget=18446744073709551615
shard s0
shard s1
assign exact:t0 shard=s0 cast=bf16
assign exact:t1 shard=s1 cast=bf16
";
    let e = compile_plan_bytes(
        p_sum_src.as_bytes(),
        b"name\tdtype\tshape\nt0\tf64\t2000000000000000000\nt1\tf64\t2000000000000000000\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "summary_total_src_bytes");

    // 9. summary_total_dst_bytes (i8 -> i32 so src fits while dst overflows across 2 shards)
    let p_sum_dst = "\
version 1
default align=1 end_align=1 header=0 budget=18446744073709551615
shard s0
shard s1
assign exact:t0 shard=s0 cast=i32
assign exact:t1 shard=s1 cast=i32
";
    let e = compile_plan_bytes(
        p_sum_dst.as_bytes(),
        b"name\tdtype\tshape\nt0\ti8\t3000000000000000000\nt1\ti8\t3000000000000000000\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "summary_total_dst_bytes");

    // 10. summary_total_plan_bytes (src & dst fit, header + dst + pad across 2 shards overflows u64)
    let p_sum_plan = "\
version 1
default align=4096 end_align=4096 header=4096 budget=18446744073709551615
shard s0
shard s1
assign exact:t0 shard=s0
assign exact:t1 shard=s1
";
    let half_minus = (u64::MAX / 2) - 4096; // 2*half_minus = u64::MAX - 8193 (fits); + 2*4096 header + tail_pad overflows!
    let inv_plan = format!("name\tdtype\tshape\nt0\tu8\t{half_minus}\nt1\tu8\t{half_minus}\n");
    let e = compile_plan_bytes(
        p_sum_plan.as_bytes(),
        inv_plan.as_bytes(),
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "summary_total_plan_bytes");

    // 11. reshard_topology_product
    let spec_ovf = "version 1\ntopology pp=18446744073709551615 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=replicate\n";
    let e = compile_reshard_bytes(
        spec_ovf.as_bytes(),
        b"name\tdtype\tshape\na\tu8\t1\n",
        InventoryFormat::Tsv,
    )
    .unwrap_err();
    record(e, "reshard_topology_product");

    // 12. aligned_io_extent & 13. diff_cost_units
    let base_plan = compile_plan_bytes(
        b"version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n",
        b"name\tdtype\tshape\na\tu8\t16\n",
        InventoryFormat::Tsv,
    )
    .unwrap();
    let mut plan_ext_ovf = base_plan.clone();
    plan_ext_ovf.shards[0].tensors[0].offset_bytes = u64::MAX - 16;
    plan_ext_ovf.shards[0].tensors[0].end_bytes = u64::MAX;
    let e = diff_compiled_plans(
        &base_plan,
        &plan_ext_ovf,
        &MigrationCostParams::default(),
        false,
    )
    .unwrap_err();
    record(e, "aligned_io_extent");

    let mut plan_cost_ovf = base_plan.clone();
    plan_cost_ovf.shards[0].tensors[0].dst_bytes = 2048;
    plan_cost_ovf.shards[0].tensors[0].end_bytes =
        plan_cost_ovf.shards[0].tensors[0].offset_bytes + 2048;
    let e = diff_compiled_plans(
        &base_plan,
        &plan_cost_ovf,
        &MigrationCostParams {
            block_size: 4096,
            read_cost_per_kib: u64::MAX,
            ..MigrationCostParams::default()
        },
        false,
    )
    .unwrap_err();
    record(e, "diff_cost_units");

    let expected_ops = [
        "elem_count",
        "src_bytes",
        "dst_bytes",
        "align_offset",
        "end_bytes",
        "src_sum",
        "tail_align",
        "summary_total_src_bytes",
        "summary_total_dst_bytes",
        "summary_total_plan_bytes",
        "reshard_topology_product",
        "aligned_io_extent",
        "diff_cost_units",
    ];
    for op in expected_ops {
        assert!(
            reached.contains(op),
            "overflow sweep missed operation '{op}'"
        );
    }
}

// ===========================================================================
// Family 6: Byte-Level Parser & Binary Decoder Mutation Fuzzer (5,000+ iters)
// ===========================================================================

fn recompute_cpd_header(mut cpd: Vec<u8>) -> Vec<u8> {
    if cpd.len() < 44 {
        return cpd;
    }
    let body_len = (cpd.len() - 44) as u32;
    cpd[8..12].copy_from_slice(&body_len.to_be_bytes());
    let digest = sha256_bytes(&cpd[44..]);
    cpd[12..44].copy_from_slice(&digest);
    cpd
}

fn mutate_bytes_distinct(rng: &mut SplitMix64, base: &[u8], iter: usize) -> Vec<u8> {
    let mut out = base.to_vec();
    match rng.gen_range(5) {
        0 if !out.is_empty() => {
            let idx = rng.gen_range(out.len());
            out[idx] ^= 1u8 << (rng.gen_range(8) as u8);
        }
        1 if out.len() > 2 => {
            let cut = 1 + rng.gen_range(out.len() - 1);
            out.truncate(cut);
        }
        2 => {
            let pos = if out.is_empty() {
                0
            } else {
                rng.gen_range(out.len())
            };
            out.insert(pos, (iter & 0xFF) as u8);
            out.insert(pos, ((iter >> 8) & 0xFF) as u8);
        }
        3 if out.len() > 4 => {
            let a = rng.gen_range(out.len());
            let b = rng.gen_range(out.len());
            out.swap(a, b);
            out.push(((iter % 251) + 1) as u8);
        }
        _ => {
            out.extend_from_slice(&((iter as u32).to_be_bytes()));
        }
    }
    if out == base {
        out.push(0xFF);
    }
    out
}

#[test]
fn family6_byte_level_parser_and_binary_decoder_mutation_fuzzer() {
    let total_iters: usize = std::env::var("CPD_FUZZ_ITERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(5_000)
        .max(5_000);

    let seed_plan = b"version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n";
    let seed_inv = b"name\tdtype\tshape\na\tf32\t4\n";
    let seed_compiled_plan = compile_plan_bytes(seed_plan, seed_inv, InventoryFormat::Tsv).unwrap();
    let seed_compiled_json = render_plan_json(&seed_compiled_plan).into_bytes();
    let seed_cpd = encode_plan_binary(&seed_compiled_plan).unwrap();

    let seed_reshard = b"version 1\ntopology pp=1 tp=2 ep=1\ndefault budget=65536\nreshard exact:a pp=0 strategy=tp_split axis=0\n";
    let seed_cast_graph = b"version 1\nnode n0 repr=f32\nnode n1 repr=bf16\nedge n0 -> n1 kind=narrow\nshard s0 budget=65536\nbind exact:a from=n0 to=n1 shard=s0\n";

    let mut rng = SplitMix64::new(0xC0D1_0006_0000_0006);
    let mut target_counts = [0usize; 6];
    let mut ok_counts = [0usize; 6];
    let mut err_counts = [0usize; 6];
    let mut distinct_inputs: BTreeSet<Vec<u8>> = BTreeSet::new();
    let mut digest_valid_body_errs = 0usize;
    let mut body_reasons_seen: BTreeSet<String> = BTreeSet::new();

    for iter in 0..total_iters {
        let target = iter % 6;
        target_counts[target] += 1;

        match target {
            // 0: compile_plan_bytes
            0 => {
                let mutated = if iter < 60 {
                    // Valid comment mutation (distinct from seed!)
                    let mut m = seed_plan.to_vec();
                    m.extend_from_slice(format!("# fuzz {iter}\n").as_bytes());
                    m
                } else {
                    mutate_bytes_distinct(&mut rng, seed_plan, iter)
                };
                assert_ne!(mutated.as_slice(), seed_plan.as_slice());
                distinct_inputs.insert(mutated.clone());
                match compile_plan_bytes(&mutated, seed_inv, InventoryFormat::Tsv) {
                    Ok(_) => ok_counts[0] += 1,
                    Err(e) => {
                        check_closed_err(&e);
                        err_counts[0] += 1;
                    }
                }
            }
            // 1: verify_compiled_plan_bytes
            1 => {
                let mutated = if iter < 60 {
                    let mut m = seed_compiled_json.clone();
                    m.extend_from_slice(&vec![b' '; (iter / 6) + 1]);
                    m.push(b'\n');
                    m
                } else {
                    mutate_bytes_distinct(&mut rng, &seed_compiled_json, iter)
                };
                assert_ne!(mutated.as_slice(), seed_compiled_json.as_slice());
                distinct_inputs.insert(mutated.clone());
                match verify_compiled_plan_bytes(
                    seed_plan,
                    seed_inv,
                    InventoryFormat::Tsv,
                    &mutated,
                ) {
                    Ok(_) => ok_counts[1] += 1,
                    Err(e) => {
                        check_closed_err(&e);
                        err_counts[1] += 1;
                    }
                }
            }
            // 2: compile_reshard_bytes
            2 => {
                let mutated = if iter < 60 {
                    let mut m = seed_reshard.to_vec();
                    m.extend_from_slice(format!("# fuzz {iter}\n").as_bytes());
                    m
                } else {
                    mutate_bytes_distinct(&mut rng, seed_reshard, iter)
                };
                assert_ne!(mutated.as_slice(), seed_reshard.as_slice());
                distinct_inputs.insert(mutated.clone());
                match compile_reshard_bytes(&mutated, seed_inv, InventoryFormat::Tsv) {
                    Ok(_) => ok_counts[2] += 1,
                    Err(e) => {
                        check_closed_err(&e);
                        err_counts[2] += 1;
                    }
                }
            }
            // 3: compile_cast_graph_bytes
            3 => {
                let mutated = if iter < 60 {
                    let mut m = seed_cast_graph.to_vec();
                    m.extend_from_slice(format!("# fuzz {iter}\n").as_bytes());
                    m
                } else {
                    mutate_bytes_distinct(&mut rng, seed_cast_graph, iter)
                };
                assert_ne!(mutated.as_slice(), seed_cast_graph.as_slice());
                distinct_inputs.insert(mutated.clone());
                match compile_cast_graph_bytes(&mutated, seed_inv, InventoryFormat::Tsv) {
                    Ok(_) => ok_counts[3] += 1,
                    Err(e) => {
                        check_closed_err(&e);
                        err_counts[3] += 1;
                    }
                }
            }
            // 4: decode_plan_binary (includes digest-recomputing body mutation mode!)
            4 => {
                let slot = iter / 6;
                let (mutated, is_digest_valid_body_mode) = if slot < 20 {
                    // Valid distinct body mutation with recomputed body_sha256 -> hits Ok!
                    let mut m = seed_cpd.clone();
                    // Mutate summary.total_src_bytes (u64 at body offset 12..20 -> file offset 56..64)
                    let val = (slot as u64) + 1000;
                    m[56..64].copy_from_slice(&val.to_be_bytes());
                    (recompute_cpd_header(m), false)
                } else if slot < 35 {
                    // Targeted body-decode syntax reasons with valid recomputed body_sha256
                    let mut m = seed_cpd.clone();
                    match slot % 6 {
                        0 => {
                            // truncated_body: shorten body by 5 bytes & recompute body_len + sha
                            m.truncate(m.len() - 5);
                        }
                        1 => {
                            // trailing_bytes: append junk & recompute body_len + sha
                            m.push((slot & 0xFF) as u8);
                            m.push(0xAA);
                        }
                        2 => {
                            // invalid_utf8 in shard_id ("s0" is at body offset 4+56+4+8+2 = 74 -> file offset 118..120)
                            m[118] = 0xFF;
                            m[119] = 0xFE;
                        }
                        3 => {
                            // invalid_identifier in shard_id (uppercase 'S' forbidden by is_valid_shard_id)
                            m[118] = b'S';
                        }
                        4 => {
                            // invalid_enum in OrderMode (at file offset 120)
                            m[120] = 99;
                        }
                        _ => {
                            // invalid_shape_len: placement shape_len byte (after shard header + name + rule_index + 3 enum bytes)
                            // Shard header ends at 118 + 2 (s0) + 1 (order) + 88 (11*u64) + 4 (tensors_len) = 213
                            // Placement: name_len(2) + "a"(1) + rule_index(8) + src_dt(1) + dst_dt(1) + cast(1) = 14 -> shape_len at 227
                            m[227] = 42;
                        }
                    }
                    (recompute_cpd_header(m), true)
                } else if slot % 4 == 0 {
                    // Header/raw mutation without digest recompute
                    (mutate_bytes_distinct(&mut rng, &seed_cpd, iter), false)
                } else {
                    // Random body mutation WITH recomputed body_len & body_sha256 so body decoder is exercised!
                    let mut m = seed_cpd.clone();
                    let body_start = 44usize;
                    let body_len = m.len() - body_start;
                    match rng.gen_range(4) {
                        0 => {
                            let pos = body_start + rng.gen_range(body_len);
                            m[pos] ^= 1u8 << (rng.gen_range(8) as u8);
                            // Also flip a structural byte to ensure variety
                            if rng.gen_range(2) == 0 {
                                let cut = body_start + 1 + rng.gen_range(body_len - 1);
                                m.truncate(cut);
                            }
                        }
                        1 => {
                            let cut = body_start + rng.gen_range(body_len);
                            m.truncate(cut);
                        }
                        2 => {
                            let extra = 1 + rng.gen_range(8);
                            for k in 0..extra {
                                m.push(((iter + k) & 0xFF) as u8);
                            }
                        }
                        _ => {
                            let pos = body_start + rng.gen_range(body_len);
                            m[pos] = 0xFF;
                            let pos2 = body_start + rng.gen_range(body_len);
                            m[pos2] = ((iter % 250) + 1) as u8;
                        }
                    }
                    let mut out = recompute_cpd_header(m);
                    if out == seed_cpd {
                        out.push(0xEE);
                        out = recompute_cpd_header(out);
                    }
                    (out, true)
                };

                assert_ne!(mutated.as_slice(), seed_cpd.as_slice());
                distinct_inputs.insert(mutated.clone());
                match decode_plan_binary(&mutated) {
                    Ok(_) => ok_counts[4] += 1,
                    Err(e) => {
                        check_closed_err(&e);
                        err_counts[4] += 1;
                        if is_digest_valid_body_mode && e.stage == ErrorStage::ParseBinary {
                            digest_valid_body_errs += 1;
                            if let Some(r) = err_reason_str(&e) {
                                body_reasons_seen.insert(r.to_string());
                            }
                        }
                    }
                }
            }
            // 5: audit_compiled_plan_bytes
            _ => {
                let mutated = if iter < 60 {
                    let mut m = seed_compiled_json.clone();
                    m.extend_from_slice(&vec![b' '; (iter / 6) + 1]);
                    m.push(b'\n');
                    m
                } else {
                    mutate_bytes_distinct(&mut rng, &seed_compiled_json, iter)
                };
                assert_ne!(mutated.as_slice(), seed_compiled_json.as_slice());
                distinct_inputs.insert(mutated.clone());
                match audit_compiled_plan_bytes(&mutated, None, None) {
                    Ok(_) => ok_counts[5] += 1,
                    Err(e) => {
                        check_closed_err(&e);
                        err_counts[5] += 1;
                    }
                }
            }
        }
    }

    // Hard non-vacuity assertions across all 6 fuzz targets
    let sum_counts: usize = target_counts.iter().sum();
    assert!(
        sum_counts >= 5_000,
        "total fuzz iterations {sum_counts} < 5000"
    );
    assert!(
        distinct_inputs.len() >= 4_000,
        "distinct_inputs {} < 4000",
        distinct_inputs.len()
    );
    for t in 0..6 {
        assert!(
            target_counts[t] >= 500,
            "fuzz target[{t}] count {} < 500",
            target_counts[t]
        );
        assert!(
            ok_counts[t] >= 1,
            "fuzz target[{t}] ok_count {} < 1",
            ok_counts[t]
        );
        assert!(
            err_counts[t] >= 100,
            "fuzz target[{t}] err_count {} < 100",
            err_counts[t]
        );
    }

    // Non-vacuity guard for digest-valid .cpd body decoding
    assert!(
        digest_valid_body_errs >= 100,
        "digest_valid_body_errs={digest_valid_body_errs} < 100"
    );
    for reason in [
        "truncated_body",
        "trailing_bytes",
        "invalid_utf8",
        "invalid_identifier",
        "invalid_enum",
        "invalid_shape_len",
    ] {
        assert!(
            body_reasons_seen.contains(reason),
            "digest-valid .cpd fuzzer missed body BinarySyntaxReason '{reason}'"
        );
    }
}

// ===========================================================================
// Family 7: Standalone Audit & Misaligned-Shard Single-Field Tamper Matrix
// ===========================================================================

#[test]
fn family7_standalone_audit_and_misaligned_shard_tamper_matrix() {
    let mut json_hits = [0usize; 10];
    let mut bin_hits = [0usize; 10];

    for variant in 0..5usize {
        let header = (variant as u64) * 16;
        let plan_src = format!(
            "version 1\ndefault align=64 end_align=64 header={header} budget=1048576 order=name_asc\n\
             shard s0\nshard s1\n\
             assign exact:a0 shard=s0\nassign exact:b0 shard=s0\nassign exact:c0 shard=s1\n"
        );
        let inv = format!(
            "name\tdtype\tshape\na0\ti8\t{}\nb0\tf32\t{}\nc0\tu8\t{}\n",
            8 + variant,
            4 + variant,
            12 + variant
        );
        let valid_plan =
            compile_plan_bytes(plan_src.as_bytes(), inv.as_bytes(), InventoryFormat::Tsv).unwrap();
        let valid_json = render_plan_json(&valid_plan).into_bytes();
        let valid_cpd = encode_plan_binary(&valid_plan).unwrap();

        // Confirm valid JSON and .cpd pass both library and CLI audit (incl. --expect-sha256)
        assert_eq!(
            audit_compiled_plan_bytes(&valid_json, None, None)
                .unwrap()
                .status,
            "ok"
        );
        assert_eq!(
            audit_compiled_plan_bytes(&valid_cpd, None, None)
                .unwrap()
                .status,
            "ok"
        );
        if variant == 0 {
            let cpd_sha = sha256_hex(&valid_cpd);
            let out_ok = run_cli_with_stdin(
                &["audit", "--compiled", "-", "--expect-sha256", &cpd_sha],
                &valid_cpd,
            );
            assert_eq!(out_ok.status.code(), Some(0));
            assert!(out_ok.stderr.is_empty());

            let wrong_sha = "f".repeat(64);
            let out_bad = run_cli_with_stdin(
                &["audit", "--compiled", "-", "--expect-sha256", &wrong_sha],
                &valid_cpd,
            );
            assert_cli_error(&out_bad, 1, "E_DIGEST_MISMATCH", "digest", None);
        }

        for kind in 0..10usize {
            let mut tampered = valid_plan.clone();
            let expected_check = match kind {
                // 0: align_zero
                0 => {
                    tampered.shards[0].align_bytes = 0;
                    VerifyCheck::AuditConfig
                }
                // 1: align_non_pow2
                1 => {
                    tampered.shards[0].align_bytes = 3000;
                    VerifyCheck::AuditConfig
                }
                // 2: offset_plus_1
                2 => {
                    tampered.shards[0].tensors[0].offset_bytes += 1;
                    VerifyCheck::Alignment
                }
                // 3: pad_eq_align
                3 => {
                    let a = tampered.shards[0].tensors[0].align_bytes;
                    tampered.shards[0].tensors[0].pad_before_bytes = a;
                    VerifyCheck::MinimalPadding
                }
                // 4: overlap_interval (shift end_bytes back to offset_bytes -> breaks contiguous partition while keeping alignment/pad valid)
                4 => {
                    let off = tampered.shards[0].tensors[0].offset_bytes;
                    tampered.shards[0].tensors[0].end_bytes = off;
                    VerifyCheck::ContiguousPartition
                }
                // 5: swapped_order
                5 => {
                    tampered.shards[0].tensors.swap(0, 1);
                    VerifyCheck::IntraShardOrder
                }
                // 6: header_over_max
                6 => {
                    tampered.shards[0].header_bytes = MAX_HEADER_BYTES + 1;
                    VerifyCheck::AuditConfig
                }
                // 7: duplicate_shard_id
                7 => {
                    let dup_id = tampered.shards[0].shard_id.clone();
                    tampered.shards[1].shard_id = dup_id;
                    VerifyCheck::SchemaShardSet
                }
                // 8: broken_summary
                8 => {
                    tampered.summary.total_plan_bytes += 1;
                    VerifyCheck::SummaryConservation
                }
                // 9: illegal_cast (i8 -> f32)
                _ => {
                    tampered.shards[0].tensors[0].src_dtype = DType::I8;
                    tampered.shards[0].tensors[0].dst_dtype = DType::F32;
                    tampered.shards[0].tensors[0].cast_applied = true;
                    VerifyCheck::CastLegality
                }
            };

            // Verify on JSON
            let t_json = render_plan_json(&tampered).into_bytes();
            assert_ne!(t_json, valid_json);
            let err_j = audit_compiled_plan_bytes(&t_json, Some(ArtifactFormat::Json), None)
                .expect_err("tampered JSON must fail audit");
            check_closed_err(&err_j);
            assert_eq!(err_j.code, ErrorCode::VerifyMismatch);
            assert_eq!(err_j.stage, ErrorStage::Audit);
            assert_eq!(
                err_check_str(&err_j),
                Some(expected_check.as_str()),
                "JSON tamper kind {kind}"
            );
            json_hits[kind] += 1;

            // Verify on .cpd binary (1:1 domain parity allows encoding every tampered plan!)
            let t_cpd = encode_plan_binary(&tampered).expect("encode tampered plan to .cpd");
            assert_ne!(t_cpd, valid_cpd);
            let err_b = audit_compiled_plan_bytes(&t_cpd, Some(ArtifactFormat::Binary), None)
                .expect_err("tampered .cpd must fail audit");
            check_closed_err(&err_b);
            assert_eq!(err_b.code, ErrorCode::VerifyMismatch);
            assert_eq!(err_b.stage, ErrorStage::Audit);
            assert_eq!(
                err_check_str(&err_b),
                Some(expected_check.as_str()),
                ".cpd tamper kind {kind}"
            );
            bin_hits[kind] += 1;
        }
    }

    for kind in 0..10usize {
        assert!(json_hits[kind] >= 5, "audit JSON tamper[{kind}] < 5");
        assert!(bin_hits[kind] >= 5, "audit .cpd tamper[{kind}] < 5");
    }
}
