#![forbid(unsafe_code)]

mod common;

use checkpoint_plan_dsl::{
    compile_plan, render_plan_json, verify_compiled_plan_json, DType, ErrorCode, ErrorStage,
    InventoryFormat,
};
use common::{
    assert_cli_error, external_oracle_verify, load_fixtures_json, parse_test_json, run_cli,
    TempWorkDir, TestJson,
};

#[test]
fn cast_matrix_exact_26_legal_38_illegal() {
    let expected_legal = |src: DType, dst: DType| -> bool {
        if src == dst {
            return true;
        }
        matches!(
            (src, dst),
            (DType::F64, DType::F32 | DType::Bf16 | DType::F16)
                | (
                    DType::F32,
                    DType::F64 | DType::Bf16 | DType::F16 | DType::I8
                )
                | (DType::Bf16, DType::F64 | DType::F32 | DType::I8)
                | (DType::F16, DType::F64 | DType::F32 | DType::I8)
                | (DType::I16, DType::I32)
                | (DType::I8, DType::I32 | DType::I16)
                | (DType::U8, DType::I32 | DType::I16)
        )
    };

    let mut legal_count = 0usize;
    let mut illegal_count = 0usize;

    for src in DType::ALL {
        for dst in DType::ALL {
            let exp = expected_legal(src, dst);
            assert_eq!(
                src.is_legal_cast(dst),
                exp,
                "DType::is_legal_cast mismatch for {} -> {}",
                src.as_str(),
                dst.as_str()
            );

            let plan = format!(
                "version 1\nshard s0 budget=65536 align=64\nassign exact:t shard=s0 cast={}\n",
                dst.as_str()
            );
            let inv = format!("name\tdtype\tshape\nt\t{}\t4\n", src.as_str());
            let res = compile_plan(&plan, &inv, InventoryFormat::Tsv);

            if exp {
                legal_count += 1;
                let compiled = res.unwrap_or_else(|e| {
                    panic!(
                        "expected legal cast {} -> {}, got {e}",
                        src.as_str(),
                        dst.as_str()
                    )
                });
                let tp = &compiled.shards[0].tensors[0];
                assert_eq!(tp.cast_applied, src != dst);
                assert_eq!(tp.dst_bytes, 4 * dst.byte_size());
                let json = render_plan_json(&compiled);
                let receipt = verify_compiled_plan_json(&plan, &inv, InventoryFormat::Tsv, &json)
                    .expect("verify legal cast");
                assert_eq!(receipt.verified_tensors, 1);
            } else {
                illegal_count += 1;
                let err = res.expect_err("expected illegal cast failure");
                assert_eq!(err.code, ErrorCode::IllegalCast);
                assert_eq!(err.stage, ErrorStage::Cast);
            }
        }
    }

    assert_eq!(legal_count, 26);
    assert_eq!(illegal_count, 38);
}

#[test]
fn differential_compiler_vs_independent_verifier_and_external_oracle() {
    let fixtures = load_fixtures_json();
    for vec_json in fixtures.get("valid_vectors").unwrap().as_array().unwrap() {
        let id = vec_json.get("id").unwrap().as_str().unwrap();
        let fmt_str = vec_json.get("inventory_format").unwrap().as_str().unwrap();
        let fmt = InventoryFormat::parse_str(fmt_str).unwrap();
        let plan_src = vec_json.get("plan_text").unwrap().as_str().unwrap();
        let inv_src = vec_json.get("inventory_text").unwrap().as_str().unwrap();

        let compiled = compile_plan(plan_src, inv_src, fmt).expect(id);
        let rendered = render_plan_json(&compiled);
        let parsed = parse_test_json(&rendered).expect("valid rendered JSON");

        external_oracle_verify(plan_src, inv_src, fmt_str, &parsed).expect(id);
        let receipt = verify_compiled_plan_json(plan_src, inv_src, fmt, &rendered).expect(id);
        assert_eq!(receipt.verified_shards, compiled.summary.shard_count);
        assert_eq!(receipt.verified_tensors, compiled.summary.tensor_count);
        assert_eq!(receipt.total_plan_bytes, compiled.summary.total_plan_bytes);
    }

    // Synthetic multi-shard test covering rank-0..8, max align=16MiB, all 3 order modes, all 8 dtypes
    let synth_plan = "\
version 1
default align=64 end_align=128 header=32 budget=33554432 order=name_asc
shard s-rank8 align=16777216 end_align=16777216 header=0 budget=33554432 order=rule_order_name_asc
shard s-mixed align=64 end_align=256 header=16 budget=65536 order=size_desc_name_asc
assign exact:r8.tensor shard=s-rank8 cast=f32
assign prefix:p. shard=s-mixed cast=i32 align=128
assign glob:g?.w shard=s-mixed cast=i8
";
    let synth_inv = "\
name\tdtype\tshape
r8.tensor\tf64\t2x2x2x2x2x2x2x2
p.a\tu8\tscalar
p.b\ti16\t10x3
p.c\ti8\t12
g1.w\tf16\t7x5
g2.w\tbf16\t3
";
    let compiled = compile_plan(synth_plan, synth_inv, InventoryFormat::Tsv).unwrap();
    let rendered = render_plan_json(&compiled);
    let parsed = parse_test_json(&rendered).unwrap();
    external_oracle_verify(synth_plan, synth_inv, "tsv", &parsed).unwrap();
    let receipt =
        verify_compiled_plan_json(synth_plan, synth_inv, InventoryFormat::Tsv, &rendered).unwrap();
    assert_eq!(receipt.verified_shards, 2);
    assert_eq!(receipt.verified_tensors, 6);
}

fn v01_fixture_parts() -> (String, String, TestJson) {
    let fixtures = load_fixtures_json();
    let v01 = &fixtures.get("valid_vectors").unwrap().as_array().unwrap()[0];
    let plan = v01.get("plan_text").unwrap().as_str().unwrap().to_string();
    let inv = v01
        .get("inventory_text")
        .unwrap()
        .as_str()
        .unwrap()
        .to_string();
    let compiled = v01.get("expected_output").unwrap().clone();
    (plan, inv, compiled)
}

fn verify_tampered_cli(plan: &str, inv: &str, compiled: &TestJson) -> std::process::Output {
    let tmp = TempWorkDir::new("tampered_verify");
    let p = tmp.write_file("v01.shardplan", plan.as_bytes());
    let i = tmp.write_file("v01.json", inv.as_bytes());
    let c = tmp.write_file("compiled.json", compiled.to_json_string().as_bytes());
    run_cli(&[
        "verify",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
        "--compiled",
        c.to_str().unwrap(),
    ])
}

#[test]
fn n09_tampered_v01_mutations_a_through_e() {
    let (plan, inv, base) = v01_fixture_parts();

    // (a) Swapped two tensor offsets causing overlap (both aligned on 4096 so O8 passes, O10 catches)
    {
        let mut m = base.clone();
        let tensors = m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("tensors")
            .unwrap()
            .as_array_mut()
            .unwrap();
        // Swap offset_bytes of embed.weight (4096) and layers.0.attn.q_proj (20480)
        *tensors[0].get_mut("offset_bytes").unwrap() = TestJson::U64(20480);
        *tensors[0].get_mut("end_bytes").unwrap() = TestJson::U64(36864);
        *tensors[1].get_mut("offset_bytes").unwrap() = TestJson::U64(4096);
        *tensors[1].get_mut("end_bytes").unwrap() = TestJson::U64(12288);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("contiguous_partition".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("embed.weight".into())),
            ])),
        );
    }

    // (b) offset_bytes shifted by +1 off 4096 boundary -> O8 alignment
    {
        let mut m = base.clone();
        let t0 = &mut m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("tensors")
            .unwrap()
            .as_array_mut()
            .unwrap()[0];
        *t0.get_mut("offset_bytes").unwrap() = TestJson::U64(4097);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("alignment".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("embed.weight".into())),
                ("offset_bytes".into(), TestJson::U64(4097)),
                ("align_bytes".into(), TestJson::U64(4096)),
            ])),
        );
    }

    // (c) summary.total_pad_bytes off by 1 -> O12 summary_conservation
    {
        let mut m = base.clone();
        *m.get_mut("summary")
            .unwrap()
            .get_mut("total_pad_bytes")
            .unwrap() = TestJson::U64(12673);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("summary_conservation".into())),
                ("field".into(), TestJson::Str("total_pad_bytes".into())),
            ])),
        );
    }

    // (d) Missing one tensor -> O2 bijection
    {
        let mut m = base.clone();
        let s0 = &mut m.get_mut("shards").unwrap().as_array_mut().unwrap()[0];
        s0.get_mut("tensors").unwrap().as_array_mut().unwrap().pop();
        *s0.get_mut("tensor_count").unwrap() = TestJson::U64(2);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("bijection".into())),
                (
                    "tensor".into(),
                    TestJson::Str("layers.0.norm.weight".into()),
                ),
            ])),
        );
    }

    // (e) summary.shard_count changed 2 -> 1 -> O12 summary_conservation
    {
        let mut m = base.clone();
        *m.get_mut("summary")
            .unwrap()
            .get_mut("shard_count")
            .unwrap() = TestJson::U64(1);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("summary_conservation".into())),
                ("field".into(), TestJson::Str("shard_count".into())),
            ])),
        );
    }
}

#[test]
fn oracle_remaining_checks_o1_o3_o4_o5_o6_o7_o9_o11() {
    let (plan, inv, base) = v01_fixture_parts();

    // O1: shard_index mismatch
    {
        let mut m = base.clone();
        *m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("shard_index")
            .unwrap() = TestJson::U64(5);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("schema_shard_set".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
            ])),
        );
    }

    // O3: rule_index tampered
    {
        let mut m = base.clone();
        *m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("tensors")
            .unwrap()
            .as_array_mut()
            .unwrap()[0]
            .get_mut("rule_index")
            .unwrap() = TestJson::U64(1);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("rule_match".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("embed.weight".into())),
            ])),
        );
    }

    // O4: cast_applied tampered
    {
        let mut m = base.clone();
        *m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("tensors")
            .unwrap()
            .as_array_mut()
            .unwrap()[0]
            .get_mut("cast_applied")
            .unwrap() = TestJson::Bool(false);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("cast_legality".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("embed.weight".into())),
                ("src_dtype".into(), TestJson::Str("f32".into())),
                ("dst_dtype".into(), TestJson::Str("bf16".into())),
            ])),
        );
    }

    // O5: elem_count tampered
    {
        let mut m = base.clone();
        *m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("tensors")
            .unwrap()
            .as_array_mut()
            .unwrap()[0]
            .get_mut("elem_count")
            .unwrap() = TestJson::U64(9999);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("tensor_sizing".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("embed.weight".into())),
            ])),
        );
    }

    // O6: align_bytes tampered
    {
        let mut m = base.clone();
        *m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("tensors")
            .unwrap()
            .as_array_mut()
            .unwrap()[0]
            .get_mut("align_bytes")
            .unwrap() = TestJson::U64(64);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("align_floor".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("embed.weight".into())),
                ("align_bytes".into(), TestJson::U64(64)),
            ])),
        );
    }

    // O7: intra-shard tensor order swapped
    {
        let mut m = base.clone();
        let tensors = m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("tensors")
            .unwrap()
            .as_array_mut()
            .unwrap();
        tensors.swap(0, 1);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("intra_shard_order".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("embed.weight".into())),
            ])),
        );
    }

    // O9: shard tail_pad_bytes == end_align_bytes (4096)
    {
        let mut m = base.clone();
        let s1 = &mut m.get_mut("shards").unwrap().as_array_mut().unwrap()[1];
        *s1.get_mut("tail_pad_bytes").unwrap() = TestJson::U64(4096);
        *s1.get_mut("total_pad_bytes").unwrap() = TestJson::U64(9856);
        *s1.get_mut("total_bytes").unwrap() = TestJson::U64(36864);
        *s1.get_mut("budget_headroom_bytes").unwrap() = TestJson::U64(4096);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("minimal_padding".into())),
                ("shard_id".into(), TestJson::Str("shard-001".into())),
                ("tail_pad_bytes".into(), TestJson::U64(4096)),
                ("end_align_bytes".into(), TestJson::U64(4096)),
            ])),
        );
    }

    // O11: shard budget_headroom_bytes tampered
    {
        let mut m = base.clone();
        *m.get_mut("shards").unwrap().as_array_mut().unwrap()[0]
            .get_mut("budget_headroom_bytes")
            .unwrap() = TestJson::U64(1234);
        let out = verify_tampered_cli(&plan, &inv, &m);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("shard_conservation".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
            ])),
        );
    }
}

#[cfg(feature = "mutants")]
mod controlled_discriminators {
    use super::*;
    use common::{run_cli_with_env, sha256_hex};

    fn run_fixture_with_mutant(
        section: &str,
        vec_id: &str,
        mutant: &str,
    ) -> (std::process::Output, TestJson) {
        let fixtures = load_fixtures_json();
        let entry = fixtures
            .get(section)
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .find(|v| v.get("id").and_then(TestJson::as_str) == Some(vec_id))
            .unwrap_or_else(|| panic!("missing fixture {vec_id}"))
            .clone();
        let fmt = entry.get("inventory_format").unwrap().as_str().unwrap();
        let plan = entry.get("plan_text").unwrap().as_str().unwrap();
        let inv = entry.get("inventory_text").unwrap().as_str().unwrap();
        let tmp = TempWorkDir::new(&format!("mut_{mutant}_{vec_id}"));
        let p = tmp.write_file("p.shardplan", plan.as_bytes());
        let i = tmp.write_file(&format!("i.{fmt}"), inv.as_bytes());
        let out = run_cli_with_env(
            &[
                "compile",
                "--plan",
                p.to_str().unwrap(),
                "--inventory",
                i.to_str().unwrap(),
            ],
            &[("CPD_TEST_MUTANT", mutant)],
        );
        (out, entry)
    }

    #[test]
    fn d01_unconditional_padding_turns_v01_to_v04_red() {
        for vid in ["V01", "V02", "V03", "V04"] {
            let (out, entry) = run_fixture_with_mutant("valid_vectors", vid, "D01");
            let exp_sha = entry
                .get("expected_canonical_sha256")
                .unwrap()
                .as_str()
                .unwrap();
            assert_ne!(sha256_hex(&out.stdout), exp_sha, "D01 must turn {vid} RED");
            if out.status.code() == Some(0) {
                let parsed = parse_test_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
                let plan = entry.get("plan_text").unwrap().as_str().unwrap();
                let inv = entry.get("inventory_text").unwrap().as_str().unwrap();
                let fmt = entry.get("inventory_format").unwrap().as_str().unwrap();
                let err = external_oracle_verify(plan, inv, fmt, &parsed)
                    .expect_err("D01 output must fail O9 oracle");
                assert!(err.contains("O9"), "expected O9 failure, got {err}");
            }
        }
    }

    #[test]
    fn d02_raw_byte_budget_turns_r06_red() {
        let (out, _) = run_fixture_with_mutant("reject_vectors", "R06", "D02");
        assert_eq!(out.status.code(), Some(0), "D02 should falsely accept R06");
    }

    #[test]
    fn d03_pre_tail_pad_budget_turns_r21_red() {
        let (out, _) = run_fixture_with_mutant("reject_vectors", "R21", "D03");
        assert_eq!(out.status.code(), Some(0), "D03 should falsely accept R21");
    }

    #[test]
    fn d04_pre_cast_budget_turns_r07_red() {
        let (out, _) = run_fixture_with_mutant("reject_vectors", "R07", "D04");
        assert_eq!(out.status.code(), Some(0), "D04 should falsely accept R07");
    }

    #[test]
    fn d05_first_match_rules_turns_r02_red() {
        let (out, _) = run_fixture_with_mutant("reject_vectors", "R02", "D05");
        assert_eq!(out.status.code(), Some(0), "D05 should falsely accept R02");
    }

    #[test]
    fn d06_permissive_cast_table_turns_r08_and_r09_red() {
        let (out_r09, _) = run_fixture_with_mutant("reject_vectors", "R09", "D06");
        assert_eq!(
            out_r09.status.code(),
            Some(0),
            "D06 should falsely accept R09"
        );
        let (out_r08, _) = run_fixture_with_mutant("reject_vectors", "R08", "D06");
        assert_cli_error(&out_r08, 1, "E_BUDGET_OVERFLOW", "layout", None);
    }

    #[test]
    fn d07_wrapping_u64_turns_r10_r11_r12_r22_r23_red() {
        for vid in ["R10", "R11", "R12", "R22", "R23"] {
            let (out, entry) = run_fixture_with_mutant("reject_vectors", vid, "D07");
            let stderr = String::from_utf8_lossy(&out.stderr);
            assert!(
                out.status.code() == Some(0) || !stderr.contains("E_INT_OVERFLOW"),
                "D07 must turn {vid} RED (no E_INT_OVERFLOW), got exit={:?} stderr={stderr}",
                out.status.code()
            );
            if out.status.code() == Some(0) {
                let parsed = parse_test_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
                let plan = entry.get("plan_text").unwrap().as_str().unwrap();
                let inv = entry.get("inventory_text").unwrap().as_str().unwrap();
                let fmt = entry.get("inventory_format").unwrap().as_str().unwrap();
                assert!(
                    external_oracle_verify(plan, inv, fmt, &parsed).is_err(),
                    "external u128 oracle must catch D07 wrapping on {vid}"
                );
            }
        }
    }

    #[test]
    fn d08_last_key_wins_json_turns_r17_red() {
        let (out, _) = run_fixture_with_mutant("reject_vectors", "R17", "D08");
        assert_eq!(out.status.code(), Some(0), "D08 should falsely accept R17");
        let parsed = parse_test_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
        let src_dt = parsed.get("shards").unwrap().as_array().unwrap()[0]
            .get("tensors")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("src_dtype")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(src_dt, "bf16");
    }

    #[test]
    fn d09_declaration_order_shards_turns_v03_red() {
        let (out, entry) = run_fixture_with_mutant("valid_vectors", "V03", "D09");
        assert_eq!(out.status.code(), Some(0));
        let parsed = parse_test_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
        let first_shard = parsed.get("shards").unwrap().as_array().unwrap()[0]
            .get("shard_id")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(first_shard, "shard-b");
        let plan = entry.get("plan_text").unwrap().as_str().unwrap();
        let inv = entry.get("inventory_text").unwrap().as_str().unwrap();
        let err = external_oracle_verify(plan, inv, "json", &parsed).unwrap_err();
        assert!(err.contains("O1"), "expected O1 failure, got {err}");
    }

    #[test]
    fn d10_sort_by_src_bytes_turns_v06_red() {
        let (out, entry) = run_fixture_with_mutant("valid_vectors", "V06", "D10");
        assert_eq!(out.status.code(), Some(0));
        let parsed = parse_test_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
        let first_t = parsed.get("shards").unwrap().as_array().unwrap()[0]
            .get("tensors")
            .unwrap()
            .as_array()
            .unwrap()[0]
            .get("name")
            .unwrap()
            .as_str()
            .unwrap();
        assert_eq!(first_t, "big_src.w");
        let plan = entry.get("plan_text").unwrap().as_str().unwrap();
        let inv = entry.get("inventory_text").unwrap().as_str().unwrap();
        let err = external_oracle_verify(plan, inv, "tsv", &parsed).unwrap_err();
        assert!(err.contains("O7"), "expected O7 failure, got {err}");
    }

    #[test]
    fn d11_end_align_inherits_default_align_turns_v06_red() {
        let (out, entry) = run_fixture_with_mutant("valid_vectors", "V06", "D11");
        assert_eq!(out.status.code(), Some(0));
        let parsed = parse_test_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap();
        let s0 = &parsed.get("shards").unwrap().as_array().unwrap()[0];
        assert_eq!(s0.get("end_align_bytes").unwrap().as_u64(), Some(4096));
        assert_eq!(s0.get("total_bytes").unwrap().as_u64(), Some(8192));
        let plan = entry.get("plan_text").unwrap().as_str().unwrap();
        let inv = entry.get("inventory_text").unwrap().as_str().unwrap();
        let err = external_oracle_verify(plan, inv, "tsv", &parsed).unwrap_err();
        assert!(err.contains("O1"), "expected O1 failure, got {err}");
    }

    #[test]
    fn d12_to_d16_extra_v06_guards_turn_v06_red() {
        for tag in [
            "D12_LITERAL_QMARK",
            "D13_NO_LEFT_ANCHOR",
            "D14_NO_RIGHT_ANCHOR",
            "D15_NO_CRLF",
            "D16_NO_INLINE_COMMENT",
        ] {
            let (out, _) = run_fixture_with_mutant("valid_vectors", "V06", tag);
            assert_ne!(out.status.code(), Some(0), "{tag} must turn V06 RED");
        }
    }
}
