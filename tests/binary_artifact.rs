#![forbid(unsafe_code)]

mod common;

use std::fs;

use checkpoint_plan_dsl::{
    compile_plan, convert_artifact_bytes, decode_plan_binary, encode_plan_binary, sha256_bytes,
    sha256_hex, ArtifactFormat, CompiledPlan, DType, ErrorCode, ErrorStage, InventoryFormat,
    OrderMode, PlanSummary, ShardLayout, TensorPlacement,
};
use common::{
    assert_cli_error, assert_closed_error_schema, load_fixtures_json, parse_test_json, run_cli,
    run_cli_with_stdin, sha256_hex as oracle_sha256_hex, TempWorkDir, TestJson,
};

fn assert_lib_error(
    err: &checkpoint_plan_dsl::CompileError,
    expected_code: ErrorCode,
    expected_stage: ErrorStage,
) {
    let rendered = checkpoint_plan_dsl::render_error_json(err);
    let doc = parse_test_json(&rendered).expect("valid error JSON");
    assert_closed_error_schema(&doc);
    assert_eq!(err.code, expected_code, "error: {rendered}");
    assert_eq!(err.stage, expected_stage, "error: {rendered}");
}

#[test]
fn product_sha256_matches_independent_test_oracle_on_boundaries() {
    for len in [0usize, 1, 3, 55, 56, 63, 64, 65, 119, 120, 128, 4096] {
        let data: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        assert_eq!(sha256_hex(&data), oracle_sha256_hex(&data), "len={len}");
    }
}

#[test]
fn v01_to_v06_binary_roundtrip_inspect_verify_convert_and_diff() {
    let fixtures = load_fixtures_json();
    let valid = fixtures.get("valid_vectors").unwrap().as_array().unwrap();
    let tmp = TempWorkDir::new("binary_v01_v06");

    for vec_json in valid {
        let id = vec_json.get("id").unwrap().as_str().unwrap();
        let inv_fmt = vec_json.get("inventory_format").unwrap().as_str().unwrap();
        let plan_text = vec_json.get("plan_text").unwrap().as_str().unwrap();
        let inv_text = vec_json.get("inventory_text").unwrap().as_str().unwrap();
        let exp_sha = vec_json
            .get("expected_canonical_sha256")
            .unwrap()
            .as_str()
            .unwrap();

        let plan_p = tmp.write_file(&format!("{id}.shardplan"), plan_text.as_bytes());
        let inv_p = tmp.write_file(&format!("{id}.{inv_fmt}"), inv_text.as_bytes());
        let cpd_p = tmp.path().join(format!("{id}.cpd"));

        // 1. compile --format binary -o <id>.cpd
        let out = run_cli(&[
            "compile",
            "--plan",
            plan_p.to_str().unwrap(),
            "--inventory",
            inv_p.to_str().unwrap(),
            "--format",
            "binary",
            "-o",
            cpd_p.to_str().unwrap(),
        ]);
        assert_eq!(out.status.code(), Some(0));
        assert!(out.stdout.is_empty());
        assert!(out.stderr.is_empty());

        let cpd_bytes = fs::read(&cpd_p).unwrap();
        let cpd_sha = oracle_sha256_hex(&cpd_bytes);

        // 2. inspect --input <id>.cpd (magic sniffing)
        let insp = run_cli(&["inspect", "--input", cpd_p.to_str().unwrap()]);
        assert_eq!(insp.status.code(), Some(0));
        let insp_doc = parse_test_json(std::str::from_utf8(&insp.stdout).unwrap()).unwrap();
        assert_eq!(
            insp_doc.get("format").and_then(TestJson::as_str),
            Some("binary")
        );
        assert_eq!(
            insp_doc.get("sha256").and_then(TestJson::as_str),
            Some(cpd_sha.as_str())
        );

        // 3. verify --compiled <id>.cpd --expect-sha256 <cpd_sha> (5-key v1 receipt)
        let ver = run_cli(&[
            "verify",
            "--plan",
            plan_p.to_str().unwrap(),
            "--inventory",
            inv_p.to_str().unwrap(),
            "--compiled",
            cpd_p.to_str().unwrap(),
            "--expect-sha256",
            &cpd_sha,
        ]);
        assert_eq!(ver.status.code(), Some(0));
        let ver_doc = parse_test_json(std::str::from_utf8(&ver.stdout).unwrap()).unwrap();
        assert_eq!(
            ver_doc.keys(),
            vec![
                "schema_version",
                "status",
                "verified_shards",
                "verified_tensors",
                "total_plan_bytes",
            ]
        );
        assert_eq!(ver_doc.get("status").and_then(TestJson::as_str), Some("ok"));

        // 4. convert --input <id>.cpd --to json --expect-sha256 <cpd_sha> -> exact v0.1 canonical JSON SHA-256!
        let conv = run_cli(&[
            "convert",
            "--input",
            cpd_p.to_str().unwrap(),
            "--to",
            "json",
            "--expect-sha256",
            &cpd_sha,
        ]);
        assert_eq!(conv.status.code(), Some(0));
        assert_eq!(
            oracle_sha256_hex(&conv.stdout),
            exp_sha,
            "{id} round-trip JSON SHA mismatch"
        );

        // 5. diff over JSON old vs .cpd new (magic sniffing) -> identical 0-cost diff
        let json_p = tmp.write_file(&format!("{id}.plan.json"), &conv.stdout);
        let diff_out = run_cli(&[
            "diff",
            "--old",
            json_p.to_str().unwrap(),
            "--new",
            cpd_p.to_str().unwrap(),
            "--require-same-tensors",
        ]);
        assert_eq!(diff_out.status.code(), Some(0));
        let diff_doc = parse_test_json(std::str::from_utf8(&diff_out.stdout).unwrap()).unwrap();
        assert_eq!(
            diff_doc
                .get("summary")
                .unwrap()
                .get("estimated_cost_units")
                .and_then(TestJson::as_u64),
            Some(0)
        );
    }
}

#[test]
fn binary_domain_parity_roundtrip_on_boundary_plans() {
    // 1. 0 shards
    let empty_plan = CompiledPlan {
        schema_version: 1,
        summary: PlanSummary {
            shard_count: 99,
            tensor_count: 42,
            total_src_bytes: 0,
            total_dst_bytes: 0,
            total_header_bytes: 0,
            total_pad_bytes: 0,
            total_plan_bytes: 0,
        },
        shards: vec![],
    };
    let bin = encode_plan_binary(&empty_plan).unwrap();
    assert_eq!(decode_plan_binary(&bin).unwrap(), empty_plan);

    // 2. Indices > u32::MAX (on 64-bit platforms), tensors.len() != tensor_count, rank-9 shape
    let big_idx: usize = if usize::BITS >= 64 {
        (u32::MAX as usize) + 1
    } else {
        usize::MAX
    };
    let boundary_plan = CompiledPlan {
        schema_version: 1,
        summary: PlanSummary {
            shard_count: 7,
            tensor_count: 999,
            total_src_bytes: 1,
            total_dst_bytes: 2,
            total_header_bytes: 3,
            total_pad_bytes: 4,
            total_plan_bytes: 9,
        },
        shards: vec![ShardLayout {
            shard_index: big_idx,
            shard_id: "s-boundary".to_string(),
            order: OrderMode::RuleOrderNameAsc,
            align_bytes: 64,
            end_align_bytes: 64,
            header_bytes: 0,
            budget_bytes: 1024,
            tensor_count: 123, // intentionally != tensors.len() (1)
            src_bytes: 1,
            payload_bytes: 2,
            tail_pad_bytes: 3,
            total_pad_bytes: 4,
            total_bytes: 9,
            budget_headroom_bytes: 1015,
            tensors: vec![TensorPlacement {
                name: "t.rank9".to_string(),
                rule_index: big_idx,
                src_dtype: DType::F32,
                dst_dtype: DType::Bf16,
                cast_applied: true,
                shape: vec![1, 2, 3, 4, 5, 6, 7, 8, 9], // rank 9 = MAX_RETAINED_SHAPE_DIMS
                elem_count: 362_880,
                src_bytes: 1,
                dst_bytes: 2,
                align_bytes: 64,
                pad_before_bytes: 0,
                offset_bytes: 0,
                end_bytes: 2,
            }],
        }],
    };
    let bin2 = encode_plan_binary(&boundary_plan).unwrap();
    assert_eq!(decode_plan_binary(&bin2).unwrap(), boundary_plan);

    // 3. 1,025 shards (> MAX_SHARDS, still in JSON parser domain!)
    let mut many_shards = Vec::with_capacity(1025);
    for i in 0..1025usize {
        many_shards.push(ShardLayout {
            shard_index: i,
            shard_id: format!("s{i:04}"),
            order: OrderMode::NameAsc,
            align_bytes: 64,
            end_align_bytes: 64,
            header_bytes: 0,
            budget_bytes: 64,
            tensor_count: 0,
            src_bytes: 0,
            payload_bytes: 0,
            tail_pad_bytes: 0,
            total_pad_bytes: 0,
            total_bytes: 0,
            budget_headroom_bytes: 64,
            tensors: vec![],
        });
    }
    let plan_1025 = CompiledPlan {
        schema_version: 1,
        summary: PlanSummary {
            shard_count: 1025,
            tensor_count: 0,
            total_src_bytes: 0,
            total_dst_bytes: 0,
            total_header_bytes: 0,
            total_pad_bytes: 0,
            total_plan_bytes: 0,
        },
        shards: many_shards,
    };
    let bin3 = encode_plan_binary(&plan_1025).unwrap();
    assert_eq!(decode_plan_binary(&bin3).unwrap(), plan_1025);
}

#[test]
fn convert_to_json_rejects_200k_empty_shard_cpd_before_allocating() {
    // 200,000 empty shards fit inside MAX_BINARY_BYTES (~21.4 MiB <= 32 MiB)
    // but would expand past MAX_COMPILED_BYTES / MAX_JSON_NODES in JSON.
    let mut shards = Vec::with_capacity(200_000);
    for i in 0..200_000usize {
        shards.push(ShardLayout {
            shard_index: i,
            shard_id: format!("s{i}"),
            order: OrderMode::NameAsc,
            align_bytes: 64,
            end_align_bytes: 64,
            header_bytes: 0,
            budget_bytes: 64,
            tensor_count: 0,
            src_bytes: 0,
            payload_bytes: 0,
            tail_pad_bytes: 0,
            total_pad_bytes: 0,
            total_bytes: 0,
            budget_headroom_bytes: 64,
            tensors: vec![],
        });
    }
    let huge = CompiledPlan {
        schema_version: 1,
        summary: PlanSummary {
            shard_count: 200_000,
            tensor_count: 0,
            total_src_bytes: 0,
            total_dst_bytes: 0,
            total_header_bytes: 0,
            total_pad_bytes: 0,
            total_plan_bytes: 0,
        },
        shards,
    };
    let cpd = encode_plan_binary(&huge).expect("200k empty shards fit in 32 MiB .cpd");
    drop(huge);

    let err = convert_artifact_bytes(
        &cpd,
        Some(ArtifactFormat::Binary),
        ArtifactFormat::Json,
        None,
    )
    .expect_err("convert --to json must fail closed before materializing >64 MiB JSON");
    assert_lib_error(&err, ErrorCode::LimitExceeded, ErrorStage::Emit);
}

#[test]
fn binary_error_reasons_and_digest_pin_mismatch() {
    let plan_src = "version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n";
    let inv = "name\tdtype\tshape\na\tf32\t4\n";
    let plan = compile_plan(plan_src, inv, InventoryFormat::Tsv).unwrap();
    let valid_cpd = encode_plan_binary(&plan).unwrap();

    // 1. Truncated header (< 44 bytes) -> truncated_header
    let err = decode_plan_binary(&valid_cpd[..43]).unwrap_err();
    assert_lib_error(&err, ErrorCode::BinarySyntax, ErrorStage::ParseBinary);
    assert_eq!(
        err.context,
        vec![(
            "reason",
            checkpoint_plan_dsl::ContextValue::Str("truncated_header".into())
        )]
    );

    // 2. Bad magic
    let mut bad_magic = valid_cpd.clone();
    bad_magic[0] = b'X';
    let err = decode_plan_binary(&bad_magic).unwrap_err();
    assert_lib_error(&err, ErrorCode::BinarySyntax, ErrorStage::ParseBinary);

    // 3. Unsupported format version
    let mut bad_ver = valid_cpd.clone();
    bad_ver[5] = 2;
    let err = decode_plan_binary(&bad_ver).unwrap_err();
    assert_lib_error(&err, ErrorCode::UnsupportedVersion, ErrorStage::ParseBinary);

    // 4. Reserved flags
    let mut bad_flags = valid_cpd.clone();
    bad_flags[7] = 1;
    let err = decode_plan_binary(&bad_flags).unwrap_err();
    assert_lib_error(&err, ErrorCode::BinarySyntax, ErrorStage::ParseBinary);

    // 5. Length mismatch
    let mut bad_len = valid_cpd.clone();
    bad_len.push(0);
    let err = decode_plan_binary(&bad_len).unwrap_err();
    assert_lib_error(&err, ErrorCode::BinarySyntax, ErrorStage::ParseBinary);

    // 6. Single-bit body flip -> E_DIGEST_MISMATCH
    let mut flipped = valid_cpd.clone();
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    let err = decode_plan_binary(&flipped).unwrap_err();
    assert_lib_error(&err, ErrorCode::DigestMismatch, ErrorStage::Digest);

    // 7. Trailing bytes with recomputed length + body_sha256 -> trailing_bytes
    let mut trailing = valid_cpd.clone();
    trailing.push(0xAA);
    let new_body_len = (trailing.len() - 44) as u32;
    trailing[8..12].copy_from_slice(&new_body_len.to_be_bytes());
    let new_sha = sha256_bytes(&trailing[44..]);
    trailing[12..44].copy_from_slice(&new_sha);
    let err = decode_plan_binary(&trailing).unwrap_err();
    assert_lib_error(&err, ErrorCode::BinarySyntax, ErrorStage::ParseBinary);
    assert_eq!(
        err.context,
        vec![(
            "reason",
            checkpoint_plan_dsl::ContextValue::Str("trailing_bytes".into())
        )]
    );

    // 8. CLI --expect-sha256 mismatch & invalid hex
    let bad_hex = run_cli_with_stdin(
        &["inspect", "--input", "-", "--expect-sha256", "not-a-sha"],
        &valid_cpd,
    );
    assert_cli_error(&bad_hex, 2, "E_CLI_USAGE", "cli", None);

    let wrong_sha = "0".repeat(64);
    let mismatch_out = run_cli_with_stdin(
        &["inspect", "--input", "-", "--expect-sha256", &wrong_sha],
        &valid_cpd,
    );
    assert_cli_error(&mismatch_out, 1, "E_DIGEST_MISMATCH", "digest", None);
}
