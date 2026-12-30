#![forbid(unsafe_code)]

mod common;

use common::{
    assert_cli_error, external_oracle_verify, fixtures_raw_bytes, load_fixtures_json,
    parse_test_json, run_cli, run_cli_with_stdin, sha256_hex, TempWorkDir, TestJson,
    PINNED_FIXTURES_SHA256,
};
use std::fs;

#[test]
fn sha256_and_pinned_fixtures_integrity() {
    assert_eq!(
        sha256_hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        sha256_hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(sha256_hex(&fixtures_raw_bytes()), PINNED_FIXTURES_SHA256);
}

#[test]
fn all_valid_vectors_v01_to_v06() {
    let fixtures = load_fixtures_json();
    let valid = fixtures
        .get("valid_vectors")
        .and_then(TestJson::as_array)
        .expect("valid_vectors array");
    assert_eq!(valid.len(), 6, "expected 6 valid vectors V01..V06");

    let expected_lengths: [(&str, usize); 6] = [
        ("V01", 3683),
        ("V02", 1862),
        ("V03", 2765),
        ("V04", 3683),
        ("V05", 2258),
        ("V06", 3112),
    ];

    let tmp = TempWorkDir::new("valid_vectors");
    let mut outputs_by_id = std::collections::BTreeMap::new();

    for (idx, vec_json) in valid.iter().enumerate() {
        let id = vec_json.get("id").unwrap().as_str().unwrap();
        let inv_fmt = vec_json.get("inventory_format").unwrap().as_str().unwrap();
        let plan_text = vec_json.get("plan_text").unwrap().as_str().unwrap();
        let inv_text = vec_json.get("inventory_text").unwrap().as_str().unwrap();
        let exp_sha = vec_json
            .get("expected_canonical_sha256")
            .unwrap()
            .as_str()
            .unwrap();
        let exp_out = vec_json.get("expected_output").unwrap();

        let plan_path = tmp.write_file(&format!("{id}.shardplan"), plan_text.as_bytes());
        let inv_path = tmp.write_file(&format!("{id}.{inv_fmt}"), inv_text.as_bytes());

        let out = run_cli(&[
            "compile",
            "--plan",
            plan_path.to_str().unwrap(),
            "--inventory",
            inv_path.to_str().unwrap(),
        ]);

        assert_eq!(
            out.status.code(),
            Some(0),
            "{id}: compile failed; stderr={}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert!(
            out.stderr.is_empty(),
            "{id}: stderr must be empty on exit 0"
        );

        let (exp_id, exp_len) = expected_lengths[idx];
        assert_eq!(id, exp_id);
        assert_eq!(
            out.stdout.len(),
            exp_len,
            "{id}: canonical byte length mismatch"
        );
        assert_eq!(
            sha256_hex(&out.stdout),
            exp_sha,
            "{id}: canonical SHA-256 mismatch"
        );

        let stdout_str = std::str::from_utf8(&out.stdout).expect("utf8 stdout");
        let parsed = parse_test_json(stdout_str).expect("valid JSON stdout");
        assert_eq!(
            &parsed, exp_out,
            "{id}: parsed JSON (including key order) mismatch"
        );

        // External independent u128 oracle check
        external_oracle_verify(plan_text, inv_text, inv_fmt, &parsed)
            .unwrap_or_else(|e| panic!("{id}: external oracle failed: {e}"));

        // C04: CLI verify subcommand round-trip check
        let compiled_path = tmp.write_file(&format!("{id}.compiled.json"), &out.stdout);
        let ver_out = run_cli(&[
            "verify",
            "--plan",
            plan_path.to_str().unwrap(),
            "--inventory",
            inv_path.to_str().unwrap(),
            "--compiled",
            compiled_path.to_str().unwrap(),
        ]);
        assert_eq!(
            ver_out.status.code(),
            Some(0),
            "{id}: verify failed; stderr={}",
            String::from_utf8_lossy(&ver_out.stderr)
        );
        assert!(ver_out.stderr.is_empty());
        let receipt_str = std::str::from_utf8(&ver_out.stdout).unwrap();
        assert!(receipt_str.ends_with('\n'));
        let receipt = parse_test_json(receipt_str).expect("valid receipt JSON");
        assert_eq!(
            receipt.keys(),
            vec![
                "schema_version",
                "status",
                "verified_shards",
                "verified_tensors",
                "total_plan_bytes",
            ]
        );
        let summary = exp_out.get("summary").unwrap();
        assert_eq!(receipt.get("schema_version").unwrap().as_u64(), Some(1));
        assert_eq!(receipt.get("status").unwrap().as_str(), Some("ok"));
        assert_eq!(receipt.get("verified_shards"), summary.get("shard_count"));
        assert_eq!(receipt.get("verified_tensors"), summary.get("tensor_count"));
        assert_eq!(
            receipt.get("total_plan_bytes"),
            summary.get("total_plan_bytes")
        );

        outputs_by_id.insert(id.to_string(), out.stdout);
    }

    assert_eq!(
        outputs_by_id["V04"], outputs_by_id["V01"],
        "V04 TSV output must be byte-identical to V01 JSON output"
    );
}

#[test]
fn all_reject_vectors_r01_to_r23() {
    let fixtures = load_fixtures_json();
    let rejects = fixtures
        .get("reject_vectors")
        .and_then(TestJson::as_array)
        .expect("reject_vectors array");
    assert_eq!(rejects.len(), 23, "expected 23 reject vectors R01..R23");

    let tmp = TempWorkDir::new("reject_vectors");

    for vec_json in rejects {
        let id = vec_json.get("id").unwrap().as_str().unwrap();
        let subcmd = vec_json.get("subcommand").unwrap().as_str().unwrap();
        let inv_fmt = vec_json.get("inventory_format").unwrap().as_str().unwrap();
        let plan_text = vec_json.get("plan_text").unwrap().as_str().unwrap();
        let inv_text = vec_json.get("inventory_text").unwrap().as_str().unwrap();
        let exp_exit = vec_json
            .get("expected_exit_code")
            .unwrap()
            .as_u64()
            .unwrap() as i32;
        let exp_err = vec_json.get("expected_error").unwrap();
        let exp_code = exp_err.get("code").unwrap().as_str().unwrap();
        let exp_stage = exp_err.get("stage").unwrap().as_str().unwrap();
        let exp_ctx = exp_err.get("context").unwrap();

        let plan_path = tmp.write_file(&format!("{id}.shardplan"), plan_text.as_bytes());
        let inv_path = tmp.write_file(&format!("{id}.{inv_fmt}"), inv_text.as_bytes());

        let out = if subcmd == "verify" {
            let tampered = vec_json
                .get("compiled_json_tampered")
                .expect("verify reject vector must include compiled_json_tampered");
            let tampered_path = tmp.write_file(
                &format!("{id}.tampered.json"),
                tampered.to_json_string().as_bytes(),
            );
            run_cli(&[
                "verify",
                "--plan",
                plan_path.to_str().unwrap(),
                "--inventory",
                inv_path.to_str().unwrap(),
                "--compiled",
                tampered_path.to_str().unwrap(),
            ])
        } else {
            run_cli(&[
                "compile",
                "--plan",
                plan_path.to_str().unwrap(),
                "--inventory",
                inv_path.to_str().unwrap(),
            ])
        };

        assert_cli_error(&out, exp_exit, exp_code, exp_stage, Some(exp_ctx));
    }
}

#[test]
fn cli_c01_to_c06_transport_and_flag_matrix() {
    let fixtures = load_fixtures_json();
    let valid = fixtures.get("valid_vectors").unwrap().as_array().unwrap();
    let v01 = &valid[0];
    let v04 = &valid[3];

    let v01_plan = v01.get("plan_text").unwrap().as_str().unwrap();
    let v01_inv = v01.get("inventory_text").unwrap().as_str().unwrap();
    let v01_sha = v01
        .get("expected_canonical_sha256")
        .unwrap()
        .as_str()
        .unwrap();
    let v04_plan = v04.get("plan_text").unwrap().as_str().unwrap();
    let v04_inv = v04.get("inventory_text").unwrap().as_str().unwrap();

    let tmp = TempWorkDir::new("cli_matrix");
    let v01_plan_path = tmp.write_file("v01.shardplan", v01_plan.as_bytes());
    let v01_inv_path = tmp.write_file("v01.json", v01_inv.as_bytes());
    let v04_plan_path = tmp.write_file("v04.shardplan", v04_plan.as_bytes());

    // C01: plan piped on stdin
    let c01 = run_cli_with_stdin(
        &[
            "compile",
            "--plan",
            "-",
            "--inventory",
            v01_inv_path.to_str().unwrap(),
        ],
        v01_plan.as_bytes(),
    );
    assert_eq!(c01.status.code(), Some(0));
    assert!(c01.stderr.is_empty());
    assert_eq!(sha256_hex(&c01.stdout), v01_sha);

    // C02: TSV inventory piped on stdin with explicit --inventory-format tsv
    let c02 = run_cli_with_stdin(
        &[
            "compile",
            "--plan",
            v04_plan_path.to_str().unwrap(),
            "--inventory",
            "-",
            "--inventory-format",
            "tsv",
        ],
        v04_inv.as_bytes(),
    );
    assert_eq!(c02.status.code(), Some(0));
    assert!(c02.stderr.is_empty());
    assert_eq!(sha256_hex(&c02.stdout), v01_sha);

    // C03: compile -o out.plan.json atomic write with no leftover .tmp files
    let out_dir = tmp.path().join("c03_out");
    fs::create_dir_all(&out_dir).unwrap();
    let out_file = out_dir.join("out.plan.json");
    let c03 = run_cli(&[
        "compile",
        "--plan",
        v01_plan_path.to_str().unwrap(),
        "--inventory",
        v01_inv_path.to_str().unwrap(),
        "-o",
        out_file.to_str().unwrap(),
    ]);
    assert_eq!(c03.status.code(), Some(0));
    assert!(c03.stdout.is_empty(), "compile -o must leave stdout empty");
    assert!(c03.stderr.is_empty());
    let written = fs::read(&out_file).expect("read out.plan.json");
    assert_eq!(sha256_hex(&written), v01_sha);
    let entries: Vec<_> = fs::read_dir(&out_dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    assert_eq!(entries, vec!["out.plan.json"], "no leftover temp files");

    // C04 (stdin variant): verify with --compiled -
    let c04_stdin = run_cli_with_stdin(
        &[
            "verify",
            "--plan",
            v01_plan_path.to_str().unwrap(),
            "--inventory",
            v01_inv_path.to_str().unwrap(),
            "--compiled",
            "-",
        ],
        &written,
    );
    assert_eq!(c04_stdin.status.code(), Some(0));
    assert!(c04_stdin.stderr.is_empty());

    // C05: dual stdin forbidden
    let c05 = run_cli(&[
        "compile",
        "--plan",
        "-",
        "--inventory",
        "-",
        "--inventory-format",
        "json",
    ]);
    assert_cli_error(
        &c05,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![(
            "reason".into(),
            TestJson::Str("dual_stdin".into()),
        )])),
    );

    // C06: --inventory - without --inventory-format
    let c06 = run_cli(&[
        "compile",
        "--plan",
        v01_plan_path.to_str().unwrap(),
        "--inventory",
        "-",
    ]);
    assert_cli_error(
        &c06,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![
            (
                "reason".into(),
                TestJson::Str("missing_inventory_format".into()),
            ),
            ("flag".into(), TestJson::Str("--inventory-format".into())),
        ])),
    );
}

#[test]
fn cli_closed_usage_and_output_aliasing_errors() {
    let tmp = TempWorkDir::new("cli_errors");
    let plan = tmp.write_file(
        "p.shardplan",
        b"version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n",
    );
    let inv = tmp.write_file(
        "i.json",
        b"{\"schema_version\": 1, \"tensors\": [{\"name\": \"a\", \"dtype\": \"f32\", \"shape\": [4]}]}\n",
    );

    // Missing subcommand
    let out = run_cli(&[]);
    assert_cli_error(
        &out,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![(
            "reason".into(),
            TestJson::Str("missing_subcommand".into()),
        )])),
    );

    // Unknown subcommand
    let out = run_cli(&["bogus"]);
    assert_cli_error(
        &out,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![(
            "reason".into(),
            TestJson::Str("unknown_subcommand".into()),
        )])),
    );

    // Unknown flag
    let out = run_cli(&["compile", "--bogus"]);
    assert_cli_error(
        &out,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![
            ("reason".into(), TestJson::Str("unknown_flag".into())),
            ("flag".into(), TestJson::Str("--bogus".into())),
        ])),
    );

    // Duplicate flag
    let out = run_cli(&[
        "compile",
        "--plan",
        plan.to_str().unwrap(),
        "--plan",
        plan.to_str().unwrap(),
        "--inventory",
        inv.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![
            ("reason".into(), TestJson::Str("duplicate_flag".into())),
            ("flag".into(), TestJson::Str("--plan".into())),
        ])),
    );

    // Invalid --inventory-format
    let out = run_cli(&[
        "compile",
        "--plan",
        plan.to_str().unwrap(),
        "--inventory",
        inv.to_str().unwrap(),
        "--inventory-format",
        "yaml",
    ]);
    assert_cli_error(
        &out,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![
            (
                "reason".into(),
                TestJson::Str("invalid_inventory_format".into()),
            ),
            ("flag".into(), TestJson::Str("--inventory-format".into())),
        ])),
    );

    // Extra positional
    let out = run_cli(&[
        "compile",
        "extra_pos",
        "--plan",
        plan.to_str().unwrap(),
        "--inventory",
        inv.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![(
            "reason".into(),
            TestJson::Str("extra_positional".into()),
        )])),
    );

    // -o aliasing --plan must fail with E_IO_ERROR (same_as_input) and leave input intact
    let orig_plan = fs::read(&plan).unwrap();
    let out = run_cli(&[
        "compile",
        "--plan",
        plan.to_str().unwrap(),
        "--inventory",
        inv.to_str().unwrap(),
        "-o",
        plan.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        2,
        "E_IO_ERROR",
        "emit",
        Some(&TestJson::Object(vec![
            (
                "path".into(),
                TestJson::Str(plan.to_string_lossy().into_owned()),
            ),
            ("reason".into(), TestJson::Str("same_as_input".into())),
        ])),
    );
    assert_eq!(fs::read(&plan).unwrap(), orig_plan);
}

#[cfg(unix)]
#[test]
fn cli_non_utf8_argv_exits_2_without_panic() {
    use common::run_cli_os;
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;

    let bad = OsStr::from_bytes(b"\xff\xfe");
    let bad_flag = OsStr::from_bytes(b"--\xff");

    // 1. Non-UTF-8 subcommand
    let out1 = run_cli_os(&[bad]);
    assert_cli_error(
        &out1,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![(
            "reason".into(),
            TestJson::Str("unknown_subcommand".into()),
        )])),
    );

    // 2. Non-UTF-8 flag
    let out2 = run_cli_os(&[OsStr::new("compile"), bad_flag]);
    assert_cli_error(&out2, 2, "E_CLI_USAGE", "cli", None);

    // 3. Non-UTF-8 --inventory-format value
    let out3 = run_cli_os(&[
        OsStr::new("compile"),
        OsStr::new("--plan"),
        OsStr::new("p.shardplan"),
        OsStr::new("--inventory"),
        OsStr::new("i.json"),
        OsStr::new("--inventory-format"),
        bad,
    ]);
    assert_cli_error(
        &out3,
        2,
        "E_CLI_USAGE",
        "cli",
        Some(&TestJson::Object(vec![
            (
                "reason".into(),
                TestJson::Str("invalid_inventory_format".into()),
            ),
            ("flag".into(), TestJson::Str("--inventory-format".into())),
        ])),
    );

    // 4. Non-UTF-8 path passed to --plan (missing file -> clean E_IO_ERROR exit 2, never panic)
    let out4 = run_cli_os(&[
        OsStr::new("compile"),
        OsStr::new("--plan"),
        bad,
        OsStr::new("--inventory"),
        OsStr::new("i.json"),
    ]);
    assert_cli_error(&out4, 2, "E_IO_ERROR", "io_limits", None);
}
