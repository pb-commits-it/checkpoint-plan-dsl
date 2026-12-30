#![forbid(unsafe_code)]

mod common;

use checkpoint_plan_dsl::{
    align_up_checked, compile_plan, glob_match_counted, limits, verify_compiled_plan_json,
    ErrorCode, ErrorStage, InventoryFormat,
};
use common::{assert_cli_error, load_fixtures_json, run_cli, sha256_hex, TempWorkDir, TestJson};
use std::fmt::Write as _;
use std::fs;
use std::sync::Mutex;

static HEAVY_LOCK: Mutex<()> = Mutex::new(());

#[cfg(target_os = "linux")]
fn read_linux_vm_hwm_kib() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let kb_str = rest.split_whitespace().next()?;
            return kb_str.parse::<u64>().ok();
        }
    }
    None
}

fn minimal_valid_plan() -> &'static str {
    "version 1\nshard shard-000 budget=65536\nassign glob:* shard=shard-000\n"
}

fn minimal_valid_inv_json() -> &'static str {
    "{\"schema_version\": 1, \"tensors\": [{\"name\": \"a.weight\", \"dtype\": \"f32\", \"shape\": [16]}]}\n"
}

#[test]
fn n01_plan_bytes_cap_plus_one() {
    let tmp = TempWorkDir::new("n01");
    let big = vec![b'#'; limits::MAX_PLAN_BYTES + 1];
    let p = tmp.write_file("big.shardplan", &big);
    let i = tmp.write_file("inv.json", minimal_valid_inv_json().as_bytes());

    let out = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        2,
        "E_LIMIT_EXCEEDED",
        "io_limits",
        Some(&TestJson::Object(vec![
            ("resource".into(), TestJson::Str("plan_bytes".into())),
            ("limit".into(), TestJson::U64(limits::MAX_PLAN_BYTES as u64)),
        ])),
    );
}

#[test]
fn n02_inventory_bytes_cap_plus_one() {
    let _guard = HEAVY_LOCK.lock().unwrap();
    let tmp = TempWorkDir::new("n02");
    let p = tmp.write_file("p.shardplan", minimal_valid_plan().as_bytes());
    let big = vec![b' '; limits::MAX_INVENTORY_BYTES + 1];
    let i_json = tmp.write_file("big.json", &big);
    let i_tsv = tmp.write_file("big.tsv", &big);

    for path in [&i_json, &i_tsv] {
        let out = run_cli(&[
            "compile",
            "--plan",
            p.to_str().unwrap(),
            "--inventory",
            path.to_str().unwrap(),
        ]);
        assert_cli_error(
            &out,
            2,
            "E_LIMIT_EXCEEDED",
            "io_limits",
            Some(&TestJson::Object(vec![
                ("resource".into(), TestJson::Str("inventory_bytes".into())),
                (
                    "limit".into(),
                    TestJson::U64(limits::MAX_INVENTORY_BYTES as u64),
                ),
            ])),
        );
    }
}

#[test]
fn n03_shards_cap_plus_one() {
    let tmp = TempWorkDir::new("n03");
    let mut plan = String::from("version 1\ndefault budget=65536\n");
    for k in 0..=limits::MAX_SHARDS {
        let _ = writeln!(&mut plan, "shard s{k:04}");
    }
    plan.push_str("assign glob:* shard=s0000\n");

    let p = tmp.write_file("many_shards.shardplan", plan.as_bytes());
    let i = tmp.write_file("inv.json", minimal_valid_inv_json().as_bytes());
    let out = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_plan",
        Some(&TestJson::Object(vec![
            ("resource".into(), TestJson::Str("shards".into())),
            ("limit".into(), TestJson::U64(limits::MAX_SHARDS as u64)),
        ])),
    );
}

#[test]
fn n04_glob_rules_cap_plus_one() {
    let tmp = TempWorkDir::new("n04");
    let mut plan = String::from("version 1\nshard s0 budget=65536\n");
    for k in 0..=limits::MAX_GLOB_RULES {
        let _ = writeln!(&mut plan, "assign glob:g{k:03}.* shard=s0");
    }

    let p = tmp.write_file("many_globs.shardplan", plan.as_bytes());
    let i = tmp.write_file("inv.json", minimal_valid_inv_json().as_bytes());
    let out = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_plan",
        Some(&TestJson::Object(vec![
            ("resource".into(), TestJson::Str("glob_rules".into())),
            ("limit".into(), TestJson::U64(limits::MAX_GLOB_RULES as u64)),
        ])),
    );
}

#[test]
fn n05_tensors_cap_plus_one_tsv_and_json() {
    let _guard = HEAVY_LOCK.lock().unwrap();
    let tmp = TempWorkDir::new("n05");
    let p = tmp.write_file("p.shardplan", minimal_valid_plan().as_bytes());

    // TSV: 65_537 tensors
    let mut tsv = String::with_capacity(1_400_000);
    tsv.push_str("name\tdtype\tshape\n");
    for k in 0..=limits::MAX_TENSORS {
        let _ = writeln!(&mut tsv, "t{k}\ti8\t1");
    }
    let i_tsv = tmp.write_file("many.tsv", tsv.as_bytes());
    let out_tsv = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i_tsv.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_tsv,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_inventory",
        Some(&TestJson::Object(vec![
            ("resource".into(), TestJson::Str("tensors".into())),
            ("limit".into(), TestJson::U64(limits::MAX_TENSORS as u64)),
        ])),
    );

    // JSON: 65_537 tensors
    let mut json = String::with_capacity(3_500_000);
    json.push_str("{\"schema_version\":1,\"tensors\":[");
    for k in 0..=limits::MAX_TENSORS {
        if k > 0 {
            json.push(',');
        }
        let _ = write!(
            &mut json,
            "{{\"name\":\"t{k}\",\"dtype\":\"i8\",\"shape\":[1]}}"
        );
    }
    json.push_str("]}\n");
    let i_json = tmp.write_file("many.json", json.as_bytes());
    let out_json = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i_json.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_json,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_inventory",
        Some(&TestJson::Object(vec![
            ("resource".into(), TestJson::Str("tensors".into())),
            ("limit".into(), TestJson::U64(limits::MAX_TENSORS as u64)),
        ])),
    );
}

#[test]
fn n06_json_depth_17_rejected() {
    let tmp = TempWorkDir::new("n06");
    let p = tmp.write_file("p.shardplan", minimal_valid_plan().as_bytes());
    let deep = format!("{}{}\n", "[".repeat(17), "]".repeat(17));
    let i = tmp.write_file("deep.json", deep.as_bytes());

    let out = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_inventory",
        Some(&TestJson::Object(vec![
            ("resource".into(), TestJson::Str("json_depth".into())),
            ("limit".into(), TestJson::U64(limits::MAX_JSON_DEPTH as u64)),
        ])),
    );
}

#[test]
fn n07_hostile_bytes_nul_bare_cr_non_ascii() {
    let tmp = TempWorkDir::new("n07");
    let ok_plan = tmp.write_file("ok.shardplan", minimal_valid_plan().as_bytes());
    let ok_inv = tmp.write_file("ok.json", minimal_valid_inv_json().as_bytes());

    let bad_plans: [(&str, &[u8]); 3] = [
        ("nul.shardplan", b"version 1\nshard s0\0 budget=64\n"),
        ("cr.shardplan", b"version 1\rshard s0 budget=64\n"),
        (
            "nonascii.shardplan",
            b"version 1\n# \xff\nshard s0 budget=64\n",
        ),
    ];
    for (fname, bytes) in bad_plans {
        let p = tmp.write_file(fname, bytes);
        let out = run_cli(&[
            "compile",
            "--plan",
            p.to_str().unwrap(),
            "--inventory",
            ok_inv.to_str().unwrap(),
        ]);
        let doc = assert_cli_error(&out, 2, "E_PLAN_SYNTAX", "parse_plan", None);
        assert_eq!(
            doc.get("error")
                .unwrap()
                .get("context")
                .unwrap()
                .get("reason")
                .and_then(TestJson::as_str),
            Some("invalid_byte")
        );
    }

    let bad_tsvs: [(&str, &[u8]); 3] = [
        ("nul.tsv", b"name\tdtype\tshape\na\0b\tf32\t4\n"),
        ("cr.tsv", b"name\tdtype\tshape\ra\tf32\t4\n"),
        ("nonascii.tsv", b"name\tdtype\tshape\na\xff\tf32\t4\n"),
    ];
    for (fname, bytes) in bad_tsvs {
        let i = tmp.write_file(fname, bytes);
        let out = run_cli(&[
            "compile",
            "--plan",
            ok_plan.to_str().unwrap(),
            "--inventory",
            i.to_str().unwrap(),
        ]);
        let doc = assert_cli_error(&out, 2, "E_INVENTORY_SYNTAX", "parse_inventory", None);
        assert_eq!(
            doc.get("error")
                .unwrap()
                .get("context")
                .unwrap()
                .get("reason")
                .and_then(TestJson::as_str),
            Some("invalid_byte")
        );
    }
}

#[test]
fn n08_directories_and_fifo_rejected() {
    let tmp = TempWorkDir::new("n08");
    let sub_dir = tmp.path().join("a_dir");
    fs::create_dir_all(&sub_dir).unwrap();
    let ok_plan = tmp.write_file("ok.shardplan", minimal_valid_plan().as_bytes());
    let ok_inv = tmp.write_file("ok.json", minimal_valid_inv_json().as_bytes());

    let expected_dir_ctx = TestJson::Object(vec![
        (
            "path".into(),
            TestJson::Str(sub_dir.to_string_lossy().into_owned()),
        ),
        ("reason".into(), TestJson::Str("not_regular_file".into())),
    ]);

    // --plan is a directory
    let out = run_cli(&[
        "compile",
        "--plan",
        sub_dir.to_str().unwrap(),
        "--inventory",
        ok_inv.to_str().unwrap(),
    ]);
    assert_cli_error(&out, 2, "E_IO_ERROR", "io_limits", Some(&expected_dir_ctx));

    // --inventory is a directory
    let out = run_cli(&[
        "compile",
        "--plan",
        ok_plan.to_str().unwrap(),
        "--inventory",
        sub_dir.to_str().unwrap(),
        "--inventory-format",
        "json",
    ]);
    assert_cli_error(&out, 2, "E_IO_ERROR", "io_limits", Some(&expected_dir_ctx));

    // --compiled is a directory
    let out = run_cli(&[
        "verify",
        "--plan",
        ok_plan.to_str().unwrap(),
        "--inventory",
        ok_inv.to_str().unwrap(),
        "--compiled",
        sub_dir.to_str().unwrap(),
    ]);
    assert_cli_error(&out, 2, "E_IO_ERROR", "io_limits", Some(&expected_dir_ctx));

    // -o is a directory (stage emit)
    let out = run_cli(&[
        "compile",
        "--plan",
        ok_plan.to_str().unwrap(),
        "--inventory",
        ok_inv.to_str().unwrap(),
        "-o",
        sub_dir.to_str().unwrap(),
    ]);
    assert_cli_error(&out, 2, "E_IO_ERROR", "emit", Some(&expected_dir_ctx));
    assert!(sub_dir.is_dir(), "directory must not be clobbered");

    // Unix FIFO rejected immediately without blocking on open
    #[cfg(unix)]
    {
        let fifo = tmp.path().join("test.fifo");
        let status = std::process::Command::new("mkfifo")
            .arg(&fifo)
            .status()
            .expect("invoke mkfifo");
        assert!(status.success(), "mkfifo failed");
        let out = run_cli(&[
            "compile",
            "--plan",
            fifo.to_str().unwrap(),
            "--inventory",
            ok_inv.to_str().unwrap(),
        ]);
        assert_cli_error(
            &out,
            2,
            "E_IO_ERROR",
            "io_limits",
            Some(&TestJson::Object(vec![
                (
                    "path".into(),
                    TestJson::Str(fifo.to_string_lossy().into_owned()),
                ),
                ("reason".into(), TestJson::Str("not_regular_file".into())),
            ])),
        );
    }
}

#[test]
fn n10_determinism_and_format_invariance() {
    let fixtures = load_fixtures_json();
    let valid = fixtures.get("valid_vectors").unwrap().as_array().unwrap();
    let v01 = &valid[0];
    let v04 = &valid[3];

    let tmp = TempWorkDir::new("n10");
    let p1 = tmp.write_file(
        "v01.shardplan",
        v01.get("plan_text").unwrap().as_str().unwrap().as_bytes(),
    );
    let i1 = tmp.write_file(
        "v01.json",
        v01.get("inventory_text")
            .unwrap()
            .as_str()
            .unwrap()
            .as_bytes(),
    );
    let p4 = tmp.write_file(
        "v04.shardplan",
        v04.get("plan_text").unwrap().as_str().unwrap().as_bytes(),
    );
    let i4 = tmp.write_file(
        "v04.tsv",
        v04.get("inventory_text")
            .unwrap()
            .as_str()
            .unwrap()
            .as_bytes(),
    );

    let r1 = run_cli(&[
        "compile",
        "--plan",
        p1.to_str().unwrap(),
        "--inventory",
        i1.to_str().unwrap(),
    ]);
    let r2 = run_cli(&[
        "compile",
        "--plan",
        p1.to_str().unwrap(),
        "--inventory",
        i1.to_str().unwrap(),
    ]);
    let r3 = run_cli(&[
        "compile",
        "--plan",
        p4.to_str().unwrap(),
        "--inventory",
        i4.to_str().unwrap(),
    ]);

    assert_eq!(r1.status.code(), Some(0));
    assert_eq!(r2.status.code(), Some(0));
    assert_eq!(r3.status.code(), Some(0));

    let expected = "bbd014fb97f3b1ebcf6cd0cfab1c652f83424b4fbccddaaa1f865c156093b0da";
    assert_eq!(sha256_hex(&r1.stdout), expected);
    assert_eq!(sha256_hex(&r2.stdout), expected);
    assert_eq!(sha256_hex(&r3.stdout), expected);
    assert_eq!(r1.stdout, r2.stdout);
    assert_eq!(r1.stdout, r3.stdout);
}

#[test]
fn n11_glob_step_bounds() {
    let check_bound = |pat: &str, txt: &str| -> (bool, usize) {
        let (matched, steps) = glob_match_counted(pat, txt);
        let bound = pat.len() * txt.len() + 2 * pat.len() + txt.len();
        assert!(
            steps <= bound,
            "glob step bound violated: steps={steps} > bound={bound} (|P|={}, |S|={})",
            pat.len(),
            txt.len()
        );
        (matched, steps)
    };

    // Pathological case 1: '*' + 128*'a' + 'b' vs 256*'a' -> exact 16_641 <= 33_796
    let pat1 = format!("*{}b", "a".repeat(128));
    let txt1 = "a".repeat(256);
    assert_eq!(pat1.len(), 130);
    assert_eq!(txt1.len(), 256);
    let (m1, s1) = check_bound(&pat1, &txt1);
    assert!(!m1);
    assert_eq!(s1, 16_641);
    assert!(s1 <= 33_796);

    // Pathological case 2: '*' + 255*'a' vs 255*'a' + 'b' -> exact 32_897 <= 66_304
    let pat2 = format!("*{}", "a".repeat(255));
    let txt2 = format!("{}b", "a".repeat(255));
    assert_eq!(pat2.len(), 256);
    assert_eq!(txt2.len(), 256);
    let (m2, s2) = check_bound(&pat2, &txt2);
    assert!(!m2);
    assert_eq!(s2, 32_897);
    assert!(s2 <= 66_304);

    // 4-star pathological patterns
    let pat4_a = format!("*a*a*a*{}b", "a".repeat(240));
    let txt4 = "a".repeat(256);
    let (m4, _) = check_bound(&pat4_a, &txt4);
    assert!(!m4);

    let pat4_b = format!(
        "*{}*{}*{}*{}b",
        "a".repeat(60),
        "a".repeat(60),
        "a".repeat(60),
        "a".repeat(60)
    );
    let (m4b, _) = check_bound(&pat4_b, &txt4);
    assert!(!m4b);
}

#[test]
fn n12_16mib_hostile_shape_arrays_json_and_tsv() {
    let _guard = HEAVY_LOCK.lock().unwrap();
    let tmp = TempWorkDir::new("n12");
    let plan = minimal_valid_plan();
    let p = tmp.write_file("p.shardplan", plan.as_bytes());

    let expected_ctx = TestJson::Object(vec![("tensor".into(), TestJson::Str("huge_rank".into()))]);

    // (a) ~16 MiB JSON with single tensor "shape": [1,1,1,...] (~8.38M dims)
    {
        let prefix = "{\"schema_version\":1,\"tensors\":[{\"name\":\"huge_rank\",\"dtype\":\"i8\",\"shape\":[";
        let suffix = "]}]}\n";
        let max_body = limits::MAX_INVENTORY_BYTES - prefix.len() - suffix.len();
        let dims = max_body.div_ceil(2);
        let mut json = String::with_capacity(limits::MAX_INVENTORY_BYTES);
        json.push_str(prefix);
        for d in 0..dims {
            if d > 0 {
                json.push(',');
            }
            json.push('1');
        }
        json.push_str(suffix);
        assert!(json.len() <= limits::MAX_INVENTORY_BYTES);
        assert!(dims > 8_000_000);

        let i_json = tmp.write_file("shape16m.json", json.as_bytes());
        let err = compile_plan(plan, &json, InventoryFormat::Json).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidShape);
        assert_eq!(err.stage, ErrorStage::ValidateDefs);
        drop(json);

        let out = run_cli(&[
            "compile",
            "--plan",
            p.to_str().unwrap(),
            "--inventory",
            i_json.to_str().unwrap(),
        ]);
        assert_cli_error(
            &out,
            1,
            "E_INVALID_SHAPE",
            "validate_defs",
            Some(&expected_ctx),
        );
    }

    // (b) ~16 MiB TSV with single tensor 1x1x1x... (~8.38M dims)
    {
        let prefix = "name\tdtype\tshape\nhuge_rank\ti8\t";
        let suffix = "\n";
        let max_body = limits::MAX_INVENTORY_BYTES - prefix.len() - suffix.len();
        let dims = max_body.div_ceil(2);
        let mut tsv = String::with_capacity(limits::MAX_INVENTORY_BYTES);
        tsv.push_str(prefix);
        for d in 0..dims {
            if d > 0 {
                tsv.push('x');
            }
            tsv.push('1');
        }
        tsv.push_str(suffix);
        assert!(tsv.len() <= limits::MAX_INVENTORY_BYTES);
        assert!(dims > 8_000_000);

        let i_tsv = tmp.write_file("shape16m.tsv", tsv.as_bytes());
        let err = compile_plan(plan, &tsv, InventoryFormat::Tsv).unwrap_err();
        assert_eq!(err.code, ErrorCode::InvalidShape);
        assert_eq!(err.stage, ErrorStage::ValidateDefs);
        drop(tsv);

        let out = run_cli(&[
            "compile",
            "--plan",
            p.to_str().unwrap(),
            "--inventory",
            i_tsv.to_str().unwrap(),
        ]);
        assert_cli_error(
            &out,
            1,
            "E_INVALID_SHAPE",
            "validate_defs",
            Some(&expected_ctx),
        );
    }

    #[cfg(target_os = "linux")]
    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        assert!(
            hwm_kib < 256 * 1024,
            "peak RSS VmHWM {hwm_kib} KiB exceeded 256 MiB ceiling"
        );
    }
}

#[test]
fn n13_64mib_compiled_hostile_memory_controls() {
    let _guard = HEAVY_LOCK.lock().unwrap();
    let tmp = TempWorkDir::new("n13");
    let plan = minimal_valid_plan();
    let inv = minimal_valid_inv_json();
    let p = tmp.write_file("p.shardplan", plan.as_bytes());
    let i = tmp.write_file("i.json", inv.as_bytes());

    // (a) 64 MiB --compiled with "shards": [{},{},...] (~22M empty objects)
    {
        let prefix = "{\"schema_version\":1,\"shards\":[";
        let suffix = "]}\n";
        let max_body = limits::MAX_COMPILED_BYTES - prefix.len() - suffix.len();
        let count = (max_body + 1) / 3; // "{}," is 3 bytes
        let mut compiled = String::with_capacity(limits::MAX_COMPILED_BYTES);
        compiled.push_str(prefix);
        for k in 0..count {
            if k > 0 {
                compiled.push(',');
            }
            compiled.push_str("{}");
        }
        compiled.push_str(suffix);
        assert!(compiled.len() <= limits::MAX_COMPILED_BYTES);
        assert!(count > 20_000_000);

        let c_path = tmp.write_file("empty_objs.json", compiled.as_bytes());
        let err =
            verify_compiled_plan_json(plan, inv, InventoryFormat::Json, &compiled).unwrap_err();
        assert_eq!(err.code, ErrorCode::LimitExceeded);
        assert_eq!(err.stage, ErrorStage::ParseCompiled);
        drop(compiled);

        let out = run_cli(&[
            "verify",
            "--plan",
            p.to_str().unwrap(),
            "--inventory",
            i.to_str().unwrap(),
            "--compiled",
            c_path.to_str().unwrap(),
        ]);
        assert_cli_error(
            &out,
            2,
            "E_LIMIT_EXCEEDED",
            "parse_compiled",
            Some(&TestJson::Object(vec![
                ("resource".into(), TestJson::Str("json_nodes".into())),
                ("limit".into(), TestJson::U64(limits::MAX_JSON_NODES)),
            ])),
        );
    }

    // (b) 64 MiB --compiled with single tensor "shape": [1,1,1,...] (~33.5M dims)
    {
        let prefix = "\
{\"schema_version\":1,\
\"summary\":{\"shard_count\":1,\"tensor_count\":1,\"total_src_bytes\":64,\"total_dst_bytes\":64,\"total_header_bytes\":0,\"total_pad_bytes\":4032,\"total_plan_bytes\":4096},\
\"shards\":[{\"shard_index\":0,\"shard_id\":\"shard-000\",\"order\":\"name_asc\",\"align_bytes\":4096,\"end_align_bytes\":4096,\"header_bytes\":0,\"budget_bytes\":65536,\"tensor_count\":1,\"src_bytes\":64,\"payload_bytes\":64,\"tail_pad_bytes\":4032,\"total_pad_bytes\":4032,\"total_bytes\":4096,\"budget_headroom_bytes\":61440,\
\"tensors\":[{\"name\":\"a.weight\",\"rule_index\":0,\"src_dtype\":\"f32\",\"dst_dtype\":\"f32\",\"cast_applied\":false,\"shape\":[";
        let suffix = "],\"elem_count\":16,\"src_bytes\":64,\"dst_bytes\":64,\"align_bytes\":4096,\"pad_before_bytes\":0,\"offset_bytes\":0,\"end_bytes\":64}]}]}\n";
        let max_body = limits::MAX_COMPILED_BYTES - prefix.len() - suffix.len();
        let dims = max_body.div_ceil(2);
        let mut compiled = String::with_capacity(limits::MAX_COMPILED_BYTES);
        compiled.push_str(prefix);
        for d in 0..dims {
            if d > 0 {
                compiled.push(',');
            }
            compiled.push('1');
        }
        compiled.push_str(suffix);
        assert!(compiled.len() <= limits::MAX_COMPILED_BYTES);
        assert!(dims > 33_000_000);

        let c_path = tmp.write_file("shape64m.json", compiled.as_bytes());
        let err =
            verify_compiled_plan_json(plan, inv, InventoryFormat::Json, &compiled).unwrap_err();
        assert_eq!(err.code, ErrorCode::VerifyMismatch);
        assert_eq!(err.stage, ErrorStage::Verify);
        drop(compiled);

        let out = run_cli(&[
            "verify",
            "--plan",
            p.to_str().unwrap(),
            "--inventory",
            i.to_str().unwrap(),
            "--compiled",
            c_path.to_str().unwrap(),
        ]);
        assert_cli_error(
            &out,
            1,
            "E_VERIFY_MISMATCH",
            "verify",
            Some(&TestJson::Object(vec![
                ("check".into(), TestJson::Str("tensor_sizing".into())),
                ("shard_id".into(), TestJson::Str("shard-000".into())),
                ("tensor".into(), TestJson::Str("a.weight".into())),
            ])),
        );
    }

    #[cfg(target_os = "linux")]
    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        assert!(
            hwm_kib < 256 * 1024,
            "peak RSS VmHWM {hwm_kib} KiB exceeded 256 MiB ceiling"
        );
    }
}

#[test]
fn pass1_per_object_key_cap_32_vs_33() {
    let tmp = TempWorkDir::new("pass1_keys_cap");
    let p = tmp.write_file("p.shardplan", minimal_valid_plan().as_bytes());
    let i = tmp.write_file("i.json", minimal_valid_inv_json().as_bytes());

    let expected_ctx = TestJson::Object(vec![
        ("resource".into(), TestJson::Str("json_object_keys".into())),
        (
            "limit".into(),
            TestJson::U64(limits::MAX_JSON_OBJECT_KEYS as u64),
        ),
    ]);

    // 33 keys in --compiled (Stage 3b parse_compiled) -> E_LIMIT_EXCEEDED
    let mut obj33 = String::from("{");
    for k in 0..33 {
        if k > 0 {
            obj33.push(',');
        }
        let _ = write!(&mut obj33, "\"k{k:02}\":0");
    }
    obj33.push_str("}\n");
    let c33 = tmp.write_file("c33.json", obj33.as_bytes());
    let out33 = run_cli(&[
        "verify",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
        "--compiled",
        c33.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out33,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_compiled",
        Some(&expected_ctx),
    );

    // Adversarial escaped-key object ("<46 chars>\n":0 x 64) -> E_LIMIT_EXCEEDED at key 33
    let mut esc_obj = String::from("{");
    for k in 0..64 {
        if k > 0 {
            esc_obj.push(',');
        }
        let _ = write!(&mut esc_obj, "\"{:046}\\n\":0", k);
    }
    esc_obj.push_str("}\n");
    let c_esc = tmp.write_file("c_esc.json", esc_obj.as_bytes());
    let out_esc = run_cli(&[
        "verify",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
        "--compiled",
        c_esc.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_esc,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_compiled",
        Some(&expected_ctx),
    );

    // 33 keys in --inventory (Stage 3 parse_inventory) -> E_LIMIT_EXCEEDED
    let i33 = tmp.write_file("i33.json", obj33.as_bytes());
    let out_i33 = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i33.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_i33,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_inventory",
        Some(&expected_ctx),
    );

    // Exact cap boundary: 32 keys passes Pass 1 and fails Pass 2 with unknown_key (NOT E_LIMIT_EXCEEDED)
    let mut obj32 = String::from("{\"schema_version\":1");
    for k in 1..32 {
        let _ = write!(&mut obj32, ",\"k{k:02}\":0");
    }
    obj32.push_str("}\n");
    let c32 = tmp.write_file("c32.json", obj32.as_bytes());
    let out32 = run_cli(&[
        "verify",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
        "--compiled",
        c32.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out32,
        2,
        "E_COMPILED_JSON_SYNTAX",
        "parse_compiled",
        Some(&TestJson::Object(vec![
            ("reason".into(), TestJson::Str("unknown_key".into())),
            ("key".into(), TestJson::Str("k01".into())),
        ])),
    );
}

#[test]
fn layout_summary_sum_field_by_field_ordering() {
    // Multi-shard summary overflow ordering case:
    //   shard a: i8 [2^61] cast=i32 (src=2^61, dst=2^63)
    //   shard b: i8 [2^61] cast=i32 (src=2^61, dst=2^63)
    //   shard c: f32 [3*2^60] cast=i8 (src=3*2^62, dst=3*2^60)
    // Field-by-field sums total_src_bytes first: 2^61 + 2^61 + 3*2^62 = 2^64 -> summary_total_src_bytes.
    // (Shard-by-shard would overflow total_dst_bytes at shard b first.)
    let plan = "\
version 1
default budget=18446744073709551615 header=0 align=4096 end_align=4096
shard a
shard b
shard c
assign exact:ta shard=a cast=i32
assign exact:tb shard=b cast=i32
assign exact:tc shard=c cast=i8
";
    let inv = "\
name\tdtype\tshape
ta\ti8\t2305843009213693952
tb\ti8\t2305843009213693952
tc\tf32\t3458764513820540928
";

    let tmp = TempWorkDir::new("summary_sum_order");
    let p = tmp.write_file("p.shardplan", plan.as_bytes());
    let i = tmp.write_file("i.tsv", inv.as_bytes());
    let out = run_cli(&[
        "compile",
        "--plan",
        p.to_str().unwrap(),
        "--inventory",
        i.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out,
        1,
        "E_INT_OVERFLOW",
        "layout",
        Some(&TestJson::Object(vec![(
            "operation".into(),
            TestJson::Str("summary_total_src_bytes".into()),
        )])),
    );
}

#[test]
fn additional_boundaries_and_precedence_controls() {
    let tmp = TempWorkDir::new("extra_bounds");
    let ok_inv = tmp.write_file("inv.json", minimal_valid_inv_json().as_bytes());

    // Plan lines cap + 1 (32_769 lines)
    let mut many_lines = String::from("version 1\nshard s0 budget=65536\nassign glob:* shard=s0\n");
    for _ in 3..=limits::MAX_PLAN_LINES {
        many_lines.push_str("# pad\n");
    }
    let p_lines = tmp.write_file("lines.shardplan", many_lines.as_bytes());
    let out_lines = run_cli(&[
        "compile",
        "--plan",
        p_lines.to_str().unwrap(),
        "--inventory",
        ok_inv.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_lines,
        2,
        "E_LIMIT_EXCEEDED",
        "parse_plan",
        Some(&TestJson::Object(vec![
            ("resource".into(), TestJson::Str("plan_lines".into())),
            ("limit".into(), TestJson::U64(limits::MAX_PLAN_LINES as u64)),
        ])),
    );

    // Stage 3 vs Stage 4 precedence: oversized literal at dim index 10 (> u64::MAX) fails Stage 3
    let ok_plan = tmp.write_file("ok.shardplan", minimal_valid_plan().as_bytes());
    let inv_over = tmp.write_file(
        "over10.tsv",
        b"name\tdtype\tshape\na.weight\ti8\t1x1x1x1x1x1x1x1x1x1x99999999999999999999999\n",
    );
    let out_over = run_cli(&[
        "compile",
        "--plan",
        ok_plan.to_str().unwrap(),
        "--inventory",
        inv_over.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_over,
        2,
        "E_INVENTORY_SYNTAX",
        "parse_inventory",
        Some(&TestJson::Object(vec![
            ("reason".into(), TestJson::Str("invalid_integer".into())),
            ("line".into(), TestJson::U64(2)),
        ])),
    );

    // schema_version checked first regardless of root key order
    let inv_ver2 = tmp.write_file(
        "ver2.json",
        b"{\"unknown_future\": true, \"schema_version\": 2, \"tensors\": []}\n",
    );
    let out_ver2 = run_cli(&[
        "compile",
        "--plan",
        ok_plan.to_str().unwrap(),
        "--inventory",
        inv_ver2.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_ver2,
        2,
        "E_UNSUPPORTED_VERSION",
        "parse_inventory",
        Some(&TestJson::Object(vec![(
            "version".into(),
            TestJson::U64(2),
        )])),
    );

    // Stage 2 IDENT vs Stage 4 E_INVALID_DTYPE / E_INVALID_ORDER
    let p_bad_ident = tmp.write_file(
        "bad_ident.shardplan",
        b"version 1\nshard s0 budget=65536\nassign glob:* shard=s0 cast=f-32\n",
    );
    let out_bi = run_cli(&[
        "compile",
        "--plan",
        p_bad_ident.to_str().unwrap(),
        "--inventory",
        ok_inv.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_bi,
        2,
        "E_PLAN_SYNTAX",
        "parse_plan",
        Some(&TestJson::Object(vec![
            ("line".into(), TestJson::U64(3)),
            ("reason".into(), TestJson::Str("invalid_identifier".into())),
        ])),
    );

    let p_bad_dtype = tmp.write_file(
        "bad_dtype.shardplan",
        b"version 1\nshard s0 budget=65536\nassign glob:* shard=s0 cast=fp8\n",
    );
    let out_bd = run_cli(&[
        "compile",
        "--plan",
        p_bad_dtype.to_str().unwrap(),
        "--inventory",
        ok_inv.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_bd,
        1,
        "E_INVALID_DTYPE",
        "validate_defs",
        Some(&TestJson::Object(vec![
            ("rule_index".into(), TestJson::U64(0)),
            ("dtype".into(), TestJson::Str("fp8".into())),
        ])),
    );

    let p_bad_order = tmp.write_file(
        "bad_order.shardplan",
        b"version 1\nshard s0 budget=65536 order=Name_Asc\nassign glob:* shard=s0\n",
    );
    let out_bo = run_cli(&[
        "compile",
        "--plan",
        p_bad_order.to_str().unwrap(),
        "--inventory",
        ok_inv.to_str().unwrap(),
    ]);
    assert_cli_error(
        &out_bo,
        1,
        "E_INVALID_ORDER",
        "validate_defs",
        Some(&TestJson::Object(vec![
            ("shard_id".into(), TestJson::Str("s0".into())),
            ("order".into(), TestJson::Str("Name_Asc".into())),
        ])),
    );

    // align_up_checked boundary checks
    assert_eq!(align_up_checked(0, 4096), Some((0, 0)));
    assert_eq!(
        align_up_checked(u64::MAX - 4095, 4096),
        Some((u64::MAX - 4095, 0))
    );
    assert_eq!(align_up_checked(u64::MAX - 4094, 4096), None);
    assert_eq!(align_up_checked(u64::MAX, 1), Some((u64::MAX, 0)));
}
