#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};

use checkpoint_plan_dsl::{
    verify_compiled_plan_json, ContextValue, DType, ErrorCode, ErrorStage, InventoryFormat,
};

fn manifest_dir() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|entry| {
            entry
                .unwrap_or_else(|e| panic!("read_dir entry in {}: {e}", dir.display()))
                .path()
        })
        .collect();
    entries.sort();

    for path in entries {
        let meta = fs::symlink_metadata(&path)
            .unwrap_or_else(|e| panic!("metadata {}: {e}", path.display()));
        if meta.file_type().is_dir() {
            collect_rs_files(&path, out);
        } else if meta.file_type().is_file()
            && path.extension().and_then(|ext| ext.to_str()) == Some("rs")
        {
            out.push(path);
        }
    }
}

fn scanned_public_text_files() -> Vec<PathBuf> {
    let root = manifest_dir();
    let mut files = vec![root.join("README.md"), root.join("Cargo.toml")];
    collect_rs_files(&root.join("src"), &mut files);
    collect_rs_files(&root.join("tests"), &mut files);
    files
}

fn rel_display(path: &Path) -> String {
    path.strip_prefix(manifest_dir())
        .unwrap_or(path)
        .display()
        .to_string()
}

#[test]
fn no_unpublished_plan_or_section_refs() {
    let plan_ref = concat!("plan", ".md");
    let section_sign = '\u{00a7}';
    let mut hits = Vec::new();

    for path in scanned_public_text_files() {
        let content =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for (idx, line) in content.lines().enumerate() {
            if line.to_ascii_lowercase().contains(plan_ref) || line.contains(section_sign) {
                hits.push(format!(
                    "{}:{}: {}",
                    rel_display(&path),
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }

    assert!(
        hits.is_empty(),
        "found unpublished document or section references:\n{}",
        hits.join("\n")
    );
}

#[test]
fn no_internal_review_or_slice_labels() {
    let forbidden: [&str; 20] = [
        concat!("R", "2 follow-up"),
        concat!("r", "2_followup"),
        concat!("r", "2_f", "1_"),
        concat!("r", "2_f", "2_"),
        concat!("reviewer", " witness"),
        concat!("Reviewer's", " exact witness"),
        concat!("fn ", "b", "1_"),
        concat!("fn ", "f", "1_"),
        concat!("B", "1 witness"),
        concat!("Starter ", "Slice ", "S", "1"),
        concat!("in ", "S", "1"),
        concat!("per ", "S", "1"),
        concat!("S", "1 cast"),
        concat!("S", "1 legal-cast"),
        concat!("to ", "S", "2"),
        concat!("Stage ", "3/3b"),
        concat!("_b", "1_"),
        concat!("_b", "2_"),
        concat!("Stages ", "`", "1"),
        concat!("Stages ", "`", "5..7"),
    ];

    let mut hits = Vec::new();
    for path in scanned_public_text_files() {
        let content =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for (idx, line) in content.lines().enumerate() {
            for &needle in &forbidden {
                if line.contains(needle) {
                    hits.push(format!(
                        "{}:{} matched {:?}: {}",
                        rel_display(&path),
                        idx + 1,
                        needle,
                        line.trim()
                    ));
                }
            }
        }
    }

    assert!(
        hits.is_empty(),
        "found internal review or slice labels:\n{}",
        hits.join("\n")
    );
}

#[test]
fn readme_cast_and_parser_claims_match_code() {
    let mut legal = 0usize;
    let mut illegal = 0usize;
    let mut float_to_non_i8_int_illegal = 0usize;

    for src in DType::ALL {
        for dst in DType::ALL {
            if src.is_legal_cast(dst) {
                legal += 1;
            } else {
                illegal += 1;
                if matches!(src, DType::F64 | DType::F32 | DType::Bf16 | DType::F16)
                    && matches!(dst, DType::I32 | DType::I16 | DType::U8)
                {
                    float_to_non_i8_int_illegal += 1;
                }
            }
        }
    }

    assert_eq!(legal, 26);
    assert_eq!(illegal, 38);
    assert_eq!(float_to_non_i8_int_illegal, 12);

    let readme = fs::read_to_string(manifest_dir().join("README.md")).expect("read README.md");
    let mut readme_issues = Vec::new();
    match readme
        .lines()
        .find(|line| line.contains("Illegal casts (38):"))
    {
        Some(illegal_line) => {
            if !illegal_line.contains("float -> {i32, i16, u8}") {
                readme_issues.push(format!(
                    "README.md illegal-cast summary must include all 12 'float -> {{i32, i16, u8}}' pairs; got: {illegal_line}"
                ));
            }
        }
        None => readme_issues.push("README.md must document 'Illegal casts (38):'".to_string()),
    }

    let false_keyset_claim = concat!("< 4 ", "KiB");
    if readme.contains(false_keyset_claim) {
        readme_issues.push(format!(
            "README.md must not claim {false_keyset_claim} key-set memory on adversarial objects"
        ));
    }

    let false_streaming_claim = concat!("two-pass", " streaming");
    if readme.contains(false_streaming_claim) {
        readme_issues.push(format!(
            "README.md must not describe the buffered parser as {false_streaming_claim}"
        ));
    }

    let imprecise_glob_claim = concat!("non-", "backtracking");
    if readme.contains(imprecise_glob_claim) {
        readme_issues.push(format!(
            "README.md must not describe single-star rollback as {imprecise_glob_claim}"
        ));
    }

    assert!(
        readme_issues.is_empty(),
        "README.md claim mismatches:\n{}",
        readme_issues.join("\n")
    );
}

#[test]
fn no_github_dir_or_banned_codename_and_zero_deps() {
    let root = manifest_dir();
    assert!(
        !root.join(".github").exists(),
        ".github directory must not exist in repository"
    );

    let banned = concat!("at", "las");
    let mut hits = Vec::new();
    for path in scanned_public_text_files() {
        let content =
            fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        for (idx, line) in content.lines().enumerate() {
            if line.to_ascii_lowercase().contains(banned) {
                hits.push(format!(
                    "{}:{}: {}",
                    rel_display(&path),
                    idx + 1,
                    line.trim()
                ));
            }
        }
    }
    assert!(
        hits.is_empty(),
        "found forbidden codename hits:\n{}",
        hits.join("\n")
    );

    let cargo_toml = fs::read_to_string(root.join("Cargo.toml")).expect("read Cargo.toml");
    let mut current_section: Option<&str> = None;
    let mut seen_deps = false;
    let mut seen_dev_deps = false;

    for raw_line in cargo_toml.lines() {
        let line = raw_line.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let section = line[1..line.len() - 1].trim();
            if section == "dependencies" {
                seen_deps = true;
            } else if section == "dev-dependencies" {
                seen_dev_deps = true;
            } else if section.starts_with("dependencies.")
                || section.starts_with("dev-dependencies.")
                || section.starts_with("build-dependencies.")
                || section.ends_with(".dependencies")
                || section.ends_with(".dev-dependencies")
                || section.ends_with(".build-dependencies")
            {
                panic!("unexpected dependency table in Cargo.toml: [{section}]");
            }
            current_section = Some(section);
        } else if matches!(
            current_section,
            Some("dependencies" | "dev-dependencies" | "build-dependencies")
        ) {
            panic!("Cargo.toml dependency section must be empty, found: {line}");
        }
    }

    assert!(seen_deps, "Cargo.toml must declare empty [dependencies]");
    assert!(
        seen_dev_deps,
        "Cargo.toml must declare empty [dev-dependencies]"
    );
}

#[test]
fn license_compatibility_and_large_escaped_key_sanity() {
    let license_path = manifest_dir().join("LICENSE");
    if let Ok(meta) = fs::symlink_metadata(&license_path) {
        assert!(meta.file_type().is_file(), "LICENSE must be a regular file");
        let text = fs::read_to_string(&license_path).expect("LICENSE must be valid UTF-8");
        assert!(!text.trim().is_empty(), "LICENSE must be non-empty");
        assert!(
            text.contains("MIT License"),
            "LICENSE must contain 'MIT License'"
        );
    }

    let plan = "version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n";
    let inv =
        "{\"schema_version\":1,\"tensors\":[{\"name\":\"a\",\"dtype\":\"u8\",\"shape\":[1]}]}\n";
    let large_escaped_key = format!("{}\\n", "k".repeat(8192));
    let compiled = format!("{{\"{large_escaped_key}\":0}}\n");
    assert!(compiled.len() > 8192);

    let err = verify_compiled_plan_json(plan, inv, InventoryFormat::Json, &compiled).unwrap_err();
    assert_eq!(err.code, ErrorCode::CompiledJsonSyntax);
    assert_eq!(err.stage, ErrorStage::ParseCompiled);
    assert_eq!(
        err.context,
        vec![
            ("reason", ContextValue::Str("missing_key".to_string())),
            ("key", ContextValue::Str("schema_version".to_string())),
        ]
    );
}
