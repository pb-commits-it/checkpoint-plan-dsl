#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

pub const PINNED_FIXTURES_SHA256: &str =
    "f035ce28ee34fc761c82a6d6b05e80578cd76424bd225aea41be15d2ad3394f9";

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub struct TempWorkDir {
    path: PathBuf,
}

impl TempWorkDir {
    pub fn new(prefix: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("cpd_test_{prefix}_{pid}_{seq}"));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create temp work dir");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write_file(&self, name: &str, content: &[u8]) -> PathBuf {
        let p = self.path.join(name);
        fs::write(&p, content).expect("write temp file");
        p
    }
}

impl Drop for TempWorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_checkpoint-plan-dsl")
}

pub fn run_cli(args: &[&str]) -> Output {
    Command::new(bin_path())
        .env_clear()
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn checkpoint-plan-dsl")
}

pub fn run_cli_os(args: &[&OsStr]) -> Output {
    Command::new(bin_path())
        .env_clear()
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn checkpoint-plan-dsl")
}

pub fn run_cli_with_stdin(args: &[&str], stdin_bytes: &[u8]) -> Output {
    let mut child = Command::new(bin_path())
        .env_clear()
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn checkpoint-plan-dsl");
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(stdin_bytes);
    }
    child.wait_with_output().expect("wait checkpoint-plan-dsl")
}

pub fn run_cli_with_env(args: &[&str], envs: &[(&str, &str)]) -> Output {
    let mut cmd = Command::new(bin_path());
    cmd.env_clear();
    for (k, v) in envs {
        cmd.env(k, v);
    }
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .expect("spawn checkpoint-plan-dsl")
}

/// Pure-std SHA-256 returning lowercase 64-char hex digest.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let b = &chunk[i * 4..i * 4 + 4];
            *word = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let vals = [a, b, c, d, e, f, g, hh];
        for (slot, delta) in h.iter_mut().zip(vals) {
            *slot = slot.wrapping_add(delta);
        }
    }

    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

/// Zero-dependency test-only order-preserving JSON AST (never used in product `src/`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TestJson {
    Null,
    Bool(bool),
    U64(u64),
    Str(String),
    Array(Vec<TestJson>),
    Object(Vec<(String, TestJson)>),
}

impl TestJson {
    pub fn as_object(&self) -> Option<&[(String, TestJson)]> {
        match self {
            TestJson::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn as_object_mut(&mut self) -> Option<&mut Vec<(String, TestJson)>> {
        match self {
            TestJson::Object(entries) => Some(entries),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[TestJson]> {
        match self {
            TestJson::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self) -> Option<&mut Vec<TestJson>> {
        match self {
            TestJson::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            TestJson::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            TestJson::U64(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            TestJson::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&TestJson> {
        self.as_object()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn get_mut(&mut self, key: &str) -> Option<&mut TestJson> {
        self.as_object_mut()?
            .iter_mut()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn keys(&self) -> Vec<&str> {
        self.as_object()
            .map(|entries| entries.iter().map(|(k, _)| k.as_str()).collect())
            .unwrap_or_default()
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            TestJson::Null => out.push_str("null"),
            TestJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            TestJson::U64(n) => {
                use std::fmt::Write as _;
                let _ = write!(out, "{n}");
            }
            TestJson::Str(s) => write_escaped_json_str(out, s),
            TestJson::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_json(out);
                }
                out.push(']');
            }
            TestJson::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    write_escaped_json_str(out, k);
                    out.push_str(": ");
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_escaped_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

struct TestJsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> TestJsonParser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn parse_value(&mut self) -> Result<TestJson, String> {
        self.skip_ws();
        if self.pos >= self.bytes.len() {
            return Err("unexpected EOF".to_string());
        }
        match self.bytes[self.pos] {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(TestJson::Str),
            b't' => {
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(TestJson::Bool(true))
                } else {
                    Err("invalid token".to_string())
                }
            }
            b'f' => {
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(TestJson::Bool(false))
                } else {
                    Err("invalid token".to_string())
                }
            }
            b'n' => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(TestJson::Null)
                } else {
                    Err("invalid token".to_string())
                }
            }
            b'0'..=b'9' => self.parse_u64().map(TestJson::U64),
            c => Err(format!("unexpected byte 0x{c:02x} at {}", self.pos)),
        }
    }

    fn parse_object(&mut self) -> Result<TestJson, String> {
        self.pos += 1; // '{'
        self.skip_ws();
        let mut entries = Vec::new();
        let mut seen = BTreeSet::new();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b'}' {
            self.pos += 1;
            return Ok(TestJson::Object(entries));
        }
        loop {
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b'"' {
                return Err(format!("expected string key at {}", self.pos));
            }
            let key = self.parse_string()?;
            if !seen.insert(key.clone()) {
                return Err(format!("duplicate key {key}"));
            }
            self.skip_ws();
            if self.pos >= self.bytes.len() || self.bytes[self.pos] != b':' {
                return Err(format!("expected ':' at {}", self.pos));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return Err("unterminated object".to_string());
            }
            match self.bytes[self.pos] {
                b',' => self.pos += 1,
                b'}' => {
                    self.pos += 1;
                    return Ok(TestJson::Object(entries));
                }
                c => return Err(format!("expected ',' or '}}' got 0x{c:02x}")),
            }
        }
    }

    fn parse_array(&mut self) -> Result<TestJson, String> {
        self.pos += 1; // '['
        self.skip_ws();
        let mut items = Vec::new();
        if self.pos < self.bytes.len() && self.bytes[self.pos] == b']' {
            self.pos += 1;
            return Ok(TestJson::Array(items));
        }
        loop {
            let val = self.parse_value()?;
            items.push(val);
            self.skip_ws();
            if self.pos >= self.bytes.len() {
                return Err("unterminated array".to_string());
            }
            match self.bytes[self.pos] {
                b',' => self.pos += 1,
                b']' => {
                    self.pos += 1;
                    return Ok(TestJson::Array(items));
                }
                c => return Err(format!("expected ',' or ']' got 0x{c:02x}")),
            }
        }
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    if self.pos >= self.bytes.len() {
                        return Err("unterminated escape".to_string());
                    }
                    let esc = self.bytes[self.pos];
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if !self.bytes[self.pos..].starts_with(b"\\u") {
                                    return Err("lone high surrogate".to_string());
                                }
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err("invalid low surrogate".to_string());
                                }
                                let cp = 0x10000
                                    + (((code as u32) - 0xD800) << 10)
                                    + ((lo as u32) - 0xDC00);
                                out.push(char::from_u32(cp).ok_or("bad unicode")?);
                            } else {
                                out.push(char::from_u32(code as u32).ok_or("bad unicode")?);
                            }
                        }
                        _ => return Err(format!("invalid escape 0x{esc:02x}")),
                    }
                }
                0x00..=0x1F => return Err("unescaped control char".to_string()),
                _ => {
                    let s =
                        std::str::from_utf8(&self.bytes[self.pos..]).map_err(|_| "invalid utf8")?;
                    let ch = s.chars().next().ok_or("eof")?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated unicode escape".to_string());
        }
        let s =
            std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|_| "invalid utf8")?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| "invalid hex escape".to_string())
    }

    fn parse_u64(&mut self) -> Result<u64, String> {
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|_| "utf8")?;
        if s.len() > 1 && s.starts_with('0') {
            return Err("leading zero".to_string());
        }
        s.parse::<u64>().map_err(|_| format!("invalid u64 {s}"))
    }
}

pub fn parse_test_json(src: &str) -> Result<TestJson, String> {
    let mut p = TestJsonParser::new(src);
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing bytes at {}", p.pos));
    }
    Ok(val)
}

pub fn fixtures_raw_bytes() -> Vec<u8> {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures.json");
    fs::read(&p).expect("read tests/fixtures.json")
}

pub fn load_fixtures_json() -> TestJson {
    let bytes = fixtures_raw_bytes();
    assert_eq!(
        sha256_hex(&bytes),
        PINNED_FIXTURES_SHA256,
        "tests/fixtures.json SHA-256 drifted from pinned digest"
    );
    let s = std::str::from_utf8(&bytes).expect("fixtures.json utf8");
    parse_test_json(s).expect("parse tests/fixtures.json")
}

/// Validates that an emitted error JSON conforms to the closed error-context schema.
pub fn assert_closed_error_schema(err_doc: &TestJson) {
    assert_eq!(
        err_doc.keys(),
        vec!["schema_version", "error"],
        "error root keys must be exact"
    );
    assert_eq!(
        err_doc.get("schema_version").and_then(TestJson::as_u64),
        Some(1)
    );
    let err = err_doc.get("error").expect("error object");
    assert_eq!(
        err.keys(),
        vec!["code", "stage", "message", "context"],
        "error keys must be exact"
    );
    let code = err
        .get("code")
        .and_then(TestJson::as_str)
        .expect("error.code");
    let stage = err
        .get("stage")
        .and_then(TestJson::as_str)
        .expect("error.stage");
    let msg = err
        .get("message")
        .and_then(TestJson::as_str)
        .expect("error.message");
    assert!(!msg.is_empty(), "error.message must be non-empty");
    let ctx = err.get("context").expect("error.context");
    let keys = ctx.keys();

    match code {
        "E_CLI_USAGE" => {
            assert_eq!(stage, "cli");
            assert!(keys == vec!["reason"] || keys == vec!["reason", "flag"]);
            let r = ctx.get("reason").and_then(TestJson::as_str).unwrap();
            assert!(
                [
                    "missing_subcommand",
                    "unknown_subcommand",
                    "missing_flag",
                    "unknown_flag",
                    "duplicate_flag",
                    "dual_stdin",
                    "missing_inventory_format",
                    "invalid_inventory_format",
                    "extra_positional",
                    "invalid_integer_flag",
                    "invalid_artifact_format",
                    "invalid_sha256",
                ]
                .contains(&r),
                "unclosed E_CLI_USAGE reason: {r}"
            );
        }
        "E_IO_ERROR" => {
            assert!(stage == "io_limits" || stage == "emit");
            assert_eq!(keys, vec!["path", "reason"]);
            let r = ctx.get("reason").and_then(TestJson::as_str).unwrap();
            assert!(
                [
                    "nul_in_path",
                    "not_regular_file",
                    "same_as_input",
                    "open_failed",
                    "read_failed",
                    "write_failed",
                    "rename_failed",
                ]
                .contains(&r),
                "unclosed E_IO_ERROR reason: {r}"
            );
        }
        "E_LIMIT_EXCEEDED" => {
            assert!(
                [
                    "io_limits",
                    "parse_plan",
                    "parse_inventory",
                    "parse_compiled",
                    "parse_reshard",
                    "reshard",
                    "parse_cast_graph",
                    "cast_graph",
                    "diff",
                    "parse_binary",
                    "emit",
                ]
                .contains(&stage),
                "unexpected E_LIMIT_EXCEEDED stage: {stage}"
            );
            assert_eq!(keys, vec!["resource", "limit"]);
            let r = ctx.get("resource").and_then(TestJson::as_str).unwrap();
            assert!(
                [
                    "plan_bytes",
                    "plan_lines",
                    "inventory_bytes",
                    "compiled_bytes",
                    "json_depth",
                    "json_nodes",
                    "json_object_keys",
                    "shards",
                    "rules",
                    "glob_rules",
                    "tensors",
                    "reshard_slices",
                    "output_bytes",
                    "output_json_nodes",
                    "cast_nodes",
                    "cast_edges",
                    "cast_paths",
                    "cast_path_len",
                    "cast_placements",
                    "binary_bytes",
                ]
                .contains(&r),
                "unclosed E_LIMIT_EXCEEDED resource: {r}"
            );
            assert!(ctx.get("limit").and_then(TestJson::as_u64).is_some());
        }
        "E_PLAN_SYNTAX" => {
            assert!(
                ["parse_plan", "parse_reshard", "parse_cast_graph"].contains(&stage),
                "unexpected E_PLAN_SYNTAX stage: {stage}"
            );
            assert_eq!(keys, vec!["line", "reason"]);
            assert!(ctx.get("line").and_then(TestJson::as_u64).is_some());
            let r = ctx.get("reason").and_then(TestJson::as_str).unwrap();
            assert!(
                [
                    "invalid_byte",
                    "invalid_section_order",
                    "duplicate_key",
                    "unknown_key",
                    "missing_required_key",
                    "invalid_integer",
                    "invalid_identifier",
                    "too_many_wildcards",
                    "unexpected_eof",
                    "unexpected_token",
                ]
                .contains(&r),
                "unclosed E_PLAN_SYNTAX reason: {r}"
            );
        }
        "E_UNSUPPORTED_VERSION" => {
            assert!(
                [
                    "parse_plan",
                    "parse_inventory",
                    "parse_compiled",
                    "parse_reshard",
                    "parse_cast_graph",
                    "parse_binary",
                    "emit",
                ]
                .contains(&stage),
                "unexpected E_UNSUPPORTED_VERSION stage: {stage}"
            );
            assert_eq!(keys, vec!["version"]);
            assert!(ctx.get("version").and_then(TestJson::as_u64).is_some());
        }
        "E_BINARY_SYNTAX" => {
            assert!(
                ["parse_binary", "emit"].contains(&stage),
                "unexpected E_BINARY_SYNTAX stage: {stage}"
            );
            assert_eq!(keys, vec!["reason"]);
            let r = ctx.get("reason").and_then(TestJson::as_str).unwrap();
            assert!(
                [
                    "truncated_header",
                    "invalid_magic",
                    "reserved_flags",
                    "length_mismatch",
                    "truncated_body",
                    "trailing_bytes",
                    "invalid_utf8",
                    "invalid_identifier",
                    "invalid_enum",
                    "invalid_shape_len",
                    "invalid_integer",
                ]
                .contains(&r),
                "unclosed E_BINARY_SYNTAX reason: {r}"
            );
        }
        "E_DIGEST_MISMATCH" => {
            assert_eq!(stage, "digest");
            assert_eq!(keys, vec!["expected", "actual"]);
        }
        "E_INT_OVERFLOW" => {
            assert!(
                [
                    "validate_defs",
                    "cast",
                    "layout",
                    "reshard",
                    "cast_graph",
                    "diff",
                ]
                .contains(&stage),
                "unexpected E_INT_OVERFLOW stage: {stage}"
            );
            assert!(
                keys == vec!["operation"]
                    || keys == vec!["tensor", "operation"]
                    || keys == vec!["shard_id", "operation"]
                    || keys == vec!["shard_id", "tensor", "operation"],
                "unexpected E_INT_OVERFLOW context keys: {keys:?}"
            );
            assert!(ctx.get("operation").and_then(TestJson::as_str).is_some());
        }
        "E_DUPLICATE_SHARD" => {
            assert!(
                ["validate_defs", "reshard", "cast_graph", "diff"].contains(&stage),
                "unexpected E_DUPLICATE_SHARD stage: {stage}"
            );
            assert_eq!(keys, vec!["shard_id"]);
        }
        "E_DUPLICATE_TENSOR" => {
            assert!(
                ["validate_defs", "diff"].contains(&stage),
                "unexpected E_DUPLICATE_TENSOR stage: {stage}"
            );
            assert_eq!(keys, vec!["tensor"]);
        }
        "E_DIFF_TENSOR_SET_MISMATCH" => {
            assert_eq!(stage, "diff");
            assert_eq!(keys, vec!["added", "removed"]);
        }
        "E_INVALID_COST_PARAM" => {
            assert_eq!(stage, "diff");
            assert_eq!(keys, vec!["param"]);
        }
        "E_CAST_GRAPH_CYCLE" => {
            assert_eq!(stage, "cast_graph");
            assert_eq!(keys, vec!["cycle"]);
        }
        "E_ILLEGAL_CAST_EDGE" => {
            assert_eq!(stage, "cast_graph");
            assert_eq!(keys, vec!["src", "dst", "kind"]);
        }
        "E_UNREACHABLE_CAST_PATH" | "E_AMBIGUOUS_CAST_PATH" => {
            assert_eq!(stage, "cast_graph");
            assert_eq!(keys, vec!["from", "to"]);
        }
        "E_UNKNOWN_NODE" | "E_DUPLICATE_NODE" | "E_INVALID_QUANT_CONFIG" => {
            assert_eq!(stage, "cast_graph");
            assert_eq!(keys, vec!["node"]);
        }
        "E_DUPLICATE_EDGE" => {
            assert_eq!(stage, "cast_graph");
            assert_eq!(keys, vec!["src", "dst"]);
        }
        "E_SYNTH_NAME_COLLISION" => {
            assert_eq!(stage, "cast_graph");
            assert_eq!(keys, vec!["tensor", "source_tensor"]);
        }
        "E_INVALID_TOPOLOGY" => {
            assert_eq!(stage, "reshard");
            assert!(
                keys == vec!["pp", "tp", "ep"] || keys == vec!["rule_index", "pp", "topology_pp"],
                "unexpected E_INVALID_TOPOLOGY context keys: {keys:?}"
            );
        }
        "E_INVALID_SPLIT_AXIS" => {
            assert_eq!(stage, "reshard");
            assert_eq!(keys, vec!["rule_index", "tensor", "axis", "rank"]);
        }
        "E_RESHARD_DIVISIBILITY" => {
            assert_eq!(stage, "reshard");
            assert_eq!(keys, vec!["rule_index", "tensor", "axis", "dim", "tp"]);
        }
        "E_INVALID_EXPERT_ID" => {
            assert_eq!(stage, "reshard");
            assert!(
                keys == vec!["rule_index", "experts", "topology_ep"]
                    || keys == vec!["rule_index", "expert_id", "experts"]
                    || keys == vec!["rule_index", "tensor"],
                "unexpected E_INVALID_EXPERT_ID context keys: {keys:?}"
            );
        }
        "E_INVENTORY_SYNTAX" => {
            assert_eq!(stage, "parse_inventory");
            let r = ctx.get("reason").and_then(TestJson::as_str).unwrap();
            assert!(
                [
                    "invalid_utf8",
                    "invalid_json",
                    "duplicate_key",
                    "unknown_key",
                    "missing_key",
                    "invalid_type",
                    "invalid_integer",
                    "invalid_identifier",
                    "invalid_byte",
                    "invalid_header",
                    "invalid_columns",
                ]
                .contains(&r),
                "unclosed E_INVENTORY_SYNTAX reason: {r}"
            );
            if ["duplicate_key", "unknown_key", "missing_key"].contains(&r) {
                assert_eq!(keys, vec!["reason", "key"]);
            } else if ["invalid_byte", "invalid_header", "invalid_columns"].contains(&r) {
                assert_eq!(keys, vec!["reason", "line"]);
            } else {
                assert!(keys == vec!["reason"] || keys == vec!["reason", "line"]);
            }
        }
        "E_COMPILED_JSON_SYNTAX" => {
            assert_eq!(stage, "parse_compiled");
            let r = ctx.get("reason").and_then(TestJson::as_str).unwrap();
            assert!(
                [
                    "invalid_utf8",
                    "invalid_json",
                    "duplicate_key",
                    "unknown_key",
                    "missing_key",
                    "invalid_type",
                    "invalid_integer",
                    "invalid_identifier",
                ]
                .contains(&r),
                "unclosed E_COMPILED_JSON_SYNTAX reason: {r}"
            );
            if ["duplicate_key", "unknown_key", "missing_key"].contains(&r) {
                assert_eq!(keys, vec!["reason", "key"]);
            } else {
                assert_eq!(keys, vec!["reason"]);
            }
        }
        "E_VERIFY_MISMATCH" => {
            assert!(
                stage == "verify" || stage == "audit",
                "unexpected E_VERIFY_MISMATCH stage: {stage}"
            );
            let check = ctx.get("check").and_then(TestJson::as_str).unwrap();
            match check {
                "schema_shard_set" => {
                    assert!(keys == vec!["check"] || keys == vec!["check", "shard_id"]);
                }
                "bijection" => {
                    assert!(
                        keys == vec!["check", "shard_id", "tensor"]
                            || keys == vec!["check", "tensor"]
                            || keys == vec!["check", "shard_id"]
                    );
                }
                "rule_match" => {
                    assert!(
                        keys == vec!["check", "shard_id", "tensor"]
                            || keys == vec!["check", "tensor"]
                            || keys == vec!["check", "rule_index"]
                    );
                }
                "cast_legality" => {
                    assert_eq!(
                        keys,
                        vec!["check", "shard_id", "tensor", "src_dtype", "dst_dtype"]
                    );
                }
                "tensor_sizing" | "intra_shard_order" => {
                    assert_eq!(keys, vec!["check", "shard_id", "tensor"]);
                }
                "align_floor" => {
                    assert_eq!(keys, vec!["check", "shard_id", "tensor", "align_bytes"]);
                }
                "alignment" => {
                    assert!(
                        keys == vec!["check", "shard_id", "tensor", "offset_bytes", "align_bytes"]
                            || keys == vec!["check", "shard_id", "total_bytes", "end_align_bytes"]
                    );
                }
                "minimal_padding" => {
                    assert!(
                        keys == vec![
                            "check",
                            "shard_id",
                            "tensor",
                            "pad_before_bytes",
                            "align_bytes"
                        ] || keys == vec!["check", "shard_id", "tail_pad_bytes", "end_align_bytes"]
                    );
                }
                "contiguous_partition" => {
                    assert!(
                        keys == vec!["check", "shard_id", "tensor"]
                            || keys == vec!["check", "shard_id"]
                    );
                }
                "shard_conservation" => {
                    assert_eq!(keys, vec!["check", "shard_id"]);
                }
                "summary_conservation" => {
                    assert_eq!(keys, vec!["check", "field"]);
                    let f = ctx.get("field").and_then(TestJson::as_str).unwrap();
                    assert!([
                        "shard_count",
                        "tensor_count",
                        "source_tensor_count",
                        "slice_count",
                        "placement_count",
                        "aux_tensor_count",
                        "logical_src_bytes",
                        "primary_dst_bytes",
                        "aux_dst_bytes",
                        "total_src_bytes",
                        "total_dst_bytes",
                        "total_header_bytes",
                        "total_pad_bytes",
                        "total_plan_bytes",
                        "replication_overhead_bytes",
                    ]
                    .contains(&f));
                }
                "reshard_topology" => {
                    assert!(keys == vec!["check"] || keys == vec!["check", "shard_id"]);
                }
                "reshard_conservation" => {
                    assert!(
                        keys == vec!["check", "tensor"]
                            || keys == vec!["check", "shard_id", "tensor"]
                    );
                }
                "reshard_expert_routing" => {
                    assert_eq!(keys, vec!["check", "shard_id", "tensor"]);
                }
                "cast_graph_dag" => {
                    assert!(keys == vec!["check"] || keys == vec!["check", "shard_id", "tensor"]);
                }
                "cast_graph_synthesis" => {
                    assert!(
                        keys == vec!["check", "tensor"]
                            || keys == vec!["check", "shard_id", "tensor"]
                    );
                }
                "cast_graph_overhead_proof" => {
                    assert!(keys == vec!["check", "shard_id"] || keys == vec!["check", "field"]);
                }
                "audit_config" => {
                    assert!(keys == vec!["check"] || keys == vec!["check", "shard_id"]);
                }
                other => panic!("unclosed E_VERIFY_MISMATCH check: {other}"),
            }
        }
        _ => {}
    }
}

pub fn assert_cli_error(
    output: &Output,
    expected_exit: i32,
    expected_code: &str,
    expected_stage: &str,
    expected_context: Option<&TestJson>,
) -> TestJson {
    assert_eq!(
        output.status.code(),
        Some(expected_exit),
        "unexpected exit code; stdout={:?} stderr={:?}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stdout.is_empty(),
        "stdout MUST be empty on non-zero exit, got: {:?}",
        String::from_utf8_lossy(&output.stdout)
    );
    let stderr = std::str::from_utf8(&output.stderr).expect("stderr must be valid UTF-8");
    assert!(
        stderr.ends_with('\n'),
        "stderr JSON must end with LF newline"
    );
    let doc = parse_test_json(stderr).expect("stderr must be valid JSON");
    assert_closed_error_schema(&doc);
    let err = doc.get("error").unwrap();
    assert_eq!(
        err.get("code").and_then(TestJson::as_str),
        Some(expected_code)
    );
    assert_eq!(
        err.get("stage").and_then(TestJson::as_str),
        Some(expected_stage)
    );
    if let Some(exp_ctx) = expected_context {
        assert_eq!(
            err.get("context"),
            Some(exp_ctx),
            "error.context mismatch (including key order)"
        );
    }
    doc
}

// ---------------------------------------------------------------------------
// Independent External u128 Layout Oracle (completely separate from src/)
// ---------------------------------------------------------------------------

fn oracle_dtype_bytes(dt: &str) -> Option<u128> {
    match dt {
        "f64" => Some(8),
        "f32" | "i32" => Some(4),
        "bf16" | "f16" | "i16" => Some(2),
        "i8" | "u8" => Some(1),
        _ => None,
    }
}

fn oracle_is_legal_cast(src: &str, dst: &str) -> bool {
    const LEGAL: &[(&str, &str)] = &[
        ("f64", "f64"),
        ("f64", "f32"),
        ("f64", "bf16"),
        ("f64", "f16"),
        ("f32", "f64"),
        ("f32", "f32"),
        ("f32", "bf16"),
        ("f32", "f16"),
        ("f32", "i8"),
        ("bf16", "f64"),
        ("bf16", "f32"),
        ("bf16", "bf16"),
        ("bf16", "i8"),
        ("f16", "f64"),
        ("f16", "f32"),
        ("f16", "f16"),
        ("f16", "i8"),
        ("i32", "i32"),
        ("i16", "i32"),
        ("i16", "i16"),
        ("i8", "i32"),
        ("i8", "i16"),
        ("i8", "i8"),
        ("u8", "i32"),
        ("u8", "i16"),
        ("u8", "u8"),
    ];
    LEGAL.contains(&(src, dst))
}

fn oracle_glob_dp(pat: &str, txt: &str) -> bool {
    let p = pat.as_bytes();
    let s = txt.as_bytes();
    let mut prev = vec![false; s.len() + 1];
    prev[0] = true;
    for &pb in p {
        let mut curr = vec![false; s.len() + 1];
        if pb == b'*' {
            let mut any = false;
            for j in 0..=s.len() {
                if prev[j] {
                    any = true;
                }
                curr[j] = any;
            }
        } else {
            for j in 0..s.len() {
                if prev[j] && (pb == b'?' || pb == s[j]) {
                    curr[j + 1] = true;
                }
            }
        }
        prev = curr;
    }
    prev[s.len()]
}

#[derive(Debug)]
struct OracleShard {
    align: u64,
    end_align: u64,
    header: u64,
    budget: u64,
    order: String,
}

#[derive(Debug)]
struct OracleRule {
    idx: usize,
    kind: String,
    pat: String,
    shard: String,
    cast: Option<String>,
    align: Option<u64>,
}

fn oracle_parse_plan(plan_src: &str) -> (BTreeMap<String, OracleShard>, Vec<OracleRule>) {
    let mut def_align = 4096u64;
    let mut def_end_align: Option<u64> = None;
    let mut def_header = 0u64;
    let mut def_budget: Option<u64> = None;
    let mut def_order = "name_asc".to_string();
    let mut shards = BTreeMap::new();
    let mut rules = Vec::new();

    for raw_line in plan_src.replace("\r\n", "\n").lines() {
        let line = raw_line.split('#').next().unwrap_or("");
        let toks: Vec<&str> = line.split([' ', '\t']).filter(|t| !t.is_empty()).collect();
        if toks.is_empty() {
            continue;
        }
        match toks[0] {
            "version" => assert_eq!(toks[1], "1"),
            "default" => {
                for kv in &toks[1..] {
                    let (k, v) = kv.split_once('=').unwrap();
                    match k {
                        "align" => def_align = v.parse().unwrap(),
                        "end_align" => def_end_align = Some(v.parse().unwrap()),
                        "header" => def_header = v.parse().unwrap(),
                        "budget" => def_budget = Some(v.parse().unwrap()),
                        "order" => def_order = v.to_string(),
                        _ => panic!("unknown default key {k}"),
                    }
                }
            }
            "shard" => {
                let id = toks[1].to_string();
                let mut align = None;
                let mut end_align = None;
                let mut header = None;
                let mut budget = None;
                let mut order = None;
                for kv in &toks[2..] {
                    let (k, v) = kv.split_once('=').unwrap();
                    match k {
                        "align" => align = Some(v.parse().unwrap()),
                        "end_align" => end_align = Some(v.parse().unwrap()),
                        "header" => header = Some(v.parse().unwrap()),
                        "budget" => budget = Some(v.parse().unwrap()),
                        "order" => order = Some(v.to_string()),
                        _ => panic!("unknown shard key {k}"),
                    }
                }
                let eff_align = align.unwrap_or(def_align);
                let eff_end_align = end_align.or(def_end_align).unwrap_or(eff_align);
                shards.insert(
                    id,
                    OracleShard {
                        align: eff_align,
                        end_align: eff_end_align,
                        header: header.unwrap_or(def_header),
                        budget: budget.or(def_budget).unwrap(),
                        order: order.unwrap_or_else(|| def_order.clone()),
                    },
                );
            }
            "assign" => {
                let (kind, pat) = toks[1].split_once(':').unwrap();
                let mut shard = None;
                let mut cast = None;
                let mut align = None;
                for kv in &toks[2..] {
                    let (k, v) = kv.split_once('=').unwrap();
                    match k {
                        "shard" => shard = Some(v.to_string()),
                        "cast" => cast = Some(v.to_string()),
                        "align" => align = Some(v.parse().unwrap()),
                        _ => panic!("unknown assign key {k}"),
                    }
                }
                let idx = rules.len();
                rules.push(OracleRule {
                    idx,
                    kind: kind.to_string(),
                    pat: pat.to_string(),
                    shard: shard.unwrap(),
                    cast,
                    align,
                });
            }
            other => panic!("unknown directive {other}"),
        }
    }
    (shards, rules)
}

fn oracle_parse_inventory(inv_src: &str, fmt: &str) -> BTreeMap<String, (String, Vec<u64>)> {
    let mut map = BTreeMap::new();
    if fmt == "json" {
        let j = parse_test_json(inv_src).expect("oracle parse json inv");
        for t in j.get("tensors").unwrap().as_array().unwrap() {
            let name = t.get("name").unwrap().as_str().unwrap().to_string();
            let dt = t.get("dtype").unwrap().as_str().unwrap().to_string();
            let shape: Vec<u64> = t
                .get("shape")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            map.insert(name, (dt, shape));
        }
    } else {
        let norm = inv_src.replace("\r\n", "\n");
        for (i, line) in norm.lines().enumerate() {
            if i == 0 {
                assert_eq!(line, "name\tdtype\tshape");
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            let shape = if cols[2] == "scalar" {
                vec![]
            } else {
                cols[2].split('x').map(|d| d.parse().unwrap()).collect()
            };
            map.insert(cols[0].to_string(), (cols[1].to_string(), shape));
        }
    }
    map
}

/// Independent external u128 oracle verifying O1..O12 directly on parsed JSON output.
pub fn external_oracle_verify(
    plan_src: &str,
    inv_src: &str,
    inv_fmt: &str,
    compiled: &TestJson,
) -> Result<(), String> {
    let (shards_cfg, rules) = oracle_parse_plan(plan_src);
    let inv = oracle_parse_inventory(inv_src, inv_fmt);

    // O1
    if compiled.get("schema_version").and_then(TestJson::as_u64) != Some(1) {
        return Err("O1: schema_version != 1".into());
    }
    let shards = compiled
        .get("shards")
        .and_then(TestJson::as_array)
        .ok_or("O1: missing shards")?;
    if shards.len() != shards_cfg.len() {
        return Err("O1: shard count mismatch".into());
    }
    let expected_ids: Vec<&String> = shards_cfg.keys().collect();
    for (i, s) in shards.iter().enumerate() {
        let sid = s.get("shard_id").and_then(TestJson::as_str).ok_or("O1")?;
        if sid != expected_ids[i].as_str() {
            return Err(format!("O1: shard order mismatch at {i}: {sid}"));
        }
        if s.get("shard_index").and_then(TestJson::as_u64) != Some(i as u64) {
            return Err(format!("O1: shard_index mismatch on {sid}"));
        }
        let cfg = &shards_cfg[sid];
        if s.get("order").and_then(TestJson::as_str) != Some(cfg.order.as_str())
            || s.get("align_bytes").and_then(TestJson::as_u64) != Some(cfg.align)
            || s.get("end_align_bytes").and_then(TestJson::as_u64) != Some(cfg.end_align)
            || s.get("header_bytes").and_then(TestJson::as_u64) != Some(cfg.header)
            || s.get("budget_bytes").and_then(TestJson::as_u64) != Some(cfg.budget)
        {
            return Err(format!("O1: shard config mismatch on {sid}"));
        }
    }

    // O2..O11
    let mut placed = BTreeSet::new();
    let mut rule_hits = vec![0usize; rules.len()];
    let mut g_tensors: u128 = 0;
    let mut g_src: u128 = 0;
    let mut g_dst: u128 = 0;
    let mut g_hdr: u128 = 0;
    let mut g_pad: u128 = 0;
    let mut g_plan: u128 = 0;

    for s in shards {
        let sid = s.get("shard_id").unwrap().as_str().unwrap();
        let cfg = &shards_cfg[sid];
        let tensors = s.get("tensors").unwrap().as_array().unwrap();
        if tensors.is_empty()
            || s.get("tensor_count").unwrap().as_u64().unwrap() != tensors.len() as u64
        {
            return Err(format!("O2: shard {sid} tensor_count"));
        }

        let mut pos: u128 = cfg.header as u128;
        let mut s_src: u128 = 0;
        let mut s_dst: u128 = 0;
        let mut s_pad: u128 = 0;

        for (j, t) in tensors.iter().enumerate() {
            let name = t.get("name").unwrap().as_str().unwrap();
            if !placed.insert(name.to_string()) {
                return Err(format!("O2: duplicate tensor {name}"));
            }
            let (inv_dt, inv_shape) = inv.get(name).ok_or_else(|| format!("O2: unknown {name}"))?;

            // O3
            let mut matched = Vec::new();
            for r in &rules {
                let hit = match r.kind.as_str() {
                    "exact" => name == r.pat,
                    "prefix" => name.starts_with(&r.pat),
                    "glob" => oracle_glob_dp(&r.pat, name),
                    _ => false,
                };
                if hit {
                    matched.push(r);
                }
            }
            if matched.len() != 1 {
                return Err(format!("O3: {name} matched {} rules", matched.len()));
            }
            let r = matched[0];
            rule_hits[r.idx] += 1;
            let expected_dst = r.cast.as_deref().unwrap_or(inv_dt.as_str());
            let dst_dt = t.get("dst_dtype").unwrap().as_str().unwrap();
            if t.get("rule_index").unwrap().as_u64().unwrap() != r.idx as u64
                || r.shard != sid
                || dst_dt != expected_dst
            {
                return Err(format!("O3: rule mismatch on {name}"));
            }

            // O4
            let src_dt = t.get("src_dtype").unwrap().as_str().unwrap();
            if src_dt != inv_dt
                || !oracle_is_legal_cast(src_dt, dst_dt)
                || t.get("cast_applied").unwrap().as_bool().unwrap() != (src_dt != dst_dt)
            {
                return Err(format!("O4: cast mismatch on {name}"));
            }

            // O5
            let shape: Vec<u64> = t
                .get("shape")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            if &shape != inv_shape || shape.len() > 8 || shape.contains(&0) {
                return Err(format!("O5: shape mismatch on {name}"));
            }
            let mut elem: u128 = 1;
            for &d in &shape {
                elem = elem.checked_mul(d as u128).ok_or("O5 overflow")?;
                if elem > u64::MAX as u128 {
                    return Err("O5 elem > u64::MAX".into());
                }
            }
            let src_b = elem
                .checked_mul(oracle_dtype_bytes(src_dt).unwrap())
                .ok_or("O5")?;
            let dst_b = elem
                .checked_mul(oracle_dtype_bytes(dst_dt).unwrap())
                .ok_or("O5")?;
            if src_b > u64::MAX as u128
                || dst_b > u64::MAX as u128
                || t.get("elem_count").unwrap().as_u64().unwrap() as u128 != elem
                || t.get("src_bytes").unwrap().as_u64().unwrap() as u128 != src_b
                || t.get("dst_bytes").unwrap().as_u64().unwrap() as u128 != dst_b
            {
                return Err(format!("O5: sizing mismatch on {name}"));
            }

            // O6
            let eff_align = r.align.unwrap_or(cfg.align);
            let t_align = t.get("align_bytes").unwrap().as_u64().unwrap();
            if t_align != eff_align || t_align < cfg.align || !t_align.is_power_of_two() {
                return Err(format!("O6: align floor on {name}"));
            }

            // O7
            if j > 0 {
                let prev = &tensors[j - 1];
                let prev_name = prev.get("name").unwrap().as_str().unwrap();
                let prev_dst = prev.get("dst_bytes").unwrap().as_u64().unwrap();
                let prev_rule = prev.get("rule_index").unwrap().as_u64().unwrap();
                let cur_dst = dst_b as u64;
                let cur_rule = r.idx as u64;
                let ok = match cfg.order.as_str() {
                    "name_asc" => prev_name < name,
                    "size_desc_name_asc" => {
                        prev_dst > cur_dst || (prev_dst == cur_dst && prev_name < name)
                    }
                    "rule_order_name_asc" => {
                        prev_rule < cur_rule || (prev_rule == cur_rule && prev_name < name)
                    }
                    _ => false,
                };
                if !ok {
                    return Err(format!("O7: order violation at {name} in {sid}"));
                }
            }

            // O8, O9, O10
            let pad = t.get("pad_before_bytes").unwrap().as_u64().unwrap();
            let off = t.get("offset_bytes").unwrap().as_u64().unwrap();
            let end = t.get("end_bytes").unwrap().as_u64().unwrap();
            if off % t_align != 0 || off % cfg.align != 0 {
                return Err(format!("O8: alignment on {name}"));
            }
            if pad >= t_align {
                return Err(format!("O9: minimal padding on {name}"));
            }
            if pos + pad as u128 != off as u128 || off as u128 + dst_b != end as u128 || off >= end
            {
                return Err(format!("O10: partition on {name}"));
            }
            pos = end as u128;
            s_src += src_b;
            s_dst += dst_b;
            s_pad += pad as u128;
        }

        let tail_pad = s.get("tail_pad_bytes").unwrap().as_u64().unwrap();
        let total = s.get("total_bytes").unwrap().as_u64().unwrap();
        if total % cfg.end_align != 0 {
            return Err(format!("O8: shard end alignment on {sid}"));
        }
        if tail_pad >= cfg.end_align {
            return Err(format!("O9: shard tail padding on {sid}"));
        }
        if pos + tail_pad as u128 != total as u128 {
            return Err(format!("O10: shard tail partition on {sid}"));
        }
        s_pad += tail_pad as u128;

        // O11
        let headroom = s.get("budget_headroom_bytes").unwrap().as_u64().unwrap();
        if total > cfg.budget
            || headroom != cfg.budget - total
            || s.get("src_bytes").unwrap().as_u64().unwrap() as u128 != s_src
            || s.get("payload_bytes").unwrap().as_u64().unwrap() as u128 != s_dst
            || s.get("total_pad_bytes").unwrap().as_u64().unwrap() as u128 != s_pad
            || cfg.header as u128 + s_dst + s_pad != total as u128
        {
            return Err(format!("O11: conservation/budget on {sid}"));
        }

        g_tensors += tensors.len() as u128;
        g_src += s_src;
        g_dst += s_dst;
        g_hdr += cfg.header as u128;
        g_pad += s_pad;
        g_plan += total as u128;
    }

    if placed.len() != inv.len() {
        return Err("O2: missing inventory tensor".into());
    }
    if rule_hits.contains(&0) {
        return Err("O3: unused rule".into());
    }

    // O12
    let sum = compiled.get("summary").ok_or("O12: missing summary")?;
    if sum.get("shard_count").unwrap().as_u64().unwrap() != shards.len() as u64
        || sum.get("tensor_count").unwrap().as_u64().unwrap() as u128 != g_tensors
        || sum.get("total_src_bytes").unwrap().as_u64().unwrap() as u128 != g_src
        || sum.get("total_dst_bytes").unwrap().as_u64().unwrap() as u128 != g_dst
        || sum.get("total_header_bytes").unwrap().as_u64().unwrap() as u128 != g_hdr
        || sum.get("total_pad_bytes").unwrap().as_u64().unwrap() as u128 != g_pad
        || sum.get("total_plan_bytes").unwrap().as_u64().unwrap() as u128 != g_plan
        || g_hdr + g_dst + g_pad != g_plan
    {
        return Err("O12: summary conservation".into());
    }

    Ok(())
}
