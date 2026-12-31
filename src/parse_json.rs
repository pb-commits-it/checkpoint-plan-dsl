use std::borrow::Cow;
use std::collections::BTreeSet;

use crate::emit::truncate_error_echo;
use crate::limits::{
    MAX_CAST_PATHS, MAX_CAST_PATH_LEN, MAX_CAST_PLACEMENTS, MAX_JSON_DEPTH, MAX_JSON_NODES,
    MAX_JSON_OBJECT_KEYS, MAX_RESHARD_SLICES, MAX_RETAINED_SHAPE_DIMS, MAX_SLICE_NAME_LEN,
    MAX_SYNTH_TENSOR_NAME_LEN, MAX_TENSORS,
};
use crate::model::{
    CastGraphPlacement, CastGraphShardLayout, CastGraphSummary, CastPathEntry, CastRepr,
    CastTensorRole, CompileError, CompiledCastGraphPlan, CompiledJsonSyntaxReason, CompiledPlan,
    CompiledReshardPlan, ContextValue, DType, ErrorCode, ErrorStage, InventorySyntaxReason,
    LimitResource, OrderMode, PlanSummary, RawTensorInput, ReshardShardLayout, ReshardStrategy,
    ReshardSummary, ReshardedTensorPlacement, ShardLayout, TensorPlacement, TopologySpec,
};
use crate::parse_plan::{is_valid_ident, is_valid_shard_id, is_valid_tensor_name};

#[cfg(feature = "mutants")]
use crate::model::is_mutant;

pub(crate) fn is_valid_slice_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_SLICE_NAME_LEN
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

pub(crate) fn is_valid_synth_tensor_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_SYNTH_TENSOR_NAME_LEN
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DocKind {
    Inventory,
    Compiled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JsonReason {
    InvalidUtf8,
    InvalidJson,
    DuplicateKey,
    UnknownKey,
    MissingKey,
    InvalidType,
    InvalidInteger,
    InvalidIdentifier,
}

impl DocKind {
    pub(crate) fn stage(self) -> ErrorStage {
        match self {
            DocKind::Inventory => ErrorStage::ParseInventory,
            DocKind::Compiled => ErrorStage::ParseCompiled,
        }
    }

    fn syntax_code(self) -> ErrorCode {
        match self {
            DocKind::Inventory => ErrorCode::InventorySyntax,
            DocKind::Compiled => ErrorCode::CompiledJsonSyntax,
        }
    }

    fn reason_str(self, reason: JsonReason) -> &'static str {
        match self {
            DocKind::Inventory => match reason {
                JsonReason::InvalidUtf8 => InventorySyntaxReason::InvalidUtf8.as_str(),
                JsonReason::InvalidJson => InventorySyntaxReason::InvalidJson.as_str(),
                JsonReason::DuplicateKey => InventorySyntaxReason::DuplicateKey.as_str(),
                JsonReason::UnknownKey => InventorySyntaxReason::UnknownKey.as_str(),
                JsonReason::MissingKey => InventorySyntaxReason::MissingKey.as_str(),
                JsonReason::InvalidType => InventorySyntaxReason::InvalidType.as_str(),
                JsonReason::InvalidInteger => InventorySyntaxReason::InvalidInteger.as_str(),
                JsonReason::InvalidIdentifier => InventorySyntaxReason::InvalidIdentifier.as_str(),
            },
            DocKind::Compiled => match reason {
                JsonReason::InvalidUtf8 => CompiledJsonSyntaxReason::InvalidUtf8.as_str(),
                JsonReason::InvalidJson => CompiledJsonSyntaxReason::InvalidJson.as_str(),
                JsonReason::DuplicateKey => CompiledJsonSyntaxReason::DuplicateKey.as_str(),
                JsonReason::UnknownKey => CompiledJsonSyntaxReason::UnknownKey.as_str(),
                JsonReason::MissingKey => CompiledJsonSyntaxReason::MissingKey.as_str(),
                JsonReason::InvalidType => CompiledJsonSyntaxReason::InvalidType.as_str(),
                JsonReason::InvalidInteger => CompiledJsonSyntaxReason::InvalidInteger.as_str(),
                JsonReason::InvalidIdentifier => {
                    CompiledJsonSyntaxReason::InvalidIdentifier.as_str()
                }
            },
        }
    }

    pub(crate) fn syntax_err(self, reason: JsonReason, msg: impl Into<String>) -> CompileError {
        CompileError::new(
            self.syntax_code(),
            self.stage(),
            msg,
            vec![(
                "reason",
                ContextValue::Str(self.reason_str(reason).to_string()),
            )],
        )
    }

    pub(crate) fn key_err(
        self,
        reason: JsonReason,
        key: &str,
        msg: impl Into<String>,
    ) -> CompileError {
        CompileError::new(
            self.syntax_code(),
            self.stage(),
            msg,
            vec![
                (
                    "reason",
                    ContextValue::Str(self.reason_str(reason).to_string()),
                ),
                (
                    "key",
                    ContextValue::Str(truncate_error_echo(key).into_owned()),
                ),
            ],
        )
    }

    pub(crate) fn limit_err(self, resource: LimitResource, limit: u64) -> CompileError {
        CompileError::new(
            ErrorCode::LimitExceeded,
            self.stage(),
            format!(
                "JSON document exceeded {} limit of {}",
                resource.as_str(),
                limit
            ),
            vec![
                ("resource", ContextValue::Str(resource.as_str().to_string())),
                ("limit", ContextValue::U64(limit)),
            ],
        )
    }
}

pub(crate) struct JsonCursor<'a> {
    src: &'a str,
    bytes: &'a [u8],
    pub(crate) pos: usize,
    pub(crate) kind: DocKind,
    depth: usize,
    retained_nodes: u64,
    allow_dup_keys: bool,
    enforce_key_cap: bool,
}

impl<'a> JsonCursor<'a> {
    pub(crate) fn new(
        src: &'a str,
        kind: DocKind,
        allow_dup_keys: bool,
        enforce_key_cap: bool,
    ) -> Self {
        Self {
            src,
            bytes: src.as_bytes(),
            pos: 0,
            kind,
            depth: 0,
            retained_nodes: 0,
            allow_dup_keys,
            enforce_key_cap,
        }
    }

    #[inline]
    pub(crate) fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    #[inline]
    pub(crate) fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    #[inline]
    fn bump_node(&mut self) -> Result<(), CompileError> {
        self.retained_nodes += 1;
        if self.retained_nodes > MAX_JSON_NODES {
            return Err(self
                .kind
                .limit_err(LimitResource::JsonNodes, MAX_JSON_NODES));
        }
        Ok(())
    }

    fn enter_container(&mut self) -> Result<(), CompileError> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err(self
                .kind
                .limit_err(LimitResource::JsonDepth, MAX_JSON_DEPTH as u64));
        }
        Ok(())
    }

    fn parse_hex4(&mut self) -> Result<u16, CompileError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidJson, "truncated \\u escape"));
        }
        let hex = &self.bytes[self.pos..self.pos + 4];
        if !hex.iter().all(u8::is_ascii_hexdigit) {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidJson, "invalid hex digit in \\u escape"));
        }
        let s = &self.src[self.pos..self.pos + 4];
        self.pos += 4;
        u16::from_str_radix(s, 16)
            .map_err(|_| self.kind.syntax_err(JsonReason::InvalidJson, "bad hex4"))
    }

    /// Parses a strict RFC 8259 JSON string, borrowing `&'a str` when no escapes occur.
    fn parse_string_cow(&mut self) -> Result<Cow<'a, str>, CompileError> {
        if self.peek() != Some(b'"') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidJson, "expected '\"'"));
        }
        self.pos += 1;
        let start = self.pos;

        // Fast zero-copy scan until '"' or '\'
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    let borrowed = &self.src[start..self.pos];
                    self.pos += 1;
                    return Ok(Cow::Borrowed(borrowed));
                }
                b'\\' => break,
                0x00..=0x1F => {
                    return Err(self.kind.syntax_err(
                        JsonReason::InvalidJson,
                        "unescaped control character in JSON string",
                    ));
                }
                _ => {
                    self.pos += 1;
                }
            }
        }

        if self.pos >= self.bytes.len() {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidJson, "unterminated JSON string"));
        }

        // Slow path: string contains at least one escape
        let mut out = String::from(&self.src[start..self.pos]);
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            match b {
                b'"' => {
                    self.pos += 1;
                    return Ok(Cow::Owned(out));
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| {
                        self.kind
                            .syntax_err(JsonReason::InvalidJson, "unterminated escape sequence")
                    })?;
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
                                    return Err(self.kind.syntax_err(
                                        JsonReason::InvalidJson,
                                        "lone UTF-16 high surrogate",
                                    ));
                                }
                                self.pos += 2;
                                let lo = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(self.kind.syntax_err(
                                        JsonReason::InvalidJson,
                                        "invalid UTF-16 low surrogate",
                                    ));
                                }
                                let cp = 0x10000
                                    + (((code as u32) - 0xD800) << 10)
                                    + ((lo as u32) - 0xDC00);
                                let ch = char::from_u32(cp).ok_or_else(|| {
                                    self.kind.syntax_err(
                                        JsonReason::InvalidJson,
                                        "invalid unicode scalar",
                                    )
                                })?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(self.kind.syntax_err(
                                    JsonReason::InvalidJson,
                                    "lone UTF-16 low surrogate",
                                ));
                            } else {
                                let ch = char::from_u32(code as u32).ok_or_else(|| {
                                    self.kind.syntax_err(
                                        JsonReason::InvalidJson,
                                        "invalid unicode scalar",
                                    )
                                })?;
                                out.push(ch);
                            }
                        }
                        _ => {
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidJson,
                                format!("invalid escape '\\x{esc:02x}'"),
                            ));
                        }
                    }
                }
                0x00..=0x1F => {
                    return Err(self.kind.syntax_err(
                        JsonReason::InvalidJson,
                        "unescaped control character in JSON string",
                    ));
                }
                _ => {
                    let ch = self.src[self.pos..].chars().next().ok_or_else(|| {
                        self.kind
                            .syntax_err(JsonReason::InvalidJson, "unexpected EOF in string")
                    })?;
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
        Err(self
            .kind
            .syntax_err(JsonReason::InvalidJson, "unterminated JSON string"))
    }

    /// Scans a strict RFC 8259 number token and returns `(slice, is_plain_unsigned_int)`.
    fn scan_number(&mut self) -> Result<(&'a str, bool), CompileError> {
        let start = self.pos;
        let mut is_plain_uint = true;

        if self.peek() == Some(b'-') {
            is_plain_uint = false;
            self.pos += 1;
        }

        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    return Err(self
                        .kind
                        .syntax_err(JsonReason::InvalidJson, "leading zero in JSON number"));
                }
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(self
                    .kind
                    .syntax_err(JsonReason::InvalidJson, "invalid JSON number"));
            }
        }

        if self.peek() == Some(b'.') {
            is_plain_uint = false;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self
                    .kind
                    .syntax_err(JsonReason::InvalidJson, "missing digits after '.'"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_plain_uint = false;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self
                    .kind
                    .syntax_err(JsonReason::InvalidJson, "missing digits in exponent"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }

        Ok((&self.src[start..self.pos], is_plain_uint))
    }

    // ---------------- Pass 1: Strict RFC 8259 syntax + depth + dup-key + key cap + node cap ----------------

    fn pass1_value(&mut self) -> Result<(), CompileError> {
        self.skip_ws();
        let b = self.peek().ok_or_else(|| {
            self.kind.syntax_err(
                JsonReason::InvalidJson,
                "unexpected EOF expecting JSON value",
            )
        })?;
        match b {
            b'{' => self.pass1_object(),
            b'[' => self.pass1_array(false),
            b'"' => {
                self.bump_node()?;
                let _ = self.parse_string_cow()?;
                Ok(())
            }
            b'-' | b'0'..=b'9' => {
                self.bump_node()?;
                let _ = self.scan_number()?;
                Ok(())
            }
            b't' => {
                self.bump_node()?;
                if self.bytes[self.pos..].starts_with(b"true") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(self
                        .kind
                        .syntax_err(JsonReason::InvalidJson, "invalid literal"))
                }
            }
            b'f' => {
                self.bump_node()?;
                if self.bytes[self.pos..].starts_with(b"false") {
                    self.pos += 5;
                    Ok(())
                } else {
                    Err(self
                        .kind
                        .syntax_err(JsonReason::InvalidJson, "invalid literal"))
                }
            }
            b'n' => {
                self.bump_node()?;
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err(self
                        .kind
                        .syntax_err(JsonReason::InvalidJson, "invalid literal"))
                }
            }
            _ => Err(self.kind.syntax_err(
                JsonReason::InvalidJson,
                format!("unexpected byte 0x{b:02x} in JSON value"),
            )),
        }
    }

    fn pass1_object(&mut self) -> Result<(), CompileError> {
        self.enter_container()?;
        self.bump_node()?;
        self.pos += 1; // '{'
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(());
        }

        let mut seen_keys: BTreeSet<Cow<'a, str>> = BTreeSet::new();
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self
                    .kind
                    .syntax_err(JsonReason::InvalidJson, "expected string object key"));
            }
            let key = self.parse_string_cow()?;
            self.bump_node()?;

            if !self.allow_dup_keys && seen_keys.contains(key.as_ref()) {
                let shown = truncate_error_echo(key.as_ref());
                return Err(self.kind.key_err(
                    JsonReason::DuplicateKey,
                    &shown,
                    format!("duplicate JSON object key '{shown}'"),
                ));
            }
            if self.enforce_key_cap
                && !seen_keys.contains(key.as_ref())
                && seen_keys.len() >= MAX_JSON_OBJECT_KEYS
            {
                return Err(self
                    .kind
                    .limit_err(LimitResource::JsonObjectKeys, MAX_JSON_OBJECT_KEYS as u64));
            }
            let is_shape_key = matches!(key.as_ref(), "shape" | "src_shape" | "slice_shape");
            seen_keys.insert(key);

            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(self
                    .kind
                    .syntax_err(JsonReason::InvalidJson, "expected ':' after object key"));
            }
            self.pos += 1;
            self.skip_ws();

            if is_shape_key && self.peek() == Some(b'[') {
                self.pass1_array(true)?;
            } else {
                self.pass1_value()?;
            }

            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b'}') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                _ => {
                    return Err(self.kind.syntax_err(
                        JsonReason::InvalidJson,
                        "expected ',' or '}' in JSON object",
                    ));
                }
            }
        }
    }

    fn pass1_array(&mut self, stream_shape_tail: bool) -> Result<(), CompileError> {
        self.enter_container()?;
        self.bump_node()?;
        self.pos += 1; // '['
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            self.depth -= 1;
            return Ok(());
        }

        let mut idx: usize = 0;
        loop {
            self.skip_ws();
            if stream_shape_tail && idx >= MAX_RETAINED_SHAPE_DIMS {
                if matches!(self.peek(), Some(b'0'..=b'9')) {
                    let saved = self.pos;
                    let (_, is_plain_uint) = self.scan_number()?;
                    if !is_plain_uint {
                        // Non-integer number at tail: count it normally so node cap holds
                        self.pos = saved;
                        self.pass1_value()?;
                    }
                } else {
                    self.pass1_value()?;
                }
            } else {
                self.pass1_value()?;
            }
            idx += 1;

            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                }
                Some(b']') => {
                    self.pos += 1;
                    self.depth -= 1;
                    return Ok(());
                }
                _ => {
                    return Err(self
                        .kind
                        .syntax_err(JsonReason::InvalidJson, "expected ',' or ']' in JSON array"));
                }
            }
        }
    }

    pub(crate) fn run_pass1(&mut self) -> Result<(), CompileError> {
        self.pass1_value()?;
        self.skip_ws();
        if self.pos != self.bytes.len() {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidJson,
                "trailing non-whitespace after root",
            ));
        }
        Ok(())
    }

    // ---------------- Pass 2 helpers (zero-alloc skipping & direct-to-struct decode) ----------------

    pub(crate) fn reset_for_pass2(&mut self) {
        self.pos = 0;
        self.depth = 0;
    }

    fn skip_valid_value(&mut self) -> Result<(), CompileError> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_ws();
                    let _ = self.parse_string_cow()?;
                    self.skip_ws();
                    self.pos += 1; // ':'
                    self.skip_valid_value()?;
                    self.skip_ws();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    } else {
                        self.pos += 1; // '}'
                        return Ok(());
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_valid_value()?;
                    self.skip_ws();
                    if self.peek() == Some(b',') {
                        self.pos += 1;
                    } else {
                        self.pos += 1; // ']'
                        return Ok(());
                    }
                }
            }
            Some(b'"') => {
                let _ = self.parse_string_cow()?;
                Ok(())
            }
            Some(b'-' | b'0'..=b'9') => {
                let _ = self.scan_number()?;
                Ok(())
            }
            Some(b't' | b'n') => {
                self.pos += 4;
                Ok(())
            }
            Some(b'f') => {
                self.pos += 5;
                Ok(())
            }
            _ => Err(self
                .kind
                .syntax_err(JsonReason::InvalidJson, "unexpected token in Pass 2 skip")),
        }
    }

    pub(crate) fn decode_u64(&mut self) -> Result<u64, CompileError> {
        self.skip_ws();
        match self.peek() {
            Some(b'-' | b'0'..=b'9') => {
                let (slice, is_plain_uint) = self.scan_number()?;
                if !is_plain_uint {
                    let shown = truncate_error_echo(slice);
                    return Err(self.kind.syntax_err(
                        JsonReason::InvalidInteger,
                        format!("expected unsigned integer, got '{shown}'"),
                    ));
                }
                slice.parse::<u64>().map_err(|_| {
                    let shown = truncate_error_echo(slice);
                    self.kind.syntax_err(
                        JsonReason::InvalidInteger,
                        format!("integer literal '{shown}' exceeds u64::MAX"),
                    )
                })
            }
            _ => Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "expected unsigned integer")),
        }
    }

    pub(crate) fn decode_opt_u64(&mut self) -> Result<Option<u64>, CompileError> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(None)
        } else {
            self.decode_u64().map(Some)
        }
    }

    pub(crate) fn decode_usize(&mut self) -> Result<usize, CompileError> {
        let v = self.decode_u64()?;
        usize::try_from(v).map_err(|_| {
            self.kind.syntax_err(
                JsonReason::InvalidInteger,
                format!("integer {v} exceeds platform index range"),
            )
        })
    }

    pub(crate) fn decode_bool(&mut self) -> Result<bool, CompileError> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            Ok(true)
        } else if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            Ok(false)
        } else {
            Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "expected boolean"))
        }
    }

    pub(crate) fn decode_string_cow(&mut self) -> Result<Cow<'a, str>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'"') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "expected string"));
        }
        self.parse_string_cow()
    }

    /// Decodes a JSON `"shape"` array, validating all elements as `u64` while retaining at most `9` dims.
    pub(crate) fn decode_shape_array(&mut self) -> Result<Vec<u64>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "expected array for 'shape'"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut shape = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(shape);
        }
        loop {
            let dim = self.decode_u64()?;
            if shape.len() < MAX_RETAINED_SHAPE_DIMS {
                shape.push(dim);
            }
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(shape);
            }
        }
    }

    /// Verifies root is an object and checks `schema_version == 1` FIRST regardless of key order.
    pub(crate) fn check_root_schema_version_first(&mut self) -> Result<(), CompileError> {
        self.reset_for_pass2();
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "JSON root must be an object"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut found_version: Option<u64> = None;
        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                if key.as_ref() == "schema_version" {
                    found_version = Some(self.decode_u64()?);
                } else {
                    self.skip_valid_value()?;
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }
        let ver = found_version.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "schema_version",
                "missing required key 'schema_version'",
            )
        })?;
        if ver != 1 {
            return Err(CompileError::new(
                ErrorCode::UnsupportedVersion,
                self.kind.stage(),
                format!("unsupported JSON schema_version {ver}"),
                vec![("version", ContextValue::U64(ver))],
            ));
        }
        Ok(())
    }

    fn decode_inventory_pass2(&mut self) -> Result<Vec<RawTensorInput>, CompileError> {
        self.check_root_schema_version_first()?;
        self.reset_for_pass2();
        self.skip_ws();
        self.pos += 1; // '{'
        self.skip_ws();

        let mut tensors: Option<Vec<RawTensorInput>> = None;
        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "schema_version" => {
                        let _ = self.decode_u64()?;
                    }
                    "tensors" => {
                        tensors = Some(self.decode_inventory_tensors_array()?);
                    }
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown inventory root key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        tensors.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "tensors",
                "missing required key 'tensors'",
            )
        })
    }

    fn decode_inventory_tensors_array(&mut self) -> Result<Vec<RawTensorInput>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'tensors' must be an array"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let item = self.decode_inventory_tensor_obj()?;
            if out.len() >= MAX_TENSORS {
                return Err(self
                    .kind
                    .limit_err(LimitResource::Tensors, MAX_TENSORS as u64));
            }
            out.push(item);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_inventory_tensor_obj(&mut self) -> Result<RawTensorInput, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "tensor entry must be an object"));
        }
        self.pos += 1;
        self.skip_ws();

        let mut name: Option<String> = None;
        let mut dtype: Option<String> = None;
        let mut shape: Option<Vec<u64>> = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "name" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_tensor_name(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid tensor name '{shown}'"),
                            ));
                        }
                        name = Some(s.into_owned());
                    }
                    "dtype" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_ident(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid dtype identifier '{shown}'"),
                            ));
                        }
                        dtype = Some(s.into_owned());
                    }
                    "shape" => {
                        shape = Some(self.decode_shape_array()?);
                    }
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown tensor object key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let name = name.ok_or_else(|| {
            self.kind
                .key_err(JsonReason::MissingKey, "name", "missing tensor key 'name'")
        })?;
        let dtype = dtype.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "dtype",
                "missing tensor key 'dtype'",
            )
        })?;
        let shape = shape.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "shape",
                "missing tensor key 'shape'",
            )
        })?;
        Ok(RawTensorInput { name, dtype, shape })
    }

    fn decode_compiled_pass2(&mut self) -> Result<CompiledPlan, CompileError> {
        self.check_root_schema_version_first()?;
        self.reset_for_pass2();
        self.skip_ws();
        self.pos += 1; // '{'
        self.skip_ws();

        let mut summary: Option<PlanSummary> = None;
        let mut shards: Option<Vec<ShardLayout>> = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "schema_version" => {
                        let _ = self.decode_u64()?;
                    }
                    "summary" => {
                        summary = Some(self.decode_summary_obj()?);
                    }
                    "shards" => {
                        shards = Some(self.decode_shards_array()?);
                    }
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown compiled root key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let summary = summary.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "summary",
                "missing required key 'summary'",
            )
        })?;
        let shards = shards.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "shards",
                "missing required key 'shards'",
            )
        })?;

        Ok(CompiledPlan {
            schema_version: 1,
            summary,
            shards,
        })
    }

    fn decode_summary_obj(&mut self) -> Result<PlanSummary, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'summary' must be an object"));
        }
        self.pos += 1;
        self.skip_ws();

        let mut shard_count = None;
        let mut tensor_count = None;
        let mut total_src_bytes = None;
        let mut total_dst_bytes = None;
        let mut total_header_bytes = None;
        let mut total_pad_bytes = None;
        let mut total_plan_bytes = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "shard_count" => shard_count = Some(self.decode_u64()?),
                    "tensor_count" => tensor_count = Some(self.decode_u64()?),
                    "total_src_bytes" => total_src_bytes = Some(self.decode_u64()?),
                    "total_dst_bytes" => total_dst_bytes = Some(self.decode_u64()?),
                    "total_header_bytes" => total_header_bytes = Some(self.decode_u64()?),
                    "total_pad_bytes" => total_pad_bytes = Some(self.decode_u64()?),
                    "total_plan_bytes" => total_plan_bytes = Some(self.decode_u64()?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown summary key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing summary key '{k}'"),
                )
            })
        };

        Ok(PlanSummary {
            shard_count: req(shard_count, "shard_count")?,
            tensor_count: req(tensor_count, "tensor_count")?,
            total_src_bytes: req(total_src_bytes, "total_src_bytes")?,
            total_dst_bytes: req(total_dst_bytes, "total_dst_bytes")?,
            total_header_bytes: req(total_header_bytes, "total_header_bytes")?,
            total_pad_bytes: req(total_pad_bytes, "total_pad_bytes")?,
            total_plan_bytes: req(total_plan_bytes, "total_plan_bytes")?,
        })
    }

    fn decode_shards_array(&mut self) -> Result<Vec<ShardLayout>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'shards' must be an array"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        let mut total_tensors: usize = 0;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let shard = self.decode_shard_obj(&mut total_tensors)?;
            out.push(shard);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_shard_obj(&mut self, total_tensors: &mut usize) -> Result<ShardLayout, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "shard entry must be an object"));
        }
        self.pos += 1;
        self.skip_ws();

        let mut shard_index = None;
        let mut shard_id = None;
        let mut order = None;
        let mut align_bytes = None;
        let mut end_align_bytes = None;
        let mut header_bytes = None;
        let mut budget_bytes = None;
        let mut tensor_count = None;
        let mut src_bytes = None;
        let mut payload_bytes = None;
        let mut tail_pad_bytes = None;
        let mut total_pad_bytes = None;
        let mut total_bytes = None;
        let mut budget_headroom_bytes = None;
        let mut tensors = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "shard_index" => shard_index = Some(self.decode_usize()?),
                    "shard_id" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_shard_id(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid shard_id '{shown}'"),
                            ));
                        }
                        shard_id = Some(s.into_owned());
                    }
                    "order" => {
                        let s = self.decode_string_cow()?;
                        let parsed = OrderMode::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid order '{shown}'"),
                            )
                        })?;
                        order = Some(parsed);
                    }
                    "align_bytes" => align_bytes = Some(self.decode_u64()?),
                    "end_align_bytes" => end_align_bytes = Some(self.decode_u64()?),
                    "header_bytes" => header_bytes = Some(self.decode_u64()?),
                    "budget_bytes" => budget_bytes = Some(self.decode_u64()?),
                    "tensor_count" => tensor_count = Some(self.decode_u64()?),
                    "src_bytes" => src_bytes = Some(self.decode_u64()?),
                    "payload_bytes" => payload_bytes = Some(self.decode_u64()?),
                    "tail_pad_bytes" => tail_pad_bytes = Some(self.decode_u64()?),
                    "total_pad_bytes" => total_pad_bytes = Some(self.decode_u64()?),
                    "total_bytes" => total_bytes = Some(self.decode_u64()?),
                    "budget_headroom_bytes" => budget_headroom_bytes = Some(self.decode_u64()?),
                    "tensors" => tensors = Some(self.decode_placements_array(total_tensors)?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown shard key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req_u64 = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing shard key '{k}'"),
                )
            })
        };

        Ok(ShardLayout {
            shard_index: shard_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "shard_index",
                    "missing shard key 'shard_index'",
                )
            })?,
            shard_id: shard_id.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "shard_id",
                    "missing shard key 'shard_id'",
                )
            })?,
            order: order.ok_or_else(|| {
                self.kind
                    .key_err(JsonReason::MissingKey, "order", "missing shard key 'order'")
            })?,
            align_bytes: req_u64(align_bytes, "align_bytes")?,
            end_align_bytes: req_u64(end_align_bytes, "end_align_bytes")?,
            header_bytes: req_u64(header_bytes, "header_bytes")?,
            budget_bytes: req_u64(budget_bytes, "budget_bytes")?,
            tensor_count: req_u64(tensor_count, "tensor_count")?,
            src_bytes: req_u64(src_bytes, "src_bytes")?,
            payload_bytes: req_u64(payload_bytes, "payload_bytes")?,
            tail_pad_bytes: req_u64(tail_pad_bytes, "tail_pad_bytes")?,
            total_pad_bytes: req_u64(total_pad_bytes, "total_pad_bytes")?,
            total_bytes: req_u64(total_bytes, "total_bytes")?,
            budget_headroom_bytes: req_u64(budget_headroom_bytes, "budget_headroom_bytes")?,
            tensors: tensors.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "tensors",
                    "missing shard key 'tensors'",
                )
            })?,
        })
    }

    fn decode_placements_array(
        &mut self,
        total_tensors: &mut usize,
    ) -> Result<Vec<TensorPlacement>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "shard 'tensors' must be an array"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let item = self.decode_placement_obj()?;
            if *total_tensors >= MAX_TENSORS {
                return Err(self
                    .kind
                    .limit_err(LimitResource::Tensors, MAX_TENSORS as u64));
            }
            *total_tensors += 1;
            out.push(item);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_placement_obj(&mut self) -> Result<TensorPlacement, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidType,
                "tensor placement must be an object",
            ));
        }
        self.pos += 1;
        self.skip_ws();

        let mut name = None;
        let mut rule_index = None;
        let mut src_dtype = None;
        let mut dst_dtype = None;
        let mut cast_applied = None;
        let mut shape = None;
        let mut elem_count = None;
        let mut src_bytes = None;
        let mut dst_bytes = None;
        let mut align_bytes = None;
        let mut pad_before_bytes = None;
        let mut offset_bytes = None;
        let mut end_bytes = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "name" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_tensor_name(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid tensor name '{shown}'"),
                            ));
                        }
                        name = Some(s.into_owned());
                    }
                    "rule_index" => rule_index = Some(self.decode_usize()?),
                    "src_dtype" => {
                        let s = self.decode_string_cow()?;
                        let dt = DType::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid src_dtype '{shown}'"),
                            )
                        })?;
                        src_dtype = Some(dt);
                    }
                    "dst_dtype" => {
                        let s = self.decode_string_cow()?;
                        let dt = DType::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid dst_dtype '{shown}'"),
                            )
                        })?;
                        dst_dtype = Some(dt);
                    }
                    "cast_applied" => cast_applied = Some(self.decode_bool()?),
                    "shape" => shape = Some(self.decode_shape_array()?),
                    "elem_count" => elem_count = Some(self.decode_u64()?),
                    "src_bytes" => src_bytes = Some(self.decode_u64()?),
                    "dst_bytes" => dst_bytes = Some(self.decode_u64()?),
                    "align_bytes" => align_bytes = Some(self.decode_u64()?),
                    "pad_before_bytes" => pad_before_bytes = Some(self.decode_u64()?),
                    "offset_bytes" => offset_bytes = Some(self.decode_u64()?),
                    "end_bytes" => end_bytes = Some(self.decode_u64()?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown tensor placement key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req_u64 = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing tensor placement key '{k}'"),
                )
            })
        };

        Ok(TensorPlacement {
            name: name.ok_or_else(|| {
                self.kind
                    .key_err(JsonReason::MissingKey, "name", "missing placement 'name'")
            })?,
            rule_index: rule_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "rule_index",
                    "missing placement 'rule_index'",
                )
            })?,
            src_dtype: src_dtype.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "src_dtype",
                    "missing placement 'src_dtype'",
                )
            })?,
            dst_dtype: dst_dtype.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "dst_dtype",
                    "missing placement 'dst_dtype'",
                )
            })?,
            cast_applied: cast_applied.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "cast_applied",
                    "missing placement 'cast_applied'",
                )
            })?,
            shape: shape.ok_or_else(|| {
                self.kind
                    .key_err(JsonReason::MissingKey, "shape", "missing placement 'shape'")
            })?,
            elem_count: req_u64(elem_count, "elem_count")?,
            src_bytes: req_u64(src_bytes, "src_bytes")?,
            dst_bytes: req_u64(dst_bytes, "dst_bytes")?,
            align_bytes: req_u64(align_bytes, "align_bytes")?,
            pad_before_bytes: req_u64(pad_before_bytes, "pad_before_bytes")?,
            offset_bytes: req_u64(offset_bytes, "offset_bytes")?,
            end_bytes: req_u64(end_bytes, "end_bytes")?,
        })
    }
    fn decode_reshard_pass2(&mut self) -> Result<CompiledReshardPlan, CompileError> {
        self.check_root_schema_version_first()?;
        self.reset_for_pass2();
        self.skip_ws();
        self.pos += 1; // '{'
        self.skip_ws();

        let mut topology: Option<TopologySpec> = None;
        let mut summary: Option<ReshardSummary> = None;
        let mut shards: Option<Vec<ReshardShardLayout>> = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "schema_version" => {
                        let _ = self.decode_u64()?;
                    }
                    "topology" => {
                        topology = Some(self.decode_topology_obj()?);
                    }
                    "summary" => {
                        summary = Some(self.decode_reshard_summary_obj()?);
                    }
                    "shards" => {
                        shards = Some(self.decode_reshard_shards_array()?);
                    }
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown compiled reshard root key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let topology = topology.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "topology",
                "missing required key 'topology'",
            )
        })?;
        let summary = summary.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "summary",
                "missing required key 'summary'",
            )
        })?;
        let shards = shards.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "shards",
                "missing required key 'shards'",
            )
        })?;

        Ok(CompiledReshardPlan {
            schema_version: 1,
            topology,
            summary,
            shards,
        })
    }

    fn decode_topology_obj(&mut self) -> Result<TopologySpec, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'topology' must be an object"));
        }
        self.pos += 1;
        self.skip_ws();

        let mut pp = None;
        let mut tp = None;
        let mut ep = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "pp" => pp = Some(self.decode_u64()?),
                    "tp" => tp = Some(self.decode_u64()?),
                    "ep" => ep = Some(self.decode_u64()?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown topology key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing topology key '{k}'"),
                )
            })
        };

        Ok(TopologySpec {
            pp: req(pp, "pp")?,
            tp: req(tp, "tp")?,
            ep: req(ep, "ep")?,
        })
    }

    fn decode_reshard_summary_obj(&mut self) -> Result<ReshardSummary, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'summary' must be an object"));
        }
        self.pos += 1;
        self.skip_ws();

        let mut shard_count = None;
        let mut source_tensor_count = None;
        let mut slice_count = None;
        let mut logical_src_bytes = None;
        let mut total_src_bytes = None;
        let mut total_dst_bytes = None;
        let mut total_header_bytes = None;
        let mut total_pad_bytes = None;
        let mut total_plan_bytes = None;
        let mut replication_overhead_bytes = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "shard_count" => shard_count = Some(self.decode_u64()?),
                    "source_tensor_count" => source_tensor_count = Some(self.decode_u64()?),
                    "slice_count" => slice_count = Some(self.decode_u64()?),
                    "logical_src_bytes" => logical_src_bytes = Some(self.decode_u64()?),
                    "total_src_bytes" => total_src_bytes = Some(self.decode_u64()?),
                    "total_dst_bytes" => total_dst_bytes = Some(self.decode_u64()?),
                    "total_header_bytes" => total_header_bytes = Some(self.decode_u64()?),
                    "total_pad_bytes" => total_pad_bytes = Some(self.decode_u64()?),
                    "total_plan_bytes" => total_plan_bytes = Some(self.decode_u64()?),
                    "replication_overhead_bytes" => {
                        replication_overhead_bytes = Some(self.decode_u64()?)
                    }
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown reshard summary key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing reshard summary key '{k}'"),
                )
            })
        };

        Ok(ReshardSummary {
            shard_count: req(shard_count, "shard_count")?,
            source_tensor_count: req(source_tensor_count, "source_tensor_count")?,
            slice_count: req(slice_count, "slice_count")?,
            logical_src_bytes: req(logical_src_bytes, "logical_src_bytes")?,
            total_src_bytes: req(total_src_bytes, "total_src_bytes")?,
            total_dst_bytes: req(total_dst_bytes, "total_dst_bytes")?,
            total_header_bytes: req(total_header_bytes, "total_header_bytes")?,
            total_pad_bytes: req(total_pad_bytes, "total_pad_bytes")?,
            total_plan_bytes: req(total_plan_bytes, "total_plan_bytes")?,
            replication_overhead_bytes: req(
                replication_overhead_bytes,
                "replication_overhead_bytes",
            )?,
        })
    }

    fn decode_reshard_shards_array(&mut self) -> Result<Vec<ReshardShardLayout>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'shards' must be an array"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        let mut total_slices: usize = 0;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let shard = self.decode_reshard_shard_obj(&mut total_slices)?;
            out.push(shard);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_reshard_shard_obj(
        &mut self,
        total_slices: &mut usize,
    ) -> Result<ReshardShardLayout, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidType,
                "reshard shard entry must be an object",
            ));
        }
        self.pos += 1;
        self.skip_ws();

        let mut shard_index = None;
        let mut shard_id = None;
        let mut pp_rank = None;
        let mut tp_rank = None;
        let mut ep_rank = None;
        let mut order = None;
        let mut align_bytes = None;
        let mut end_align_bytes = None;
        let mut header_bytes = None;
        let mut budget_bytes = None;
        let mut slice_count = None;
        let mut src_bytes = None;
        let mut payload_bytes = None;
        let mut tail_pad_bytes = None;
        let mut total_pad_bytes = None;
        let mut total_bytes = None;
        let mut budget_headroom_bytes = None;
        let mut slices = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "shard_index" => shard_index = Some(self.decode_usize()?),
                    "shard_id" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_shard_id(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid shard_id '{shown}'"),
                            ));
                        }
                        shard_id = Some(s.into_owned());
                    }
                    "pp_rank" => pp_rank = Some(self.decode_u64()?),
                    "tp_rank" => tp_rank = Some(self.decode_u64()?),
                    "ep_rank" => ep_rank = Some(self.decode_u64()?),
                    "order" => {
                        let s = self.decode_string_cow()?;
                        let parsed = OrderMode::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid order '{shown}'"),
                            )
                        })?;
                        order = Some(parsed);
                    }
                    "align_bytes" => align_bytes = Some(self.decode_u64()?),
                    "end_align_bytes" => end_align_bytes = Some(self.decode_u64()?),
                    "header_bytes" => header_bytes = Some(self.decode_u64()?),
                    "budget_bytes" => budget_bytes = Some(self.decode_u64()?),
                    "slice_count" => slice_count = Some(self.decode_u64()?),
                    "src_bytes" => src_bytes = Some(self.decode_u64()?),
                    "payload_bytes" => payload_bytes = Some(self.decode_u64()?),
                    "tail_pad_bytes" => tail_pad_bytes = Some(self.decode_u64()?),
                    "total_pad_bytes" => total_pad_bytes = Some(self.decode_u64()?),
                    "total_bytes" => total_bytes = Some(self.decode_u64()?),
                    "budget_headroom_bytes" => budget_headroom_bytes = Some(self.decode_u64()?),
                    "slices" => slices = Some(self.decode_reshard_slices_array(total_slices)?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown reshard shard key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req_u64 = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing reshard shard key '{k}'"),
                )
            })
        };

        Ok(ReshardShardLayout {
            shard_index: shard_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "shard_index",
                    "missing reshard shard key 'shard_index'",
                )
            })?,
            shard_id: shard_id.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "shard_id",
                    "missing reshard shard key 'shard_id'",
                )
            })?,
            pp_rank: req_u64(pp_rank, "pp_rank")?,
            tp_rank: req_u64(tp_rank, "tp_rank")?,
            ep_rank: req_u64(ep_rank, "ep_rank")?,
            order: order.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "order",
                    "missing reshard shard key 'order'",
                )
            })?,
            align_bytes: req_u64(align_bytes, "align_bytes")?,
            end_align_bytes: req_u64(end_align_bytes, "end_align_bytes")?,
            header_bytes: req_u64(header_bytes, "header_bytes")?,
            budget_bytes: req_u64(budget_bytes, "budget_bytes")?,
            slice_count: req_u64(slice_count, "slice_count")?,
            src_bytes: req_u64(src_bytes, "src_bytes")?,
            payload_bytes: req_u64(payload_bytes, "payload_bytes")?,
            tail_pad_bytes: req_u64(tail_pad_bytes, "tail_pad_bytes")?,
            total_pad_bytes: req_u64(total_pad_bytes, "total_pad_bytes")?,
            total_bytes: req_u64(total_bytes, "total_bytes")?,
            budget_headroom_bytes: req_u64(budget_headroom_bytes, "budget_headroom_bytes")?,
            slices: slices.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "slices",
                    "missing reshard shard key 'slices'",
                )
            })?,
        })
    }

    fn decode_reshard_slices_array(
        &mut self,
        total_slices: &mut usize,
    ) -> Result<Vec<ReshardedTensorPlacement>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "shard 'slices' must be an array"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let item = self.decode_reshard_slice_obj()?;
            if *total_slices >= MAX_RESHARD_SLICES {
                return Err(self
                    .kind
                    .limit_err(LimitResource::ReshardSlices, MAX_RESHARD_SLICES as u64));
            }
            *total_slices += 1;
            out.push(item);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_reshard_slice_obj(&mut self) -> Result<ReshardedTensorPlacement, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidType,
                "reshard slice placement must be an object",
            ));
        }
        self.pos += 1;
        self.skip_ws();

        let mut slice_name = None;
        let mut source_tensor = None;
        let mut rule_index = None;
        let mut strategy = None;
        let mut split_axis: Option<Option<u64>> = None;
        let mut slice_start: Option<Option<u64>> = None;
        let mut slice_end: Option<Option<u64>> = None;
        let mut replica_factor = None;
        let mut expert_id: Option<Option<u64>> = None;
        let mut src_dtype = None;
        let mut dst_dtype = None;
        let mut cast_applied = None;
        let mut src_shape = None;
        let mut slice_shape = None;
        let mut elem_count = None;
        let mut src_bytes = None;
        let mut dst_bytes = None;
        let mut align_bytes = None;
        let mut pad_before_bytes = None;
        let mut offset_bytes = None;
        let mut end_bytes = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "slice_name" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_slice_name(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid slice_name '{shown}'"),
                            ));
                        }
                        slice_name = Some(s.into_owned());
                    }
                    "source_tensor" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_tensor_name(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid source_tensor '{shown}'"),
                            ));
                        }
                        source_tensor = Some(s.into_owned());
                    }
                    "rule_index" => rule_index = Some(self.decode_usize()?),
                    "strategy" => {
                        let s = self.decode_string_cow()?;
                        let parsed = ReshardStrategy::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid reshard strategy '{shown}'"),
                            )
                        })?;
                        strategy = Some(parsed);
                    }
                    "split_axis" => split_axis = Some(self.decode_opt_u64()?),
                    "slice_start" => slice_start = Some(self.decode_opt_u64()?),
                    "slice_end" => slice_end = Some(self.decode_opt_u64()?),
                    "replica_factor" => replica_factor = Some(self.decode_u64()?),
                    "expert_id" => expert_id = Some(self.decode_opt_u64()?),
                    "src_dtype" => {
                        let s = self.decode_string_cow()?;
                        let dt = DType::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid src_dtype '{shown}'"),
                            )
                        })?;
                        src_dtype = Some(dt);
                    }
                    "dst_dtype" => {
                        let s = self.decode_string_cow()?;
                        let dt = DType::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid dst_dtype '{shown}'"),
                            )
                        })?;
                        dst_dtype = Some(dt);
                    }
                    "cast_applied" => cast_applied = Some(self.decode_bool()?),
                    "src_shape" => src_shape = Some(self.decode_shape_array()?),
                    "slice_shape" => slice_shape = Some(self.decode_shape_array()?),
                    "elem_count" => elem_count = Some(self.decode_u64()?),
                    "src_bytes" => src_bytes = Some(self.decode_u64()?),
                    "dst_bytes" => dst_bytes = Some(self.decode_u64()?),
                    "align_bytes" => align_bytes = Some(self.decode_u64()?),
                    "pad_before_bytes" => pad_before_bytes = Some(self.decode_u64()?),
                    "offset_bytes" => offset_bytes = Some(self.decode_u64()?),
                    "end_bytes" => end_bytes = Some(self.decode_u64()?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown reshard slice key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req_u64 = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing reshard slice key '{k}'"),
                )
            })
        };

        Ok(ReshardedTensorPlacement {
            slice_name: slice_name.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "slice_name",
                    "missing slice 'slice_name'",
                )
            })?,
            source_tensor: source_tensor.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "source_tensor",
                    "missing slice 'source_tensor'",
                )
            })?,
            rule_index: rule_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "rule_index",
                    "missing slice 'rule_index'",
                )
            })?,
            strategy: strategy.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "strategy",
                    "missing slice 'strategy'",
                )
            })?,
            split_axis: split_axis.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "split_axis",
                    "missing slice 'split_axis'",
                )
            })?,
            slice_start: slice_start.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "slice_start",
                    "missing slice 'slice_start'",
                )
            })?,
            slice_end: slice_end.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "slice_end",
                    "missing slice 'slice_end'",
                )
            })?,
            replica_factor: req_u64(replica_factor, "replica_factor")?,
            expert_id: expert_id.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "expert_id",
                    "missing slice 'expert_id'",
                )
            })?,
            src_dtype: src_dtype.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "src_dtype",
                    "missing slice 'src_dtype'",
                )
            })?,
            dst_dtype: dst_dtype.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "dst_dtype",
                    "missing slice 'dst_dtype'",
                )
            })?,
            cast_applied: cast_applied.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "cast_applied",
                    "missing slice 'cast_applied'",
                )
            })?,
            src_shape: src_shape.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "src_shape",
                    "missing slice 'src_shape'",
                )
            })?,
            slice_shape: slice_shape.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "slice_shape",
                    "missing slice 'slice_shape'",
                )
            })?,
            elem_count: req_u64(elem_count, "elem_count")?,
            src_bytes: req_u64(src_bytes, "src_bytes")?,
            dst_bytes: req_u64(dst_bytes, "dst_bytes")?,
            align_bytes: req_u64(align_bytes, "align_bytes")?,
            pad_before_bytes: req_u64(pad_before_bytes, "pad_before_bytes")?,
            offset_bytes: req_u64(offset_bytes, "offset_bytes")?,
            end_bytes: req_u64(end_bytes, "end_bytes")?,
        })
    }
    fn decode_cast_graph_pass2(&mut self) -> Result<CompiledCastGraphPlan, CompileError> {
        self.check_root_schema_version_first()?;
        self.reset_for_pass2();
        self.skip_ws();
        self.pos += 1; // '{'
        self.skip_ws();

        let mut summary: Option<CastGraphSummary> = None;
        let mut cast_paths: Option<Vec<CastPathEntry>> = None;
        let mut shards: Option<Vec<CastGraphShardLayout>> = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "schema_version" => {
                        let _ = self.decode_u64()?;
                    }
                    "summary" => summary = Some(self.decode_cast_graph_summary_obj()?),
                    "cast_paths" => cast_paths = Some(self.decode_cast_paths_array()?),
                    "shards" => shards = Some(self.decode_cast_graph_shards_array()?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown compiled cast-graph root key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let summary = summary.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "summary",
                "missing required key 'summary'",
            )
        })?;
        let cast_paths = cast_paths.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "cast_paths",
                "missing required key 'cast_paths'",
            )
        })?;
        let shards = shards.ok_or_else(|| {
            self.kind.key_err(
                JsonReason::MissingKey,
                "shards",
                "missing required key 'shards'",
            )
        })?;

        Ok(CompiledCastGraphPlan {
            schema_version: 1,
            summary,
            cast_paths,
            shards,
        })
    }

    fn decode_cast_graph_summary_obj(&mut self) -> Result<CastGraphSummary, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'summary' must be an object"));
        }
        self.pos += 1;
        self.skip_ws();

        let mut shard_count = None;
        let mut source_tensor_count = None;
        let mut placement_count = None;
        let mut aux_tensor_count = None;
        let mut logical_src_bytes = None;
        let mut primary_dst_bytes = None;
        let mut aux_dst_bytes = None;
        let mut total_dst_bytes = None;
        let mut total_header_bytes = None;
        let mut total_pad_bytes = None;
        let mut total_plan_bytes = None;
        let mut effective_millibits_per_elem = None;
        let mut compression_bps = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "shard_count" => shard_count = Some(self.decode_u64()?),
                    "source_tensor_count" => source_tensor_count = Some(self.decode_u64()?),
                    "placement_count" => placement_count = Some(self.decode_u64()?),
                    "aux_tensor_count" => aux_tensor_count = Some(self.decode_u64()?),
                    "logical_src_bytes" => logical_src_bytes = Some(self.decode_u64()?),
                    "primary_dst_bytes" => primary_dst_bytes = Some(self.decode_u64()?),
                    "aux_dst_bytes" => aux_dst_bytes = Some(self.decode_u64()?),
                    "total_dst_bytes" => total_dst_bytes = Some(self.decode_u64()?),
                    "total_header_bytes" => total_header_bytes = Some(self.decode_u64()?),
                    "total_pad_bytes" => total_pad_bytes = Some(self.decode_u64()?),
                    "total_plan_bytes" => total_plan_bytes = Some(self.decode_u64()?),
                    "effective_millibits_per_elem" => {
                        effective_millibits_per_elem = Some(self.decode_u64()?)
                    }
                    "compression_bps" => compression_bps = Some(self.decode_u64()?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown cast-graph summary key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing cast-graph summary key '{k}'"),
                )
            })
        };

        Ok(CastGraphSummary {
            shard_count: req(shard_count, "shard_count")?,
            source_tensor_count: req(source_tensor_count, "source_tensor_count")?,
            placement_count: req(placement_count, "placement_count")?,
            aux_tensor_count: req(aux_tensor_count, "aux_tensor_count")?,
            logical_src_bytes: req(logical_src_bytes, "logical_src_bytes")?,
            primary_dst_bytes: req(primary_dst_bytes, "primary_dst_bytes")?,
            aux_dst_bytes: req(aux_dst_bytes, "aux_dst_bytes")?,
            total_dst_bytes: req(total_dst_bytes, "total_dst_bytes")?,
            total_header_bytes: req(total_header_bytes, "total_header_bytes")?,
            total_pad_bytes: req(total_pad_bytes, "total_pad_bytes")?,
            total_plan_bytes: req(total_plan_bytes, "total_plan_bytes")?,
            effective_millibits_per_elem: req(
                effective_millibits_per_elem,
                "effective_millibits_per_elem",
            )?,
            compression_bps: req(compression_bps, "compression_bps")?,
        })
    }

    fn decode_cast_paths_array(&mut self) -> Result<Vec<CastPathEntry>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'cast_paths' must be an array"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let item = self.decode_cast_path_obj()?;
            if out.len() >= MAX_CAST_PATHS {
                return Err(self
                    .kind
                    .limit_err(LimitResource::CastPaths, MAX_CAST_PATHS as u64));
            }
            out.push(item);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_cast_path_obj(&mut self) -> Result<CastPathEntry, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidType,
                "cast_paths entry must be an object",
            ));
        }
        self.pos += 1;
        self.skip_ws();

        let mut path_index = None;
        let mut from_node = None;
        let mut to_node = None;
        let mut nodes = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "path_index" => path_index = Some(self.decode_usize()?),
                    "from_node" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_ident(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid from_node '{shown}'"),
                            ));
                        }
                        from_node = Some(s.into_owned());
                    }
                    "to_node" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_ident(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid to_node '{shown}'"),
                            ));
                        }
                        to_node = Some(s.into_owned());
                    }
                    "nodes" => {
                        self.skip_ws();
                        if self.peek() != Some(b'[') {
                            return Err(self
                                .kind
                                .syntax_err(JsonReason::InvalidType, "'nodes' must be an array"));
                        }
                        self.pos += 1;
                        self.skip_ws();
                        let mut list = Vec::new();
                        if self.peek() == Some(b']') {
                            self.pos += 1;
                        } else {
                            loop {
                                let s = self.decode_string_cow()?;
                                if !is_valid_ident(&s) {
                                    let shown = truncate_error_echo(&s);
                                    return Err(self.kind.syntax_err(
                                        JsonReason::InvalidIdentifier,
                                        format!("invalid cast path node '{shown}'"),
                                    ));
                                }
                                if list.len() >= MAX_CAST_PATH_LEN {
                                    return Err(self.kind.limit_err(
                                        LimitResource::CastPathLen,
                                        MAX_CAST_PATH_LEN as u64,
                                    ));
                                }
                                list.push(s.into_owned());
                                self.skip_ws();
                                if self.peek() == Some(b',') {
                                    self.pos += 1;
                                } else {
                                    self.pos += 1; // ']'
                                    break;
                                }
                            }
                        }
                        nodes = Some(list);
                    }
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown cast_path key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        Ok(CastPathEntry {
            path_index: path_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "path_index",
                    "missing cast_path key 'path_index'",
                )
            })?,
            from_node: from_node.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "from_node",
                    "missing cast_path key 'from_node'",
                )
            })?,
            to_node: to_node.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "to_node",
                    "missing cast_path key 'to_node'",
                )
            })?,
            nodes: nodes.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "nodes",
                    "missing cast_path key 'nodes'",
                )
            })?,
        })
    }

    fn decode_cast_graph_shards_array(
        &mut self,
    ) -> Result<Vec<CastGraphShardLayout>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self
                .kind
                .syntax_err(JsonReason::InvalidType, "'shards' must be an array"));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        let mut total_placements: usize = 0;
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let shard = self.decode_cast_graph_shard_obj(&mut total_placements)?;
            out.push(shard);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_cast_graph_shard_obj(
        &mut self,
        total_placements: &mut usize,
    ) -> Result<CastGraphShardLayout, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidType,
                "cast-graph shard entry must be an object",
            ));
        }
        self.pos += 1;
        self.skip_ws();

        let mut shard_index = None;
        let mut shard_id = None;
        let mut order = None;
        let mut align_bytes = None;
        let mut end_align_bytes = None;
        let mut header_bytes = None;
        let mut budget_bytes = None;
        let mut placement_count = None;
        let mut primary_count = None;
        let mut aux_count = None;
        let mut src_bytes = None;
        let mut primary_payload_bytes = None;
        let mut aux_payload_bytes = None;
        let mut payload_bytes = None;
        let mut tail_pad_bytes = None;
        let mut total_pad_bytes = None;
        let mut pad_upper_bound_bytes = None;
        let mut total_bytes = None;
        let mut budget_headroom_bytes = None;
        let mut placements = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "shard_index" => shard_index = Some(self.decode_usize()?),
                    "shard_id" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_shard_id(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid shard_id '{shown}'"),
                            ));
                        }
                        shard_id = Some(s.into_owned());
                    }
                    "order" => {
                        let s = self.decode_string_cow()?;
                        let parsed = OrderMode::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid order '{shown}'"),
                            )
                        })?;
                        order = Some(parsed);
                    }
                    "align_bytes" => align_bytes = Some(self.decode_u64()?),
                    "end_align_bytes" => end_align_bytes = Some(self.decode_u64()?),
                    "header_bytes" => header_bytes = Some(self.decode_u64()?),
                    "budget_bytes" => budget_bytes = Some(self.decode_u64()?),
                    "placement_count" => placement_count = Some(self.decode_u64()?),
                    "primary_count" => primary_count = Some(self.decode_u64()?),
                    "aux_count" => aux_count = Some(self.decode_u64()?),
                    "src_bytes" => src_bytes = Some(self.decode_u64()?),
                    "primary_payload_bytes" => primary_payload_bytes = Some(self.decode_u64()?),
                    "aux_payload_bytes" => aux_payload_bytes = Some(self.decode_u64()?),
                    "payload_bytes" => payload_bytes = Some(self.decode_u64()?),
                    "tail_pad_bytes" => tail_pad_bytes = Some(self.decode_u64()?),
                    "total_pad_bytes" => total_pad_bytes = Some(self.decode_u64()?),
                    "pad_upper_bound_bytes" => pad_upper_bound_bytes = Some(self.decode_u64()?),
                    "total_bytes" => total_bytes = Some(self.decode_u64()?),
                    "budget_headroom_bytes" => budget_headroom_bytes = Some(self.decode_u64()?),
                    "placements" => {
                        placements =
                            Some(self.decode_cast_graph_placements_array(total_placements)?)
                    }
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown cast-graph shard key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req_u64 = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing cast-graph shard key '{k}'"),
                )
            })
        };

        Ok(CastGraphShardLayout {
            shard_index: shard_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "shard_index",
                    "missing cast-graph shard key 'shard_index'",
                )
            })?,
            shard_id: shard_id.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "shard_id",
                    "missing cast-graph shard key 'shard_id'",
                )
            })?,
            order: order.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "order",
                    "missing cast-graph shard key 'order'",
                )
            })?,
            align_bytes: req_u64(align_bytes, "align_bytes")?,
            end_align_bytes: req_u64(end_align_bytes, "end_align_bytes")?,
            header_bytes: req_u64(header_bytes, "header_bytes")?,
            budget_bytes: req_u64(budget_bytes, "budget_bytes")?,
            placement_count: req_u64(placement_count, "placement_count")?,
            primary_count: req_u64(primary_count, "primary_count")?,
            aux_count: req_u64(aux_count, "aux_count")?,
            src_bytes: req_u64(src_bytes, "src_bytes")?,
            primary_payload_bytes: req_u64(primary_payload_bytes, "primary_payload_bytes")?,
            aux_payload_bytes: req_u64(aux_payload_bytes, "aux_payload_bytes")?,
            payload_bytes: req_u64(payload_bytes, "payload_bytes")?,
            tail_pad_bytes: req_u64(tail_pad_bytes, "tail_pad_bytes")?,
            total_pad_bytes: req_u64(total_pad_bytes, "total_pad_bytes")?,
            pad_upper_bound_bytes: req_u64(pad_upper_bound_bytes, "pad_upper_bound_bytes")?,
            total_bytes: req_u64(total_bytes, "total_bytes")?,
            budget_headroom_bytes: req_u64(budget_headroom_bytes, "budget_headroom_bytes")?,
            placements: placements.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "placements",
                    "missing cast-graph shard key 'placements'",
                )
            })?,
        })
    }

    fn decode_cast_graph_placements_array(
        &mut self,
        total_placements: &mut usize,
    ) -> Result<Vec<CastGraphPlacement>, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'[') {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidType,
                "shard 'placements' must be an array",
            ));
        }
        self.pos += 1;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            let item = self.decode_cast_graph_placement_obj()?;
            if *total_placements >= MAX_CAST_PLACEMENTS {
                return Err(self
                    .kind
                    .limit_err(LimitResource::CastPlacements, MAX_CAST_PLACEMENTS as u64));
            }
            *total_placements += 1;
            out.push(item);
            self.skip_ws();
            if self.peek() == Some(b',') {
                self.pos += 1;
            } else {
                self.pos += 1; // ']'
                return Ok(out);
            }
        }
    }

    fn decode_cast_graph_placement_obj(&mut self) -> Result<CastGraphPlacement, CompileError> {
        self.skip_ws();
        if self.peek() != Some(b'{') {
            return Err(self.kind.syntax_err(
                JsonReason::InvalidType,
                "cast-graph placement must be an object",
            ));
        }
        self.pos += 1;
        self.skip_ws();

        let mut name = None;
        let mut parent_tensor = None;
        let mut role = None;
        let mut rule_index = None;
        let mut path_index = None;
        let mut src_dtype = None;
        let mut dst_repr = None;
        let mut cast_applied = None;
        let mut block_size: Option<Option<u64>> = None;
        let mut shape = None;
        let mut elem_count = None;
        let mut src_bytes = None;
        let mut dst_bytes = None;
        let mut align_bytes = None;
        let mut pad_before_bytes = None;
        let mut offset_bytes = None;
        let mut end_bytes = None;

        if self.peek() != Some(b'}') {
            loop {
                self.skip_ws();
                let key = self.parse_string_cow()?;
                self.skip_ws();
                self.pos += 1; // ':'
                match key.as_ref() {
                    "name" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_synth_tensor_name(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid placement name '{shown}'"),
                            ));
                        }
                        name = Some(s.into_owned());
                    }
                    "parent_tensor" => {
                        let s = self.decode_string_cow()?;
                        if !is_valid_tensor_name(&s) {
                            let shown = truncate_error_echo(&s);
                            return Err(self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid parent_tensor '{shown}'"),
                            ));
                        }
                        parent_tensor = Some(s.into_owned());
                    }
                    "role" => {
                        let s = self.decode_string_cow()?;
                        let parsed = CastTensorRole::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid role '{shown}'"),
                            )
                        })?;
                        role = Some(parsed);
                    }
                    "rule_index" => rule_index = Some(self.decode_usize()?),
                    "path_index" => path_index = Some(self.decode_usize()?),
                    "src_dtype" => {
                        let s = self.decode_string_cow()?;
                        let dt = DType::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid src_dtype '{shown}'"),
                            )
                        })?;
                        src_dtype = Some(dt);
                    }
                    "dst_repr" => {
                        let s = self.decode_string_cow()?;
                        let repr = CastRepr::parse_str(&s).ok_or_else(|| {
                            let shown = truncate_error_echo(&s);
                            self.kind.syntax_err(
                                JsonReason::InvalidIdentifier,
                                format!("invalid dst_repr '{shown}'"),
                            )
                        })?;
                        dst_repr = Some(repr);
                    }
                    "cast_applied" => cast_applied = Some(self.decode_bool()?),
                    "block_size" => block_size = Some(self.decode_opt_u64()?),
                    "shape" => shape = Some(self.decode_shape_array()?),
                    "elem_count" => elem_count = Some(self.decode_u64()?),
                    "src_bytes" => src_bytes = Some(self.decode_u64()?),
                    "dst_bytes" => dst_bytes = Some(self.decode_u64()?),
                    "align_bytes" => align_bytes = Some(self.decode_u64()?),
                    "pad_before_bytes" => pad_before_bytes = Some(self.decode_u64()?),
                    "offset_bytes" => offset_bytes = Some(self.decode_u64()?),
                    "end_bytes" => end_bytes = Some(self.decode_u64()?),
                    other => {
                        let shown = truncate_error_echo(other);
                        return Err(self.kind.key_err(
                            JsonReason::UnknownKey,
                            &shown,
                            format!("unknown cast-graph placement key '{shown}'"),
                        ));
                    }
                }
                self.skip_ws();
                if self.peek() == Some(b',') {
                    self.pos += 1;
                } else {
                    self.pos += 1; // '}'
                    break;
                }
            }
        }

        let req_u64 = |opt: Option<u64>, k: &str| -> Result<u64, CompileError> {
            opt.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    k,
                    format!("missing cast-graph placement key '{k}'"),
                )
            })
        };

        Ok(CastGraphPlacement {
            name: name.ok_or_else(|| {
                self.kind
                    .key_err(JsonReason::MissingKey, "name", "missing placement 'name'")
            })?,
            parent_tensor: parent_tensor.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "parent_tensor",
                    "missing placement 'parent_tensor'",
                )
            })?,
            role: role.ok_or_else(|| {
                self.kind
                    .key_err(JsonReason::MissingKey, "role", "missing placement 'role'")
            })?,
            rule_index: rule_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "rule_index",
                    "missing placement 'rule_index'",
                )
            })?,
            path_index: path_index.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "path_index",
                    "missing placement 'path_index'",
                )
            })?,
            src_dtype: src_dtype.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "src_dtype",
                    "missing placement 'src_dtype'",
                )
            })?,
            dst_repr: dst_repr.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "dst_repr",
                    "missing placement 'dst_repr'",
                )
            })?,
            cast_applied: cast_applied.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "cast_applied",
                    "missing placement 'cast_applied'",
                )
            })?,
            block_size: block_size.ok_or_else(|| {
                self.kind.key_err(
                    JsonReason::MissingKey,
                    "block_size",
                    "missing placement 'block_size'",
                )
            })?,
            shape: shape.ok_or_else(|| {
                self.kind
                    .key_err(JsonReason::MissingKey, "shape", "missing placement 'shape'")
            })?,
            elem_count: req_u64(elem_count, "elem_count")?,
            src_bytes: req_u64(src_bytes, "src_bytes")?,
            dst_bytes: req_u64(dst_bytes, "dst_bytes")?,
            align_bytes: req_u64(align_bytes, "align_bytes")?,
            pad_before_bytes: req_u64(pad_before_bytes, "pad_before_bytes")?,
            offset_bytes: req_u64(offset_bytes, "offset_bytes")?,
            end_bytes: req_u64(end_bytes, "end_bytes")?,
        })
    }
}

pub(crate) fn parse_inventory_json(bytes: &[u8]) -> Result<Vec<RawTensorInput>, CompileError> {
    let src = std::str::from_utf8(bytes).map_err(|_| {
        DocKind::Inventory.syntax_err(JsonReason::InvalidUtf8, "inventory JSON is not valid UTF-8")
    })?;
    #[cfg(feature = "mutants")]
    let allow_dup = is_mutant("D08");
    #[cfg(not(feature = "mutants"))]
    let allow_dup = false;

    let mut cursor = JsonCursor::new(src, DocKind::Inventory, allow_dup, true);
    cursor.run_pass1()?;
    cursor.decode_inventory_pass2()
}

pub(crate) fn parse_compiled_json(bytes: &[u8]) -> Result<CompiledPlan, CompileError> {
    let src = std::str::from_utf8(bytes).map_err(|_| {
        DocKind::Compiled.syntax_err(JsonReason::InvalidUtf8, "compiled JSON is not valid UTF-8")
    })?;
    let mut cursor = JsonCursor::new(src, DocKind::Compiled, false, true);
    cursor.run_pass1()?;
    cursor.decode_compiled_pass2()
}

pub(crate) fn parse_compiled_reshard_json(
    bytes: &[u8],
) -> Result<CompiledReshardPlan, CompileError> {
    let src = std::str::from_utf8(bytes).map_err(|_| {
        DocKind::Compiled.syntax_err(
            JsonReason::InvalidUtf8,
            "compiled reshard JSON is not valid UTF-8",
        )
    })?;
    let mut cursor = JsonCursor::new(src, DocKind::Compiled, false, true);
    cursor.run_pass1()?;
    cursor.decode_reshard_pass2()
}

pub(crate) fn parse_compiled_cast_graph_json(
    bytes: &[u8],
) -> Result<CompiledCastGraphPlan, CompileError> {
    let src = std::str::from_utf8(bytes).map_err(|_| {
        DocKind::Compiled.syntax_err(
            JsonReason::InvalidUtf8,
            "compiled cast-graph JSON is not valid UTF-8",
        )
    })?;
    let mut cursor = JsonCursor::new(src, DocKind::Compiled, false, true);
    cursor.run_pass1()?;
    cursor.decode_cast_graph_pass2()
}

#[cfg(test)]
pub(crate) fn count_compiled_json_nodes(bytes: &[u8]) -> Result<u64, CompileError> {
    let src = std::str::from_utf8(bytes).map_err(|_| {
        DocKind::Compiled.syntax_err(JsonReason::InvalidUtf8, "JSON is not valid UTF-8")
    })?;
    let mut cursor = JsonCursor::new(src, DocKind::Compiled, false, true);
    cursor.run_pass1()?;
    Ok(cursor.retained_nodes)
}
