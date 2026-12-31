use std::collections::BTreeSet;

use crate::emit::truncate_error_echo;
use crate::limits::{
    MAX_GLOB_RULES, MAX_GLOB_STARS, MAX_IDENT_LEN, MAX_PLAN_LINES, MAX_RULES, MAX_SHARDS,
    MAX_SHARD_ID_LEN, MAX_TENSOR_NAME_LEN,
};
use crate::model::{
    CompileError, ContextValue, ErrorCode, ErrorStage, LimitResource, ParsedPlan, PlanSyntaxReason,
    RawDefault, RawRule, RawShard, Selector,
};

#[cfg(feature = "mutants")]
use crate::model::is_mutant;

pub(crate) fn is_valid_ident(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_IDENT_LEN
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
}

pub(crate) fn is_valid_shard_id(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_SHARD_ID_LEN {
        return false;
    }
    if !(bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit()) {
        return false;
    }
    if !bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
    {
        return false;
    }
    !s.contains("..")
}

pub(crate) fn is_valid_tensor_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= MAX_TENSOR_NAME_LEN
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'-'))
}

pub(crate) fn is_valid_prefix(s: &str) -> bool {
    is_valid_tensor_name(s)
}

pub(crate) fn validate_glob_pattern(s: &str) -> Result<(), PlanSyntaxReason> {
    if s.is_empty() || s.len() > MAX_TENSOR_NAME_LEN {
        return Err(PlanSyntaxReason::InvalidIdentifier);
    }
    let mut stars = 0usize;
    for &b in s.as_bytes() {
        if !(b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b':' | b'*' | b'?' | b'-')) {
            return Err(PlanSyntaxReason::InvalidIdentifier);
        }
        if b == b'*' {
            stars += 1;
        }
    }
    if stars > MAX_GLOB_STARS {
        return Err(PlanSyntaxReason::TooManyWildcards);
    }
    Ok(())
}

pub(crate) fn parse_strict_u64(s: &str) -> Option<u64> {
    let bytes = s.as_bytes();
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    s.parse::<u64>().ok()
}

fn glob_match_counted_core(pat: &[u8], txt: &[u8], literal_qmark: bool) -> (bool, usize) {
    let mut pi = 0usize;
    let mut si = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_si = 0usize;
    let mut steps = 0usize;

    while si < txt.len() {
        steps += 1;
        if pi < pat.len() && ((!literal_qmark && pat[pi] == b'?') || pat[pi] == txt[si]) {
            pi += 1;
            si += 1;
        } else if pi < pat.len() && pat[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_si = si;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_si += 1;
            si = star_si;
        } else {
            return (false, steps);
        }
    }

    while pi < pat.len() && pat[pi] == b'*' {
        steps += 1;
        pi += 1;
    }

    (pi == pat.len(), steps)
}

/// Iterative two-pointer glob matcher (no exponential backtracking) returning `(matched, step_count)`.
///
/// Anchored at both ends; `?` matches any single byte and `*` matches zero or more bytes.
/// Guaranteed `steps <= |P| * |S| + 2 * |P| + |S|` with `O(1)` auxiliary memory.
pub fn glob_match_counted(pattern: &str, text: &str) -> (bool, usize) {
    #[cfg(feature = "mutants")]
    {
        if is_mutant("D12_LITERAL_QMARK") {
            return glob_match_counted_core(pattern.as_bytes(), text.as_bytes(), true);
        }
        if is_mutant("D13_NO_LEFT_ANCHOR") {
            let mut total = 0usize;
            for start in 0..=text.len() {
                let (m, s) =
                    glob_match_counted_core(pattern.as_bytes(), &text.as_bytes()[start..], false);
                total += s;
                if m {
                    return (true, total);
                }
            }
            return (false, total);
        }
        if is_mutant("D14_NO_RIGHT_ANCHOR") {
            let mut total = 0usize;
            for end in 0..=text.len() {
                let (m, s) =
                    glob_match_counted_core(pattern.as_bytes(), &text.as_bytes()[..end], false);
                total += s;
                if m {
                    return (true, total);
                }
            }
            return (false, total);
        }
    }
    glob_match_counted_core(pattern.as_bytes(), text.as_bytes(), false)
}

pub fn glob_match(pattern: &str, text: &str) -> bool {
    glob_match_counted(pattern, text).0
}

fn plan_syntax_err(line: u64, reason: PlanSyntaxReason, msg: impl Into<String>) -> CompileError {
    CompileError::new(
        ErrorCode::PlanSyntax,
        ErrorStage::ParsePlan,
        msg,
        vec![
            ("line", ContextValue::U64(line)),
            ("reason", ContextValue::Str(reason.as_str().to_string())),
        ],
    )
}

fn plan_limit_err(resource: LimitResource, limit: usize) -> CompileError {
    CompileError::new(
        ErrorCode::LimitExceeded,
        ErrorStage::ParsePlan,
        format!(
            ".shardplan exceeded {} limit of {}",
            resource.as_str(),
            limit
        ),
        vec![
            ("resource", ContextValue::Str(resource.as_str().to_string())),
            ("limit", ContextValue::U64(limit as u64)),
        ],
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    NeedVersion,
    AfterVersion,
    InShards,
    InAssigns,
}

pub(crate) fn parse_plan_bytes(bytes: &[u8]) -> Result<ParsedPlan, CompileError> {
    #[cfg(feature = "mutants")]
    let forbid_crlf = is_mutant("D15_NO_CRLF");
    #[cfg(not(feature = "mutants"))]
    let forbid_crlf = false;

    #[cfg(feature = "mutants")]
    let strip_inline_comments = !is_mutant("D16_NO_INLINE_COMMENT");
    #[cfg(not(feature = "mutants"))]
    let strip_inline_comments = true;

    // Step 1: strict ASCII & CRLF/LF validation + line count
    let mut cur_line: u64 = 1;
    let mut i = 0usize;
    let mut newline_count: usize = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            0x20..=0x7E | b'\t' => {
                i += 1;
            }
            b'\n' => {
                newline_count += 1;
                cur_line += 1;
                i += 1;
            }
            b'\r' => {
                if !forbid_crlf && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    newline_count += 1;
                    cur_line += 1;
                    i += 2;
                } else {
                    return Err(plan_syntax_err(
                        cur_line,
                        PlanSyntaxReason::InvalidByte,
                        format!("bare CR byte at line {cur_line}"),
                    ));
                }
            }
            _ => {
                return Err(plan_syntax_err(
                    cur_line,
                    PlanSyntaxReason::InvalidByte,
                    format!("disallowed byte 0x{b:02x} at line {cur_line}"),
                ));
            }
        }
    }

    let total_lines = if bytes.is_empty() {
        0usize
    } else if bytes.ends_with(b"\n") {
        newline_count
    } else {
        newline_count + 1
    };

    // Step 2: line cap
    if total_lines > MAX_PLAN_LINES {
        return Err(plan_limit_err(LimitResource::PlanLines, MAX_PLAN_LINES));
    }

    let src = std::str::from_utf8(bytes).map_err(|_| {
        plan_syntax_err(
            1,
            PlanSyntaxReason::InvalidByte,
            "invalid ASCII in .shardplan",
        )
    })?;

    let mut section = Section::NeedVersion;
    let mut has_shard = false;
    let mut default_cfg: Option<RawDefault> = None;
    let mut shards: Vec<RawShard> = Vec::new();
    let mut rules: Vec<RawRule> = Vec::new();
    let mut glob_count: usize = 0;

    let mut last_line_num: u64 = 1;
    for (idx, raw_line) in src.split('\n').enumerate() {
        let line_num = (idx as u64) + 1;
        // Skip empty trailing split after final '\n'
        if idx == newline_count && raw_line.is_empty() && bytes.ends_with(b"\n") {
            continue;
        }
        last_line_num = line_num;

        let no_cr = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let effective = if strip_inline_comments {
            no_cr.split('#').next().unwrap_or("")
        } else if no_cr.trim_start_matches([' ', '\t']).starts_with('#') {
            ""
        } else {
            no_cr
        };

        let tokens: Vec<&str> = effective
            .split([' ', '\t'])
            .filter(|t| !t.is_empty())
            .collect();
        if tokens.is_empty() {
            continue;
        }

        match tokens[0] {
            "version" => {
                if section != Section::NeedVersion {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("unexpected 'version' directive at line {line_num}"),
                    ));
                }
                if tokens.len() < 2 {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("missing version integer at line {line_num}"),
                    ));
                }
                if tokens.len() > 2 {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::UnexpectedToken,
                        format!("unexpected extra token on version line {line_num}"),
                    ));
                }
                let ver = parse_strict_u64(tokens[1]).ok_or_else(|| {
                    let shown = truncate_error_echo(tokens[1]);
                    plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidInteger,
                        format!("invalid version integer '{shown}' at line {line_num}"),
                    )
                })?;
                if ver != 1 {
                    return Err(CompileError::new(
                        ErrorCode::UnsupportedVersion,
                        ErrorStage::ParsePlan,
                        format!("unsupported .shardplan version {ver}"),
                        vec![("version", ContextValue::U64(ver))],
                    ));
                }
                section = Section::AfterVersion;
            }
            "default" => {
                if section != Section::AfterVersion {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'default' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 2 {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("'default' requires at least one key=value at line {line_num}"),
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut def = RawDefault::default();
                for &tok in &tokens[1..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed default token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on default line {line_num}"),
                        ));
                    }
                    match k {
                        "align" => {
                            def.align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid align integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "end_align" => {
                            def.end_align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!(
                                        "invalid end_align integer '{shown}' at line {line_num}"
                                    ),
                                )
                            })?);
                        }
                        "header" => {
                            def.header = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid header integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "budget" => {
                            def.budget = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid budget integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "order" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!(
                                        "invalid order identifier '{shown}' at line {line_num}"
                                    ),
                                ));
                            }
                            def.order = Some(v.to_string());
                        }
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(plan_syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown default key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }
                default_cfg = Some(def);
                section = Section::InShards;
            }
            "shard" => {
                if !matches!(section, Section::AfterVersion | Section::InShards) {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'shard' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 2 {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("missing shard_id on shard line {line_num}"),
                    ));
                }
                let shard_id = tokens[1];
                if !is_valid_shard_id(shard_id) {
                    let shown = truncate_error_echo(shard_id);
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidIdentifier,
                        format!("invalid shard_id '{shown}' at line {line_num}"),
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut raw = RawShard {
                    shard_id: shard_id.to_string(),
                    align: None,
                    end_align: None,
                    header: None,
                    budget: None,
                    order: None,
                };
                for &tok in &tokens[2..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed shard token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on shard line {line_num}"),
                        ));
                    }
                    match k {
                        "budget" => {
                            raw.budget = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid budget integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "header" => {
                            raw.header = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid header integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "align" => {
                            raw.align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid align integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "end_align" => {
                            raw.end_align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!(
                                        "invalid end_align integer '{shown}' at line {line_num}"
                                    ),
                                )
                            })?);
                        }
                        "order" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!(
                                        "invalid order identifier '{shown}' at line {line_num}"
                                    ),
                                ));
                            }
                            raw.order = Some(v.to_string());
                        }
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(plan_syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown shard key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }
                if shards.len() >= MAX_SHARDS {
                    return Err(plan_limit_err(LimitResource::Shards, MAX_SHARDS));
                }
                shards.push(raw);
                has_shard = true;
                section = Section::InShards;
            }
            "assign" => {
                if !((section == Section::InShards && has_shard) || section == Section::InAssigns) {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'assign' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 3 {
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("incomplete assign directive at line {line_num}"),
                    ));
                }
                let sel_tok = tokens[1];
                let selector = if let Some(rest) = sel_tok.strip_prefix("exact:") {
                    if !is_valid_tensor_name(rest) {
                        let shown = truncate_error_echo(rest);
                        return Err(plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::InvalidIdentifier,
                            format!("invalid exact selector '{shown}' at line {line_num}"),
                        ));
                    }
                    Selector::Exact(rest.to_string())
                } else if let Some(rest) = sel_tok.strip_prefix("prefix:") {
                    if !is_valid_prefix(rest) {
                        let shown = truncate_error_echo(rest);
                        return Err(plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::InvalidIdentifier,
                            format!("invalid prefix selector '{shown}' at line {line_num}"),
                        ));
                    }
                    Selector::Prefix(rest.to_string())
                } else if let Some(rest) = sel_tok.strip_prefix("glob:") {
                    validate_glob_pattern(rest).map_err(|reason| {
                        let shown = truncate_error_echo(rest);
                        plan_syntax_err(
                            line_num,
                            reason,
                            format!("invalid glob selector '{shown}' at line {line_num}"),
                        )
                    })?;
                    Selector::Glob(rest.to_string())
                } else {
                    let shown = truncate_error_echo(sel_tok);
                    return Err(plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidIdentifier,
                        format!("invalid selector '{shown}' at line {line_num}"),
                    ));
                };

                let mut seen = BTreeSet::new();
                let mut target_shard: Option<String> = None;
                let mut cast: Option<String> = None;
                let mut align: Option<u64> = None;

                for &tok in &tokens[2..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed assign token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(plan_syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on assign line {line_num}"),
                        ));
                    }
                    match k {
                        "shard" => {
                            if !is_valid_shard_id(v) {
                                let shown = truncate_error_echo(v);
                                return Err(plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid shard_id '{shown}' at line {line_num}"),
                                ));
                            }
                            target_shard = Some(v.to_string());
                        }
                        "cast" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid cast identifier '{shown}' at line {line_num}"),
                                ));
                            }
                            cast = Some(v.to_string());
                        }
                        "align" => {
                            align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                plan_syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid align integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(plan_syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown assign key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }

                let target_shard = target_shard.ok_or_else(|| {
                    plan_syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("assign directive missing required 'shard=' at line {line_num}"),
                    )
                })?;

                if rules.len() >= MAX_RULES {
                    return Err(plan_limit_err(LimitResource::Rules, MAX_RULES));
                }
                if matches!(selector, Selector::Glob(_)) {
                    if glob_count >= MAX_GLOB_RULES {
                        return Err(plan_limit_err(LimitResource::GlobRules, MAX_GLOB_RULES));
                    }
                    glob_count += 1;
                }

                let rule_index = rules.len();
                rules.push(RawRule {
                    rule_index,
                    selector,
                    target_shard,
                    cast,
                    align,
                });
                section = Section::InAssigns;
            }
            other => {
                let shown = truncate_error_echo(other);
                return Err(plan_syntax_err(
                    line_num,
                    PlanSyntaxReason::InvalidSectionOrder,
                    format!("unknown directive '{shown}' at line {line_num}"),
                ));
            }
        }
    }

    if section != Section::InAssigns {
        return Err(plan_syntax_err(
            last_line_num,
            PlanSyntaxReason::UnexpectedEof,
            "unexpected EOF before completing version, shard, and assign sections",
        ));
    }

    Ok(ParsedPlan {
        default: default_cfg,
        shards,
        rules,
    })
}
