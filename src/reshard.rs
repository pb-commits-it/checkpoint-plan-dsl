use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::align_up_checked;
use crate::emit::truncate_error_echo;
use crate::limits::{
    DEFAULT_ALIGN_BYTES, DEFAULT_HEADER_BYTES, MAX_ALIGN_BYTES, MAX_GLOB_RULES, MAX_HEADER_BYTES,
    MAX_PLAN_LINES, MAX_RESHARD_SLICES, MAX_RULES, MAX_SHAPE_DIMS, MAX_SHARDS, MAX_SLICE_NAME_LEN,
};
use crate::model::{
    CompileError, CompiledReshardPlan, ContextValue, DType, ErrorCode, ErrorStage, LimitResource,
    OrderMode, PlanSyntaxReason, RawDefault, RawTensorInput, ReshardShardLayout, ReshardStrategy,
    ReshardSummary, ReshardVerifyReceipt, ReshardedTensorPlacement, Selector, SplitDivMode,
    TopologySpec, ValidatedTensor, VerifyCheck,
};
use crate::parse_plan::{
    glob_match, is_valid_ident, is_valid_prefix, is_valid_tensor_name, parse_strict_u64,
    validate_glob_pattern,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawRankOverride {
    pp: u64,
    tp: u64,
    ep: u64,
    align: Option<u64>,
    end_align: Option<u64>,
    header: Option<u64>,
    budget: Option<u64>,
    order: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpertSelector {
    Static(u64),
    Segment(u64),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawReshardRule {
    rule_index: usize,
    selector: Selector,
    pp: u64,
    strategy: ReshardStrategy,
    axis: Option<u64>,
    div: SplitDivMode,
    experts: Option<u64>,
    expert_sel: Option<ExpertSelector>,
    cast: Option<String>,
    align: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedReshardSpec {
    topology: TopologySpec,
    default: Option<RawDefault>,
    ranks: Vec<RawRankOverride>,
    rules: Vec<RawReshardRule>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RankShardConfig {
    shard_id: String,
    pp_rank: u64,
    tp_rank: u64,
    ep_rank: u64,
    align_bytes: u64,
    end_align_bytes: u64,
    header_bytes: u64,
    budget_bytes: u64,
    order: OrderMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ValidatedReshardRule {
    rule_index: usize,
    selector: Selector,
    pp: u64,
    strategy: ReshardStrategy,
    axis: Option<u64>,
    div: SplitDivMode,
    experts: Option<u64>,
    expert_sel: Option<ExpertSelector>,
    cast: Option<DType>,
    align: Option<u64>,
}

pub(crate) struct ValidatedReshardDefs {
    topology: TopologySpec,
    shards: BTreeMap<String, RankShardConfig>,
    rules: Vec<ValidatedReshardRule>,
    tensors: Vec<ValidatedTensor>,
}

pub(crate) fn canonical_rank_shard_id(pp: u64, tp: u64, ep: u64) -> String {
    format!("pp{pp:04}-tp{tp:04}-ep{ep:04}")
}

pub(crate) fn canonical_slice_name(source_tensor: &str, pp: u64, tp: u64, ep: u64) -> String {
    format!("{source_tensor}:pp{pp:04}.tp{tp:04}.ep{ep:04}")
}

fn is_valid_align(v: u64) -> bool {
    (1..=MAX_ALIGN_BYTES).contains(&v) && v.is_power_of_two()
}

fn syntax_err(line: u64, reason: PlanSyntaxReason, msg: impl Into<String>) -> CompileError {
    CompileError::new(
        ErrorCode::PlanSyntax,
        ErrorStage::ParseReshard,
        msg,
        vec![
            ("line", ContextValue::U64(line)),
            ("reason", ContextValue::Str(reason.as_str().to_string())),
        ],
    )
}

fn limit_err(stage: ErrorStage, resource: LimitResource, limit: u64) -> CompileError {
    CompileError::new(
        ErrorCode::LimitExceeded,
        stage,
        format!(
            "reshard spec exceeded {} limit of {}",
            resource.as_str(),
            limit
        ),
        vec![
            ("resource", ContextValue::Str(resource.as_str().to_string())),
            ("limit", ContextValue::U64(limit)),
        ],
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Section {
    NeedVersion,
    NeedTopology,
    AfterTopology,
    InRanks,
    InReshards,
}

pub(crate) fn parse_reshard_bytes(bytes: &[u8]) -> Result<ParsedReshardSpec, CompileError> {
    let mut cur_line: u64 = 1;
    let mut i = 0usize;
    let mut newline_count: usize = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            0x20..=0x7E | b'\t' => i += 1,
            b'\n' => {
                newline_count += 1;
                cur_line += 1;
                i += 1;
            }
            b'\r' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    newline_count += 1;
                    cur_line += 1;
                    i += 2;
                } else {
                    return Err(syntax_err(
                        cur_line,
                        PlanSyntaxReason::InvalidByte,
                        format!("bare CR byte at line {cur_line}"),
                    ));
                }
            }
            _ => {
                return Err(syntax_err(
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

    if total_lines > MAX_PLAN_LINES {
        return Err(limit_err(
            ErrorStage::ParseReshard,
            LimitResource::PlanLines,
            MAX_PLAN_LINES as u64,
        ));
    }

    let src = std::str::from_utf8(bytes).map_err(|_| {
        syntax_err(
            1,
            PlanSyntaxReason::InvalidByte,
            "invalid ASCII in .reshard",
        )
    })?;

    let mut section = Section::NeedVersion;
    let mut topology: Option<TopologySpec> = None;
    let mut default_cfg: Option<RawDefault> = None;
    let mut ranks: Vec<RawRankOverride> = Vec::new();
    let mut rules: Vec<RawReshardRule> = Vec::new();
    let mut glob_count: usize = 0;

    let mut last_line_num: u64 = 1;
    for (idx, raw_line) in src.split('\n').enumerate() {
        let line_num = (idx as u64) + 1;
        if idx == newline_count && raw_line.is_empty() && bytes.ends_with(b"\n") {
            continue;
        }
        last_line_num = line_num;

        let no_cr = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let effective = no_cr.split('#').next().unwrap_or("");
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
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("unexpected 'version' directive at line {line_num}"),
                    ));
                }
                if tokens.len() < 2 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("missing version integer at line {line_num}"),
                    ));
                }
                if tokens.len() > 2 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::UnexpectedToken,
                        format!("unexpected extra token on version line {line_num}"),
                    ));
                }
                let ver = parse_strict_u64(tokens[1]).ok_or_else(|| {
                    let shown = truncate_error_echo(tokens[1]);
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidInteger,
                        format!("invalid version integer '{shown}' at line {line_num}"),
                    )
                })?;
                if ver != 1 {
                    return Err(CompileError::new(
                        ErrorCode::UnsupportedVersion,
                        ErrorStage::ParseReshard,
                        format!("unsupported .reshard version {ver}"),
                        vec![("version", ContextValue::U64(ver))],
                    ));
                }
                section = Section::NeedTopology;
            }
            "topology" => {
                if section != Section::NeedTopology {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'topology' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 2 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("'topology' requires pp, tp, ep at line {line_num}"),
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut pp = None;
                let mut tp = None;
                let mut ep = None;
                for &tok in &tokens[1..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed topology token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on topology line {line_num}"),
                        ));
                    }
                    let val = parse_strict_u64(v).ok_or_else(|| {
                        let shown = truncate_error_echo(v);
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::InvalidInteger,
                            format!("invalid topology integer '{shown}' at line {line_num}"),
                        )
                    })?;
                    match k {
                        "pp" => pp = Some(val),
                        "tp" => tp = Some(val),
                        "ep" => ep = Some(val),
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown topology key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }
                let (Some(pp), Some(tp), Some(ep)) = (pp, tp, ep) else {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("'topology' requires pp, tp, and ep keys at line {line_num}"),
                    ));
                };
                topology = Some(TopologySpec { pp, tp, ep });
                section = Section::AfterTopology;
            }
            "default" => {
                if section != Section::AfterTopology {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'default' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 2 {
                    return Err(syntax_err(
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
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed default token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on default line {line_num}"),
                        ));
                    }
                    match k {
                        "align" => {
                            def.align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid align integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "end_align" => {
                            def.end_align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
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
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid header integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "budget" => {
                            def.budget = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid budget integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "order" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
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
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown default key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }
                default_cfg = Some(def);
                section = Section::InRanks;
            }
            "rank" => {
                if !matches!(section, Section::AfterTopology | Section::InRanks) {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'rank' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 4 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("'rank' requires pp, tp, ep keys at line {line_num}"),
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut pp = None;
                let mut tp = None;
                let mut ep = None;
                let mut align = None;
                let mut end_align = None;
                let mut header = None;
                let mut budget = None;
                let mut order = None;
                for &tok in &tokens[1..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed rank token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on rank line {line_num}"),
                        ));
                    }
                    match k {
                        "pp" => {
                            pp = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid pp integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "tp" => {
                            tp = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid tp integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "ep" => {
                            ep = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid ep integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "align" => {
                            align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid align integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "end_align" => {
                            end_align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!(
                                        "invalid end_align integer '{shown}' at line {line_num}"
                                    ),
                                )
                            })?);
                        }
                        "header" => {
                            header = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid header integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "budget" => {
                            budget = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid budget integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "order" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!(
                                        "invalid order identifier '{shown}' at line {line_num}"
                                    ),
                                ));
                            }
                            order = Some(v.to_string());
                        }
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown rank key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }
                let (Some(pp), Some(tp), Some(ep)) = (pp, tp, ep) else {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("'rank' requires pp, tp, and ep keys at line {line_num}"),
                    ));
                };
                if ranks.len() >= MAX_SHARDS {
                    return Err(limit_err(
                        ErrorStage::ParseReshard,
                        LimitResource::Shards,
                        MAX_SHARDS as u64,
                    ));
                }
                ranks.push(RawRankOverride {
                    pp,
                    tp,
                    ep,
                    align,
                    end_align,
                    header,
                    budget,
                    order,
                });
                section = Section::InRanks;
            }
            "reshard" => {
                if !matches!(
                    section,
                    Section::AfterTopology | Section::InRanks | Section::InReshards
                ) {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'reshard' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 4 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("incomplete reshard directive at line {line_num}"),
                    ));
                }

                let sel_tok = tokens[1];
                let selector = if let Some(rest) = sel_tok.strip_prefix("exact:") {
                    if !is_valid_tensor_name(rest) {
                        let shown = truncate_error_echo(rest);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::InvalidIdentifier,
                            format!("invalid exact selector '{shown}' at line {line_num}"),
                        ));
                    }
                    Selector::Exact(rest.to_string())
                } else if let Some(rest) = sel_tok.strip_prefix("prefix:") {
                    if !is_valid_prefix(rest) {
                        let shown = truncate_error_echo(rest);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::InvalidIdentifier,
                            format!("invalid prefix selector '{shown}' at line {line_num}"),
                        ));
                    }
                    Selector::Prefix(rest.to_string())
                } else if let Some(rest) = sel_tok.strip_prefix("glob:") {
                    validate_glob_pattern(rest).map_err(|reason| {
                        let shown = truncate_error_echo(rest);
                        syntax_err(
                            line_num,
                            reason,
                            format!("invalid glob selector '{shown}' at line {line_num}"),
                        )
                    })?;
                    Selector::Glob(rest.to_string())
                } else {
                    let shown = truncate_error_echo(sel_tok);
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidIdentifier,
                        format!("invalid selector '{shown}' at line {line_num}"),
                    ));
                };

                let mut seen = BTreeSet::new();
                let mut pp: Option<u64> = None;
                let mut strategy: Option<ReshardStrategy> = None;
                let mut axis: Option<u64> = None;
                let mut div: Option<SplitDivMode> = None;
                let mut experts: Option<u64> = None;
                let mut expert: Option<u64> = None;
                let mut expert_segment: Option<u64> = None;
                let mut cast: Option<String> = None;
                let mut align: Option<u64> = None;

                for &tok in &tokens[2..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed reshard token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on reshard line {line_num}"),
                        ));
                    }
                    match k {
                        "pp" => {
                            pp = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid pp integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "strategy" => {
                            strategy = Some(ReshardStrategy::parse_str(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid strategy '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "axis" => {
                            axis = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid axis integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "div" => {
                            div = Some(SplitDivMode::parse_str(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid div mode '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "experts" => {
                            experts = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid experts integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "expert" => {
                            expert = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid expert integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "expert_segment" => {
                            expert_segment = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!(
                                        "invalid expert_segment integer '{shown}' at line {line_num}"
                                    ),
                                )
                            })?);
                        }
                        "cast" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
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
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid align integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown reshard key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }

                let pp = pp.ok_or_else(|| {
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("reshard directive missing required 'pp=' at line {line_num}"),
                    )
                })?;
                let strategy = strategy.ok_or_else(|| {
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!(
                            "reshard directive missing required 'strategy=' at line {line_num}"
                        ),
                    )
                })?;

                // Exact strategy key matrix validation
                let expert_sel = match strategy {
                    ReshardStrategy::Replicate => {
                        if axis.is_some()
                            || div.is_some()
                            || experts.is_some()
                            || expert.is_some()
                            || expert_segment.is_some()
                        {
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!(
                                    "strategy 'replicate' forbids axis/div/experts/expert/expert_segment at line {line_num}"
                                ),
                            ));
                        }
                        None
                    }
                    ReshardStrategy::TpSplit => {
                        if experts.is_some() || expert.is_some() || expert_segment.is_some() {
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!(
                                    "strategy 'tp_split' forbids experts/expert/expert_segment at line {line_num}"
                                ),
                            ));
                        }
                        if axis.is_none() {
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::MissingRequiredKey,
                                format!("strategy 'tp_split' requires 'axis=' at line {line_num}"),
                            ));
                        }
                        None
                    }
                    ReshardStrategy::MoeExpert => {
                        if axis.is_some() || div.is_some() {
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!(
                                    "strategy 'moe_expert' forbids axis/div at line {line_num}"
                                ),
                            ));
                        }
                        if experts.is_none() {
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::MissingRequiredKey,
                                format!(
                                    "strategy 'moe_expert' requires 'experts=' at line {line_num}"
                                ),
                            ));
                        }
                        match (expert, expert_segment) {
                            (Some(id), None) => Some(ExpertSelector::Static(id)),
                            (None, Some(seg)) => Some(ExpertSelector::Segment(seg)),
                            (Some(_), Some(_)) => {
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::UnexpectedToken,
                                    format!(
                                        "cannot specify both 'expert=' and 'expert_segment=' at line {line_num}"
                                    ),
                                ));
                            }
                            (None, None) => {
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::MissingRequiredKey,
                                    format!(
                                        "strategy 'moe_expert' requires 'expert=' or 'expert_segment=' at line {line_num}"
                                    ),
                                ));
                            }
                        }
                    }
                    ReshardStrategy::MoeSplit => {
                        if axis.is_none() {
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::MissingRequiredKey,
                                format!("strategy 'moe_split' requires 'axis=' at line {line_num}"),
                            ));
                        }
                        if experts.is_none() {
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::MissingRequiredKey,
                                format!(
                                    "strategy 'moe_split' requires 'experts=' at line {line_num}"
                                ),
                            ));
                        }
                        match (expert, expert_segment) {
                            (Some(id), None) => Some(ExpertSelector::Static(id)),
                            (None, Some(seg)) => Some(ExpertSelector::Segment(seg)),
                            (Some(_), Some(_)) => {
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::UnexpectedToken,
                                    format!(
                                        "cannot specify both 'expert=' and 'expert_segment=' at line {line_num}"
                                    ),
                                ));
                            }
                            (None, None) => {
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::MissingRequiredKey,
                                    format!(
                                        "strategy 'moe_split' requires 'expert=' or 'expert_segment=' at line {line_num}"
                                    ),
                                ));
                            }
                        }
                    }
                };

                if rules.len() >= MAX_RULES {
                    return Err(limit_err(
                        ErrorStage::ParseReshard,
                        LimitResource::Rules,
                        MAX_RULES as u64,
                    ));
                }
                if matches!(selector, Selector::Glob(_)) {
                    if glob_count >= MAX_GLOB_RULES {
                        return Err(limit_err(
                            ErrorStage::ParseReshard,
                            LimitResource::GlobRules,
                            MAX_GLOB_RULES as u64,
                        ));
                    }
                    glob_count += 1;
                }

                let rule_index = rules.len();
                rules.push(RawReshardRule {
                    rule_index,
                    selector,
                    pp,
                    strategy,
                    axis,
                    div: div.unwrap_or(SplitDivMode::Even),
                    experts,
                    expert_sel,
                    cast,
                    align,
                });
                section = Section::InReshards;
            }
            other => {
                let shown = truncate_error_echo(other);
                return Err(syntax_err(
                    line_num,
                    PlanSyntaxReason::InvalidSectionOrder,
                    format!("unknown directive '{shown}' at line {line_num}"),
                ));
            }
        }
    }

    if section != Section::InReshards {
        return Err(syntax_err(
            last_line_num,
            PlanSyntaxReason::UnexpectedEof,
            "unexpected EOF before completing version, topology, and reshard sections",
        ));
    }

    Ok(ParsedReshardSpec {
        topology: topology.unwrap(),
        default: default_cfg,
        ranks,
        rules,
    })
}

pub(crate) fn validate_reshard_defs(
    parsed: &ParsedReshardSpec,
    raw_tensors: &[RawTensorInput],
) -> Result<ValidatedReshardDefs, CompileError> {
    let topo = parsed.topology;
    // Exact topology validation precedence: zero -> overflow -> > MAX_SHARDS
    if topo.pp == 0 || topo.tp == 0 || topo.ep == 0 {
        return Err(CompileError::new(
            ErrorCode::InvalidTopology,
            ErrorStage::Reshard,
            format!(
                "topology degrees must all be >= 1 (got pp={}, tp={}, ep={})",
                topo.pp, topo.tp, topo.ep
            ),
            vec![
                ("pp", ContextValue::U64(topo.pp)),
                ("tp", ContextValue::U64(topo.tp)),
                ("ep", ContextValue::U64(topo.ep)),
            ],
        ));
    }
    let total_ranks = topo
        .pp
        .checked_mul(topo.tp)
        .and_then(|x| x.checked_mul(topo.ep))
        .ok_or_else(|| {
            CompileError::new(
                ErrorCode::IntOverflow,
                ErrorStage::Reshard,
                "topology rank product overflowed u64",
                vec![(
                    "operation",
                    ContextValue::Str("reshard_topology_product".to_string()),
                )],
            )
        })?;
    if total_ranks > MAX_SHARDS as u64 {
        return Err(limit_err(
            ErrorStage::Reshard,
            LimitResource::Shards,
            MAX_SHARDS as u64,
        ));
    }

    // Validate defaults
    let mut def_align: Option<u64> = None;
    let mut def_end_align: Option<u64> = None;
    let mut def_header: Option<u64> = None;
    let mut def_budget: Option<u64> = None;
    let mut def_order: Option<OrderMode> = None;

    if let Some(ref d) = parsed.default {
        if let Some(a) = d.align {
            if !is_valid_align(a) {
                return Err(CompileError::new(
                    ErrorCode::InvalidAlign,
                    ErrorStage::ValidateDefs,
                    format!("invalid default align {a}"),
                    vec![
                        ("scope", ContextValue::Str("default".to_string())),
                        ("align", ContextValue::U64(a)),
                    ],
                ));
            }
            def_align = Some(a);
        }
        if let Some(ea) = d.end_align {
            if !is_valid_align(ea) {
                return Err(CompileError::new(
                    ErrorCode::InvalidAlign,
                    ErrorStage::ValidateDefs,
                    format!("invalid default end_align {ea}"),
                    vec![
                        ("scope", ContextValue::Str("default".to_string())),
                        ("align", ContextValue::U64(ea)),
                    ],
                ));
            }
            def_end_align = Some(ea);
        }
        if let Some(h) = d.header {
            if h > MAX_HEADER_BYTES {
                return Err(CompileError::new(
                    ErrorCode::InvalidHeader,
                    ErrorStage::ValidateDefs,
                    format!("invalid default header {h}"),
                    vec![
                        ("scope", ContextValue::Str("default".to_string())),
                        ("header", ContextValue::U64(h)),
                    ],
                ));
            }
            def_header = Some(h);
        }
        if let Some(b) = d.budget {
            if b == 0 {
                return Err(CompileError::new(
                    ErrorCode::InvalidBudget,
                    ErrorStage::ValidateDefs,
                    "default budget must be >= 1",
                    vec![
                        ("scope", ContextValue::Str("default".to_string())),
                        ("budget", ContextValue::U64(b)),
                    ],
                ));
            }
            def_budget = Some(b);
        }
        if let Some(ref ord_s) = d.order {
            let ord = OrderMode::parse_str(ord_s).ok_or_else(|| {
                CompileError::new(
                    ErrorCode::InvalidOrder,
                    ErrorStage::ValidateDefs,
                    format!("invalid default order '{ord_s}'"),
                    vec![
                        ("scope", ContextValue::Str("default".to_string())),
                        ("order", ContextValue::Str(ord_s.clone())),
                    ],
                )
            })?;
            def_order = Some(ord);
        }
    }

    // Validate rank overrides
    let mut rank_overrides: BTreeMap<(u64, u64, u64), &RawRankOverride> = BTreeMap::new();
    for raw in &parsed.ranks {
        if raw.pp >= topo.pp || raw.tp >= topo.tp || raw.ep >= topo.ep {
            return Err(CompileError::new(
                ErrorCode::InvalidTopology,
                ErrorStage::Reshard,
                format!(
                    "rank override (pp={}, tp={}, ep={}) out of bounds for topology ({}, {}, {})",
                    raw.pp, raw.tp, raw.ep, topo.pp, topo.tp, topo.ep
                ),
                vec![
                    ("pp", ContextValue::U64(raw.pp)),
                    ("tp", ContextValue::U64(raw.tp)),
                    ("ep", ContextValue::U64(raw.ep)),
                ],
            ));
        }
        let sid = canonical_rank_shard_id(raw.pp, raw.tp, raw.ep);
        if rank_overrides
            .insert((raw.pp, raw.tp, raw.ep), raw)
            .is_some()
        {
            return Err(CompileError::new(
                ErrorCode::DuplicateShard,
                ErrorStage::Reshard,
                format!("duplicate rank override for '{sid}'"),
                vec![("shard_id", ContextValue::Str(sid))],
            ));
        }
        if let Some(a) = raw.align {
            if !is_valid_align(a) {
                return Err(CompileError::new(
                    ErrorCode::InvalidAlign,
                    ErrorStage::ValidateDefs,
                    format!("invalid shard '{sid}' align {a}"),
                    vec![
                        ("shard_id", ContextValue::Str(sid)),
                        ("align", ContextValue::U64(a)),
                    ],
                ));
            }
        }
        if let Some(ea) = raw.end_align {
            if !is_valid_align(ea) {
                return Err(CompileError::new(
                    ErrorCode::InvalidAlign,
                    ErrorStage::ValidateDefs,
                    format!("invalid shard '{sid}' end_align {ea}"),
                    vec![
                        ("shard_id", ContextValue::Str(sid)),
                        ("align", ContextValue::U64(ea)),
                    ],
                ));
            }
        }
        if let Some(h) = raw.header {
            if h > MAX_HEADER_BYTES {
                return Err(CompileError::new(
                    ErrorCode::InvalidHeader,
                    ErrorStage::ValidateDefs,
                    format!("invalid shard '{sid}' header {h}"),
                    vec![
                        ("shard_id", ContextValue::Str(sid)),
                        ("header", ContextValue::U64(h)),
                    ],
                ));
            }
        }
        if let Some(b) = raw.budget {
            if b == 0 {
                return Err(CompileError::new(
                    ErrorCode::InvalidBudget,
                    ErrorStage::ValidateDefs,
                    format!("shard '{sid}' budget must be >= 1"),
                    vec![
                        ("shard_id", ContextValue::Str(sid)),
                        ("budget", ContextValue::U64(b)),
                    ],
                ));
            }
        }
        if let Some(ref ord_s) = raw.order {
            if OrderMode::parse_str(ord_s).is_none() {
                return Err(CompileError::new(
                    ErrorCode::InvalidOrder,
                    ErrorStage::ValidateDefs,
                    format!("invalid shard '{sid}' order '{ord_s}'"),
                    vec![
                        ("shard_id", ContextValue::Str(sid)),
                        ("order", ContextValue::Str(ord_s.clone())),
                    ],
                ));
            }
        }
    }

    // Materialize canonical rank configs
    let mut shards: BTreeMap<String, RankShardConfig> = BTreeMap::new();
    for p in 0..topo.pp {
        for t in 0..topo.tp {
            for e in 0..topo.ep {
                let sid = canonical_rank_shard_id(p, t, e);
                let ov = rank_overrides.get(&(p, t, e)).copied();
                let resolved_budget =
                    ov.and_then(|r| r.budget).or(def_budget).ok_or_else(|| {
                        CompileError::new(
                            ErrorCode::MissingBudget,
                            ErrorStage::ValidateDefs,
                            format!("shard '{sid}' has no resolved budget"),
                            vec![("shard_id", ContextValue::Str(sid.clone()))],
                        )
                    })?;
                let resolved_align = ov
                    .and_then(|r| r.align)
                    .or(def_align)
                    .unwrap_or(DEFAULT_ALIGN_BYTES);
                let resolved_end_align = ov
                    .and_then(|r| r.end_align)
                    .or(def_end_align)
                    .unwrap_or(resolved_align);
                let resolved_header = ov
                    .and_then(|r| r.header)
                    .or(def_header)
                    .unwrap_or(DEFAULT_HEADER_BYTES);
                let resolved_order = ov
                    .and_then(|r| r.order.as_deref())
                    .and_then(OrderMode::parse_str)
                    .or(def_order)
                    .unwrap_or(OrderMode::NameAsc);
                shards.insert(
                    sid.clone(),
                    RankShardConfig {
                        shard_id: sid,
                        pp_rank: p,
                        tp_rank: t,
                        ep_rank: e,
                        align_bytes: resolved_align,
                        end_align_bytes: resolved_end_align,
                        header_bytes: resolved_header,
                        budget_bytes: resolved_budget,
                        order: resolved_order,
                    },
                );
            }
        }
    }

    // Validate reshard rules
    let mut rules: Vec<ValidatedReshardRule> = Vec::with_capacity(parsed.rules.len());
    for raw in &parsed.rules {
        if raw.pp >= topo.pp {
            return Err(CompileError::new(
                ErrorCode::InvalidTopology,
                ErrorStage::Reshard,
                format!(
                    "rule {} targets pp={} outside topology pp={}",
                    raw.rule_index, raw.pp, topo.pp
                ),
                vec![
                    ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                    ("pp", ContextValue::U64(raw.pp)),
                    ("topology_pp", ContextValue::U64(topo.pp)),
                ],
            ));
        }
        let cast = match raw.cast {
            Some(ref dt_s) => {
                let dt = DType::parse_str(dt_s).ok_or_else(|| {
                    CompileError::new(
                        ErrorCode::InvalidDtype,
                        ErrorStage::ValidateDefs,
                        format!("rule {} has unknown cast dtype '{dt_s}'", raw.rule_index),
                        vec![
                            ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                            ("dtype", ContextValue::Str(dt_s.clone())),
                        ],
                    )
                })?;
                Some(dt)
            }
            None => None,
        };
        if let Some(a) = raw.align {
            if !is_valid_align(a) {
                return Err(CompileError::new(
                    ErrorCode::InvalidAlign,
                    ErrorStage::ValidateDefs,
                    format!("rule {} has invalid align {a}", raw.rule_index),
                    vec![
                        ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                        ("align", ContextValue::U64(a)),
                    ],
                ));
            }
        }
        if let Some(experts) = raw.experts {
            if experts == 0 || experts % topo.ep != 0 {
                return Err(CompileError::new(
                    ErrorCode::InvalidExpertId,
                    ErrorStage::Reshard,
                    format!(
                        "rule {} experts={} must be >= 1 and divisible by ep={}",
                        raw.rule_index, experts, topo.ep
                    ),
                    vec![
                        ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                        ("experts", ContextValue::U64(experts)),
                        ("topology_ep", ContextValue::U64(topo.ep)),
                    ],
                ));
            }
            if let Some(ExpertSelector::Static(id)) = raw.expert_sel {
                if id >= experts {
                    return Err(CompileError::new(
                        ErrorCode::InvalidExpertId,
                        ErrorStage::Reshard,
                        format!(
                            "rule {} static expert={} out of range for experts={}",
                            raw.rule_index, id, experts
                        ),
                        vec![
                            ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                            ("expert_id", ContextValue::U64(id)),
                            ("experts", ContextValue::U64(experts)),
                        ],
                    ));
                }
            }
        }

        rules.push(ValidatedReshardRule {
            rule_index: raw.rule_index,
            selector: raw.selector.clone(),
            pp: raw.pp,
            strategy: raw.strategy,
            axis: raw.axis,
            div: raw.div,
            experts: raw.experts,
            expert_sel: raw.expert_sel,
            cast,
            align: raw.align,
        });
    }

    // Validate inventory tensors
    if raw_tensors.is_empty() {
        return Err(CompileError::new(
            ErrorCode::EmptyInventory,
            ErrorStage::ValidateDefs,
            "tensor inventory is empty",
            vec![],
        ));
    }

    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut tensors: Vec<ValidatedTensor> = Vec::with_capacity(raw_tensors.len());
    for raw in raw_tensors {
        if !seen_names.insert(raw.name.as_str()) {
            return Err(CompileError::new(
                ErrorCode::DuplicateTensor,
                ErrorStage::ValidateDefs,
                format!("duplicate tensor name '{}'", raw.name),
                vec![("tensor", ContextValue::Str(raw.name.clone()))],
            ));
        }
        let src_dtype = DType::parse_str(&raw.dtype).ok_or_else(|| {
            CompileError::new(
                ErrorCode::InvalidDtype,
                ErrorStage::ValidateDefs,
                format!("tensor '{}' has unknown dtype '{}'", raw.name, raw.dtype),
                vec![
                    ("tensor", ContextValue::Str(raw.name.clone())),
                    ("dtype", ContextValue::Str(raw.dtype.clone())),
                ],
            )
        })?;
        if raw.shape.len() > MAX_SHAPE_DIMS || raw.shape.contains(&0) {
            return Err(CompileError::new(
                ErrorCode::InvalidShape,
                ErrorStage::ValidateDefs,
                format!("tensor '{}' has invalid shape", raw.name),
                vec![("tensor", ContextValue::Str(raw.name.clone()))],
            ));
        }
        let mut elem_count = 1u64;
        for &d in &raw.shape {
            elem_count = elem_count.checked_mul(d).ok_or_else(|| {
                CompileError::new(
                    ErrorCode::IntOverflow,
                    ErrorStage::ValidateDefs,
                    format!("tensor '{}' elem_count overflow", raw.name),
                    vec![
                        ("tensor", ContextValue::Str(raw.name.clone())),
                        ("operation", ContextValue::Str("elem_count".to_string())),
                    ],
                )
            })?;
        }
        let src_bytes = elem_count
            .checked_mul(src_dtype.byte_size())
            .ok_or_else(|| {
                CompileError::new(
                    ErrorCode::IntOverflow,
                    ErrorStage::ValidateDefs,
                    format!("tensor '{}' src_bytes overflow", raw.name),
                    vec![
                        ("tensor", ContextValue::Str(raw.name.clone())),
                        ("operation", ContextValue::Str("src_bytes".to_string())),
                    ],
                )
            })?;
        tensors.push(ValidatedTensor {
            name: raw.name.clone(),
            src_dtype,
            shape: raw.shape.clone(),
            elem_count,
            src_bytes,
        });
    }

    Ok(ValidatedReshardDefs {
        topology: topo,
        shards,
        rules,
        tensors,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MatchState {
    None,
    One(usize),
    Multiple,
}

fn selector_matches(selector: &Selector, name: &str) -> bool {
    match selector {
        Selector::Exact(target) => name == target.as_str(),
        Selector::Prefix(prefix) => name.starts_with(prefix.as_str()),
        Selector::Glob(pat) => glob_match(pat, name),
    }
}

fn resolve_expert_id(
    rule: &ValidatedReshardRule,
    tensor_name: &str,
) -> Result<(u64, u64), CompileError> {
    let experts = rule.experts.expect("MoE rule has experts");
    let sel = rule.expert_sel.expect("MoE rule has expert selector");
    let expert_id = match sel {
        ExpertSelector::Static(id) => id,
        ExpertSelector::Segment(seg_idx) => {
            let seg_usize = usize::try_from(seg_idx).ok();
            let seg_str = seg_usize.and_then(|idx| tensor_name.split('.').nth(idx));
            let parsed = seg_str.and_then(parse_strict_u64);
            match parsed {
                Some(id) if id < experts => id,
                _ => {
                    return Err(CompileError::new(
                        ErrorCode::InvalidExpertId,
                        ErrorStage::Reshard,
                        format!(
                            "rule {} could not resolve valid expert_id (< {}) from segment {} of '{}'",
                            rule.rule_index, experts, seg_idx, tensor_name
                        ),
                        vec![
                            ("rule_index", ContextValue::U64(rule.rule_index as u64)),
                            ("tensor", ContextValue::Str(tensor_name.to_string())),
                        ],
                    ));
                }
            }
        }
    };
    if expert_id >= experts {
        return Err(CompileError::new(
            ErrorCode::InvalidExpertId,
            ErrorStage::Reshard,
            format!(
                "rule {} resolved expert_id={} >= experts={} for '{}'",
                rule.rule_index, expert_id, experts, tensor_name
            ),
            vec![
                ("rule_index", ContextValue::U64(rule.rule_index as u64)),
                ("tensor", ContextValue::Str(tensor_name.to_string())),
            ],
        ));
    }
    Ok((expert_id, experts))
}

fn compute_tp_slice_interval(dim: u64, tp: u64, t_rank: u64, div: SplitDivMode) -> (u64, u64) {
    match div {
        SplitDivMode::Even => {
            let width = dim / tp;
            let start = t_rank * width;
            (start, start + width)
        }
        SplitDivMode::Balanced => {
            let base = dim / tp;
            let rem = dim % tp;
            let width = base + u64::from(t_rank < rem);
            let start = t_rank * base + t_rank.min(rem);
            (start, start + width)
        }
    }
}

fn layout_slice_overflow(
    shard_id: &str,
    slice_name: &str,
    operation: &'static str,
) -> CompileError {
    CompileError::new(
        ErrorCode::IntOverflow,
        ErrorStage::Layout,
        format!("shard '{shard_id}' slice '{slice_name}' overflow during {operation}"),
        vec![
            ("shard_id", ContextValue::Str(shard_id.to_string())),
            ("tensor", ContextValue::Str(slice_name.to_string())),
            ("operation", ContextValue::Str(operation.to_string())),
        ],
    )
}

fn layout_shard_overflow(shard_id: &str, operation: &'static str) -> CompileError {
    CompileError::new(
        ErrorCode::IntOverflow,
        ErrorStage::Layout,
        format!("shard '{shard_id}' overflow during {operation}"),
        vec![
            ("shard_id", ContextValue::Str(shard_id.to_string())),
            ("operation", ContextValue::Str(operation.to_string())),
        ],
    )
}

fn summary_overflow(operation: &'static str) -> CompileError {
    CompileError::new(
        ErrorCode::IntOverflow,
        ErrorStage::Layout,
        format!("global reshard summary overflow during {operation}"),
        vec![("operation", ContextValue::Str(operation.to_string()))],
    )
}

pub(crate) fn compile_reshard_validated(
    defs: &ValidatedReshardDefs,
) -> Result<CompiledReshardPlan, CompileError> {
    let topo = defs.topology;

    // ---------------- Stage 5: Bijection (O(N + R) memory) ----------------
    let mut sorted_tensors: Vec<(&str, usize)> = defs
        .tensors
        .iter()
        .enumerate()
        .map(|(idx, t)| (t.name.as_str(), idx))
        .collect();
    sorted_tensors.sort_by(|a, b| a.0.cmp(b.0));

    for rule in &defs.rules {
        if let Selector::Exact(ref target) = rule.selector {
            if sorted_tensors
                .binary_search_by_key(&target.as_str(), |&(name, _)| name)
                .is_err()
            {
                return Err(CompileError::new(
                    ErrorCode::UnknownTensor,
                    ErrorStage::Bijection,
                    format!(
                        "rule {} exact selector '{}' does not exist in inventory",
                        rule.rule_index, target
                    ),
                    vec![
                        ("rule_index", ContextValue::U64(rule.rule_index as u64)),
                        ("tensor", ContextValue::Str(target.clone())),
                    ],
                ));
            }
        }
    }

    let mut match_state: Vec<MatchState> = vec![MatchState::None; sorted_tensors.len()];
    let mut rule_hits: Vec<usize> = vec![0; defs.rules.len()];
    let mut earliest_multi: usize = sorted_tensors.len();

    for rule in &defs.rules {
        if earliest_multi == 0 {
            break;
        }
        let limit = earliest_multi;

        let mut record = |pos: usize| -> bool {
            match match_state[pos] {
                MatchState::None => {
                    match_state[pos] = MatchState::One(rule.rule_index);
                    rule_hits[rule.rule_index] += 1;
                    false
                }
                MatchState::One(_) => {
                    match_state[pos] = MatchState::Multiple;
                    rule_hits[rule.rule_index] += 1;
                    if pos < earliest_multi {
                        earliest_multi = pos;
                    }
                    true
                }
                MatchState::Multiple => {
                    rule_hits[rule.rule_index] += 1;
                    true
                }
            }
        };

        match &rule.selector {
            Selector::Exact(name) => {
                let Ok(pos) = sorted_tensors
                    .binary_search_by_key(&name.as_str(), |&(tensor_name, _)| tensor_name)
                else {
                    unreachable!("exact selectors were pre-validated");
                };
                if pos < limit {
                    let _ = record(pos);
                }
            }
            Selector::Prefix(prefix) => {
                let start = sorted_tensors.partition_point(|&(name, _)| name < prefix.as_str());
                if start < limit {
                    for (offset, &(name, _)) in sorted_tensors[start..limit].iter().enumerate() {
                        if !name.starts_with(prefix.as_str()) {
                            break;
                        }
                        if record(start + offset) {
                            break;
                        }
                    }
                }
            }
            Selector::Glob(pat) => {
                for (pos, &(name, _)) in sorted_tensors[..limit].iter().enumerate() {
                    if glob_match(pat, name) && record(pos) {
                        break;
                    }
                }
            }
        }
    }

    if earliest_multi < sorted_tensors.len() {
        let name = sorted_tensors[earliest_multi].0;
        let rule_indices: Vec<u64> = defs
            .rules
            .iter()
            .filter(|rule| selector_matches(&rule.selector, name))
            .map(|rule| rule.rule_index as u64)
            .collect();
        return Err(CompileError::new(
            ErrorCode::BijectionDuplicateMatch,
            ErrorStage::Bijection,
            format!("tensor '{name}' matched multiple rules"),
            vec![
                ("tensor", ContextValue::Str(name.to_string())),
                ("rule_indices", ContextValue::U64List(rule_indices)),
            ],
        ));
    }

    for (pos, &(name, _)) in sorted_tensors.iter().enumerate() {
        if matches!(match_state[pos], MatchState::None) {
            return Err(CompileError::new(
                ErrorCode::BijectionDroppedTensor,
                ErrorStage::Bijection,
                format!("tensor '{name}' matched 0 reshard rules"),
                vec![("tensor", ContextValue::Str(name.to_string()))],
            ));
        }
    }

    for (r_idx, &hits) in rule_hits.iter().enumerate() {
        if hits == 0 {
            return Err(CompileError::new(
                ErrorCode::UnusedRule,
                ErrorStage::Bijection,
                format!("reshard rule {r_idx} matched 0 tensors"),
                vec![("rule_index", ContextValue::U64(r_idx as u64))],
            ));
        }
    }

    // ---------------- Pre-allocation checked slice count guard ----------------
    // Count all slices with checked arithmetic BEFORE allocating any slice.
    let tp_times_ep = topo.tp.checked_mul(topo.ep).ok_or_else(|| {
        limit_err(
            ErrorStage::Reshard,
            LimitResource::ReshardSlices,
            MAX_RESHARD_SLICES as u64,
        )
    })?;
    let mut planned_total_slices: u64 = 0;
    for state in &match_state {
        let MatchState::One(r_idx) = *state else {
            unreachable!("bijection guarantees every tensor matched exactly one rule");
        };
        let per_tensor = match defs.rules[r_idx].strategy {
            ReshardStrategy::Replicate | ReshardStrategy::TpSplit => tp_times_ep,
            ReshardStrategy::MoeExpert | ReshardStrategy::MoeSplit => topo.tp,
        };
        planned_total_slices = planned_total_slices
            .checked_add(per_tensor)
            .ok_or_else(|| {
                limit_err(
                    ErrorStage::Reshard,
                    LimitResource::ReshardSlices,
                    MAX_RESHARD_SLICES as u64,
                )
            })?;
        if planned_total_slices > MAX_RESHARD_SLICES as u64 {
            return Err(limit_err(
                ErrorStage::Reshard,
                LimitResource::ReshardSlices,
                MAX_RESHARD_SLICES as u64,
            ));
        }
    }

    // ---------------- Stage 6: Strategy slicing, routing & cast validation ----------------
    struct PendingSlice<'a> {
        slice_name: String,
        tensor: &'a ValidatedTensor,
        rule: &'a ValidatedReshardRule,
        split_axis: Option<u64>,
        slice_start: Option<u64>,
        slice_end: Option<u64>,
        replica_factor: u64,
        expert_id: Option<u64>,
        dst_dtype: DType,
        slice_shape: Vec<u64>,
        elem_count: u64,
        src_bytes: u64,
        dst_bytes: u64,
    }

    let mut per_shard: BTreeMap<String, Vec<PendingSlice<'_>>> = BTreeMap::new();
    for sid in defs.shards.keys() {
        per_shard.insert(sid.clone(), Vec::new());
    }

    let mut logical_src_bytes: u64 = 0;
    for (pos, &(_name, t_idx)) in sorted_tensors.iter().enumerate() {
        let MatchState::One(r_idx) = match_state[pos] else {
            unreachable!();
        };
        let t = &defs.tensors[t_idx];
        let rule = &defs.rules[r_idx];
        logical_src_bytes = logical_src_bytes
            .checked_add(t.src_bytes)
            .ok_or_else(|| summary_overflow("summary_total_src_bytes"))?;

        let dst_dtype = rule.cast.unwrap_or(t.src_dtype);
        if !t.src_dtype.is_legal_cast(dst_dtype) {
            return Err(CompileError::new(
                ErrorCode::IllegalCast,
                ErrorStage::Cast,
                format!(
                    "illegal cast {} -> {} for tensor '{}'",
                    t.src_dtype.as_str(),
                    dst_dtype.as_str(),
                    t.name
                ),
                vec![
                    ("tensor", ContextValue::Str(t.name.clone())),
                    (
                        "src_dtype",
                        ContextValue::Str(t.src_dtype.as_str().to_string()),
                    ),
                    (
                        "dst_dtype",
                        ContextValue::Str(dst_dtype.as_str().to_string()),
                    ),
                ],
            ));
        }

        let (expert_id, ep_start, ep_end) = match rule.strategy {
            ReshardStrategy::Replicate | ReshardStrategy::TpSplit => (None, 0u64, topo.ep),
            ReshardStrategy::MoeExpert | ReshardStrategy::MoeSplit => {
                let (eid, experts) = resolve_expert_id(rule, &t.name)?;
                let ep_rank = eid / (experts / topo.ep);
                (Some(eid), ep_rank, ep_rank + 1)
            }
        };

        let is_split = matches!(
            rule.strategy,
            ReshardStrategy::TpSplit | ReshardStrategy::MoeSplit
        );
        let split_dim_info = if is_split {
            let axis = rule.axis.expect("split strategy requires axis");
            if axis >= t.shape.len() as u64 {
                return Err(CompileError::new(
                    ErrorCode::InvalidSplitAxis,
                    ErrorStage::Reshard,
                    format!(
                        "rule {} split axis {} out of range for tensor '{}' of rank {}",
                        rule.rule_index,
                        axis,
                        t.name,
                        t.shape.len()
                    ),
                    vec![
                        ("rule_index", ContextValue::U64(rule.rule_index as u64)),
                        ("tensor", ContextValue::Str(t.name.clone())),
                        ("axis", ContextValue::U64(axis)),
                        ("rank", ContextValue::U64(t.shape.len() as u64)),
                    ],
                ));
            }
            let dim = t.shape[axis as usize];
            let divisible = match rule.div {
                SplitDivMode::Even => dim % topo.tp == 0,
                SplitDivMode::Balanced => dim >= topo.tp,
            };
            if !divisible {
                return Err(CompileError::new(
                    ErrorCode::ReshardDivisibility,
                    ErrorStage::Reshard,
                    format!(
                        "rule {} tensor '{}' axis {} dim {} incompatible with tp={} under div={}",
                        rule.rule_index,
                        t.name,
                        axis,
                        dim,
                        topo.tp,
                        rule.div.as_str()
                    ),
                    vec![
                        ("rule_index", ContextValue::U64(rule.rule_index as u64)),
                        ("tensor", ContextValue::Str(t.name.clone())),
                        ("axis", ContextValue::U64(axis)),
                        ("dim", ContextValue::U64(dim)),
                        ("tp", ContextValue::U64(topo.tp)),
                    ],
                ));
            }
            Some((axis, dim))
        } else {
            None
        };

        let replica_factor = match rule.strategy {
            ReshardStrategy::Replicate => tp_times_ep,
            ReshardStrategy::TpSplit => topo.ep,
            ReshardStrategy::MoeExpert => topo.tp,
            ReshardStrategy::MoeSplit => 1,
        };

        for tp_rank in 0..topo.tp {
            let (slice_start, slice_end, slice_shape, elem_count, src_bytes) =
                if let Some((axis, dim)) = split_dim_info {
                    let (start, end) = compute_tp_slice_interval(dim, topo.tp, tp_rank, rule.div);
                    let width = end - start;
                    let mut sh = t.shape.clone();
                    sh[axis as usize] = width;
                    let mut ec = 1u64;
                    for &d in &sh {
                        ec = ec
                            .checked_mul(d)
                            .expect("slice elem_count <= source elem_count");
                    }
                    let sb = ec
                        .checked_mul(t.src_dtype.byte_size())
                        .expect("slice src_bytes <= source src_bytes");
                    (Some(start), Some(end), sh, ec, sb)
                } else {
                    (None, None, t.shape.clone(), t.elem_count, t.src_bytes)
                };

            let dst_bytes = elem_count
                .checked_mul(dst_dtype.byte_size())
                .ok_or_else(|| {
                    CompileError::new(
                        ErrorCode::IntOverflow,
                        ErrorStage::Cast,
                        format!("tensor '{}' slice dst_bytes overflow", t.name),
                        vec![
                            ("tensor", ContextValue::Str(t.name.clone())),
                            ("operation", ContextValue::Str("dst_bytes".to_string())),
                        ],
                    )
                })?;

            for ep_rank in ep_start..ep_end {
                let sid = canonical_rank_shard_id(rule.pp, tp_rank, ep_rank);
                let cfg = &defs.shards[&sid];
                if let Some(a) = rule.align {
                    if a < cfg.align_bytes {
                        return Err(CompileError::new(
                            ErrorCode::AlignWeakensShard,
                            ErrorStage::ValidateDefs,
                            format!(
                                "rule {} align {} weakens shard '{}' align {}",
                                rule.rule_index, a, sid, cfg.align_bytes
                            ),
                            vec![
                                ("rule_index", ContextValue::U64(rule.rule_index as u64)),
                                ("shard_id", ContextValue::Str(sid)),
                                ("rule_align", ContextValue::U64(a)),
                                ("shard_align", ContextValue::U64(cfg.align_bytes)),
                            ],
                        ));
                    }
                }
                let slice_name = canonical_slice_name(&t.name, rule.pp, tp_rank, ep_rank);
                debug_assert!(slice_name.len() <= MAX_SLICE_NAME_LEN);
                per_shard.get_mut(&sid).unwrap().push(PendingSlice {
                    slice_name,
                    tensor: t,
                    rule,
                    split_axis: split_dim_info.map(|(ax, _)| ax),
                    slice_start,
                    slice_end,
                    replica_factor,
                    expert_id,
                    dst_dtype,
                    slice_shape: slice_shape.clone(),
                    elem_count,
                    src_bytes,
                    dst_bytes,
                });
            }
        }
    }

    // Empty shard check across all topology ranks
    for (sid, list) in &per_shard {
        if list.is_empty() {
            return Err(CompileError::new(
                ErrorCode::EmptyShard,
                ErrorStage::Bijection,
                format!("shard '{sid}' received 0 slices"),
                vec![("shard_id", ContextValue::Str(sid.clone()))],
            ));
        }
    }

    // ---------------- Stage 7: Layout & Checked Arithmetic ----------------
    let mut shard_layouts: Vec<ReshardShardLayout> = Vec::with_capacity(defs.shards.len());
    for (shard_index, (sid, cfg)) in defs.shards.iter().enumerate() {
        let mut items = per_shard.remove(sid).unwrap();
        match cfg.order {
            OrderMode::NameAsc => items.sort_by(|a, b| a.slice_name.cmp(&b.slice_name)),
            OrderMode::SizeDescNameAsc => items.sort_by(|a, b| {
                b.dst_bytes
                    .cmp(&a.dst_bytes)
                    .then_with(|| a.slice_name.cmp(&b.slice_name))
            }),
            OrderMode::RuleOrderNameAsc => items.sort_by(|a, b| {
                a.rule
                    .rule_index
                    .cmp(&b.rule.rule_index)
                    .then_with(|| a.slice_name.cmp(&b.slice_name))
            }),
        }

        let mut byte_pos = cfg.header_bytes;
        let mut pad_sum = 0u64;
        let mut src_sum = 0u64;
        let mut payload_sum = 0u64;
        let mut slices = Vec::with_capacity(items.len());

        for item in items {
            let align_bytes = item.rule.align.unwrap_or(cfg.align_bytes);
            let (offset_bytes, pad_before_bytes) = align_up_checked(byte_pos, align_bytes)
                .ok_or_else(|| layout_slice_overflow(sid, &item.slice_name, "align_offset"))?;
            let end_bytes = offset_bytes
                .checked_add(item.dst_bytes)
                .ok_or_else(|| layout_slice_overflow(sid, &item.slice_name, "end_bytes"))?;
            pad_sum = pad_sum
                .checked_add(pad_before_bytes)
                .ok_or_else(|| layout_slice_overflow(sid, &item.slice_name, "pad_sum"))?;
            src_sum = src_sum
                .checked_add(item.src_bytes)
                .ok_or_else(|| layout_slice_overflow(sid, &item.slice_name, "src_sum"))?;
            payload_sum = payload_sum
                .checked_add(item.dst_bytes)
                .ok_or_else(|| layout_slice_overflow(sid, &item.slice_name, "payload_sum"))?;
            byte_pos = end_bytes;

            slices.push(ReshardedTensorPlacement {
                slice_name: item.slice_name,
                source_tensor: item.tensor.name.clone(),
                rule_index: item.rule.rule_index,
                strategy: item.rule.strategy,
                split_axis: item.split_axis,
                slice_start: item.slice_start,
                slice_end: item.slice_end,
                replica_factor: item.replica_factor,
                expert_id: item.expert_id,
                src_dtype: item.tensor.src_dtype,
                dst_dtype: item.dst_dtype,
                cast_applied: item.tensor.src_dtype != item.dst_dtype,
                src_shape: item.tensor.shape.clone(),
                slice_shape: item.slice_shape,
                elem_count: item.elem_count,
                src_bytes: item.src_bytes,
                dst_bytes: item.dst_bytes,
                align_bytes,
                pad_before_bytes,
                offset_bytes,
                end_bytes,
            });
        }

        let (total_bytes, tail_pad_bytes) = align_up_checked(byte_pos, cfg.end_align_bytes)
            .ok_or_else(|| layout_shard_overflow(sid, "tail_align"))?;
        let total_pad_bytes = pad_sum
            .checked_add(tail_pad_bytes)
            .ok_or_else(|| layout_shard_overflow(sid, "total_pad_bytes"))?;

        if total_bytes > cfg.budget_bytes {
            return Err(CompileError::new(
                ErrorCode::BudgetOverflow,
                ErrorStage::Layout,
                format!(
                    "shard '{sid}' total_bytes {total_bytes} exceeds budget_bytes {}",
                    cfg.budget_bytes
                ),
                vec![
                    ("shard_id", ContextValue::Str(sid.clone())),
                    ("total_bytes", ContextValue::U64(total_bytes)),
                    ("budget_bytes", ContextValue::U64(cfg.budget_bytes)),
                ],
            ));
        }

        let budget_headroom_bytes = cfg.budget_bytes - total_bytes;
        shard_layouts.push(ReshardShardLayout {
            shard_index,
            shard_id: sid.clone(),
            pp_rank: cfg.pp_rank,
            tp_rank: cfg.tp_rank,
            ep_rank: cfg.ep_rank,
            order: cfg.order,
            align_bytes: cfg.align_bytes,
            end_align_bytes: cfg.end_align_bytes,
            header_bytes: cfg.header_bytes,
            budget_bytes: cfg.budget_bytes,
            slice_count: slices.len() as u64,
            src_bytes: src_sum,
            payload_bytes: payload_sum,
            tail_pad_bytes,
            total_pad_bytes,
            total_bytes,
            budget_headroom_bytes,
            slices,
        });
    }

    let sum_field =
        |op: &'static str, extract: fn(&ReshardShardLayout) -> u64| -> Result<u64, CompileError> {
            let mut acc = 0u64;
            for s in &shard_layouts {
                acc = acc
                    .checked_add(extract(s))
                    .ok_or_else(|| summary_overflow(op))?;
            }
            Ok(acc)
        };

    let slice_count: u64 = shard_layouts.iter().map(|s| s.slice_count).sum();
    let total_src_bytes = sum_field("summary_total_src_bytes", |s| s.src_bytes)?;
    let total_dst_bytes = sum_field("summary_total_dst_bytes", |s| s.payload_bytes)?;
    let total_header_bytes = sum_field("summary_total_header_bytes", |s| s.header_bytes)?;
    let total_pad_bytes = sum_field("summary_total_pad_bytes", |s| s.total_pad_bytes)?;
    let total_plan_bytes = sum_field("summary_total_plan_bytes", |s| s.total_bytes)?;
    let replication_overhead_bytes = total_src_bytes - logical_src_bytes;

    Ok(CompiledReshardPlan {
        schema_version: 1,
        topology: topo,
        summary: ReshardSummary {
            shard_count: shard_layouts.len() as u64,
            source_tensor_count: defs.tensors.len() as u64,
            slice_count,
            logical_src_bytes,
            total_src_bytes,
            total_dst_bytes,
            total_header_bytes,
            total_pad_bytes,
            total_plan_bytes,
            replication_overhead_bytes,
        },
        shards: shard_layouts,
    })
}

// ---------------------------------------------------------------------------
// Independent u128 Reshard Conservation Verifier
// ---------------------------------------------------------------------------

const RESHARD_VERIFIER_LEGAL_CASTS: [(DType, DType); 26] = [
    (DType::F64, DType::F64),
    (DType::F64, DType::F32),
    (DType::F64, DType::Bf16),
    (DType::F64, DType::F16),
    (DType::F32, DType::F64),
    (DType::F32, DType::F32),
    (DType::F32, DType::Bf16),
    (DType::F32, DType::F16),
    (DType::F32, DType::I8),
    (DType::Bf16, DType::F64),
    (DType::Bf16, DType::F32),
    (DType::Bf16, DType::Bf16),
    (DType::Bf16, DType::I8),
    (DType::F16, DType::F64),
    (DType::F16, DType::F32),
    (DType::F16, DType::F16),
    (DType::F16, DType::I8),
    (DType::I32, DType::I32),
    (DType::I16, DType::I32),
    (DType::I16, DType::I16),
    (DType::I8, DType::I32),
    (DType::I8, DType::I16),
    (DType::I8, DType::I8),
    (DType::U8, DType::I32),
    (DType::U8, DType::I16),
    (DType::U8, DType::U8),
];

fn verifier_dtype_bytes_u128(dt: DType) -> u128 {
    match dt {
        DType::F64 => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bf16 | DType::F16 | DType::I16 => 2,
        DType::I8 | DType::U8 => 1,
    }
}

fn verifier_glob_matches(pat: &str, text: &str) -> bool {
    let p = pat.as_bytes();
    let s = text.as_bytes();
    let mut pi = 0usize;
    let mut si = 0usize;
    let mut star_pi: Option<usize> = None;
    let mut star_si = 0usize;

    while si < s.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_si = si;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_si += 1;
            si = star_si;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

fn verifier_selector_matches(sel: &Selector, name: &str) -> bool {
    match sel {
        Selector::Exact(e) => name == e,
        Selector::Prefix(p) => name.starts_with(p.as_str()),
        Selector::Glob(g) => verifier_glob_matches(g, name),
    }
}

fn mismatch(
    check: VerifyCheck,
    msg: impl Into<String>,
    extra: Vec<(&'static str, ContextValue)>,
) -> CompileError {
    let mut ctx = Vec::with_capacity(1 + extra.len());
    ctx.push(("check", ContextValue::Str(check.as_str().to_string())));
    ctx.extend(extra);
    CompileError::new(ErrorCode::VerifyMismatch, ErrorStage::Verify, msg, ctx)
}

pub(crate) fn verify_compiled_reshard(
    defs: &ValidatedReshardDefs,
    compiled: &CompiledReshardPlan,
) -> Result<ReshardVerifyReceipt, CompileError> {
    let topo = defs.topology;

    // 1. Schema, topology & canonical shard configs
    if compiled.schema_version != 1 || compiled.topology != topo {
        return Err(mismatch(
            VerifyCheck::ReshardTopology,
            "compiled reshard schema_version or topology does not match spec",
            vec![],
        ));
    }
    if compiled.shards.is_empty() || compiled.shards.len() != defs.shards.len() {
        return Err(mismatch(
            VerifyCheck::ReshardTopology,
            format!(
                "compiled shard count {} does not match topology shard count {}",
                compiled.shards.len(),
                defs.shards.len()
            ),
            vec![],
        ));
    }
    for (i, ((expected_id, cfg), shard)) in
        defs.shards.iter().zip(compiled.shards.iter()).enumerate()
    {
        if shard.shard_id != *expected_id
            || shard.shard_index != i
            || shard.pp_rank != cfg.pp_rank
            || shard.tp_rank != cfg.tp_rank
            || shard.ep_rank != cfg.ep_rank
            || shard.order != cfg.order
            || shard.align_bytes != cfg.align_bytes
            || shard.end_align_bytes != cfg.end_align_bytes
            || shard.header_bytes != cfg.header_bytes
            || shard.budget_bytes != cfg.budget_bytes
        {
            return Err(mismatch(
                VerifyCheck::ReshardTopology,
                format!(
                    "shard '{}' at index {} violates canonical topology rank or config",
                    shard.shard_id, i
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
    }

    // 2. Source-tensor bijection, unique slice names, and independent rule matching
    let mut inv_map: BTreeMap<&str, &ValidatedTensor> = BTreeMap::new();
    for t in &defs.tensors {
        inv_map.insert(t.name.as_str(), t);
    }

    let mut tensor_rule: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rule_hits = vec![0usize; defs.rules.len()];
    for t in &defs.tensors {
        let mut matched: Option<usize> = None;
        let mut count = 0usize;
        for rule in &defs.rules {
            if verifier_selector_matches(&rule.selector, &t.name) {
                count += 1;
                matched = Some(rule.rule_index);
            }
        }
        if count != 1 {
            return Err(mismatch(
                VerifyCheck::RuleMatch,
                format!(
                    "inventory tensor '{}' matched {} reshard rules (expected 1)",
                    t.name, count
                ),
                vec![("tensor", ContextValue::Str(t.name.clone()))],
            ));
        }
        let r_idx = matched.unwrap();
        tensor_rule.insert(t.name.as_str(), r_idx);
        rule_hits[r_idx] += 1;
    }
    for (r_idx, &hits) in rule_hits.iter().enumerate() {
        if hits == 0 {
            return Err(mismatch(
                VerifyCheck::RuleMatch,
                format!("reshard rule {r_idx} matched 0 inventory tensors"),
                vec![("rule_index", ContextValue::U64(r_idx as u64))],
            ));
        }
    }

    let mut seen_slice_names: BTreeSet<&str> = BTreeSet::new();
    let mut seen_sources: BTreeSet<&str> = BTreeSet::new();
    let mut slices_by_source: BTreeMap<
        &str,
        Vec<(&ReshardShardLayout, &ReshardedTensorPlacement)>,
    > = BTreeMap::new();

    for shard in &compiled.shards {
        if shard.slices.is_empty() || shard.slice_count != shard.slices.len() as u64 {
            return Err(mismatch(
                VerifyCheck::Bijection,
                format!(
                    "shard '{}' has invalid slice_count {} for {} slices",
                    shard.shard_id,
                    shard.slice_count,
                    shard.slices.len()
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
        for s in &shard.slices {
            if !seen_slice_names.insert(s.slice_name.as_str()) {
                return Err(mismatch(
                    VerifyCheck::Bijection,
                    format!("duplicate slice_name '{}'", s.slice_name),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                    ],
                ));
            }
            if !inv_map.contains_key(s.source_tensor.as_str()) {
                return Err(mismatch(
                    VerifyCheck::Bijection,
                    format!(
                        "slice '{}' references unknown source_tensor '{}'",
                        s.slice_name, s.source_tensor
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.source_tensor.clone())),
                    ],
                ));
            }
            seen_sources.insert(s.source_tensor.as_str());
            slices_by_source
                .entry(s.source_tensor.as_str())
                .or_default()
                .push((shard, s));
        }
    }
    for &inv_name in inv_map.keys() {
        if !seen_sources.contains(inv_name) {
            return Err(mismatch(
                VerifyCheck::Bijection,
                format!("inventory tensor '{inv_name}' missing from resharded plan"),
                vec![("tensor", ContextValue::Str(inv_name.to_string()))],
            ));
        }
    }

    // 3. Per-slice routing, expert routing, and rule compliance
    for shard in &compiled.shards {
        for s in &shard.slices {
            let r_idx = tensor_rule[s.source_tensor.as_str()];
            let rule = &defs.rules[r_idx];

            // Expert routing checked first so wrong EP rank deterministically reports ReshardExpertRouting
            match rule.strategy {
                ReshardStrategy::MoeExpert | ReshardStrategy::MoeSplit => {
                    let (expected_eid, experts) = resolve_expert_id(rule, &s.source_tensor)
                        .map_err(|_| {
                            mismatch(
                                VerifyCheck::ReshardExpertRouting,
                                format!("cannot resolve expert_id for slice '{}'", s.slice_name),
                                vec![
                                    ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                                    ("tensor", ContextValue::Str(s.slice_name.clone())),
                                ],
                            )
                        })?;
                    let expected_ep = expected_eid / (experts / topo.ep);
                    if s.expert_id != Some(expected_eid) || shard.ep_rank != expected_ep {
                        return Err(mismatch(
                            VerifyCheck::ReshardExpertRouting,
                            format!(
                                "slice '{}' routed to ep_rank={} / expert_id={:?} (expected ep_rank={}, expert_id={})",
                                s.slice_name, shard.ep_rank, s.expert_id, expected_ep, expected_eid
                            ),
                            vec![
                                ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                                ("tensor", ContextValue::Str(s.slice_name.clone())),
                            ],
                        ));
                    }
                }
                ReshardStrategy::Replicate | ReshardStrategy::TpSplit => {
                    if s.expert_id.is_some() {
                        return Err(mismatch(
                            VerifyCheck::ReshardExpertRouting,
                            format!("non-MoE slice '{}' must have expert_id=null", s.slice_name),
                            vec![
                                ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                                ("tensor", ContextValue::Str(s.slice_name.clone())),
                            ],
                        ));
                    }
                }
            }

            let expected_slice_name = canonical_slice_name(
                &s.source_tensor,
                shard.pp_rank,
                shard.tp_rank,
                shard.ep_rank,
            );
            let expected_replica_factor = match rule.strategy {
                ReshardStrategy::Replicate => topo.tp * topo.ep,
                ReshardStrategy::TpSplit => topo.ep,
                ReshardStrategy::MoeExpert => topo.tp,
                ReshardStrategy::MoeSplit => 1,
            };
            let inv = inv_map[s.source_tensor.as_str()];
            let expected_dst = rule.cast.unwrap_or(inv.src_dtype);

            if s.slice_name != expected_slice_name
                || s.rule_index != r_idx
                || s.strategy != rule.strategy
                || shard.pp_rank != rule.pp
                || s.replica_factor != expected_replica_factor
                || s.dst_dtype != expected_dst
            {
                return Err(mismatch(
                    VerifyCheck::RuleMatch,
                    format!(
                        "slice '{}' violates rule {} metadata or stage placement",
                        s.slice_name, r_idx
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                    ],
                ));
            }
        }
    }

    // 4. Interval partition & u128 element conservation per source tensor
    for (&src_name, group) in &slices_by_source {
        let inv = inv_map[src_name];
        let rule = &defs.rules[tensor_rule[src_name]];
        let expected_replica_factor: u128 = match rule.strategy {
            ReshardStrategy::Replicate => (topo.tp as u128) * (topo.ep as u128),
            ReshardStrategy::TpSplit => topo.ep as u128,
            ReshardStrategy::MoeExpert => topo.tp as u128,
            ReshardStrategy::MoeSplit => 1u128,
        };

        let expected_ep_range: Vec<u64> = match rule.strategy {
            ReshardStrategy::Replicate | ReshardStrategy::TpSplit => (0..topo.ep).collect(),
            ReshardStrategy::MoeExpert | ReshardStrategy::MoeSplit => {
                let (eid, experts) = resolve_expert_id(rule, src_name).unwrap();
                vec![eid / (experts / topo.ep)]
            }
        };

        let mut by_ep: BTreeMap<u64, BTreeMap<u64, &ReshardedTensorPlacement>> = BTreeMap::new();
        let mut total_elems_u128: u128 = 0;

        for &(shard, s) in group {
            total_elems_u128 += s.elem_count as u128;
            if by_ep
                .entry(shard.ep_rank)
                .or_default()
                .insert(shard.tp_rank, s)
                .is_some()
            {
                return Err(mismatch(
                    VerifyCheck::ReshardConservation,
                    format!(
                        "source tensor '{src_name}' duplicated on (tp={}, ep={})",
                        shard.tp_rank, shard.ep_rank
                    ),
                    vec![("tensor", ContextValue::Str(src_name.to_string()))],
                ));
            }
        }

        if by_ep.len() != expected_ep_range.len() {
            return Err(mismatch(
                VerifyCheck::ReshardConservation,
                format!("source tensor '{src_name}' missing expected EP replicas"),
                vec![("tensor", ContextValue::Str(src_name.to_string()))],
            ));
        }

        for &ep_rank in &expected_ep_range {
            let Some(tp_map) = by_ep.get(&ep_rank) else {
                return Err(mismatch(
                    VerifyCheck::ReshardConservation,
                    format!("source tensor '{src_name}' missing ep_rank={ep_rank}"),
                    vec![("tensor", ContextValue::Str(src_name.to_string()))],
                ));
            };
            if tp_map.len() as u64 != topo.tp {
                return Err(mismatch(
                    VerifyCheck::ReshardConservation,
                    format!(
                        "source tensor '{src_name}' on ep_rank={ep_rank} has {} TP slices (expected {})",
                        tp_map.len(),
                        topo.tp
                    ),
                    vec![("tensor", ContextValue::Str(src_name.to_string()))],
                ));
            }

            let is_split = matches!(
                rule.strategy,
                ReshardStrategy::TpSplit | ReshardStrategy::MoeSplit
            );
            if is_split {
                let axis = rule.axis.unwrap();
                if axis >= inv.shape.len() as u64 {
                    return Err(mismatch(
                        VerifyCheck::ReshardConservation,
                        format!("source tensor '{src_name}' invalid split axis {axis}"),
                        vec![("tensor", ContextValue::Str(src_name.to_string()))],
                    ));
                }
                let dim = inv.shape[axis as usize];
                let mut cursor = 0u64;
                for tp_rank in 0..topo.tp {
                    let s = tp_map[&tp_rank];
                    let (exp_start, exp_end) =
                        compute_tp_slice_interval(dim, topo.tp, tp_rank, rule.div);
                    let (Some(got_ax), Some(got_start), Some(got_end)) =
                        (s.split_axis, s.slice_start, s.slice_end)
                    else {
                        return Err(mismatch(
                            VerifyCheck::ReshardConservation,
                            format!("split slice '{}' missing interval fields", s.slice_name),
                            vec![("tensor", ContextValue::Str(s.slice_name.clone()))],
                        ));
                    };
                    if got_ax != axis
                        || got_start != cursor
                        || got_start != exp_start
                        || got_end != exp_end
                        || got_start >= got_end
                    {
                        return Err(mismatch(
                            VerifyCheck::ReshardConservation,
                            format!(
                                "slice '{}' interval [{got_start}, {got_end}) breaks partition [{exp_start}, {exp_end})",
                                s.slice_name
                            ),
                            vec![("tensor", ContextValue::Str(s.slice_name.clone()))],
                        ));
                    }
                    let mut exp_slice_shape = inv.shape.clone();
                    exp_slice_shape[axis as usize] = got_end - got_start;
                    if s.slice_shape != exp_slice_shape {
                        return Err(mismatch(
                            VerifyCheck::ReshardConservation,
                            format!(
                                "slice '{}' slice_shape mismatches interval width",
                                s.slice_name
                            ),
                            vec![("tensor", ContextValue::Str(s.slice_name.clone()))],
                        ));
                    }
                    cursor = got_end;
                }
                if cursor != dim {
                    return Err(mismatch(
                        VerifyCheck::ReshardConservation,
                        format!(
                            "source tensor '{src_name}' partition ended at {cursor} != dim {dim}"
                        ),
                        vec![("tensor", ContextValue::Str(src_name.to_string()))],
                    ));
                }
            } else {
                for tp_rank in 0..topo.tp {
                    let s = tp_map[&tp_rank];
                    if s.split_axis.is_some()
                        || s.slice_start.is_some()
                        || s.slice_end.is_some()
                        || s.slice_shape != inv.shape
                    {
                        return Err(mismatch(
                            VerifyCheck::ReshardConservation,
                            format!(
                                "unsplit slice '{}' has non-null split metadata or altered shape",
                                s.slice_name
                            ),
                            vec![("tensor", ContextValue::Str(s.slice_name.clone()))],
                        ));
                    }
                }
            }
        }

        let expected_total_elems = (inv.elem_count as u128) * expected_replica_factor;
        if total_elems_u128 != expected_total_elems {
            return Err(mismatch(
                VerifyCheck::ReshardConservation,
                format!(
                    "source tensor '{src_name}' conserved {total_elems_u128} elems != expected {expected_total_elems}"
                ),
                vec![("tensor", ContextValue::Str(src_name.to_string()))],
            ));
        }
    }

    // 5. Cast legality
    for shard in &compiled.shards {
        for s in &shard.slices {
            let inv = inv_map[s.source_tensor.as_str()];
            if s.src_dtype != inv.src_dtype
                || !RESHARD_VERIFIER_LEGAL_CASTS.contains(&(s.src_dtype, s.dst_dtype))
                || s.cast_applied != (s.src_dtype != s.dst_dtype)
            {
                return Err(mismatch(
                    VerifyCheck::CastLegality,
                    format!(
                        "slice '{}' violates cast legality ({} -> {})",
                        s.slice_name,
                        s.src_dtype.as_str(),
                        s.dst_dtype.as_str()
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                        (
                            "src_dtype",
                            ContextValue::Str(s.src_dtype.as_str().to_string()),
                        ),
                        (
                            "dst_dtype",
                            ContextValue::Str(s.dst_dtype.as_str().to_string()),
                        ),
                    ],
                ));
            }
        }
    }

    // 6. Independent u128 slice sizing
    for shard in &compiled.shards {
        for s in &shard.slices {
            let inv = inv_map[s.source_tensor.as_str()];
            let sizing_err = || {
                mismatch(
                    VerifyCheck::TensorSizing,
                    format!(
                        "slice '{}' failed independent u128 sizing check",
                        s.slice_name
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                    ],
                )
            };
            if s.src_shape != inv.shape
                || s.slice_shape.len() > MAX_SHAPE_DIMS
                || s.slice_shape.contains(&0)
            {
                return Err(sizing_err());
            }
            let mut elem_128: u128 = 1;
            for &d in &s.slice_shape {
                elem_128 = elem_128.checked_mul(d as u128).ok_or_else(sizing_err)?;
                if elem_128 > u64::MAX as u128 {
                    return Err(sizing_err());
                }
            }
            let src_128 = elem_128
                .checked_mul(verifier_dtype_bytes_u128(s.src_dtype))
                .ok_or_else(sizing_err)?;
            let dst_128 = elem_128
                .checked_mul(verifier_dtype_bytes_u128(s.dst_dtype))
                .ok_or_else(sizing_err)?;
            if src_128 > u64::MAX as u128
                || dst_128 > u64::MAX as u128
                || (s.elem_count as u128) != elem_128
                || (s.src_bytes as u128) != src_128
                || (s.dst_bytes as u128) != dst_128
            {
                return Err(sizing_err());
            }
        }
    }

    // 7. Effective alignment floor
    for shard in &compiled.shards {
        for s in &shard.slices {
            let rule = &defs.rules[s.rule_index];
            let expected_align = rule.align.unwrap_or(shard.align_bytes);
            if s.align_bytes != expected_align
                || s.align_bytes < shard.align_bytes
                || !s.align_bytes.is_power_of_two()
            {
                return Err(mismatch(
                    VerifyCheck::AlignFloor,
                    format!(
                        "slice '{}' align_bytes {} violates floor/rule alignment {}",
                        s.slice_name, s.align_bytes, expected_align
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                        ("align_bytes", ContextValue::U64(s.align_bytes)),
                    ],
                ));
            }
        }
    }

    // 8. Intra-shard ordering
    for shard in &compiled.shards {
        for pair in shard.slices.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            let ordered = match shard.order {
                OrderMode::NameAsc => a.slice_name < b.slice_name,
                OrderMode::SizeDescNameAsc => {
                    a.dst_bytes > b.dst_bytes
                        || (a.dst_bytes == b.dst_bytes && a.slice_name < b.slice_name)
                }
                OrderMode::RuleOrderNameAsc => {
                    a.rule_index < b.rule_index
                        || (a.rule_index == b.rule_index && a.slice_name < b.slice_name)
                }
            };
            if !ordered {
                return Err(mismatch(
                    VerifyCheck::IntraShardOrder,
                    format!(
                        "shard '{}' violates order '{}' at slice '{}'",
                        shard.shard_id,
                        shard.order.as_str(),
                        b.slice_name
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(b.slice_name.clone())),
                    ],
                ));
            }
        }
    }

    // 9. Alignment divisibility
    for shard in &compiled.shards {
        for s in &shard.slices {
            if s.offset_bytes % s.align_bytes != 0 || s.offset_bytes % shard.align_bytes != 0 {
                return Err(mismatch(
                    VerifyCheck::Alignment,
                    format!(
                        "slice '{}' offset_bytes {} not aligned to {}",
                        s.slice_name, s.offset_bytes, s.align_bytes
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                        ("offset_bytes", ContextValue::U64(s.offset_bytes)),
                        ("align_bytes", ContextValue::U64(s.align_bytes)),
                    ],
                ));
            }
        }
        if shard.total_bytes % shard.end_align_bytes != 0 {
            return Err(mismatch(
                VerifyCheck::Alignment,
                format!(
                    "shard '{}' total_bytes {} not aligned to end_align_bytes {}",
                    shard.shard_id, shard.total_bytes, shard.end_align_bytes
                ),
                vec![
                    ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                    ("total_bytes", ContextValue::U64(shard.total_bytes)),
                    ("end_align_bytes", ContextValue::U64(shard.end_align_bytes)),
                ],
            ));
        }
    }

    // 10. Minimal padding bounds
    for shard in &compiled.shards {
        for s in &shard.slices {
            if s.pad_before_bytes >= s.align_bytes {
                return Err(mismatch(
                    VerifyCheck::MinimalPadding,
                    format!(
                        "slice '{}' pad_before_bytes {} >= align_bytes {}",
                        s.slice_name, s.pad_before_bytes, s.align_bytes
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                        ("pad_before_bytes", ContextValue::U64(s.pad_before_bytes)),
                        ("align_bytes", ContextValue::U64(s.align_bytes)),
                    ],
                ));
            }
        }
        if shard.tail_pad_bytes >= shard.end_align_bytes {
            return Err(mismatch(
                VerifyCheck::MinimalPadding,
                format!(
                    "shard '{}' tail_pad_bytes {} >= end_align_bytes {}",
                    shard.shard_id, shard.tail_pad_bytes, shard.end_align_bytes
                ),
                vec![
                    ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                    ("tail_pad_bytes", ContextValue::U64(shard.tail_pad_bytes)),
                    ("end_align_bytes", ContextValue::U64(shard.end_align_bytes)),
                ],
            ));
        }
    }

    // 11. Exact contiguous non-overlapping partition in u128
    for shard in &compiled.shards {
        let mut pos: u128 = shard.header_bytes as u128;
        for s in &shard.slices {
            let expected_off = pos + (s.pad_before_bytes as u128);
            let expected_end = (s.offset_bytes as u128) + (s.dst_bytes as u128);
            if expected_off != (s.offset_bytes as u128)
                || expected_end != (s.end_bytes as u128)
                || s.offset_bytes >= s.end_bytes
            {
                return Err(mismatch(
                    VerifyCheck::ContiguousPartition,
                    format!(
                        "shard '{}' slice '{}' breaks contiguous partition",
                        shard.shard_id, s.slice_name
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(s.slice_name.clone())),
                    ],
                ));
            }
            pos = s.end_bytes as u128;
        }
        if pos + (shard.tail_pad_bytes as u128) != (shard.total_bytes as u128) {
            return Err(mismatch(
                VerifyCheck::ContiguousPartition,
                format!(
                    "shard '{}' tail_pad_bytes breaks contiguous partition",
                    shard.shard_id
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
    }

    // 12. Per-shard budget & conservation in u128
    let mut g_slices: u128 = 0;
    let mut g_src: u128 = 0;
    let mut g_dst: u128 = 0;
    let mut g_header: u128 = 0;
    let mut g_pad: u128 = 0;
    let mut g_plan: u128 = 0;

    for shard in &compiled.shards {
        let mut s_src: u128 = 0;
        let mut s_dst: u128 = 0;
        let mut s_pad: u128 = 0;
        for s in &shard.slices {
            s_src += s.src_bytes as u128;
            s_dst += s.dst_bytes as u128;
            s_pad += s.pad_before_bytes as u128;
        }
        s_pad += shard.tail_pad_bytes as u128;

        let headroom_ok = shard.total_bytes <= shard.budget_bytes
            && shard.budget_headroom_bytes == shard.budget_bytes - shard.total_bytes;
        let sums_ok = s_src == shard.src_bytes as u128
            && s_dst == shard.payload_bytes as u128
            && s_pad == shard.total_pad_bytes as u128
            && (shard.header_bytes as u128) + s_dst + s_pad == shard.total_bytes as u128;

        if !headroom_ok || !sums_ok {
            return Err(mismatch(
                VerifyCheck::ShardConservation,
                format!(
                    "shard '{}' failed budget or byte conservation check",
                    shard.shard_id
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }

        g_slices += shard.slices.len() as u128;
        g_src += s_src;
        g_dst += s_dst;
        g_header += shard.header_bytes as u128;
        g_pad += s_pad;
        g_plan += shard.total_bytes as u128;
    }

    // 13. Global summary conservation in u128
    let g_logical_src: u128 = defs.tensors.iter().map(|t| t.src_bytes as u128).sum();
    let sum = &compiled.summary;
    let checks: [(&'static str, bool); 11] = [
        (
            "shard_count",
            sum.shard_count == compiled.shards.len() as u64,
        ),
        (
            "source_tensor_count",
            sum.source_tensor_count == defs.tensors.len() as u64,
        ),
        ("slice_count", sum.slice_count as u128 == g_slices),
        (
            "logical_src_bytes",
            sum.logical_src_bytes as u128 == g_logical_src,
        ),
        ("total_src_bytes", sum.total_src_bytes as u128 == g_src),
        ("total_dst_bytes", sum.total_dst_bytes as u128 == g_dst),
        (
            "total_header_bytes",
            sum.total_header_bytes as u128 == g_header,
        ),
        ("total_pad_bytes", sum.total_pad_bytes as u128 == g_pad),
        ("total_plan_bytes", sum.total_plan_bytes as u128 == g_plan),
        ("total_plan_bytes", g_header + g_dst + g_pad == g_plan),
        (
            "replication_overhead_bytes",
            g_src >= g_logical_src
                && (sum.replication_overhead_bytes as u128) == (g_src - g_logical_src),
        ),
    ];
    for (field, ok) in checks {
        if !ok {
            return Err(mismatch(
                VerifyCheck::SummaryConservation,
                format!("summary.{field} failed global u128 conservation check"),
                vec![("field", ContextValue::Str(field.to_string()))],
            ));
        }
    }

    Ok(ReshardVerifyReceipt {
        schema_version: 1,
        status: "ok".to_string(),
        verified_shards: compiled.summary.shard_count,
        verified_source_tensors: compiled.summary.source_tensor_count,
        verified_slices: compiled.summary.slice_count,
        total_plan_bytes: compiled.summary.total_plan_bytes,
    })
}
