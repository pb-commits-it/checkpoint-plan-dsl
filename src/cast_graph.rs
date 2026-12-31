use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::align_up_checked;
use crate::emit::truncate_error_echo;
use crate::limits::{
    DEFAULT_ALIGN_BYTES, DEFAULT_HEADER_BYTES, MAX_ALIGN_BYTES, MAX_CAST_EDGES, MAX_CAST_NODES,
    MAX_CAST_PATHS, MAX_CAST_PATH_LEN, MAX_CAST_PLACEMENTS, MAX_GLOB_RULES, MAX_HEADER_BYTES,
    MAX_PLAN_LINES, MAX_QUANT_BLOCK_SIZE, MAX_RULES, MAX_SHAPE_DIMS, MAX_SHARDS,
    MAX_SYNTH_TENSOR_NAME_LEN, MIN_QUANT_BLOCK_SIZE,
};
use crate::model::{
    CastEdgeKind, CastGraphPlacement, CastGraphShardLayout, CastGraphSummary,
    CastGraphVerifyReceipt, CastPathEntry, CastRepr, CastTensorRole, CompileError,
    CompiledCastGraphPlan, ContextValue, DType, ErrorCode, ErrorStage, LimitResource, OrderMode,
    PlanSyntaxReason, QuantScheme, RawDefault, RawShard, RawTensorInput, Selector, ShardConfig,
    ValidatedTensor, VerifyCheck,
};
use crate::parse_plan::{
    glob_match, is_valid_ident, is_valid_prefix, is_valid_shard_id, is_valid_tensor_name,
    parse_strict_u64, validate_glob_pattern,
};

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawCastNode {
    id: String,
    repr: String,
    block_size: Option<u64>,
    scale_dtype: Option<String>,
    zp_dtype: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawCastEdge {
    src: String,
    dst: String,
    kind: CastEdgeKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawBindRule {
    rule_index: usize,
    selector: Selector,
    from_node: String,
    to_node: String,
    target_shard: String,
    align: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedCastGraph {
    default: Option<RawDefault>,
    nodes: Vec<RawCastNode>,
    edges: Vec<RawCastEdge>,
    shards: Vec<RawShard>,
    binds: Vec<RawBindRule>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct QuantNodeConfig {
    scheme: QuantScheme,
    block_size: u64,
    scale_dtype: DType,
    zp_dtype: Option<DType>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ValidatedNodeSpec {
    Primitive(DType),
    Quant(QuantNodeConfig),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ValidatedBindRule {
    rule_index: usize,
    selector: Selector,
    from_node: String,
    from_dtype: DType,
    to_node: String,
    path_index: usize,
    target_shard: String,
    align: Option<u64>,
}

pub(crate) struct ValidatedCastGraphDefs {
    nodes: BTreeMap<String, ValidatedNodeSpec>,
    edges: Vec<RawCastEdge>,
    cast_paths: Vec<CastPathEntry>,
    shards: BTreeMap<String, ShardConfig>,
    binds: Vec<ValidatedBindRule>,
    tensors: Vec<ValidatedTensor>,
}

pub(crate) fn compute_aux_bytes_checked(blocks: u64, elem_size: u64) -> Option<u64> {
    blocks.checked_mul(elem_size)
}

pub(crate) fn compute_pad_upper_bound_checked(aligns: &[u64], end_align: u64) -> Option<u64> {
    let mut bound = end_align.checked_sub(1)?;
    for &a in aligns {
        let term = a.checked_sub(1)?;
        bound = bound.checked_add(term)?;
    }
    Some(bound)
}

pub(crate) fn compute_effective_millibits_checked(
    total_plan_bytes: u128,
    total_logical_elems: u128,
) -> Option<u64> {
    if total_logical_elems == 0 {
        return None;
    }
    let scaled = total_plan_bytes.checked_mul(8_000)?;
    u64::try_from(scaled / total_logical_elems).ok()
}

pub(crate) fn compute_compression_bps_checked(
    total_plan_bytes: u128,
    logical_src_bytes: u128,
) -> Option<u64> {
    if logical_src_bytes == 0 {
        return None;
    }
    let scaled = total_plan_bytes.checked_mul(10_000)?;
    u64::try_from(scaled / logical_src_bytes).ok()
}

fn is_valid_align(v: u64) -> bool {
    (1..=MAX_ALIGN_BYTES).contains(&v) && v.is_power_of_two()
}

fn is_valid_block_size(v: u64) -> bool {
    v == 0 || ((MIN_QUANT_BLOCK_SIZE..=MAX_QUANT_BLOCK_SIZE).contains(&v) && v.is_power_of_two())
}

fn syntax_err(line: u64, reason: PlanSyntaxReason, msg: impl Into<String>) -> CompileError {
    CompileError::new(
        ErrorCode::PlanSyntax,
        ErrorStage::ParseCastGraph,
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
            "cast-graph exceeded {} limit of {}",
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
    AfterVersion,
    NeedNodes,
    InNodes,
    InEdges,
    InShards,
    InBinds,
}

pub(crate) fn parse_cast_graph_bytes(bytes: &[u8]) -> Result<ParsedCastGraph, CompileError> {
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
            ErrorStage::ParseCastGraph,
            LimitResource::PlanLines,
            MAX_PLAN_LINES as u64,
        ));
    }

    let src = std::str::from_utf8(bytes).map_err(|_| {
        syntax_err(
            1,
            PlanSyntaxReason::InvalidByte,
            "invalid ASCII in .castgraph",
        )
    })?;

    let mut section = Section::NeedVersion;
    let mut default_cfg: Option<RawDefault> = None;
    let mut nodes: Vec<RawCastNode> = Vec::new();
    let mut edges: Vec<RawCastEdge> = Vec::new();
    let mut shards: Vec<RawShard> = Vec::new();
    let mut binds: Vec<RawBindRule> = Vec::new();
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
                        ErrorStage::ParseCastGraph,
                        format!("unsupported .castgraph version {ver}"),
                        vec![("version", ContextValue::U64(ver))],
                    ));
                }
                section = Section::AfterVersion;
            }
            "default" => {
                if section != Section::AfterVersion {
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
                section = Section::NeedNodes;
            }
            "node" => {
                if !matches!(
                    section,
                    Section::AfterVersion | Section::NeedNodes | Section::InNodes
                ) {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'node' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 3 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("incomplete node directive at line {line_num}"),
                    ));
                }
                let id = tokens[1];
                if !is_valid_ident(id) {
                    let shown = truncate_error_echo(id);
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidIdentifier,
                        format!("invalid node id '{shown}' at line {line_num}"),
                    ));
                }
                let mut seen = BTreeSet::new();
                let mut repr: Option<String> = None;
                let mut block_size: Option<u64> = None;
                let mut scale_dtype: Option<String> = None;
                let mut zp_dtype: Option<String> = None;

                for &tok in &tokens[2..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed node token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on node line {line_num}"),
                        ));
                    }
                    match k {
                        "repr" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid repr identifier '{shown}' at line {line_num}"),
                                ));
                            }
                            repr = Some(v.to_string());
                        }
                        "block_size" => {
                            block_size = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!(
                                        "invalid block_size integer '{shown}' at line {line_num}"
                                    ),
                                )
                            })?);
                        }
                        "scale_dtype" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!(
                                        "invalid scale_dtype identifier '{shown}' at line {line_num}"
                                    ),
                                ));
                            }
                            scale_dtype = Some(v.to_string());
                        }
                        "zp_dtype" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!(
                                        "invalid zp_dtype identifier '{shown}' at line {line_num}"
                                    ),
                                ));
                            }
                            zp_dtype = Some(v.to_string());
                        }
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown node key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }
                let repr = repr.ok_or_else(|| {
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("node directive missing required 'repr=' at line {line_num}"),
                    )
                })?;
                if nodes.len() >= MAX_CAST_NODES {
                    return Err(limit_err(
                        ErrorStage::ParseCastGraph,
                        LimitResource::CastNodes,
                        MAX_CAST_NODES as u64,
                    ));
                }
                nodes.push(RawCastNode {
                    id: id.to_string(),
                    repr,
                    block_size,
                    scale_dtype,
                    zp_dtype,
                });
                section = Section::InNodes;
            }
            "edge" => {
                if !matches!(section, Section::InNodes | Section::InEdges) {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'edge' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 5 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("incomplete edge directive at line {line_num}"),
                    ));
                }
                if tokens.len() > 5 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::UnexpectedToken,
                        format!("unexpected extra token on edge line {line_num}"),
                    ));
                }
                let src_node = tokens[1];
                if !is_valid_ident(src_node) {
                    let shown = truncate_error_echo(src_node);
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidIdentifier,
                        format!("invalid edge src node '{shown}' at line {line_num}"),
                    ));
                }
                if tokens[2] != "->" {
                    let shown = truncate_error_echo(tokens[2]);
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::UnexpectedToken,
                        format!("expected '->' on edge line {line_num}, got '{shown}'"),
                    ));
                }
                let dst_node = tokens[3];
                if !is_valid_ident(dst_node) {
                    let shown = truncate_error_echo(dst_node);
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidIdentifier,
                        format!("invalid edge dst node '{shown}' at line {line_num}"),
                    ));
                }
                let (k, v) = tokens[4].split_once('=').ok_or_else(|| {
                    let shown = truncate_error_echo(tokens[4]);
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::UnknownKey,
                        format!("malformed edge token '{shown}' at line {line_num}"),
                    )
                })?;
                if k != "kind" {
                    let shown = truncate_error_echo(k);
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::UnknownKey,
                        format!("unknown edge key '{shown}' at line {line_num}"),
                    ));
                }
                let kind = CastEdgeKind::parse_str(v).ok_or_else(|| {
                    let shown = truncate_error_echo(v);
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidIdentifier,
                        format!("invalid edge kind '{shown}' at line {line_num}"),
                    )
                })?;
                if edges.len() >= MAX_CAST_EDGES {
                    return Err(limit_err(
                        ErrorStage::ParseCastGraph,
                        LimitResource::CastEdges,
                        MAX_CAST_EDGES as u64,
                    ));
                }
                edges.push(RawCastEdge {
                    src: src_node.to_string(),
                    dst: dst_node.to_string(),
                    kind,
                });
                section = Section::InEdges;
            }
            "shard" => {
                if !matches!(
                    section,
                    Section::InNodes | Section::InEdges | Section::InShards
                ) {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'shard' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 2 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("missing shard_id on shard line {line_num}"),
                    ));
                }
                let shard_id = tokens[1];
                if !is_valid_shard_id(shard_id) {
                    let shown = truncate_error_echo(shard_id);
                    return Err(syntax_err(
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
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed shard token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on shard line {line_num}"),
                        ));
                    }
                    match k {
                        "budget" => {
                            raw.budget = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid budget integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "header" => {
                            raw.header = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid header integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "align" => {
                            raw.align = Some(parse_strict_u64(v).ok_or_else(|| {
                                let shown = truncate_error_echo(v);
                                syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidInteger,
                                    format!("invalid align integer '{shown}' at line {line_num}"),
                                )
                            })?);
                        }
                        "end_align" => {
                            raw.end_align = Some(parse_strict_u64(v).ok_or_else(|| {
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
                            raw.order = Some(v.to_string());
                        }
                        _ => {
                            let shown = truncate_error_echo(k);
                            return Err(syntax_err(
                                line_num,
                                PlanSyntaxReason::UnknownKey,
                                format!("unknown shard key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }
                if shards.len() >= MAX_SHARDS {
                    return Err(limit_err(
                        ErrorStage::ParseCastGraph,
                        LimitResource::Shards,
                        MAX_SHARDS as u64,
                    ));
                }
                shards.push(raw);
                section = Section::InShards;
            }
            "bind" => {
                if !matches!(section, Section::InShards | Section::InBinds) {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::InvalidSectionOrder,
                        format!("'bind' directive out of section order at line {line_num}"),
                    ));
                }
                if tokens.len() < 5 {
                    return Err(syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("incomplete bind directive at line {line_num}"),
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
                let mut from_node: Option<String> = None;
                let mut to_node: Option<String> = None;
                let mut target_shard: Option<String> = None;
                let mut align: Option<u64> = None;

                for &tok in &tokens[2..] {
                    let (k, v) = tok.split_once('=').ok_or_else(|| {
                        let shown = truncate_error_echo(tok);
                        syntax_err(
                            line_num,
                            PlanSyntaxReason::UnknownKey,
                            format!("malformed bind token '{shown}' at line {line_num}"),
                        )
                    })?;
                    if !seen.insert(k) {
                        let shown = truncate_error_echo(k);
                        return Err(syntax_err(
                            line_num,
                            PlanSyntaxReason::DuplicateKey,
                            format!("duplicate key '{shown}' on bind line {line_num}"),
                        ));
                    }
                    match k {
                        "from" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid from node '{shown}' at line {line_num}"),
                                ));
                            }
                            from_node = Some(v.to_string());
                        }
                        "to" => {
                            if !is_valid_ident(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid to node '{shown}' at line {line_num}"),
                                ));
                            }
                            to_node = Some(v.to_string());
                        }
                        "shard" => {
                            if !is_valid_shard_id(v) {
                                let shown = truncate_error_echo(v);
                                return Err(syntax_err(
                                    line_num,
                                    PlanSyntaxReason::InvalidIdentifier,
                                    format!("invalid shard_id '{shown}' at line {line_num}"),
                                ));
                            }
                            target_shard = Some(v.to_string());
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
                                format!("unknown bind key '{shown}' at line {line_num}"),
                            ));
                        }
                    }
                }

                let from_node = from_node.ok_or_else(|| {
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("bind directive missing required 'from=' at line {line_num}"),
                    )
                })?;
                let to_node = to_node.ok_or_else(|| {
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("bind directive missing required 'to=' at line {line_num}"),
                    )
                })?;
                let target_shard = target_shard.ok_or_else(|| {
                    syntax_err(
                        line_num,
                        PlanSyntaxReason::MissingRequiredKey,
                        format!("bind directive missing required 'shard=' at line {line_num}"),
                    )
                })?;

                if binds.len() >= MAX_RULES {
                    return Err(limit_err(
                        ErrorStage::ParseCastGraph,
                        LimitResource::Rules,
                        MAX_RULES as u64,
                    ));
                }
                if matches!(selector, Selector::Glob(_)) {
                    if glob_count >= MAX_GLOB_RULES {
                        return Err(limit_err(
                            ErrorStage::ParseCastGraph,
                            LimitResource::GlobRules,
                            MAX_GLOB_RULES as u64,
                        ));
                    }
                    glob_count += 1;
                }

                let rule_index = binds.len();
                binds.push(RawBindRule {
                    rule_index,
                    selector,
                    from_node,
                    to_node,
                    target_shard,
                    align,
                });
                section = Section::InBinds;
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

    if section != Section::InBinds {
        return Err(syntax_err(
            last_line_num,
            PlanSyntaxReason::UnexpectedEof,
            "unexpected EOF before completing version, node, shard, and bind sections",
        ));
    }

    Ok(ParsedCastGraph {
        default: default_cfg,
        nodes,
        edges,
        shards,
        binds,
    })
}

fn check_edge_legality(
    src_spec: ValidatedNodeSpec,
    dst_spec: ValidatedNodeSpec,
    kind: CastEdgeKind,
) -> bool {
    match (src_spec, dst_spec) {
        (ValidatedNodeSpec::Primitive(a), ValidatedNodeSpec::Primitive(b)) => {
            if a == b || !a.is_legal_cast(b) {
                return false;
            }
            match kind {
                CastEdgeKind::Promote => b.byte_size() > a.byte_size(),
                CastEdgeKind::Narrow => b.byte_size() < a.byte_size(),
                CastEdgeKind::Quantize | CastEdgeKind::Dequantize => false,
            }
        }
        (ValidatedNodeSpec::Primitive(a), ValidatedNodeSpec::Quant(_)) => {
            matches!(a, DType::F32 | DType::Bf16 | DType::F16) && kind == CastEdgeKind::Quantize
        }
        (ValidatedNodeSpec::Quant(_), ValidatedNodeSpec::Primitive(b)) => {
            matches!(b, DType::F32 | DType::Bf16 | DType::F16) && kind == CastEdgeKind::Dequantize
        }
        (ValidatedNodeSpec::Quant(_), ValidatedNodeSpec::Quant(_)) => false,
    }
}

/// Runs Kahn's algorithm in canonical lexicographic order.
/// Returns `Ok(topo_order)` if acyclic, or `Err(canonical_cycle_string)` if any cycle exists.
fn kahn_topo_sort(node_names: &[&str], adj: &[Vec<usize>]) -> Result<Vec<usize>, String> {
    let n = node_names.len();
    let mut in_deg = vec![0usize; n];
    for nbrs in adj {
        for &v in nbrs {
            in_deg[v] += 1;
        }
    }

    let mut ready: BTreeSet<usize> = BTreeSet::new();
    for (u, &deg) in in_deg.iter().enumerate() {
        if deg == 0 {
            ready.insert(u);
        }
    }

    let mut topo = Vec::with_capacity(n);
    while let Some(u) = ready.pop_first() {
        topo.push(u);
        for &v in &adj[u] {
            in_deg[v] -= 1;
            if in_deg[v] == 0 {
                ready.insert(v);
            }
        }
    }

    if topo.len() == n {
        return Ok(topo);
    }

    // Extract a deterministic forward cycle witness from the residual subgraph.
    // Every residual node has at least one incoming edge from another residual node,
    // so following the lexicographically smallest residual predecessor always closes a cycle.
    let mut residual = vec![false; n];
    let mut first_residual = 0usize;
    let mut found_first = false;
    for (u, &deg) in in_deg.iter().enumerate() {
        if deg > 0 {
            residual[u] = true;
            if !found_first {
                first_residual = u;
                found_first = true;
            }
        }
    }

    let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, nbrs) in adj.iter().enumerate() {
        if !residual[u] {
            continue;
        }
        for &v in nbrs {
            if residual[v] {
                rev_adj[v].push(u);
            }
        }
    }
    for preds in &mut rev_adj {
        preds.sort_unstable();
    }

    let mut walk: Vec<usize> = Vec::new();
    let mut seen_pos: BTreeMap<usize, usize> = BTreeMap::new();
    let mut cur = first_residual;
    let repeat_pos = loop {
        if let Some(&pos) = seen_pos.get(&cur) {
            break pos;
        }
        seen_pos.insert(cur, walk.len());
        walk.push(cur);
        cur = rev_adj[cur][0];
    };

    // walk[repeat_pos..] traced backward: cur <- walk[last] <- ... <- walk[repeat_pos+1] <- cur
    let mut cycle_nodes: Vec<&str> = Vec::with_capacity(walk.len() - repeat_pos + 1);
    cycle_nodes.push(node_names[cur]);
    for &node_idx in walk[repeat_pos + 1..].iter().rev() {
        cycle_nodes.push(node_names[node_idx]);
    }
    cycle_nodes.push(node_names[cur]);
    Err(cycle_nodes.join("->"))
}

fn resolve_unique_paths_dp(
    node_names: &[&str],
    name_to_idx: &BTreeMap<&str, usize>,
    adj: &[Vec<usize>],
    topo: &[usize],
    pairs: &BTreeSet<(&str, &str)>,
) -> Result<Vec<CastPathEntry>, CompileError> {
    if pairs.len() > MAX_CAST_PATHS {
        return Err(limit_err(
            ErrorStage::CastGraph,
            LimitResource::CastPaths,
            MAX_CAST_PATHS as u64,
        ));
    }

    let n = node_names.len();
    let mut dp_cache: BTreeMap<usize, (Vec<u8>, Vec<Option<usize>>)> = BTreeMap::new();
    let mut entries = Vec::with_capacity(pairs.len());

    for (path_index, &(from_s, to_s)) in pairs.iter().enumerate() {
        let from_idx = name_to_idx[from_s];
        let to_idx = name_to_idx[to_s];

        if from_idx == to_idx {
            entries.push(CastPathEntry {
                path_index,
                from_node: from_s.to_string(),
                to_node: to_s.to_string(),
                nodes: vec![from_s.to_string()],
            });
            continue;
        }

        let (counts, prev) = dp_cache.entry(from_idx).or_insert_with(|| {
            let mut counts = vec![0u8; n];
            let mut prev: Vec<Option<usize>> = vec![None; n];
            counts[from_idx] = 1;
            for &u in topo {
                let c = counts[u];
                if c == 0 {
                    continue;
                }
                for &v in &adj[u] {
                    counts[v] = counts[v].saturating_add(c).min(2);
                    if prev[v].is_none() {
                        prev[v] = Some(u);
                    }
                }
            }
            (counts, prev)
        });

        match counts[to_idx] {
            0 => {
                return Err(CompileError::new(
                    ErrorCode::UnreachableCastPath,
                    ErrorStage::CastGraph,
                    format!("no directed cast path from '{from_s}' to '{to_s}'"),
                    vec![
                        ("from", ContextValue::Str(from_s.to_string())),
                        ("to", ContextValue::Str(to_s.to_string())),
                    ],
                ));
            }
            1 => {
                let mut rev_path = Vec::new();
                let mut cur = to_idx;
                rev_path.push(node_names[cur].to_string());
                while cur != from_idx {
                    let p = prev[cur].expect("unique path must have predecessor");
                    cur = p;
                    rev_path.push(node_names[cur].to_string());
                    if rev_path.len() > MAX_CAST_PATH_LEN {
                        return Err(limit_err(
                            ErrorStage::CastGraph,
                            LimitResource::CastPathLen,
                            MAX_CAST_PATH_LEN as u64,
                        ));
                    }
                }
                rev_path.reverse();
                if rev_path.len() > MAX_CAST_PATH_LEN {
                    return Err(limit_err(
                        ErrorStage::CastGraph,
                        LimitResource::CastPathLen,
                        MAX_CAST_PATH_LEN as u64,
                    ));
                }
                entries.push(CastPathEntry {
                    path_index,
                    from_node: from_s.to_string(),
                    to_node: to_s.to_string(),
                    nodes: rev_path,
                });
            }
            _ => {
                return Err(CompileError::new(
                    ErrorCode::AmbiguousCastPath,
                    ErrorStage::CastGraph,
                    format!("multiple directed cast paths from '{from_s}' to '{to_s}'"),
                    vec![
                        ("from", ContextValue::Str(from_s.to_string())),
                        ("to", ContextValue::Str(to_s.to_string())),
                    ],
                ));
            }
        }
    }

    Ok(entries)
}

pub(crate) fn validate_cast_graph_defs(
    parsed: &ParsedCastGraph,
    raw_tensors: &[RawTensorInput],
) -> Result<ValidatedCastGraphDefs, CompileError> {
    // 1. Validate nodes (uniqueness & repr/quant config)
    let mut nodes: BTreeMap<String, ValidatedNodeSpec> = BTreeMap::new();
    for raw in &parsed.nodes {
        if nodes.contains_key(&raw.id) {
            return Err(CompileError::new(
                ErrorCode::DuplicateNode,
                ErrorStage::CastGraph,
                format!("duplicate cast-graph node '{}'", raw.id),
                vec![("node", ContextValue::Str(raw.id.clone()))],
            ));
        }
        let repr = CastRepr::parse_str(&raw.repr).ok_or_else(|| {
            CompileError::new(
                ErrorCode::InvalidDtype,
                ErrorStage::CastGraph,
                format!("node '{}' has unknown repr '{}'", raw.id, raw.repr),
                vec![
                    ("node", ContextValue::Str(raw.id.clone())),
                    ("dtype", ContextValue::Str(raw.repr.clone())),
                ],
            )
        })?;
        let spec = match repr {
            CastRepr::Primitive(dt) => {
                if raw.block_size.is_some() || raw.scale_dtype.is_some() || raw.zp_dtype.is_some() {
                    return Err(CompileError::new(
                        ErrorCode::InvalidQuantConfig,
                        ErrorStage::CastGraph,
                        format!(
                            "primitive node '{}' forbids block_size/scale_dtype/zp_dtype",
                            raw.id
                        ),
                        vec![("node", ContextValue::Str(raw.id.clone()))],
                    ));
                }
                ValidatedNodeSpec::Primitive(dt)
            }
            CastRepr::Quant(scheme) => {
                let Some(bs) = raw.block_size else {
                    return Err(CompileError::new(
                        ErrorCode::InvalidQuantConfig,
                        ErrorStage::CastGraph,
                        format!("quant node '{}' requires block_size", raw.id),
                        vec![("node", ContextValue::Str(raw.id.clone()))],
                    ));
                };
                if !is_valid_block_size(bs) {
                    return Err(CompileError::new(
                        ErrorCode::InvalidQuantConfig,
                        ErrorStage::CastGraph,
                        format!("quant node '{}' has invalid block_size {bs}", raw.id),
                        vec![("node", ContextValue::Str(raw.id.clone()))],
                    ));
                }
                let Some(ref sd_s) = raw.scale_dtype else {
                    return Err(CompileError::new(
                        ErrorCode::InvalidQuantConfig,
                        ErrorStage::CastGraph,
                        format!("quant node '{}' requires scale_dtype", raw.id),
                        vec![("node", ContextValue::Str(raw.id.clone()))],
                    ));
                };
                let scale_dtype = match DType::parse_str(sd_s) {
                    Some(dt @ (DType::F32 | DType::Bf16 | DType::F16)) => dt,
                    _ => {
                        return Err(CompileError::new(
                            ErrorCode::InvalidQuantConfig,
                            ErrorStage::CastGraph,
                            format!(
                                "quant node '{}' scale_dtype must be f32, bf16, or f16",
                                raw.id
                            ),
                            vec![("node", ContextValue::Str(raw.id.clone()))],
                        ));
                    }
                };
                let zp_dtype = if scheme.is_asymmetric() {
                    let Some(ref zp_s) = raw.zp_dtype else {
                        return Err(CompileError::new(
                            ErrorCode::InvalidQuantConfig,
                            ErrorStage::CastGraph,
                            format!("asymmetric quant node '{}' requires zp_dtype", raw.id),
                            vec![("node", ContextValue::Str(raw.id.clone()))],
                        ));
                    };
                    match DType::parse_str(zp_s) {
                        Some(dt @ (DType::I8 | DType::U8)) => Some(dt),
                        _ => {
                            return Err(CompileError::new(
                                ErrorCode::InvalidQuantConfig,
                                ErrorStage::CastGraph,
                                format!(
                                    "asymmetric quant node '{}' zp_dtype must be i8 or u8",
                                    raw.id
                                ),
                                vec![("node", ContextValue::Str(raw.id.clone()))],
                            ));
                        }
                    }
                } else {
                    match raw.zp_dtype.as_deref() {
                        None | Some("none") => None,
                        Some(_) => {
                            return Err(CompileError::new(
                                ErrorCode::InvalidQuantConfig,
                                ErrorStage::CastGraph,
                                format!(
                                    "symmetric quant node '{}' forbids non-none zp_dtype",
                                    raw.id
                                ),
                                vec![("node", ContextValue::Str(raw.id.clone()))],
                            ));
                        }
                    }
                };
                ValidatedNodeSpec::Quant(QuantNodeConfig {
                    scheme,
                    block_size: bs,
                    scale_dtype,
                    zp_dtype,
                })
            }
        };
        nodes.insert(raw.id.clone(), spec);
    }

    // Known edge endpoints & duplicate edge check
    let node_names: Vec<&str> = nodes.keys().map(String::as_str).collect();
    let mut name_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    for (idx, &name) in node_names.iter().enumerate() {
        name_to_idx.insert(name, idx);
    }
    let mut seen_edges: BTreeSet<(&str, &str)> = BTreeSet::new();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); node_names.len()];

    for e in &parsed.edges {
        if !nodes.contains_key(&e.src) {
            return Err(CompileError::new(
                ErrorCode::UnknownNode,
                ErrorStage::CastGraph,
                format!("edge references unknown source node '{}'", e.src),
                vec![("node", ContextValue::Str(e.src.clone()))],
            ));
        }
        if !nodes.contains_key(&e.dst) {
            return Err(CompileError::new(
                ErrorCode::UnknownNode,
                ErrorStage::CastGraph,
                format!("edge references unknown destination node '{}'", e.dst),
                vec![("node", ContextValue::Str(e.dst.clone()))],
            ));
        }
        if !seen_edges.insert((e.src.as_str(), e.dst.as_str())) {
            return Err(CompileError::new(
                ErrorCode::DuplicateEdge,
                ErrorStage::CastGraph,
                format!("duplicate cast edge '{} -> {}'", e.src, e.dst),
                vec![
                    ("src", ContextValue::Str(e.src.clone())),
                    ("dst", ContextValue::Str(e.dst.clone())),
                ],
            ));
        }
        adj[name_to_idx[e.src.as_str()]].push(name_to_idx[e.dst.as_str()]);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
    }

    // 2. Kahn acyclicity check FIRST (so self-loops deterministically yield E_CAST_GRAPH_CYCLE)
    let topo = kahn_topo_sort(&node_names, &adj).map_err(|cycle| {
        CompileError::new(
            ErrorCode::CastGraphCycle,
            ErrorStage::CastGraph,
            format!("cast graph contains a cycle: {cycle}"),
            vec![("cycle", ContextValue::Str(cycle))],
        )
    })?;

    // 3. Strict edge legality
    for e in &parsed.edges {
        let src_spec = nodes[&e.src];
        let dst_spec = nodes[&e.dst];
        if !check_edge_legality(src_spec, dst_spec, e.kind) {
            return Err(CompileError::new(
                ErrorCode::IllegalCastEdge,
                ErrorStage::CastGraph,
                format!(
                    "illegal cast edge '{} -> {}' with kind '{}'",
                    e.src,
                    e.dst,
                    e.kind.as_str()
                ),
                vec![
                    ("src", ContextValue::Str(e.src.clone())),
                    ("dst", ContextValue::Str(e.dst.clone())),
                    ("kind", ContextValue::Str(e.kind.as_str().to_string())),
                ],
            ));
        }
    }

    // 4. Validate defaults & shards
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

    let mut shards: BTreeMap<String, ShardConfig> = BTreeMap::new();
    for raw in &parsed.shards {
        if shards.contains_key(&raw.shard_id) {
            return Err(CompileError::new(
                ErrorCode::DuplicateShard,
                ErrorStage::CastGraph,
                format!("duplicate shard_id '{}'", raw.shard_id),
                vec![("shard_id", ContextValue::Str(raw.shard_id.clone()))],
            ));
        }
        if let Some(a) = raw.align {
            if !is_valid_align(a) {
                return Err(CompileError::new(
                    ErrorCode::InvalidAlign,
                    ErrorStage::ValidateDefs,
                    format!("invalid shard '{}' align {a}", raw.shard_id),
                    vec![
                        ("shard_id", ContextValue::Str(raw.shard_id.clone())),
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
                    format!("invalid shard '{}' end_align {ea}", raw.shard_id),
                    vec![
                        ("shard_id", ContextValue::Str(raw.shard_id.clone())),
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
                    format!("invalid shard '{}' header {h}", raw.shard_id),
                    vec![
                        ("shard_id", ContextValue::Str(raw.shard_id.clone())),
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
                    format!("shard '{}' budget must be >= 1", raw.shard_id),
                    vec![
                        ("shard_id", ContextValue::Str(raw.shard_id.clone())),
                        ("budget", ContextValue::U64(b)),
                    ],
                ));
            }
        }
        let resolved_order = if let Some(ref ord_s) = raw.order {
            OrderMode::parse_str(ord_s).ok_or_else(|| {
                CompileError::new(
                    ErrorCode::InvalidOrder,
                    ErrorStage::ValidateDefs,
                    format!("invalid shard '{}' order '{ord_s}'", raw.shard_id),
                    vec![
                        ("shard_id", ContextValue::Str(raw.shard_id.clone())),
                        ("order", ContextValue::Str(ord_s.clone())),
                    ],
                )
            })?
        } else {
            def_order.unwrap_or(OrderMode::NameAsc)
        };
        let resolved_budget = raw.budget.or(def_budget).ok_or_else(|| {
            CompileError::new(
                ErrorCode::MissingBudget,
                ErrorStage::ValidateDefs,
                format!("shard '{}' has no resolved budget", raw.shard_id),
                vec![("shard_id", ContextValue::Str(raw.shard_id.clone()))],
            )
        })?;
        let resolved_align = raw.align.or(def_align).unwrap_or(DEFAULT_ALIGN_BYTES);
        let resolved_end_align = raw.end_align.or(def_end_align).unwrap_or(resolved_align);
        let resolved_header = raw.header.or(def_header).unwrap_or(DEFAULT_HEADER_BYTES);
        shards.insert(
            raw.shard_id.clone(),
            ShardConfig {
                shard_id: raw.shard_id.clone(),
                align_bytes: resolved_align,
                end_align_bytes: resolved_end_align,
                header_bytes: resolved_header,
                budget_bytes: resolved_budget,
                order: resolved_order,
            },
        );
    }

    // 5. Validate bind endpoints, shards, alignments & resolve unique paths
    let mut distinct_pairs: BTreeSet<(&str, &str)> = BTreeSet::new();
    for raw in &parsed.binds {
        let Some(from_spec) = nodes.get(&raw.from_node) else {
            return Err(CompileError::new(
                ErrorCode::UnknownNode,
                ErrorStage::CastGraph,
                format!(
                    "bind {} references unknown from node '{}'",
                    raw.rule_index, raw.from_node
                ),
                vec![("node", ContextValue::Str(raw.from_node.clone()))],
            ));
        };
        if !matches!(from_spec, ValidatedNodeSpec::Primitive(_)) {
            return Err(CompileError::new(
                ErrorCode::InvalidQuantConfig,
                ErrorStage::CastGraph,
                format!(
                    "bind {} from node '{}' must be a primitive dtype node",
                    raw.rule_index, raw.from_node
                ),
                vec![("node", ContextValue::Str(raw.from_node.clone()))],
            ));
        }
        if !nodes.contains_key(&raw.to_node) {
            return Err(CompileError::new(
                ErrorCode::UnknownNode,
                ErrorStage::CastGraph,
                format!(
                    "bind {} references unknown to node '{}'",
                    raw.rule_index, raw.to_node
                ),
                vec![("node", ContextValue::Str(raw.to_node.clone()))],
            ));
        }
        let target_cfg = shards.get(&raw.target_shard).ok_or_else(|| {
            CompileError::new(
                ErrorCode::UnknownShard,
                ErrorStage::ValidateDefs,
                format!(
                    "bind {} references unknown shard '{}'",
                    raw.rule_index, raw.target_shard
                ),
                vec![
                    ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                    ("shard_id", ContextValue::Str(raw.target_shard.clone())),
                ],
            )
        })?;
        if let Some(a) = raw.align {
            if !is_valid_align(a) {
                return Err(CompileError::new(
                    ErrorCode::InvalidAlign,
                    ErrorStage::ValidateDefs,
                    format!("bind {} has invalid align {a}", raw.rule_index),
                    vec![
                        ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                        ("align", ContextValue::U64(a)),
                    ],
                ));
            }
            if a < target_cfg.align_bytes {
                return Err(CompileError::new(
                    ErrorCode::AlignWeakensShard,
                    ErrorStage::ValidateDefs,
                    format!(
                        "bind {} align {} weakens shard '{}' align {}",
                        raw.rule_index, a, raw.target_shard, target_cfg.align_bytes
                    ),
                    vec![
                        ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                        ("shard_id", ContextValue::Str(raw.target_shard.clone())),
                        ("rule_align", ContextValue::U64(a)),
                        ("shard_align", ContextValue::U64(target_cfg.align_bytes)),
                    ],
                ));
            }
        }
        distinct_pairs.insert((raw.from_node.as_str(), raw.to_node.as_str()));
    }

    let cast_paths =
        resolve_unique_paths_dp(&node_names, &name_to_idx, &adj, &topo, &distinct_pairs)?;
    let mut pair_to_path_idx: BTreeMap<(&str, &str), usize> = BTreeMap::new();
    for entry in &cast_paths {
        pair_to_path_idx.insert(
            (entry.from_node.as_str(), entry.to_node.as_str()),
            entry.path_index,
        );
    }

    let mut binds = Vec::with_capacity(parsed.binds.len());
    for raw in &parsed.binds {
        let ValidatedNodeSpec::Primitive(from_dtype) = nodes[&raw.from_node] else {
            unreachable!();
        };
        let path_index = pair_to_path_idx[&(raw.from_node.as_str(), raw.to_node.as_str())];
        binds.push(ValidatedBindRule {
            rule_index: raw.rule_index,
            selector: raw.selector.clone(),
            from_node: raw.from_node.clone(),
            from_dtype,
            to_node: raw.to_node.clone(),
            path_index,
            target_shard: raw.target_shard.clone(),
            align: raw.align,
        });
    }

    // 6. Validate inventory tensors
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

    Ok(ValidatedCastGraphDefs {
        nodes,
        edges: parsed.edges.clone(),
        cast_paths,
        shards,
        binds,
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

fn quant_primary_bytes(scheme: QuantScheme, elem_count: u64) -> u64 {
    debug_assert!(elem_count >= 1);
    if scheme.is_four_bit() {
        ((elem_count - 1) / 2) + 1
    } else {
        elem_count
    }
}

fn quant_block_count(block_size: u64, elem_count: u64) -> u64 {
    debug_assert!(elem_count >= 1);
    (elem_count - 1)
        .checked_div(block_size)
        .map_or(1, |q| q + 1)
}

fn layout_tensor_overflow(shard_id: &str, name: &str, operation: &'static str) -> CompileError {
    CompileError::new(
        ErrorCode::IntOverflow,
        ErrorStage::Layout,
        format!("shard '{shard_id}' placement '{name}' overflow during {operation}"),
        vec![
            ("shard_id", ContextValue::Str(shard_id.to_string())),
            ("tensor", ContextValue::Str(name.to_string())),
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

fn cast_graph_overflow(stage: ErrorStage, operation: &'static str) -> CompileError {
    CompileError::new(
        ErrorCode::IntOverflow,
        stage,
        format!("cast-graph overflow during {operation}"),
        vec![("operation", ContextValue::Str(operation.to_string()))],
    )
}

pub(crate) fn compile_cast_graph_validated(
    defs: &ValidatedCastGraphDefs,
) -> Result<CompiledCastGraphPlan, CompileError> {
    // ---------------- Bijection (O(N + R) memory) ----------------
    let mut sorted_tensors: Vec<(&str, usize)> = defs
        .tensors
        .iter()
        .enumerate()
        .map(|(idx, t)| (t.name.as_str(), idx))
        .collect();
    sorted_tensors.sort_by(|a, b| a.0.cmp(b.0));

    for rule in &defs.binds {
        if let Selector::Exact(ref target) = rule.selector {
            if sorted_tensors
                .binary_search_by_key(&target.as_str(), |&(name, _)| name)
                .is_err()
            {
                return Err(CompileError::new(
                    ErrorCode::UnknownTensor,
                    ErrorStage::Bijection,
                    format!(
                        "bind {} exact selector '{}' does not exist in inventory",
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
    let mut rule_hits: Vec<usize> = vec![0; defs.binds.len()];
    let mut earliest_multi: usize = sorted_tensors.len();

    for rule in &defs.binds {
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
            .binds
            .iter()
            .filter(|rule| selector_matches(&rule.selector, name))
            .map(|rule| rule.rule_index as u64)
            .collect();
        return Err(CompileError::new(
            ErrorCode::BijectionDuplicateMatch,
            ErrorStage::Bijection,
            format!("tensor '{name}' matched multiple bind rules"),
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
                format!("tensor '{name}' matched 0 bind rules"),
                vec![("tensor", ContextValue::Str(name.to_string()))],
            ));
        }
    }

    for (r_idx, &hits) in rule_hits.iter().enumerate() {
        if hits == 0 {
            return Err(CompileError::new(
                ErrorCode::UnusedRule,
                ErrorStage::Bijection,
                format!("bind rule {r_idx} matched 0 tensors"),
                vec![("rule_index", ContextValue::U64(r_idx as u64))],
            ));
        }
    }

    // ---------------- Pre-allocation checked placement count guard ----------------
    let mut planned_placements: u64 = 0;
    for state in &match_state {
        let MatchState::One(r_idx) = *state else {
            unreachable!();
        };
        let to_spec = defs.nodes[&defs.binds[r_idx].to_node];
        let per_tensor: u64 = match to_spec {
            ValidatedNodeSpec::Primitive(_) => 1,
            ValidatedNodeSpec::Quant(q) => {
                if q.scheme.is_asymmetric() {
                    3
                } else {
                    2
                }
            }
        };
        planned_placements = planned_placements.checked_add(per_tensor).ok_or_else(|| {
            limit_err(
                ErrorStage::CastGraph,
                LimitResource::CastPlacements,
                MAX_CAST_PLACEMENTS as u64,
            )
        })?;
        if planned_placements > MAX_CAST_PLACEMENTS as u64 {
            return Err(limit_err(
                ErrorStage::CastGraph,
                LimitResource::CastPlacements,
                MAX_CAST_PLACEMENTS as u64,
            ));
        }
    }

    // ---------------- Synthesis & Cast Matching ----------------
    struct PendingPlacement {
        name: String,
        parent_tensor: String,
        role: CastTensorRole,
        rule_index: usize,
        path_index: usize,
        src_dtype: DType,
        dst_repr: CastRepr,
        cast_applied: bool,
        block_size: Option<u64>,
        shape: Vec<u64>,
        elem_count: u64,
        src_bytes: u64,
        dst_bytes: u64,
        align_bytes: u64,
    }

    let mut per_shard: BTreeMap<&str, Vec<PendingPlacement>> = BTreeMap::new();
    for sid in defs.shards.keys() {
        per_shard.insert(sid.as_str(), Vec::new());
    }

    let mut total_logical_elems_u128: u128 = 0;
    for (pos, &(_name, t_idx)) in sorted_tensors.iter().enumerate() {
        let MatchState::One(r_idx) = match_state[pos] else {
            unreachable!();
        };
        let t = &defs.tensors[t_idx];
        let rule = &defs.binds[r_idx];
        total_logical_elems_u128 += t.elem_count as u128;

        if t.src_dtype != rule.from_dtype {
            return Err(CompileError::new(
                ErrorCode::IllegalCast,
                ErrorStage::Cast,
                format!(
                    "tensor '{}' src_dtype '{}' does not match bind {} from node '{}' ({})",
                    t.name,
                    t.src_dtype.as_str(),
                    rule.rule_index,
                    rule.from_node,
                    rule.from_dtype.as_str()
                ),
                vec![
                    ("tensor", ContextValue::Str(t.name.clone())),
                    (
                        "src_dtype",
                        ContextValue::Str(t.src_dtype.as_str().to_string()),
                    ),
                    (
                        "dst_dtype",
                        ContextValue::Str(rule.from_dtype.as_str().to_string()),
                    ),
                ],
            ));
        }

        let shard_cfg = &defs.shards[&rule.target_shard];
        let eff_align = rule.align.unwrap_or(shard_cfg.align_bytes);
        let cast_applied = rule.from_node != rule.to_node;
        let to_spec = defs.nodes[&rule.to_node];
        let list = per_shard.get_mut(rule.target_shard.as_str()).unwrap();

        match to_spec {
            ValidatedNodeSpec::Primitive(dst_dt) => {
                let dst_bytes = t
                    .elem_count
                    .checked_mul(dst_dt.byte_size())
                    .ok_or_else(|| {
                        CompileError::new(
                            ErrorCode::IntOverflow,
                            ErrorStage::Cast,
                            format!("tensor '{}' dst_bytes overflow", t.name),
                            vec![
                                ("tensor", ContextValue::Str(t.name.clone())),
                                ("operation", ContextValue::Str("dst_bytes".to_string())),
                            ],
                        )
                    })?;
                list.push(PendingPlacement {
                    name: t.name.clone(),
                    parent_tensor: t.name.clone(),
                    role: CastTensorRole::Primary,
                    rule_index: rule.rule_index,
                    path_index: rule.path_index,
                    src_dtype: t.src_dtype,
                    dst_repr: CastRepr::Primitive(dst_dt),
                    cast_applied,
                    block_size: None,
                    shape: t.shape.clone(),
                    elem_count: t.elem_count,
                    src_bytes: t.src_bytes,
                    dst_bytes,
                    align_bytes: eff_align,
                });
            }
            ValidatedNodeSpec::Quant(q) => {
                let primary_bytes = quant_primary_bytes(q.scheme, t.elem_count);
                let blocks = quant_block_count(q.block_size, t.elem_count);

                let scale_name = format!("{}.__scale", t.name);
                debug_assert!(scale_name.len() <= MAX_SYNTH_TENSOR_NAME_LEN);
                if sorted_tensors
                    .binary_search_by_key(&scale_name.as_str(), |&(nm, _)| nm)
                    .is_ok()
                {
                    return Err(CompileError::new(
                        ErrorCode::SynthNameCollision,
                        ErrorStage::CastGraph,
                        format!("synthesized tensor '{scale_name}' collides with inventory tensor"),
                        vec![
                            ("tensor", ContextValue::Str(scale_name)),
                            ("source_tensor", ContextValue::Str(t.name.clone())),
                        ],
                    ));
                }
                let scale_bytes = compute_aux_bytes_checked(blocks, q.scale_dtype.byte_size())
                    .ok_or_else(|| cast_graph_overflow(ErrorStage::CastGraph, "cast_aux_bytes"))?;

                list.push(PendingPlacement {
                    name: t.name.clone(),
                    parent_tensor: t.name.clone(),
                    role: CastTensorRole::Primary,
                    rule_index: rule.rule_index,
                    path_index: rule.path_index,
                    src_dtype: t.src_dtype,
                    dst_repr: CastRepr::Quant(q.scheme),
                    cast_applied: true,
                    block_size: Some(q.block_size),
                    shape: t.shape.clone(),
                    elem_count: t.elem_count,
                    src_bytes: t.src_bytes,
                    dst_bytes: primary_bytes,
                    align_bytes: eff_align,
                });
                list.push(PendingPlacement {
                    name: scale_name,
                    parent_tensor: t.name.clone(),
                    role: CastTensorRole::AuxScale,
                    rule_index: rule.rule_index,
                    path_index: rule.path_index,
                    src_dtype: t.src_dtype,
                    dst_repr: CastRepr::Primitive(q.scale_dtype),
                    cast_applied: true,
                    block_size: Some(q.block_size),
                    shape: vec![blocks],
                    elem_count: blocks,
                    src_bytes: 0,
                    dst_bytes: scale_bytes,
                    align_bytes: eff_align,
                });

                if let Some(zp_dt) = q.zp_dtype {
                    let zp_name = format!("{}.__zp", t.name);
                    debug_assert!(zp_name.len() <= MAX_SYNTH_TENSOR_NAME_LEN);
                    if sorted_tensors
                        .binary_search_by_key(&zp_name.as_str(), |&(nm, _)| nm)
                        .is_ok()
                    {
                        return Err(CompileError::new(
                            ErrorCode::SynthNameCollision,
                            ErrorStage::CastGraph,
                            format!(
                                "synthesized tensor '{zp_name}' collides with inventory tensor"
                            ),
                            vec![
                                ("tensor", ContextValue::Str(zp_name)),
                                ("source_tensor", ContextValue::Str(t.name.clone())),
                            ],
                        ));
                    }
                    let zp_bytes = compute_aux_bytes_checked(blocks, zp_dt.byte_size())
                        .ok_or_else(|| {
                            cast_graph_overflow(ErrorStage::CastGraph, "cast_aux_bytes")
                        })?;
                    list.push(PendingPlacement {
                        name: zp_name,
                        parent_tensor: t.name.clone(),
                        role: CastTensorRole::AuxZeroPoint,
                        rule_index: rule.rule_index,
                        path_index: rule.path_index,
                        src_dtype: t.src_dtype,
                        dst_repr: CastRepr::Primitive(zp_dt),
                        cast_applied: true,
                        block_size: Some(q.block_size),
                        shape: vec![blocks],
                        elem_count: blocks,
                        src_bytes: 0,
                        dst_bytes: zp_bytes,
                        align_bytes: eff_align,
                    });
                }
            }
        }
    }

    for (&sid, list) in &per_shard {
        if list.is_empty() {
            return Err(CompileError::new(
                ErrorCode::EmptyShard,
                ErrorStage::Bijection,
                format!("shard '{sid}' received 0 placements"),
                vec![("shard_id", ContextValue::Str(sid.to_string()))],
            ));
        }
    }

    // ---------------- Layout & Analytical Padding Proof ----------------
    let mut shard_layouts: Vec<CastGraphShardLayout> = Vec::with_capacity(defs.shards.len());
    for (shard_index, (sid, cfg)) in defs.shards.iter().enumerate() {
        let mut items = per_shard.remove(sid.as_str()).unwrap();
        match cfg.order {
            OrderMode::NameAsc => items.sort_by(|a, b| a.name.cmp(&b.name)),
            OrderMode::SizeDescNameAsc => items.sort_by(|a, b| {
                b.dst_bytes
                    .cmp(&a.dst_bytes)
                    .then_with(|| a.name.cmp(&b.name))
            }),
            OrderMode::RuleOrderNameAsc => items.sort_by(|a, b| {
                a.rule_index
                    .cmp(&b.rule_index)
                    .then_with(|| a.name.cmp(&b.name))
            }),
        }

        let mut byte_pos = cfg.header_bytes;
        let mut pad_sum = 0u64;
        let mut src_sum = 0u64;
        let mut primary_payload_sum = 0u64;
        let mut aux_payload_sum = 0u64;
        let mut payload_sum = 0u64;
        let mut primary_count = 0u64;
        let mut aux_count = 0u64;
        let mut aligns: Vec<u64> = Vec::with_capacity(items.len());
        let mut placements = Vec::with_capacity(items.len());

        for item in items {
            let (offset_bytes, pad_before_bytes) = align_up_checked(byte_pos, item.align_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &item.name, "align_offset"))?;
            let end_bytes = offset_bytes
                .checked_add(item.dst_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &item.name, "end_bytes"))?;
            pad_sum = pad_sum
                .checked_add(pad_before_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &item.name, "pad_sum"))?;
            src_sum = src_sum
                .checked_add(item.src_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &item.name, "src_sum"))?;
            payload_sum = payload_sum
                .checked_add(item.dst_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &item.name, "payload_sum"))?;
            if item.role == CastTensorRole::Primary {
                primary_count += 1;
                primary_payload_sum = primary_payload_sum
                    .checked_add(item.dst_bytes)
                    .ok_or_else(|| layout_tensor_overflow(sid, &item.name, "payload_sum"))?;
            } else {
                aux_count += 1;
                aux_payload_sum = aux_payload_sum
                    .checked_add(item.dst_bytes)
                    .ok_or_else(|| layout_tensor_overflow(sid, &item.name, "payload_sum"))?;
            }
            aligns.push(item.align_bytes);
            byte_pos = end_bytes;

            placements.push(CastGraphPlacement {
                name: item.name,
                parent_tensor: item.parent_tensor,
                role: item.role,
                rule_index: item.rule_index,
                path_index: item.path_index,
                src_dtype: item.src_dtype,
                dst_repr: item.dst_repr,
                cast_applied: item.cast_applied,
                block_size: item.block_size,
                shape: item.shape,
                elem_count: item.elem_count,
                src_bytes: item.src_bytes,
                dst_bytes: item.dst_bytes,
                align_bytes: item.align_bytes,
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
        let pad_upper_bound_bytes = compute_pad_upper_bound_checked(&aligns, cfg.end_align_bytes)
            .ok_or_else(|| {
            cast_graph_overflow(ErrorStage::CastGraph, "cast_pad_upper_bound")
        })?;
        debug_assert!(total_pad_bytes <= pad_upper_bound_bytes);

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
        shard_layouts.push(CastGraphShardLayout {
            shard_index,
            shard_id: sid.clone(),
            order: cfg.order,
            align_bytes: cfg.align_bytes,
            end_align_bytes: cfg.end_align_bytes,
            header_bytes: cfg.header_bytes,
            budget_bytes: cfg.budget_bytes,
            placement_count: placements.len() as u64,
            primary_count,
            aux_count,
            src_bytes: src_sum,
            primary_payload_bytes: primary_payload_sum,
            aux_payload_bytes: aux_payload_sum,
            payload_bytes: payload_sum,
            tail_pad_bytes,
            total_pad_bytes,
            pad_upper_bound_bytes,
            total_bytes,
            budget_headroom_bytes,
            placements,
        });
    }

    let sum_field = |op: &'static str,
                     extract: fn(&CastGraphShardLayout) -> u64|
     -> Result<u64, CompileError> {
        let mut acc = 0u64;
        for s in &shard_layouts {
            acc = acc
                .checked_add(extract(s))
                .ok_or_else(|| cast_graph_overflow(ErrorStage::Layout, op))?;
        }
        Ok(acc)
    };

    let placement_count: u64 = shard_layouts.iter().map(|s| s.placement_count).sum();
    let aux_tensor_count: u64 = shard_layouts.iter().map(|s| s.aux_count).sum();
    let logical_src_bytes = sum_field("summary_total_src_bytes", |s| s.src_bytes)?;
    let primary_dst_bytes = sum_field("summary_total_dst_bytes", |s| s.primary_payload_bytes)?;
    let aux_dst_bytes = sum_field("summary_total_dst_bytes", |s| s.aux_payload_bytes)?;
    let total_dst_bytes = sum_field("summary_total_dst_bytes", |s| s.payload_bytes)?;
    let total_header_bytes = sum_field("summary_total_header_bytes", |s| s.header_bytes)?;
    let total_pad_bytes = sum_field("summary_total_pad_bytes", |s| s.total_pad_bytes)?;
    let total_plan_bytes = sum_field("summary_total_plan_bytes", |s| s.total_bytes)?;

    let effective_millibits_per_elem =
        compute_effective_millibits_checked(total_plan_bytes as u128, total_logical_elems_u128)
            .ok_or_else(|| {
                cast_graph_overflow(ErrorStage::CastGraph, "cast_effective_millibits")
            })?;
    let compression_bps =
        compute_compression_bps_checked(total_plan_bytes as u128, logical_src_bytes as u128)
            .ok_or_else(|| cast_graph_overflow(ErrorStage::CastGraph, "cast_compression_bps"))?;

    Ok(CompiledCastGraphPlan {
        schema_version: 1,
        summary: CastGraphSummary {
            shard_count: shard_layouts.len() as u64,
            source_tensor_count: defs.tensors.len() as u64,
            placement_count,
            aux_tensor_count,
            logical_src_bytes,
            primary_dst_bytes,
            aux_dst_bytes,
            total_dst_bytes,
            total_header_bytes,
            total_pad_bytes,
            total_plan_bytes,
            effective_millibits_per_elem,
            compression_bps,
        },
        cast_paths: defs.cast_paths.clone(),
        shards: shard_layouts,
    })
}

// ---------------------------------------------------------------------------
// Independent u128 Cast-Graph Verifier
// ---------------------------------------------------------------------------

const CAST_VERIFIER_LEGAL_CASTS: [(DType, DType); 26] = [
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

pub(crate) fn verify_compiled_cast_graph(
    defs: &ValidatedCastGraphDefs,
    compiled: &CompiledCastGraphPlan,
) -> Result<CastGraphVerifyReceipt, CompileError> {
    // 1. Independent DAG & cast_paths verification
    if compiled.schema_version != 1 {
        return Err(mismatch(
            VerifyCheck::CastGraphDag,
            format!("expected schema_version 1, got {}", compiled.schema_version),
            vec![],
        ));
    }

    // Re-verify every edge independently using standalone 26-entry table
    let mut edge_map: BTreeMap<(&str, &str), CastEdgeKind> = BTreeMap::new();
    for e in &defs.edges {
        let src_spec = defs.nodes[&e.src];
        let dst_spec = defs.nodes[&e.dst];
        let ok = match (src_spec, dst_spec) {
            (ValidatedNodeSpec::Primitive(a), ValidatedNodeSpec::Primitive(b)) => {
                a != b
                    && CAST_VERIFIER_LEGAL_CASTS.contains(&(a, b))
                    && ((e.kind == CastEdgeKind::Promote
                        && verifier_dtype_bytes_u128(b) > verifier_dtype_bytes_u128(a))
                        || (e.kind == CastEdgeKind::Narrow
                            && verifier_dtype_bytes_u128(b) < verifier_dtype_bytes_u128(a)))
            }
            (ValidatedNodeSpec::Primitive(a), ValidatedNodeSpec::Quant(_)) => {
                matches!(a, DType::F32 | DType::Bf16 | DType::F16)
                    && e.kind == CastEdgeKind::Quantize
            }
            (ValidatedNodeSpec::Quant(_), ValidatedNodeSpec::Primitive(b)) => {
                matches!(b, DType::F32 | DType::Bf16 | DType::F16)
                    && e.kind == CastEdgeKind::Dequantize
            }
            (ValidatedNodeSpec::Quant(_), ValidatedNodeSpec::Quant(_)) => false,
        };
        if !ok {
            return Err(mismatch(
                VerifyCheck::CastGraphDag,
                format!(
                    "edge '{} -> {}' failed independent legality check",
                    e.src, e.dst
                ),
                vec![],
            ));
        }
        edge_map.insert((e.src.as_str(), e.dst.as_str()), e.kind);
    }

    if compiled.cast_paths != defs.cast_paths {
        return Err(mismatch(
            VerifyCheck::CastGraphDag,
            "compiled cast_paths table does not match resolved unique DAG paths",
            vec![],
        ));
    }
    for (idx, cp) in compiled.cast_paths.iter().enumerate() {
        if cp.path_index != idx
            || cp.nodes.is_empty()
            || cp.nodes.len() > MAX_CAST_PATH_LEN
            || cp.nodes.first().map(String::as_str) != Some(cp.from_node.as_str())
            || cp.nodes.last().map(String::as_str) != Some(cp.to_node.as_str())
        {
            return Err(mismatch(
                VerifyCheck::CastGraphDag,
                format!("cast_paths[{idx}] has malformed path structure"),
                vec![],
            ));
        }
        for pair in cp.nodes.windows(2) {
            if !edge_map.contains_key(&(pair[0].as_str(), pair[1].as_str())) {
                return Err(mismatch(
                    VerifyCheck::CastGraphDag,
                    format!(
                        "cast_paths[{idx}] contains non-existent edge '{} -> {}'",
                        pair[0], pair[1]
                    ),
                    vec![],
                ));
            }
        }
    }

    // 2. Canonical shard set & resolved configs
    if compiled.shards.is_empty() || compiled.shards.len() != defs.shards.len() {
        return Err(mismatch(
            VerifyCheck::SchemaShardSet,
            format!(
                "compiled shard count {} != declared {}",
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
            || shard.order != cfg.order
            || shard.align_bytes != cfg.align_bytes
            || shard.end_align_bytes != cfg.end_align_bytes
            || shard.header_bytes != cfg.header_bytes
            || shard.budget_bytes != cfg.budget_bytes
        {
            return Err(mismatch(
                VerifyCheck::SchemaShardSet,
                format!("shard '{}' violates canonical config", shard.shard_id),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
    }

    // 3. Independent source-tensor bijection & bind surjectivity
    let mut inv_map: BTreeMap<&str, &ValidatedTensor> = BTreeMap::new();
    for t in &defs.tensors {
        inv_map.insert(t.name.as_str(), t);
    }

    let mut tensor_rule: BTreeMap<&str, usize> = BTreeMap::new();
    let mut rule_hits = vec![0usize; defs.binds.len()];
    for t in &defs.tensors {
        let mut matched: Option<usize> = None;
        let mut count = 0usize;
        for rule in &defs.binds {
            if verifier_selector_matches(&rule.selector, &t.name) {
                count += 1;
                matched = Some(rule.rule_index);
            }
        }
        if count != 1 {
            return Err(mismatch(
                VerifyCheck::RuleMatch,
                format!(
                    "tensor '{}' matched {} bind rules (expected 1)",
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
                format!("bind rule {r_idx} matched 0 tensors"),
                vec![("rule_index", ContextValue::U64(r_idx as u64))],
            ));
        }
    }

    // Collect placements by parent tensor while verifying unique names & shard targeting
    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    let mut by_parent: BTreeMap<&str, Vec<(&CastGraphShardLayout, &CastGraphPlacement)>> =
        BTreeMap::new();

    for shard in &compiled.shards {
        if shard.placements.is_empty() || shard.placement_count != shard.placements.len() as u64 {
            return Err(mismatch(
                VerifyCheck::Bijection,
                format!("shard '{}' has invalid placement_count", shard.shard_id),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
        for p in &shard.placements {
            if !seen_names.insert(p.name.as_str()) {
                return Err(mismatch(
                    VerifyCheck::Bijection,
                    format!("duplicate placement name '{}'", p.name),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(p.name.clone())),
                    ],
                ));
            }
            if !inv_map.contains_key(p.parent_tensor.as_str()) {
                return Err(mismatch(
                    VerifyCheck::Bijection,
                    format!(
                        "placement '{}' references unknown parent_tensor '{}'",
                        p.name, p.parent_tensor
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(p.name.clone())),
                    ],
                ));
            }
            let r_idx = tensor_rule[p.parent_tensor.as_str()];
            let rule = &defs.binds[r_idx];
            if p.path_index >= compiled.cast_paths.len() || p.path_index != rule.path_index {
                return Err(mismatch(
                    VerifyCheck::CastGraphDag,
                    format!(
                        "placement '{}' path_index {} != expected {}",
                        p.name, p.path_index, rule.path_index
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(p.name.clone())),
                    ],
                ));
            }
            if p.rule_index != r_idx || rule.target_shard != shard.shard_id {
                return Err(mismatch(
                    VerifyCheck::RuleMatch,
                    format!("placement '{}' violates bind rule {}", p.name, r_idx),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(p.name.clone())),
                    ],
                ));
            }
            by_parent
                .entry(p.parent_tensor.as_str())
                .or_default()
                .push((shard, p));
        }
    }

    if by_parent.len() != inv_map.len() {
        for &inv_name in inv_map.keys() {
            if !by_parent.contains_key(inv_name) {
                return Err(mismatch(
                    VerifyCheck::Bijection,
                    format!("inventory tensor '{inv_name}' missing from cast-graph plan"),
                    vec![("tensor", ContextValue::Str(inv_name.to_string()))],
                ));
            }
        }
    }

    // 4. Independent Primary + Auxiliary Synthesis & Alignment Inheritance Check
    for (&parent_name, group) in &by_parent {
        let inv = inv_map[parent_name];
        let rule = &defs.binds[tensor_rule[parent_name]];
        if inv.src_dtype != rule.from_dtype {
            return Err(mismatch(
                VerifyCheck::CastLegality,
                format!(
                    "tensor '{parent_name}' src_dtype '{}' does not match bind {} from node '{}' ({})",
                    inv.src_dtype.as_str(),
                    rule.rule_index,
                    rule.from_node,
                    rule.from_dtype.as_str()
                ),
                vec![
                    ("shard_id", ContextValue::Str(rule.target_shard.clone())),
                    ("tensor", ContextValue::Str(parent_name.to_string())),
                    (
                        "src_dtype",
                        ContextValue::Str(inv.src_dtype.as_str().to_string()),
                    ),
                    (
                        "dst_dtype",
                        ContextValue::Str(rule.from_dtype.as_str().to_string()),
                    ),
                ],
            ));
        }
        let to_spec = defs.nodes[&rule.to_node];
        let shard_cfg = &defs.shards[&rule.target_shard];
        let expected_align = rule.align.unwrap_or(shard_cfg.align_bytes);

        let mut elem_128: u128 = 1;
        for &d in &inv.shape {
            elem_128 = elem_128.checked_mul(d as u128).ok_or_else(|| {
                mismatch(
                    VerifyCheck::CastGraphSynthesis,
                    format!("parent '{parent_name}' elem_count overflow"),
                    vec![("tensor", ContextValue::Str(parent_name.to_string()))],
                )
            })?;
        }
        let src_128 = elem_128 * verifier_dtype_bytes_u128(inv.src_dtype);

        let synth_err = |msg: String, tensor: String| {
            mismatch(
                VerifyCheck::CastGraphSynthesis,
                msg,
                vec![
                    ("shard_id", ContextValue::Str(rule.target_shard.clone())),
                    ("tensor", ContextValue::Str(tensor)),
                ],
            )
        };

        match to_spec {
            ValidatedNodeSpec::Primitive(dst_dt) => {
                if group.len() != 1 {
                    return Err(synth_err(
                        format!(
                            "primitive tensor '{parent_name}' expected 1 placement, got {}",
                            group.len()
                        ),
                        parent_name.to_string(),
                    ));
                }
                let p = group[0].1;
                let dst_128 = elem_128 * verifier_dtype_bytes_u128(dst_dt);
                if p.name != parent_name
                    || p.role != CastTensorRole::Primary
                    || p.src_dtype != inv.src_dtype
                    || p.dst_repr != CastRepr::Primitive(dst_dt)
                    || p.cast_applied != (rule.from_node != rule.to_node)
                    || p.block_size.is_some()
                    || p.shape != inv.shape
                    || (p.elem_count as u128) != elem_128
                    || (p.src_bytes as u128) != src_128
                    || (p.dst_bytes as u128) != dst_128
                    || p.align_bytes != expected_align
                {
                    return Err(synth_err(
                        format!("primitive placement '{}' failed synthesis check", p.name),
                        p.name.clone(),
                    ));
                }
            }
            ValidatedNodeSpec::Quant(q) => {
                let expected_count = if q.scheme.is_asymmetric() { 3 } else { 2 };
                if group.len() != expected_count {
                    return Err(synth_err(
                        format!(
                            "quantized tensor '{parent_name}' expected {expected_count} placements, got {}",
                            group.len()
                        ),
                        parent_name.to_string(),
                    ));
                }
                let blocks_128: u128 = (elem_128 - 1)
                    .checked_div(u128::from(q.block_size))
                    .map_or(1, |q| q + 1);
                let primary_128: u128 = if q.scheme.is_four_bit() {
                    ((elem_128 - 1) / 2) + 1
                } else {
                    elem_128
                };
                let scale_128 = blocks_128 * verifier_dtype_bytes_u128(q.scale_dtype);

                let expected_scale_name = format!("{parent_name}.__scale");
                let expected_zp_name = format!("{parent_name}.__zp");

                let mut seen_primary = false;
                let mut seen_scale = false;
                let mut seen_zp = false;

                for &(_, p) in group {
                    if p.align_bytes != expected_align {
                        return Err(synth_err(
                            format!(
                                "placement '{}' align_bytes {} != inherited {}",
                                p.name, p.align_bytes, expected_align
                            ),
                            p.name.clone(),
                        ));
                    }
                    match p.role {
                        CastTensorRole::Primary => {
                            if seen_primary
                                || p.name != parent_name
                                || p.src_dtype != inv.src_dtype
                                || p.dst_repr != CastRepr::Quant(q.scheme)
                                || !p.cast_applied
                                || p.block_size != Some(q.block_size)
                                || p.shape != inv.shape
                                || (p.elem_count as u128) != elem_128
                                || (p.src_bytes as u128) != src_128
                                || (p.dst_bytes as u128) != primary_128
                            {
                                return Err(synth_err(
                                    format!("primary quantized placement '{}' mismatch", p.name),
                                    p.name.clone(),
                                ));
                            }
                            seen_primary = true;
                        }
                        CastTensorRole::AuxScale => {
                            if seen_scale
                                || p.name != expected_scale_name
                                || p.src_dtype != inv.src_dtype
                                || p.dst_repr != CastRepr::Primitive(q.scale_dtype)
                                || !p.cast_applied
                                || p.block_size != Some(q.block_size)
                                || p.shape.len() != 1
                                || (p.shape[0] as u128) != blocks_128
                                || (p.elem_count as u128) != blocks_128
                                || p.src_bytes != 0
                                || (p.dst_bytes as u128) != scale_128
                            {
                                return Err(synth_err(
                                    format!("aux scale placement '{}' mismatch", p.name),
                                    p.name.clone(),
                                ));
                            }
                            seen_scale = true;
                        }
                        CastTensorRole::AuxZeroPoint => {
                            let Some(zp_dt) = q.zp_dtype else {
                                return Err(synth_err(
                                    format!(
                                        "unexpected aux_zp placement '{}' for symmetric quant",
                                        p.name
                                    ),
                                    p.name.clone(),
                                ));
                            };
                            let zp_128 = blocks_128 * verifier_dtype_bytes_u128(zp_dt);
                            if seen_zp
                                || p.name != expected_zp_name
                                || p.src_dtype != inv.src_dtype
                                || p.dst_repr != CastRepr::Primitive(zp_dt)
                                || !p.cast_applied
                                || p.block_size != Some(q.block_size)
                                || p.shape.len() != 1
                                || (p.shape[0] as u128) != blocks_128
                                || (p.elem_count as u128) != blocks_128
                                || p.src_bytes != 0
                                || (p.dst_bytes as u128) != zp_128
                            {
                                return Err(synth_err(
                                    format!("aux zp placement '{}' mismatch", p.name),
                                    p.name.clone(),
                                ));
                            }
                            seen_zp = true;
                        }
                    }
                }
                if !seen_primary || !seen_scale || (q.scheme.is_asymmetric() && !seen_zp) {
                    return Err(synth_err(
                        format!("incomplete synthesis set for '{parent_name}'"),
                        parent_name.to_string(),
                    ));
                }
            }
        }
    }

    // 5. Intra-shard ordering
    for shard in &compiled.shards {
        for pair in shard.placements.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            let ordered = match shard.order {
                OrderMode::NameAsc => a.name < b.name,
                OrderMode::SizeDescNameAsc => {
                    a.dst_bytes > b.dst_bytes || (a.dst_bytes == b.dst_bytes && a.name < b.name)
                }
                OrderMode::RuleOrderNameAsc => {
                    a.rule_index < b.rule_index || (a.rule_index == b.rule_index && a.name < b.name)
                }
            };
            if !ordered {
                return Err(mismatch(
                    VerifyCheck::IntraShardOrder,
                    format!(
                        "shard '{}' violates order '{}' at '{}'",
                        shard.shard_id,
                        shard.order.as_str(),
                        b.name
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(b.name.clone())),
                    ],
                ));
            }
        }
    }

    // 6. Alignment divisibility
    for shard in &compiled.shards {
        for p in &shard.placements {
            if p.offset_bytes % p.align_bytes != 0 || p.offset_bytes % shard.align_bytes != 0 {
                return Err(mismatch(
                    VerifyCheck::Alignment,
                    format!(
                        "placement '{}' offset {} not aligned to {}",
                        p.name, p.offset_bytes, p.align_bytes
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(p.name.clone())),
                        ("offset_bytes", ContextValue::U64(p.offset_bytes)),
                        ("align_bytes", ContextValue::U64(p.align_bytes)),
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

    // 7. Minimal padding bounds
    for shard in &compiled.shards {
        for p in &shard.placements {
            if p.pad_before_bytes >= p.align_bytes {
                return Err(mismatch(
                    VerifyCheck::MinimalPadding,
                    format!(
                        "placement '{}' pad_before_bytes {} >= align_bytes {}",
                        p.name, p.pad_before_bytes, p.align_bytes
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(p.name.clone())),
                        ("pad_before_bytes", ContextValue::U64(p.pad_before_bytes)),
                        ("align_bytes", ContextValue::U64(p.align_bytes)),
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

    // 8. Contiguous partition in u128
    for shard in &compiled.shards {
        let mut pos: u128 = shard.header_bytes as u128;
        for p in &shard.placements {
            let expected_off = pos + (p.pad_before_bytes as u128);
            let expected_end = (p.offset_bytes as u128) + (p.dst_bytes as u128);
            if expected_off != (p.offset_bytes as u128)
                || expected_end != (p.end_bytes as u128)
                || p.offset_bytes >= p.end_bytes
            {
                return Err(mismatch(
                    VerifyCheck::ContiguousPartition,
                    format!(
                        "shard '{}' placement '{}' breaks contiguous partition",
                        shard.shard_id, p.name
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(p.name.clone())),
                    ],
                ));
            }
            pos = p.end_bytes as u128;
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

    // 9 & 10. Analytical padding upper bound proof + per-shard conservation in u128
    let mut g_placements: u128 = 0;
    let mut g_aux: u128 = 0;
    let mut g_src: u128 = 0;
    let mut g_prim_dst: u128 = 0;
    let mut g_aux_dst: u128 = 0;
    let mut g_dst: u128 = 0;
    let mut g_header: u128 = 0;
    let mut g_pad: u128 = 0;
    let mut g_plan: u128 = 0;

    for shard in &compiled.shards {
        let mut s_prim_cnt: u128 = 0;
        let mut s_aux_cnt: u128 = 0;
        let mut s_src: u128 = 0;
        let mut s_prim_dst: u128 = 0;
        let mut s_aux_dst: u128 = 0;
        let mut s_pad: u128 = 0;
        let mut s_pad_bound: u128 = (shard.end_align_bytes as u128) - 1;

        for p in &shard.placements {
            s_src += p.src_bytes as u128;
            s_pad += p.pad_before_bytes as u128;
            s_pad_bound += (p.align_bytes as u128) - 1;
            if p.role == CastTensorRole::Primary {
                s_prim_cnt += 1;
                s_prim_dst += p.dst_bytes as u128;
            } else {
                s_aux_cnt += 1;
                s_aux_dst += p.dst_bytes as u128;
            }
        }
        s_pad += shard.tail_pad_bytes as u128;
        let s_dst = s_prim_dst + s_aux_dst;

        if (shard.pad_upper_bound_bytes as u128) != s_pad_bound
            || (shard.total_pad_bytes as u128) > s_pad_bound
        {
            return Err(mismatch(
                VerifyCheck::CastGraphOverheadProof,
                format!(
                    "shard '{}' failed analytical padding upper bound proof",
                    shard.shard_id
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }

        let headroom_ok = shard.total_bytes <= shard.budget_bytes
            && shard.budget_headroom_bytes == shard.budget_bytes - shard.total_bytes;
        let sums_ok = s_prim_cnt == shard.primary_count as u128
            && s_aux_cnt == shard.aux_count as u128
            && s_src == shard.src_bytes as u128
            && s_prim_dst == shard.primary_payload_bytes as u128
            && s_aux_dst == shard.aux_payload_bytes as u128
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

        g_placements += shard.placements.len() as u128;
        g_aux += s_aux_cnt;
        g_src += s_src;
        g_prim_dst += s_prim_dst;
        g_aux_dst += s_aux_dst;
        g_dst += s_dst;
        g_header += shard.header_bytes as u128;
        g_pad += s_pad;
        g_plan += shard.total_bytes as u128;
    }

    // 11. Summary overhead metrics & global conservation in u128
    let g_elems: u128 = defs.tensors.iter().map(|t| t.elem_count as u128).sum();
    let expected_millibits = compute_effective_millibits_checked(g_plan, g_elems);
    let expected_bps = compute_compression_bps_checked(g_plan, g_src);
    let sum = &compiled.summary;

    if expected_millibits != Some(sum.effective_millibits_per_elem) {
        return Err(mismatch(
            VerifyCheck::CastGraphOverheadProof,
            "summary.effective_millibits_per_elem failed u128 overhead proof",
            vec![(
                "field",
                ContextValue::Str("effective_millibits_per_elem".to_string()),
            )],
        ));
    }
    if expected_bps != Some(sum.compression_bps) {
        return Err(mismatch(
            VerifyCheck::CastGraphOverheadProof,
            "summary.compression_bps failed u128 overhead proof",
            vec![("field", ContextValue::Str("compression_bps".to_string()))],
        ));
    }

    let checks: [(&'static str, bool); 12] = [
        (
            "shard_count",
            sum.shard_count == compiled.shards.len() as u64,
        ),
        (
            "source_tensor_count",
            sum.source_tensor_count == defs.tensors.len() as u64,
        ),
        (
            "placement_count",
            sum.placement_count as u128 == g_placements,
        ),
        ("aux_tensor_count", sum.aux_tensor_count as u128 == g_aux),
        ("logical_src_bytes", sum.logical_src_bytes as u128 == g_src),
        (
            "primary_dst_bytes",
            sum.primary_dst_bytes as u128 == g_prim_dst,
        ),
        ("aux_dst_bytes", sum.aux_dst_bytes as u128 == g_aux_dst),
        ("total_dst_bytes", sum.total_dst_bytes as u128 == g_dst),
        (
            "total_header_bytes",
            sum.total_header_bytes as u128 == g_header,
        ),
        ("total_pad_bytes", sum.total_pad_bytes as u128 == g_pad),
        ("total_plan_bytes", sum.total_plan_bytes as u128 == g_plan),
        ("total_plan_bytes", g_header + g_dst + g_pad == g_plan),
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

    Ok(CastGraphVerifyReceipt {
        schema_version: 1,
        status: "ok".to_string(),
        verified_shards: compiled.summary.shard_count,
        verified_source_tensors: compiled.summary.source_tensor_count,
        verified_placements: compiled.summary.placement_count,
        total_plan_bytes: compiled.summary.total_plan_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defensive_cap_bounded_cast_graph_overflow_helpers_fail_closed() {
        // Cover the 4 cap-bounded defensive cast-graph overflow operations directly without loosening caps.
        assert_eq!(compute_aux_bytes_checked(u64::MAX, 2), None);
        let e_aux = cast_graph_overflow(ErrorStage::CastGraph, "cast_aux_bytes");
        assert_eq!(e_aux.code, ErrorCode::IntOverflow);
        assert_eq!(e_aux.stage, ErrorStage::CastGraph);
        assert_eq!(
            e_aux.context,
            vec![("operation", ContextValue::Str("cast_aux_bytes".to_string()))]
        );

        assert_eq!(compute_pad_upper_bound_checked(&[u64::MAX, 2], 4096), None);
        let e_pad = cast_graph_overflow(ErrorStage::CastGraph, "cast_pad_upper_bound");
        assert_eq!(
            e_pad.context,
            vec![(
                "operation",
                ContextValue::Str("cast_pad_upper_bound".to_string())
            )]
        );

        // Both u128 multiply overflow and u64::try_from narrowing overflow return None
        assert_eq!(compute_effective_millibits_checked(u128::MAX, 1), None);
        assert_eq!(
            compute_effective_millibits_checked(u128::from(u64::MAX), 1),
            None
        );
        let e_mb = cast_graph_overflow(ErrorStage::CastGraph, "cast_effective_millibits");
        assert_eq!(
            e_mb.context,
            vec![(
                "operation",
                ContextValue::Str("cast_effective_millibits".to_string())
            )]
        );

        assert_eq!(compute_compression_bps_checked(u128::MAX, 1), None);
        assert_eq!(
            compute_compression_bps_checked(u128::from(u64::MAX), 1),
            None
        );
        let e_bps = cast_graph_overflow(ErrorStage::CastGraph, "cast_compression_bps");
        assert_eq!(
            e_bps.context,
            vec![(
                "operation",
                ContextValue::Str("cast_compression_bps".to_string())
            )]
        );
    }
}
