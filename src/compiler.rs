use std::collections::{BTreeMap, BTreeSet};

use crate::limits::{
    DEFAULT_ALIGN_BYTES, DEFAULT_HEADER_BYTES, MAX_ALIGN_BYTES, MAX_HEADER_BYTES, MAX_SHAPE_DIMS,
};
use crate::model::{
    AssignRule, CompileError, CompiledPlan, ContextValue, DType, ErrorCode, ErrorStage, OrderMode,
    ParsedPlan, PlanSummary, RawTensorInput, Selector, ShardConfig, ShardLayout, TensorPlacement,
    ValidatedTensor,
};
use crate::parse_plan::glob_match;

#[cfg(feature = "mutants")]
use crate::model::is_mutant;

pub(crate) struct ValidatedDefs {
    pub shards: BTreeMap<String, ShardConfig>,
    #[cfg_attr(not(feature = "mutants"), allow(dead_code))]
    pub shard_decl_order: Vec<String>,
    pub rules: Vec<AssignRule>,
    pub tensors: Vec<ValidatedTensor>,
}

/// Checked power-of-two alignment helper.
///
/// Returns `Some((aligned_offset, pad_bytes))` with `0 <= pad_bytes < align`,
/// or `None` if rounding up would exceed `u64::MAX`.
pub fn align_up_checked(offset: u64, align: u64) -> Option<(u64, u64)> {
    debug_assert!(align > 0 && align.is_power_of_two());
    let rem = offset & (align - 1);
    if rem == 0 {
        Some((offset, 0))
    } else {
        let pad = align - rem;
        offset.checked_add(pad).map(|aligned| (aligned, pad))
    }
}

fn is_valid_align(v: u64) -> bool {
    (1..=MAX_ALIGN_BYTES).contains(&v) && v.is_power_of_two()
}

pub(crate) fn validate_defs(
    parsed: &ParsedPlan,
    raw_tensors: &[RawTensorInput],
) -> Result<ValidatedDefs, CompileError> {
    #[cfg(feature = "mutants")]
    let mutant_d07 = is_mutant("D07");
    #[cfg(not(feature = "mutants"))]
    let mutant_d07 = false;

    #[cfg(feature = "mutants")]
    let mutant_d11 = is_mutant("D11");
    #[cfg(not(feature = "mutants"))]
    let mutant_d11 = false;

    // Stage 4a: Plan definitions (file line order)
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
    let mut shard_decl_order: Vec<String> = Vec::with_capacity(parsed.shards.len());

    for raw in &parsed.shards {
        if shards.contains_key(&raw.shard_id) {
            return Err(CompileError::new(
                ErrorCode::DuplicateShard,
                ErrorStage::ValidateDefs,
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
        let resolved_end_align = if mutant_d11 {
            raw.end_align
                .or(def_end_align)
                .or(def_align)
                .unwrap_or(resolved_align)
        } else {
            raw.end_align.or(def_end_align).unwrap_or(resolved_align)
        };
        let resolved_header = raw.header.or(def_header).unwrap_or(DEFAULT_HEADER_BYTES);

        shard_decl_order.push(raw.shard_id.clone());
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

    let mut rules: Vec<AssignRule> = Vec::with_capacity(parsed.rules.len());
    for raw in &parsed.rules {
        let target_cfg = shards.get(&raw.target_shard).ok_or_else(|| {
            CompileError::new(
                ErrorCode::UnknownShard,
                ErrorStage::ValidateDefs,
                format!(
                    "rule {} references unknown shard '{}'",
                    raw.rule_index, raw.target_shard
                ),
                vec![
                    ("rule_index", ContextValue::U64(raw.rule_index as u64)),
                    ("shard_id", ContextValue::Str(raw.target_shard.clone())),
                ],
            )
        })?;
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
            if a < target_cfg.align_bytes {
                return Err(CompileError::new(
                    ErrorCode::AlignWeakensShard,
                    ErrorStage::ValidateDefs,
                    format!(
                        "rule {} align {} weakens shard '{}' align {}",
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
        rules.push(AssignRule {
            rule_index: raw.rule_index,
            selector: raw.selector.clone(),
            target_shard: raw.target_shard.clone(),
            cast,
            align: raw.align,
        });
    }

    // Stage 4b: Inventory definitions (input order)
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
            if mutant_d07 {
                elem_count = elem_count.wrapping_mul(d);
            } else {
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
        }
        let src_bytes = if mutant_d07 {
            elem_count.wrapping_mul(src_dtype.byte_size())
        } else {
            elem_count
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
                })?
        };

        tensors.push(ValidatedTensor {
            name: raw.name.clone(),
            src_dtype,
            shape: raw.shape.clone(),
            elem_count,
            src_bytes,
        });
    }

    Ok(ValidatedDefs {
        shards,
        shard_decl_order,
        rules,
        tensors,
    })
}

fn layout_tensor_overflow(shard_id: &str, tensor: &str, operation: &'static str) -> CompileError {
    CompileError::new(
        ErrorCode::IntOverflow,
        ErrorStage::Layout,
        format!("shard '{shard_id}' tensor '{tensor}' overflow during {operation}"),
        vec![
            ("shard_id", ContextValue::Str(shard_id.to_string())),
            ("tensor", ContextValue::Str(tensor.to_string())),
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
        format!("global summary overflow during {operation}"),
        vec![("operation", ContextValue::Str(operation.to_string()))],
    )
}

fn sum_u64_field_checked(
    values: impl IntoIterator<Item = u64>,
    op: &'static str,
    wrap: bool,
) -> Result<u64, CompileError> {
    let mut acc = 0u64;
    for v in values {
        if wrap {
            acc = acc.wrapping_add(v);
        } else {
            acc = acc.checked_add(v).ok_or_else(|| summary_overflow(op))?;
        }
    }
    Ok(acc)
}

fn add_pad_checked(
    acc: u64,
    inc: u64,
    sid: &str,
    tensor: Option<&str>,
    op: &'static str,
    wrap: bool,
) -> Result<u64, CompileError> {
    if wrap {
        Ok(acc.wrapping_add(inc))
    } else {
        acc.checked_add(inc).ok_or_else(|| match tensor {
            Some(name) => layout_tensor_overflow(sid, name, op),
            None => layout_shard_overflow(sid, op),
        })
    }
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

pub(crate) fn compile_validated(defs: &ValidatedDefs) -> Result<CompiledPlan, CompileError> {
    #[cfg(feature = "mutants")]
    let (
        mutant_d01,
        mutant_d02,
        mutant_d03,
        mutant_d04,
        mutant_d05,
        mutant_d06,
        mutant_d07,
        mutant_d09,
        mutant_d10,
    ) = (
        is_mutant("D01"),
        is_mutant("D02"),
        is_mutant("D03"),
        is_mutant("D04"),
        is_mutant("D05"),
        is_mutant("D06"),
        is_mutant("D07"),
        is_mutant("D09"),
        is_mutant("D10"),
    );
    #[cfg(not(feature = "mutants"))]
    let (
        mutant_d01,
        mutant_d02,
        mutant_d03,
        mutant_d04,
        mutant_d05,
        mutant_d06,
        mutant_d07,
        mutant_d09,
        mutant_d10,
    ) = (
        false, false, false, false, false, false, false, false, false,
    );

    // ---------------- Stage 5: Bijection ----------------
    // Sorted `(tensor_name, raw_tensor_index)` gives O(N) contiguous storage and exact
    // lexicographical order for Sub-checks 2/3 and deterministic shard partitioning.
    let mut sorted_tensors: Vec<(&str, usize)> = defs
        .tensors
        .iter()
        .enumerate()
        .map(|(idx, t)| (t.name.as_str(), idx))
        .collect();
    sorted_tensors.sort_by(|a, b| a.0.cmp(b.0));

    // Sub-check 1: dangling exact:<name> rules in rule_index order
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

    // Evaluate rules in ascending rule_index order using O(N + R) memory.
    // Track only the first matched rule index plus a multi-match flag per tensor,
    // plus the lexicographically earliest conflicting sorted position `earliest_multi`.
    let mut match_state: Vec<MatchState> = vec![MatchState::None; sorted_tensors.len()];
    let mut rule_hits: Vec<usize> = vec![0; defs.rules.len()];
    let mut earliest_multi: usize = sorted_tensors.len();

    for rule in &defs.rules {
        if !mutant_d05 && earliest_multi == 0 {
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
                    if mutant_d05 {
                        return false;
                    }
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
                    unreachable!("Sub-check 1 validated all exact selectors");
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

    // Sub-check 2: lexicographically first tensor matching >= 2 rules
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

    // Sub-check 3: lexicographically first tensor matching 0 rules
    for (pos, &(name, _)) in sorted_tensors.iter().enumerate() {
        if matches!(match_state[pos], MatchState::None) {
            return Err(CompileError::new(
                ErrorCode::BijectionDroppedTensor,
                ErrorStage::Bijection,
                format!("tensor '{name}' matched 0 assign rules"),
                vec![("tensor", ContextValue::Str(name.to_string()))],
            ));
        }
    }

    // Sub-check 4: first rule_index matching 0 tensors
    for (r_idx, &hits) in rule_hits.iter().enumerate() {
        if hits == 0 {
            return Err(CompileError::new(
                ErrorCode::UnusedRule,
                ErrorStage::Bijection,
                format!("assign rule {r_idx} matched 0 tensors"),
                vec![("rule_index", ContextValue::U64(r_idx as u64))],
            ));
        }
    }

    // Partition into shards (in ascending tensor.name order within each shard)
    let mut per_shard: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    for sid in defs.shards.keys() {
        per_shard.insert(sid.as_str(), Vec::new());
    }
    for (pos, &(_name, t_idx)) in sorted_tensors.iter().enumerate() {
        let MatchState::One(r_idx) = match_state[pos] else {
            unreachable!("Sub-checks 2 and 3 guarantee every tensor matched exactly one rule");
        };
        let sid = defs.rules[r_idx].target_shard.as_str();
        per_shard.get_mut(sid).unwrap().push((t_idx, r_idx));
    }

    // Sub-check 5: lexicographically first empty shard
    for (&sid, list) in &per_shard {
        if list.is_empty() {
            return Err(CompileError::new(
                ErrorCode::EmptyShard,
                ErrorStage::Bijection,
                format!("shard '{sid}' received 0 tensors"),
                vec![("shard_id", ContextValue::Str(sid.to_string()))],
            ));
        }
    }

    // ---------------- Stage 6: Cast legality & dst_bytes ----------------
    struct CastedTensor<'a> {
        tensor: &'a ValidatedTensor,
        rule: &'a AssignRule,
        dst_dtype: DType,
        dst_bytes: u64,
    }

    let mut casted_by_shard: BTreeMap<&str, Vec<CastedTensor<'_>>> = BTreeMap::new();
    for (sid, list) in &per_shard {
        let mut casted_list = Vec::with_capacity(list.len());
        for &(t_idx, r_idx) in list {
            let t = &defs.tensors[t_idx];
            let rule = &defs.rules[r_idx];
            let dst_dtype = rule.cast.unwrap_or(t.src_dtype);

            let legal = t.src_dtype.is_legal_cast(dst_dtype)
                || (mutant_d06
                    && matches!(
                        (t.src_dtype, dst_dtype),
                        (DType::I8, DType::F32) | (DType::Bf16, DType::F16)
                    ));
            if !legal {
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

            let dst_bytes = if mutant_d07 {
                t.elem_count.wrapping_mul(dst_dtype.byte_size())
            } else {
                t.elem_count
                    .checked_mul(dst_dtype.byte_size())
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
                    })?
            };

            casted_list.push(CastedTensor {
                tensor: t,
                rule,
                dst_dtype,
                dst_bytes,
            });
        }
        casted_by_shard.insert(*sid, casted_list);
    }

    // ---------------- Stage 7: Layout & Checked Arithmetic ----------------
    let ordered_shard_ids: Vec<&str> = if mutant_d09 {
        defs.shard_decl_order.iter().map(String::as_str).collect()
    } else {
        defs.shards.keys().map(String::as_str).collect()
    };

    let mut shard_layouts: Vec<ShardLayout> = Vec::with_capacity(ordered_shard_ids.len());

    for (shard_index, sid) in ordered_shard_ids.into_iter().enumerate() {
        let cfg = &defs.shards[sid];
        let mut items = casted_by_shard.remove(sid).unwrap();

        match cfg.order {
            OrderMode::NameAsc => items.sort_by(|a, b| a.tensor.name.cmp(&b.tensor.name)),
            OrderMode::SizeDescNameAsc => {
                if mutant_d10 {
                    items.sort_by(|a, b| {
                        b.tensor
                            .src_bytes
                            .cmp(&a.tensor.src_bytes)
                            .then_with(|| a.tensor.name.cmp(&b.tensor.name))
                    });
                } else {
                    items.sort_by(|a, b| {
                        b.dst_bytes
                            .cmp(&a.dst_bytes)
                            .then_with(|| a.tensor.name.cmp(&b.tensor.name))
                    });
                }
            }
            OrderMode::RuleOrderNameAsc => {
                items.sort_by(|a, b| {
                    a.rule
                        .rule_index
                        .cmp(&b.rule.rule_index)
                        .then_with(|| a.tensor.name.cmp(&b.tensor.name))
                });
            }
        }

        let mut byte_pos = cfg.header_bytes;
        let mut pad_sum = 0u64;
        let mut src_sum = 0u64;
        let mut payload_sum = 0u64;
        let mut placements = Vec::with_capacity(items.len());

        let checked_or_wrap_add = |lhs: u64, rhs: u64| -> Option<u64> {
            if mutant_d07 {
                Some(lhs.wrapping_add(rhs))
            } else {
                lhs.checked_add(rhs)
            }
        };

        let do_align = |offset: u64, align: u64| -> Option<(u64, u64)> {
            if mutant_d01 {
                let pad = align - (offset & (align - 1));
                checked_or_wrap_add(offset, pad).map(|a| (a, pad))
            } else if mutant_d07 {
                let rem = offset & (align - 1);
                if rem == 0 {
                    Some((offset, 0))
                } else {
                    let pad = align - rem;
                    Some((offset.wrapping_add(pad), pad))
                }
            } else {
                align_up_checked(offset, align)
            }
        };

        for item in items {
            let t = item.tensor;
            let align_bytes = item.rule.align.unwrap_or(cfg.align_bytes);
            let (offset_bytes, pad_before_bytes) = do_align(byte_pos, align_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &t.name, "align_offset"))?;
            let end_bytes = checked_or_wrap_add(offset_bytes, item.dst_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &t.name, "end_bytes"))?;
            pad_sum = add_pad_checked(
                pad_sum,
                pad_before_bytes,
                sid,
                Some(&t.name),
                "pad_sum",
                mutant_d07,
            )?;
            src_sum = checked_or_wrap_add(src_sum, t.src_bytes)
                .ok_or_else(|| layout_tensor_overflow(sid, &t.name, "src_sum"))?;
            payload_sum = add_pad_checked(
                payload_sum,
                item.dst_bytes,
                sid,
                Some(&t.name),
                "payload_sum",
                mutant_d07,
            )?;
            byte_pos = end_bytes;

            placements.push(TensorPlacement {
                name: t.name.clone(),
                rule_index: item.rule.rule_index,
                src_dtype: t.src_dtype,
                dst_dtype: item.dst_dtype,
                cast_applied: t.src_dtype != item.dst_dtype,
                shape: t.shape.clone(),
                elem_count: t.elem_count,
                src_bytes: t.src_bytes,
                dst_bytes: item.dst_bytes,
                align_bytes,
                pad_before_bytes,
                offset_bytes,
                end_bytes,
            });
        }

        let (total_bytes, tail_pad_bytes) = do_align(byte_pos, cfg.end_align_bytes)
            .ok_or_else(|| layout_shard_overflow(sid, "tail_align"))?;
        let total_pad_bytes = add_pad_checked(
            pad_sum,
            tail_pad_bytes,
            sid,
            None,
            "total_pad_bytes",
            mutant_d07,
        )?;

        let budget_exceeded = if mutant_d02 {
            cfg.header_bytes.saturating_add(payload_sum) > cfg.budget_bytes
        } else if mutant_d03 {
            byte_pos > cfg.budget_bytes
        } else if mutant_d04 {
            cfg.header_bytes.saturating_add(src_sum) > cfg.budget_bytes
        } else {
            total_bytes > cfg.budget_bytes
        };

        if budget_exceeded {
            return Err(CompileError::new(
                ErrorCode::BudgetOverflow,
                ErrorStage::Layout,
                format!(
                    "shard '{sid}' total_bytes {total_bytes} exceeds budget_bytes {}",
                    cfg.budget_bytes
                ),
                vec![
                    ("shard_id", ContextValue::Str(sid.to_string())),
                    ("total_bytes", ContextValue::U64(total_bytes)),
                    ("budget_bytes", ContextValue::U64(cfg.budget_bytes)),
                ],
            ));
        }

        let budget_headroom_bytes = if mutant_d02 || mutant_d03 || mutant_d04 {
            cfg.budget_bytes.saturating_sub(total_bytes)
        } else {
            cfg.budget_bytes - total_bytes
        };

        shard_layouts.push(ShardLayout {
            shard_index,
            shard_id: sid.to_string(),
            order: cfg.order,
            align_bytes: cfg.align_bytes,
            end_align_bytes: cfg.end_align_bytes,
            header_bytes: cfg.header_bytes,
            budget_bytes: cfg.budget_bytes,
            tensor_count: placements.len() as u64,
            src_bytes: src_sum,
            payload_bytes: payload_sum,
            tail_pad_bytes,
            total_pad_bytes,
            total_bytes,
            budget_headroom_bytes,
            tensors: placements,
        });
    }

    // Global summary totals: computed field by field in deterministic schema order:
    // 1. summary_total_src_bytes
    // 2. summary_total_dst_bytes
    // 3. summary_total_header_bytes
    // 4. summary_total_pad_bytes
    // 5. summary_total_plan_bytes
    let sum_field =
        |op: &'static str, extract: fn(&ShardLayout) -> u64| -> Result<u64, CompileError> {
            sum_u64_field_checked(shard_layouts.iter().map(extract), op, mutant_d07)
        };

    let tensor_count: u64 = shard_layouts.iter().map(|s| s.tensor_count).sum();
    let total_src_bytes = sum_field("summary_total_src_bytes", |s| s.src_bytes)?;
    let total_dst_bytes = sum_field("summary_total_dst_bytes", |s| s.payload_bytes)?;
    let total_header_bytes = sum_field("summary_total_header_bytes", |s| s.header_bytes)?;
    let total_pad_bytes = sum_field("summary_total_pad_bytes", |s| s.total_pad_bytes)?;
    let total_plan_bytes = sum_field("summary_total_plan_bytes", |s| s.total_bytes)?;

    Ok(CompiledPlan {
        schema_version: 1,
        summary: PlanSummary {
            shard_count: shard_layouts.len() as u64,
            tensor_count,
            total_src_bytes,
            total_dst_bytes,
            total_header_bytes,
            total_pad_bytes,
            total_plan_bytes,
        },
        shards: shard_layouts,
    })
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;

    use crate::compile_plan;
    use crate::model::{ContextValue, ErrorCode, ErrorStage, InventoryFormat};

    #[cfg(target_os = "linux")]
    fn read_linux_vm_hwm_kib() -> Option<u64> {
        let status = std::fs::read_to_string("/proc/self/status").ok()?;
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let num = rest.split_whitespace().next()?;
                return num.parse::<u64>().ok();
            }
        }
        None
    }

    #[test]
    fn duplicate_prefix_rules_bounded_memory_and_exact_overlap() {
        const NUM_RULES: usize = 2_048;
        const NUM_TENSORS: usize = 65_536;

        let mut plan = String::with_capacity(64 + NUM_RULES * 26);
        plan.push_str("version 1\nshard s0 budget=18446744073709551615\n");
        for _ in 0..NUM_RULES {
            plan.push_str("assign prefix:t shard=s0\n");
        }

        let mut inv = String::with_capacity(32 + NUM_TENSORS * 12);
        inv.push_str("name\tdtype\tshape\n");
        for i in 0..NUM_TENSORS {
            let _ = writeln!(inv, "t{i:05}\tu8\t1");
        }

        let err = compile_plan(&plan, &inv, InventoryFormat::Tsv).unwrap_err();
        assert_eq!(err.code, ErrorCode::BijectionDuplicateMatch);
        assert_eq!(err.stage, ErrorStage::Bijection);
        let expected_rules: Vec<u64> = (0..NUM_RULES as u64).collect();
        assert_eq!(
            err.context,
            vec![
                ("tensor", ContextValue::Str("t00000".to_string())),
                ("rule_indices", ContextValue::U64List(expected_rules)),
            ]
        );

        #[cfg(target_os = "linux")]
        if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
            assert!(
                hwm_kib < 256 * 1024,
                "peak RSS VmHWM {hwm_kib} KiB exceeded 256 MiB ceiling on overlapping prefix rules"
            );
        }
    }

    #[test]
    fn lexicographically_earliest_overlap_rebuilds_full_rule_indices() {
        let plan = "\
version 1
shard s0 budget=65536
assign prefix:b shard=s0
assign prefix:b shard=s0
assign exact:a0 shard=s0
assign prefix:a shard=s0
assign glob:a* shard=s0
";
        let inv = "name\tdtype\tshape\nb1\tu8\t1\nb0\tu8\t1\na0\tu8\t1\n";

        let err = compile_plan(plan, inv, InventoryFormat::Tsv).unwrap_err();
        assert_eq!(err.code, ErrorCode::BijectionDuplicateMatch);
        assert_eq!(err.stage, ErrorStage::Bijection);
        assert_eq!(
            err.context,
            vec![
                ("tensor", ContextValue::Str("a0".to_string())),
                ("rule_indices", ContextValue::U64List(vec![2, 3, 4])),
            ]
        );
    }

    #[test]
    fn overlap_on_last_tensor_only_across_mixed_selectors() {
        let plan = "\
version 1
shard s0 budget=65536
assign exact:a0 shard=s0
assign exact:m0 shard=s0
assign exact:z0 shard=s0
assign prefix:z shard=s0
assign glob:z? shard=s0
";
        let inv = "name\tdtype\tshape\na0\tu8\t1\nm0\tu8\t1\nz0\tu8\t1\n";

        let err = compile_plan(plan, inv, InventoryFormat::Tsv).unwrap_err();
        assert_eq!(err.code, ErrorCode::BijectionDuplicateMatch);
        assert_eq!(err.stage, ErrorStage::Bijection);
        assert_eq!(
            err.context,
            vec![
                ("tensor", ContextValue::Str("z0".to_string())),
                ("rule_indices", ContextValue::U64List(vec![2, 3, 4])),
            ]
        );
    }

    #[test]
    fn defensive_cap_bounded_layout_overflow_helpers_fail_closed() {
        // These 4 checked arithmetic guards cannot overflow via public inputs due to MAX_TENSORS,
        // MAX_ALIGN_BYTES, MAX_SHARDS, and MAX_HEADER_BYTES caps; test the exact checked helpers directly.
        let err_pad =
            super::add_pad_checked(u64::MAX, 1, "s0", Some("t0"), "pad_sum", false).unwrap_err();
        assert_eq!(err_pad.code, ErrorCode::IntOverflow);
        assert_eq!(err_pad.stage, ErrorStage::Layout);
        assert_eq!(
            err_pad.context,
            vec![
                ("shard_id", ContextValue::Str("s0".to_string())),
                ("tensor", ContextValue::Str("t0".to_string())),
                ("operation", ContextValue::Str("pad_sum".to_string())),
            ]
        );

        let err_payload =
            super::add_pad_checked(u64::MAX, 1, "s0", Some("t0"), "payload_sum", false)
                .unwrap_err();
        assert_eq!(err_payload.code, ErrorCode::IntOverflow);
        assert_eq!(err_payload.stage, ErrorStage::Layout);
        assert_eq!(
            err_payload.context,
            vec![
                ("shard_id", ContextValue::Str("s0".to_string())),
                ("tensor", ContextValue::Str("t0".to_string())),
                ("operation", ContextValue::Str("payload_sum".to_string())),
            ]
        );

        let err_total_pad =
            super::add_pad_checked(u64::MAX, 1, "s0", None, "total_pad_bytes", false).unwrap_err();
        assert_eq!(err_total_pad.code, ErrorCode::IntOverflow);
        assert_eq!(err_total_pad.stage, ErrorStage::Layout);
        assert_eq!(
            err_total_pad.context,
            vec![
                ("shard_id", ContextValue::Str("s0".to_string())),
                (
                    "operation",
                    ContextValue::Str("total_pad_bytes".to_string())
                ),
            ]
        );

        let err_sum_pad =
            super::sum_u64_field_checked([u64::MAX, 1], "summary_total_pad_bytes", false)
                .unwrap_err();
        assert_eq!(err_sum_pad.code, ErrorCode::IntOverflow);
        assert_eq!(err_sum_pad.stage, ErrorStage::Layout);
        assert_eq!(
            err_sum_pad.context,
            vec![(
                "operation",
                ContextValue::Str("summary_total_pad_bytes".to_string())
            )]
        );

        let err_sum_hdr =
            super::sum_u64_field_checked([u64::MAX, 1], "summary_total_header_bytes", false)
                .unwrap_err();
        assert_eq!(err_sum_hdr.code, ErrorCode::IntOverflow);
        assert_eq!(err_sum_hdr.stage, ErrorStage::Layout);
        assert_eq!(
            err_sum_hdr.context,
            vec![(
                "operation",
                ContextValue::Str("summary_total_header_bytes".to_string())
            )]
        );
    }
}
