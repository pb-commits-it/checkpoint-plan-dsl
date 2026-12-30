use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::ValidatedDefs;
use crate::limits::MAX_SHAPE_DIMS;
use crate::model::{
    CompileError, CompiledPlan, ContextValue, DType, ErrorCode, ErrorStage, OrderMode, Selector,
    ValidatedTensor, VerifyCheck, VerifyReceipt,
};

/// Standalone 26-entry v1 legal-cast lookup table (structurally independent from `DType::is_legal_cast`).
///
/// Includes `f32`/`bf16`/`f16 -> i8` as offline layout-reservation casts per v1 policy.
const VERIFIER_LEGAL_CASTS: [(DType, DType); 26] = [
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

fn verifier_is_legal_cast(src: DType, dst: DType) -> bool {
    VERIFIER_LEGAL_CASTS.contains(&(src, dst))
}

fn verifier_dtype_bytes_u128(dt: DType) -> u128 {
    match dt {
        DType::F64 => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bf16 | DType::F16 | DType::I16 => 2,
        DType::I8 | DType::U8 => 1,
    }
}

/// Standalone iterative two-pointer glob matcher (no exponential backtracking) for independent verification (`O3`).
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

/// Independent naive layout verifier oracle (`O1..O12`) using checked `u128` arithmetic.
pub(crate) fn verify_compiled_plan(
    defs: &ValidatedDefs,
    compiled: &CompiledPlan,
) -> Result<VerifyReceipt, CompileError> {
    // O1: Schema & Canonical Shard Set
    if compiled.schema_version != 1 {
        return Err(mismatch(
            VerifyCheck::SchemaShardSet,
            format!("expected schema_version 1, got {}", compiled.schema_version),
            vec![],
        ));
    }
    if compiled.shards.is_empty() || compiled.shards.len() != defs.shards.len() {
        return Err(mismatch(
            VerifyCheck::SchemaShardSet,
            format!(
                "compiled shard count {} does not match declared shard count {}",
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
                format!(
                    "shard '{}' at index {} violates canonical shard set or resolved config",
                    shard.shard_id, i
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
    }

    // O2: Exact Bijection
    let mut inv_map: BTreeMap<&str, &ValidatedTensor> = BTreeMap::new();
    for t in &defs.tensors {
        inv_map.insert(t.name.as_str(), t);
    }
    let mut placed_names: BTreeSet<&str> = BTreeSet::new();
    for shard in &compiled.shards {
        if shard.tensors.is_empty() || shard.tensor_count != shard.tensors.len() as u64 {
            return Err(mismatch(
                VerifyCheck::Bijection,
                format!(
                    "shard '{}' has invalid tensor_count {} for {} tensors",
                    shard.shard_id,
                    shard.tensor_count,
                    shard.tensors.len()
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
        for t in &shard.tensors {
            if !placed_names.insert(t.name.as_str()) {
                return Err(mismatch(
                    VerifyCheck::Bijection,
                    format!("duplicate placed tensor '{}'", t.name),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                ));
            }
            if !inv_map.contains_key(t.name.as_str()) {
                return Err(mismatch(
                    VerifyCheck::Bijection,
                    format!("placed tensor '{}' not present in inventory", t.name),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                ));
            }
        }
    }
    for &inv_name in inv_map.keys() {
        if !placed_names.contains(inv_name) {
            return Err(mismatch(
                VerifyCheck::Bijection,
                format!("inventory tensor '{inv_name}' missing from compiled plan"),
                vec![("tensor", ContextValue::Str(inv_name.to_string()))],
            ));
        }
    }

    // O3: Independent Rule Matching & Surjectivity
    let mut rule_hits = vec![0usize; defs.rules.len()];
    for shard in &compiled.shards {
        for t in &shard.tensors {
            let inv = inv_map[t.name.as_str()];
            let mut matched_idx: Option<usize> = None;
            let mut match_count: usize = 0;
            for rule in &defs.rules {
                if verifier_selector_matches(&rule.selector, &t.name) {
                    match_count += 1;
                    matched_idx = Some(rule.rule_index);
                }
            }
            if match_count != 1 {
                return Err(mismatch(
                    VerifyCheck::RuleMatch,
                    format!(
                        "tensor '{}' matched {} assign rules (expected 1)",
                        t.name, match_count
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                ));
            }
            let r_idx = matched_idx.unwrap();
            let rule = &defs.rules[r_idx];
            let expected_dst = rule.cast.unwrap_or(inv.src_dtype);
            if t.rule_index != r_idx
                || rule.target_shard != shard.shard_id
                || t.dst_dtype != expected_dst
            {
                return Err(mismatch(
                    VerifyCheck::RuleMatch,
                    format!(
                        "tensor '{}' placement does not match rule {}",
                        t.name, r_idx
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                ));
            }
            rule_hits[r_idx] += 1;
        }
    }
    for (r_idx, &hits) in rule_hits.iter().enumerate() {
        if hits == 0 {
            return Err(mismatch(
                VerifyCheck::RuleMatch,
                format!("assign rule {r_idx} matched 0 placed tensors"),
                vec![("rule_index", ContextValue::U64(r_idx as u64))],
            ));
        }
    }

    // O4: Independent Cast Legality
    for shard in &compiled.shards {
        for t in &shard.tensors {
            let inv = inv_map[t.name.as_str()];
            if t.src_dtype != inv.src_dtype
                || !verifier_is_legal_cast(t.src_dtype, t.dst_dtype)
                || t.cast_applied != (t.src_dtype != t.dst_dtype)
            {
                return Err(mismatch(
                    VerifyCheck::CastLegality,
                    format!(
                        "tensor '{}' violates cast legality ({} -> {})",
                        t.name,
                        t.src_dtype.as_str(),
                        t.dst_dtype.as_str()
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                        (
                            "src_dtype",
                            ContextValue::Str(t.src_dtype.as_str().to_string()),
                        ),
                        (
                            "dst_dtype",
                            ContextValue::Str(t.dst_dtype.as_str().to_string()),
                        ),
                    ],
                ));
            }
        }
    }

    // O5: Independent Checked u128 Element & Byte Sizing
    for shard in &compiled.shards {
        for t in &shard.tensors {
            let inv = inv_map[t.name.as_str()];
            let sizing_err = || {
                mismatch(
                    VerifyCheck::TensorSizing,
                    format!("tensor '{}' failed independent u128 sizing check", t.name),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                )
            };
            if t.shape != inv.shape || t.shape.len() > MAX_SHAPE_DIMS || t.shape.contains(&0) {
                return Err(sizing_err());
            }
            let mut elem_128: u128 = 1;
            for &d in &t.shape {
                elem_128 = elem_128.checked_mul(d as u128).ok_or_else(sizing_err)?;
                if elem_128 > u64::MAX as u128 {
                    return Err(sizing_err());
                }
            }
            let src_128 = elem_128
                .checked_mul(verifier_dtype_bytes_u128(t.src_dtype))
                .ok_or_else(sizing_err)?;
            let dst_128 = elem_128
                .checked_mul(verifier_dtype_bytes_u128(t.dst_dtype))
                .ok_or_else(sizing_err)?;
            if src_128 > u64::MAX as u128
                || dst_128 > u64::MAX as u128
                || (t.elem_count as u128) != elem_128
                || (t.src_bytes as u128) != src_128
                || (t.dst_bytes as u128) != dst_128
            {
                return Err(sizing_err());
            }
        }
    }

    // O6: Effective Alignment Floor
    for shard in &compiled.shards {
        for t in &shard.tensors {
            let rule = &defs.rules[t.rule_index];
            let expected_align = rule.align.unwrap_or(shard.align_bytes);
            if t.align_bytes != expected_align
                || t.align_bytes < shard.align_bytes
                || !t.align_bytes.is_power_of_two()
            {
                return Err(mismatch(
                    VerifyCheck::AlignFloor,
                    format!(
                        "tensor '{}' align_bytes {} violates floor/rule alignment {}",
                        t.name, t.align_bytes, expected_align
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                        ("align_bytes", ContextValue::U64(t.align_bytes)),
                    ],
                ));
            }
        }
    }

    // O7: Deterministic Intra-Shard Order
    for shard in &compiled.shards {
        for pair in shard.tensors.windows(2) {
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
                        "shard '{}' violates order '{}' at tensor '{}'",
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

    // O8: Alignment Divisibility
    for shard in &compiled.shards {
        for t in &shard.tensors {
            if t.offset_bytes % t.align_bytes != 0 || t.offset_bytes % shard.align_bytes != 0 {
                return Err(mismatch(
                    VerifyCheck::Alignment,
                    format!(
                        "tensor '{}' offset_bytes {} not aligned to {}",
                        t.name, t.offset_bytes, t.align_bytes
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                        ("offset_bytes", ContextValue::U64(t.offset_bytes)),
                        ("align_bytes", ContextValue::U64(t.align_bytes)),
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

    // O9: Minimal Padding Bounds
    for shard in &compiled.shards {
        for t in &shard.tensors {
            if t.pad_before_bytes >= t.align_bytes {
                return Err(mismatch(
                    VerifyCheck::MinimalPadding,
                    format!(
                        "tensor '{}' pad_before_bytes {} >= align_bytes {}",
                        t.name, t.pad_before_bytes, t.align_bytes
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                        ("pad_before_bytes", ContextValue::U64(t.pad_before_bytes)),
                        ("align_bytes", ContextValue::U64(t.align_bytes)),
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

    // O10: Exact Contiguous Non-Overlapping Partition in u128
    for shard in &compiled.shards {
        let mut pos: u128 = shard.header_bytes as u128;
        for t in &shard.tensors {
            let expected_off = pos + (t.pad_before_bytes as u128);
            let expected_end = (t.offset_bytes as u128) + (t.dst_bytes as u128);
            if expected_off != (t.offset_bytes as u128)
                || expected_end != (t.end_bytes as u128)
                || t.offset_bytes >= t.end_bytes
            {
                return Err(mismatch(
                    VerifyCheck::ContiguousPartition,
                    format!(
                        "shard '{}' tensor '{}' breaks contiguous partition",
                        shard.shard_id, t.name
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                ));
            }
            pos = t.end_bytes as u128;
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

    // O11: Shard Budget & Byte Conservation in u128
    let mut g_tensors: u128 = 0;
    let mut g_src: u128 = 0;
    let mut g_dst: u128 = 0;
    let mut g_header: u128 = 0;
    let mut g_pad: u128 = 0;
    let mut g_plan: u128 = 0;

    for shard in &compiled.shards {
        let mut s_src: u128 = 0;
        let mut s_dst: u128 = 0;
        let mut s_pad: u128 = 0;
        for t in &shard.tensors {
            s_src += t.src_bytes as u128;
            s_dst += t.dst_bytes as u128;
            s_pad += t.pad_before_bytes as u128;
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

        g_tensors += shard.tensors.len() as u128;
        g_src += s_src;
        g_dst += s_dst;
        g_header += shard.header_bytes as u128;
        g_pad += s_pad;
        g_plan += shard.total_bytes as u128;
    }

    // O12: Global summary conservation in u128
    let sum = &compiled.summary;
    let checks: [(&'static str, bool); 8] = [
        (
            "shard_count",
            sum.shard_count == compiled.shards.len() as u64,
        ),
        ("tensor_count", sum.tensor_count as u128 == g_tensors),
        ("total_src_bytes", sum.total_src_bytes as u128 == g_src),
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

    Ok(VerifyReceipt {
        schema_version: 1,
        status: "ok".to_string(),
        verified_shards: compiled.summary.shard_count,
        verified_tensors: compiled.summary.tensor_count,
        total_plan_bytes: compiled.summary.total_plan_bytes,
    })
}
