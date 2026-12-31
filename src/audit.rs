#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use crate::limits::{MAX_ALIGN_BYTES, MAX_HEADER_BYTES, MAX_SHAPE_DIMS, MAX_SHARDS};
use crate::model::{
    ArtifactFormat, AuditReceipt, CompileError, CompiledPlan, ContextValue, DType, ErrorCode,
    ErrorStage, OrderMode, VerifyCheck,
};

/// Standalone 26-entry v1 legal-cast table for independent structural audit.
const AUDIT_LEGAL_CASTS: [(DType, DType); 26] = [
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

fn audit_dtype_bytes_u128(dt: DType) -> u128 {
    match dt {
        DType::F64 => 8,
        DType::F32 | DType::I32 => 4,
        DType::Bf16 | DType::F16 | DType::I16 => 2,
        DType::I8 | DType::U8 => 1,
    }
}

fn is_valid_align(v: u64) -> bool {
    (1..=MAX_ALIGN_BYTES).contains(&v) && v.is_power_of_two()
}

fn audit_err(
    check: VerifyCheck,
    msg: impl Into<String>,
    extra: Vec<(&'static str, ContextValue)>,
) -> CompileError {
    let mut ctx = Vec::with_capacity(1 + extra.len());
    ctx.push(("check", ContextValue::Str(check.as_str().to_string())));
    ctx.extend(extra);
    CompileError::new(ErrorCode::VerifyMismatch, ErrorStage::Audit, msg, ctx)
}

/// Standalone intrinsic structural self-audit (`A1..A8`) in checked `u128` arithmetic
/// without requiring `.shardplan` or inventory inputs.
pub fn audit_compiled_plan(
    compiled: &CompiledPlan,
    format: ArtifactFormat,
    sha256: String,
) -> Result<AuditReceipt, CompileError> {
    // A1: Schema, shard count bounds, canonical strictly sorted unique shard IDs & contiguous shard_index
    if compiled.schema_version != 1 {
        return Err(audit_err(
            VerifyCheck::SchemaShardSet,
            format!("expected schema_version 1, got {}", compiled.schema_version),
            vec![],
        ));
    }
    if compiled.shards.is_empty() || compiled.shards.len() > MAX_SHARDS {
        return Err(audit_err(
            VerifyCheck::SchemaShardSet,
            format!(
                "shard count {} outside valid range 1..={MAX_SHARDS}",
                compiled.shards.len()
            ),
            vec![],
        ));
    }
    for (idx, shard) in compiled.shards.iter().enumerate() {
        if shard.shard_index != idx {
            return Err(audit_err(
                VerifyCheck::SchemaShardSet,
                format!(
                    "shard '{}' has non-contiguous shard_index {} (expected {idx})",
                    shard.shard_id, shard.shard_index
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
        if idx > 0 && compiled.shards[idx - 1].shard_id >= shard.shard_id {
            return Err(audit_err(
                VerifyCheck::SchemaShardSet,
                format!(
                    "shard_id '{}' is duplicate or not in canonical ascending order",
                    shard.shard_id
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
    }

    // A2: Intrinsic shard config invariants (power-of-two alignments, header cap, positive budget)
    for shard in &compiled.shards {
        if !is_valid_align(shard.align_bytes)
            || !is_valid_align(shard.end_align_bytes)
            || shard.header_bytes > MAX_HEADER_BYTES
            || shard.budget_bytes == 0
        {
            return Err(audit_err(
                VerifyCheck::AuditConfig,
                format!(
                    "shard '{}' has invalid alignment, header, or budget configuration",
                    shard.shard_id
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
    }

    // A3: Non-empty shards, tensor_count equality, globally unique tensor names
    let mut seen_names: BTreeSet<&str> = BTreeSet::new();
    for shard in &compiled.shards {
        if shard.tensors.is_empty() || shard.tensor_count != shard.tensors.len() as u64 {
            return Err(audit_err(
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
            if !seen_names.insert(t.name.as_str()) {
                return Err(audit_err(
                    VerifyCheck::Bijection,
                    format!("duplicate tensor name '{}' across shards", t.name),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                ));
            }
        }
    }

    // A4: Independent 26-entry cast legality
    for shard in &compiled.shards {
        for t in &shard.tensors {
            if !AUDIT_LEGAL_CASTS.contains(&(t.src_dtype, t.dst_dtype))
                || t.cast_applied != (t.src_dtype != t.dst_dtype)
            {
                return Err(audit_err(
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

    // A5: Independent u128 tensor sizing & shape rank <= 8
    for shard in &compiled.shards {
        for t in &shard.tensors {
            let sizing_err = || {
                audit_err(
                    VerifyCheck::TensorSizing,
                    format!("tensor '{}' failed independent u128 sizing audit", t.name),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                    ],
                )
            };
            if t.shape.len() > MAX_SHAPE_DIMS || t.shape.contains(&0) {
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
                .checked_mul(audit_dtype_bytes_u128(t.src_dtype))
                .ok_or_else(sizing_err)?;
            let dst_128 = elem_128
                .checked_mul(audit_dtype_bytes_u128(t.dst_dtype))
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

    // A6: Alignment floor & deterministic intra-shard ordering
    for shard in &compiled.shards {
        for t in &shard.tensors {
            if !is_valid_align(t.align_bytes) || t.align_bytes < shard.align_bytes {
                return Err(audit_err(
                    VerifyCheck::AlignFloor,
                    format!(
                        "tensor '{}' align_bytes {} violates shard align floor {}",
                        t.name, t.align_bytes, shard.align_bytes
                    ),
                    vec![
                        ("shard_id", ContextValue::Str(shard.shard_id.clone())),
                        ("tensor", ContextValue::Str(t.name.clone())),
                        ("align_bytes", ContextValue::U64(t.align_bytes)),
                    ],
                ));
            }
        }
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
                return Err(audit_err(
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

    // A7: Alignment divisibility, minimal padding, and contiguous u128 partition
    for shard in &compiled.shards {
        for t in &shard.tensors {
            if t.offset_bytes % t.align_bytes != 0 || t.offset_bytes % shard.align_bytes != 0 {
                return Err(audit_err(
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
            return Err(audit_err(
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

        for t in &shard.tensors {
            if t.pad_before_bytes >= t.align_bytes {
                return Err(audit_err(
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
            return Err(audit_err(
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

        let mut pos: u128 = shard.header_bytes as u128;
        for t in &shard.tensors {
            let expected_off = pos + (t.pad_before_bytes as u128);
            let expected_end = (t.offset_bytes as u128) + (t.dst_bytes as u128);
            if expected_off != (t.offset_bytes as u128)
                || expected_end != (t.end_bytes as u128)
                || t.offset_bytes >= t.end_bytes
            {
                return Err(audit_err(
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
            return Err(audit_err(
                VerifyCheck::ContiguousPartition,
                format!(
                    "shard '{}' tail_pad_bytes breaks contiguous partition",
                    shard.shard_id
                ),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
    }

    // A8: Shard budget & global summary conservation in u128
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
            return Err(audit_err(
                VerifyCheck::ShardConservation,
                format!(
                    "shard '{}' failed budget or byte conservation audit",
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
            return Err(audit_err(
                VerifyCheck::SummaryConservation,
                format!("summary.{field} failed global u128 conservation audit"),
                vec![("field", ContextValue::Str(field.to_string()))],
            ));
        }
    }

    Ok(AuditReceipt {
        schema_version: 1,
        status: "ok".to_string(),
        format,
        sha256,
        audited_shards: compiled.summary.shard_count,
        audited_tensors: compiled.summary.tensor_count,
        total_plan_bytes: compiled.summary.total_plan_bytes,
    })
}
