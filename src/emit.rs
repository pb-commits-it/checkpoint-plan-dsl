use std::borrow::Cow;
use std::fmt::Write as _;

use crate::limits::{MAX_COMPILED_BYTES, MAX_JSON_NODES, MAX_RETAINED_SHAPE_DIMS};
use crate::model::{
    ArtifactInspectReport, AuditReceipt, CastGraphVerifyReceipt, CompileError,
    CompiledCastGraphPlan, CompiledPlan, CompiledReshardPlan, ContextValue, ErrorCode, ErrorStage,
    LimitResource, PlanDiff, ReshardVerifyReceipt, VerifyReceipt,
};

/// Maximum UTF-8 byte length of any untrusted key, name, or token echoed into an error diagnostic.
pub const MAX_ERROR_ECHO_BYTES: usize = 256;
const ERROR_ECHO_TRUNC_MARKER: &str = "...";

/// Truncates an echoed untrusted string for error diagnostics to at most
/// `MAX_ERROR_ECHO_BYTES` UTF-8 bytes, cutting strictly on a valid UTF-8
/// character boundary and appending `"..."` when truncated.
///
/// Strings with length `<= MAX_ERROR_ECHO_BYTES` are returned borrowed unchanged.
pub fn truncate_error_echo(s: &str) -> Cow<'_, str> {
    if s.len() <= MAX_ERROR_ECHO_BYTES {
        return Cow::Borrowed(s);
    }
    let prefix_budget = MAX_ERROR_ECHO_BYTES - ERROR_ECHO_TRUNC_MARKER.len();
    let mut end = prefix_budget;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + ERROR_ECHO_TRUNC_MARKER.len());
    out.push_str(&s[..end]);
    out.push_str(ERROR_ECHO_TRUNC_MARKER);
    Cow::Owned(out)
}

fn push_escaped_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_u64_array_compact(out: &mut String, nums: &[u64]) {
    out.push('[');
    for (i, &n) in nums.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{n}");
    }
    out.push(']');
}

fn push_opt_u64(out: &mut String, val: Option<u64>) {
    match val {
        Some(n) => {
            let _ = write!(out, "{n}");
        }
        None => out.push_str("null"),
    }
}

pub(crate) fn u64_dec_len(mut n: u64) -> usize {
    let mut digits = 1usize;
    while n >= 10 {
        n /= 10;
        digits += 1;
    }
    digits
}

pub(crate) fn usize_dec_len(n: usize) -> usize {
    u64_dec_len(n as u64)
}

pub(crate) fn opt_u64_json_len(val: Option<u64>) -> usize {
    match val {
        Some(n) => u64_dec_len(n),
        None => 4,
    }
}

pub(crate) fn bool_json_len(b: bool) -> usize {
    if b {
        4
    } else {
        5
    }
}

pub(crate) fn escaped_json_str_len(s: &str) -> Option<usize> {
    let mut len = 2usize; // surrounding quotes
    for ch in s.chars() {
        let inc = match ch {
            '"' | '\\' | '\u{0008}' | '\u{000c}' | '\n' | '\r' | '\t' => 2,
            c if (c as u32) < 0x20 => 6,
            c => c.len_utf8(),
        };
        len = len.checked_add(inc)?;
    }
    Some(len)
}

pub(crate) fn u64_array_compact_len(nums: &[u64]) -> Option<usize> {
    let mut len = 2usize; // '[' and ']'
    for (i, &n) in nums.iter().enumerate() {
        if i > 0 {
            len = len.checked_add(2)?; // ", "
        }
        len = len.checked_add(u64_dec_len(n))?;
    }
    Some(len)
}

fn push_str_array_compact(out: &mut String, items: &[String]) {
    out.push('[');
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_escaped_str(out, item);
    }
    out.push(']');
}

pub(crate) fn str_array_compact_len(items: &[String]) -> Option<usize> {
    let mut len = 2usize; // '[' and ']'
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            len = len.checked_add(2)?; // ", "
        }
        len = len.checked_add(escaped_json_str_len(item)?)?;
    }
    Some(len)
}

pub(crate) fn shape_retained_node_count(nums: &[u64]) -> u64 {
    // Pass 1 streams plain unsigned shape dims past MAX_RETAINED_SHAPE_DIMS.
    1u64 + (nums.len().min(MAX_RETAINED_SHAPE_DIMS) as u64)
}

fn push_opt_str(out: &mut String, val: Option<&str>) {
    match val {
        Some(s) => push_escaped_str(out, s),
        None => out.push_str("null"),
    }
}

pub(crate) fn opt_str_json_len(val: Option<&str>) -> Option<usize> {
    match val {
        Some(s) => escaped_json_str_len(s),
        None => Some(4),
    }
}

pub(crate) fn check_json_bytes_cap(exact_bytes: Option<usize>) -> Result<usize, CompileError> {
    match exact_bytes {
        Some(b) if b <= MAX_COMPILED_BYTES => Ok(b),
        _ => Err(CompileError::new(
            ErrorCode::LimitExceeded,
            ErrorStage::Emit,
            format!("rendered JSON exceeded output_bytes limit of {MAX_COMPILED_BYTES}"),
            vec![
                (
                    "resource",
                    ContextValue::Str(LimitResource::OutputBytes.as_str().to_string()),
                ),
                ("limit", ContextValue::U64(MAX_COMPILED_BYTES as u64)),
            ],
        )),
    }
}

pub(crate) fn check_json_output_caps(
    exact_bytes: Option<usize>,
    exact_nodes: Option<u64>,
) -> Result<usize, CompileError> {
    let bytes = match exact_bytes {
        Some(b) if b <= MAX_COMPILED_BYTES => b,
        _ => {
            return Err(CompileError::new(
                ErrorCode::LimitExceeded,
                ErrorStage::Emit,
                format!("rendered JSON exceeded output_bytes limit of {MAX_COMPILED_BYTES}"),
                vec![
                    (
                        "resource",
                        ContextValue::Str(LimitResource::OutputBytes.as_str().to_string()),
                    ),
                    ("limit", ContextValue::U64(MAX_COMPILED_BYTES as u64)),
                ],
            ));
        }
    };
    match exact_nodes {
        Some(n) if n <= MAX_JSON_NODES => Ok(bytes),
        _ => Err(CompileError::new(
            ErrorCode::LimitExceeded,
            ErrorStage::Emit,
            format!("rendered JSON exceeded output_json_nodes limit of {MAX_JSON_NODES}"),
            vec![
                (
                    "resource",
                    ContextValue::Str(LimitResource::OutputJsonNodes.as_str().to_string()),
                ),
                ("limit", ContextValue::U64(MAX_JSON_NODES)),
            ],
        )),
    }
}

pub(crate) fn plan_json_size(plan: &CompiledPlan) -> Option<(usize, u64)> {
    let add = |acc: &mut usize, n: usize| -> Option<()> {
        *acc = acc.checked_add(n)?;
        Some(())
    };
    let add_nodes = |acc: &mut u64, n: u64| -> Option<()> {
        *acc = acc.checked_add(n)?;
        Some(())
    };

    let mut bytes = 0usize;
    let mut nodes = 0u64;

    add(&mut bytes, "{\n".len())?;
    add(
        &mut bytes,
        "  \"schema_version\": ,\n".len() + u64_dec_len(u64::from(plan.schema_version)),
    )?;
    add(&mut bytes, "  \"summary\": {\n".len())?;
    add(
        &mut bytes,
        "    \"shard_count\": ,\n".len() + u64_dec_len(plan.summary.shard_count),
    )?;
    add(
        &mut bytes,
        "    \"tensor_count\": ,\n".len() + u64_dec_len(plan.summary.tensor_count),
    )?;
    add(
        &mut bytes,
        "    \"total_src_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_src_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_dst_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_dst_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_header_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_header_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_pad_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_pad_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_plan_bytes\": \n".len() + u64_dec_len(plan.summary.total_plan_bytes),
    )?;
    add(&mut bytes, "  },\n".len())?;
    add(&mut bytes, "  \"shards\": [\n".len())?;
    // Root object (1) + 3 keys + schema_version (1) + summary (1 + 14) + shards array (1) = 21
    add_nodes(&mut nodes, 21)?;

    for (si, shard) in plan.shards.iter().enumerate() {
        add(&mut bytes, "    {\n".len())?;
        add(
            &mut bytes,
            "      \"shard_index\": ,\n".len() + usize_dec_len(shard.shard_index),
        )?;
        add(
            &mut bytes,
            "      \"shard_id\": ,\n".len() + escaped_json_str_len(&shard.shard_id)?,
        )?;
        add(
            &mut bytes,
            "      \"order\": ,\n".len() + escaped_json_str_len(shard.order.as_str())?,
        )?;
        add(
            &mut bytes,
            "      \"align_bytes\": ,\n".len() + u64_dec_len(shard.align_bytes),
        )?;
        add(
            &mut bytes,
            "      \"end_align_bytes\": ,\n".len() + u64_dec_len(shard.end_align_bytes),
        )?;
        add(
            &mut bytes,
            "      \"header_bytes\": ,\n".len() + u64_dec_len(shard.header_bytes),
        )?;
        add(
            &mut bytes,
            "      \"budget_bytes\": ,\n".len() + u64_dec_len(shard.budget_bytes),
        )?;
        add(
            &mut bytes,
            "      \"tensor_count\": ,\n".len() + u64_dec_len(shard.tensor_count),
        )?;
        add(
            &mut bytes,
            "      \"src_bytes\": ,\n".len() + u64_dec_len(shard.src_bytes),
        )?;
        add(
            &mut bytes,
            "      \"payload_bytes\": ,\n".len() + u64_dec_len(shard.payload_bytes),
        )?;
        add(
            &mut bytes,
            "      \"tail_pad_bytes\": ,\n".len() + u64_dec_len(shard.tail_pad_bytes),
        )?;
        add(
            &mut bytes,
            "      \"total_pad_bytes\": ,\n".len() + u64_dec_len(shard.total_pad_bytes),
        )?;
        add(
            &mut bytes,
            "      \"total_bytes\": ,\n".len() + u64_dec_len(shard.total_bytes),
        )?;
        add(
            &mut bytes,
            "      \"budget_headroom_bytes\": ,\n".len() + u64_dec_len(shard.budget_headroom_bytes),
        )?;
        add(&mut bytes, "      \"tensors\": [\n".len())?;
        // Shard object (1) + 15 keys + 14 scalars + tensors array (1) = 31
        add_nodes(&mut nodes, 31)?;

        for (ti, t) in shard.tensors.iter().enumerate() {
            add(&mut bytes, "        {\n".len())?;
            add(
                &mut bytes,
                "          \"name\": ,\n".len() + escaped_json_str_len(&t.name)?,
            )?;
            add(
                &mut bytes,
                "          \"rule_index\": ,\n".len() + usize_dec_len(t.rule_index),
            )?;
            add(
                &mut bytes,
                "          \"src_dtype\": ,\n".len() + escaped_json_str_len(t.src_dtype.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"dst_dtype\": ,\n".len() + escaped_json_str_len(t.dst_dtype.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"cast_applied\": ,\n".len() + bool_json_len(t.cast_applied),
            )?;
            add(
                &mut bytes,
                "          \"shape\": ,\n".len() + u64_array_compact_len(&t.shape)?,
            )?;
            add(
                &mut bytes,
                "          \"elem_count\": ,\n".len() + u64_dec_len(t.elem_count),
            )?;
            add(
                &mut bytes,
                "          \"src_bytes\": ,\n".len() + u64_dec_len(t.src_bytes),
            )?;
            add(
                &mut bytes,
                "          \"dst_bytes\": ,\n".len() + u64_dec_len(t.dst_bytes),
            )?;
            add(
                &mut bytes,
                "          \"align_bytes\": ,\n".len() + u64_dec_len(t.align_bytes),
            )?;
            add(
                &mut bytes,
                "          \"pad_before_bytes\": ,\n".len() + u64_dec_len(t.pad_before_bytes),
            )?;
            add(
                &mut bytes,
                "          \"offset_bytes\": ,\n".len() + u64_dec_len(t.offset_bytes),
            )?;
            add(
                &mut bytes,
                "          \"end_bytes\": \n".len() + u64_dec_len(t.end_bytes),
            )?;
            if ti + 1 < shard.tensors.len() {
                add(&mut bytes, "        },\n".len())?;
            } else {
                add(&mut bytes, "        }\n".len())?;
            }
            // Placement object (1) + 13 keys + 12 scalars + shape array
            add_nodes(
                &mut nodes,
                26u64.checked_add(shape_retained_node_count(&t.shape))?,
            )?;
        }

        add(&mut bytes, "      ]\n".len())?;
        if si + 1 < plan.shards.len() {
            add(&mut bytes, "    },\n".len())?;
        } else {
            add(&mut bytes, "    }\n".len())?;
        }
    }

    add(&mut bytes, "  ]\n}\n".len())?;
    Some((bytes, nodes))
}

/// Renders a `CompiledPlan` after enforcing pre-allocation byte and JSON node caps.
pub fn render_plan_json_checked(plan: &CompiledPlan) -> Result<String, CompileError> {
    let (exact_bytes, exact_nodes) = match plan_json_size(plan) {
        Some((b, n)) => (Some(b), Some(n)),
        None => (None, None),
    };
    let _cap = check_json_output_caps(exact_bytes, exact_nodes)?;
    Ok(render_plan_json(plan))
}

/// Renders a `CompiledPlan` in byte-canonical, 2-space-indented JSON with fixed key order and trailing LF.
pub fn render_plan_json(plan: &CompiledPlan) -> String {
    let mut out = String::with_capacity(512 + plan.shards.len() * 512);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", plan.schema_version);
    out.push_str("  \"summary\": {\n");
    let _ = writeln!(out, "    \"shard_count\": {},", plan.summary.shard_count);
    let _ = writeln!(out, "    \"tensor_count\": {},", plan.summary.tensor_count);
    let _ = writeln!(
        out,
        "    \"total_src_bytes\": {},",
        plan.summary.total_src_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_dst_bytes\": {},",
        plan.summary.total_dst_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_header_bytes\": {},",
        plan.summary.total_header_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_pad_bytes\": {},",
        plan.summary.total_pad_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_plan_bytes\": {}",
        plan.summary.total_plan_bytes
    );
    out.push_str("  },\n");
    out.push_str("  \"shards\": [\n");

    for (si, shard) in plan.shards.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"shard_index\": {},", shard.shard_index);
        out.push_str("      \"shard_id\": ");
        push_escaped_str(&mut out, &shard.shard_id);
        out.push_str(",\n");
        out.push_str("      \"order\": ");
        push_escaped_str(&mut out, shard.order.as_str());
        out.push_str(",\n");
        let _ = writeln!(out, "      \"align_bytes\": {},", shard.align_bytes);
        let _ = writeln!(out, "      \"end_align_bytes\": {},", shard.end_align_bytes);
        let _ = writeln!(out, "      \"header_bytes\": {},", shard.header_bytes);
        let _ = writeln!(out, "      \"budget_bytes\": {},", shard.budget_bytes);
        let _ = writeln!(out, "      \"tensor_count\": {},", shard.tensor_count);
        let _ = writeln!(out, "      \"src_bytes\": {},", shard.src_bytes);
        let _ = writeln!(out, "      \"payload_bytes\": {},", shard.payload_bytes);
        let _ = writeln!(out, "      \"tail_pad_bytes\": {},", shard.tail_pad_bytes);
        let _ = writeln!(out, "      \"total_pad_bytes\": {},", shard.total_pad_bytes);
        let _ = writeln!(out, "      \"total_bytes\": {},", shard.total_bytes);
        let _ = writeln!(
            out,
            "      \"budget_headroom_bytes\": {},",
            shard.budget_headroom_bytes
        );
        out.push_str("      \"tensors\": [\n");

        for (ti, t) in shard.tensors.iter().enumerate() {
            out.push_str("        {\n");
            out.push_str("          \"name\": ");
            push_escaped_str(&mut out, &t.name);
            out.push_str(",\n");
            let _ = writeln!(out, "          \"rule_index\": {},", t.rule_index);
            out.push_str("          \"src_dtype\": ");
            push_escaped_str(&mut out, t.src_dtype.as_str());
            out.push_str(",\n");
            out.push_str("          \"dst_dtype\": ");
            push_escaped_str(&mut out, t.dst_dtype.as_str());
            out.push_str(",\n");
            let _ = writeln!(
                out,
                "          \"cast_applied\": {},",
                if t.cast_applied { "true" } else { "false" }
            );
            out.push_str("          \"shape\": ");
            push_u64_array_compact(&mut out, &t.shape);
            out.push_str(",\n");
            let _ = writeln!(out, "          \"elem_count\": {},", t.elem_count);
            let _ = writeln!(out, "          \"src_bytes\": {},", t.src_bytes);
            let _ = writeln!(out, "          \"dst_bytes\": {},", t.dst_bytes);
            let _ = writeln!(out, "          \"align_bytes\": {},", t.align_bytes);
            let _ = writeln!(
                out,
                "          \"pad_before_bytes\": {},",
                t.pad_before_bytes
            );
            let _ = writeln!(out, "          \"offset_bytes\": {},", t.offset_bytes);
            let _ = writeln!(out, "          \"end_bytes\": {}", t.end_bytes);
            if ti + 1 < shard.tensors.len() {
                out.push_str("        },\n");
            } else {
                out.push_str("        }\n");
            }
        }

        out.push_str("      ]\n");
        if si + 1 < plan.shards.len() {
            out.push_str("    },\n");
        } else {
            out.push_str("    }\n");
        }
    }

    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

/// Renders a canonical verification receipt JSON (`verify` exit `0`).
pub fn render_verify_receipt_json(receipt: &VerifyReceipt) -> String {
    let mut out = String::with_capacity(192);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", receipt.schema_version);
    out.push_str("  \"status\": ");
    push_escaped_str(&mut out, &receipt.status);
    out.push_str(",\n");
    let _ = writeln!(out, "  \"verified_shards\": {},", receipt.verified_shards);
    let _ = writeln!(out, "  \"verified_tensors\": {},", receipt.verified_tensors);
    let _ = writeln!(out, "  \"total_plan_bytes\": {}", receipt.total_plan_bytes);
    out.push_str("}\n");
    out
}

pub(crate) fn reshard_plan_json_size(plan: &CompiledReshardPlan) -> Option<(usize, u64)> {
    let add = |acc: &mut usize, n: usize| -> Option<()> {
        *acc = acc.checked_add(n)?;
        Some(())
    };
    let add_nodes = |acc: &mut u64, n: u64| -> Option<()> {
        *acc = acc.checked_add(n)?;
        Some(())
    };

    let mut bytes = 0usize;
    let mut nodes = 0u64;

    // Root: "{\n", schema_version, topology, summary, shards: [\n ... ]\n}\n
    add(&mut bytes, "{\n".len())?;
    add(
        &mut bytes,
        "  \"schema_version\": ,\n".len() + u64_dec_len(u64::from(plan.schema_version)),
    )?;
    add(&mut bytes, "  \"topology\": {\n".len())?;
    add(
        &mut bytes,
        "    \"pp\": ,\n".len() + u64_dec_len(plan.topology.pp),
    )?;
    add(
        &mut bytes,
        "    \"tp\": ,\n".len() + u64_dec_len(plan.topology.tp),
    )?;
    add(
        &mut bytes,
        "    \"ep\": \n".len() + u64_dec_len(plan.topology.ep),
    )?;
    add(&mut bytes, "  },\n".len())?;

    add(&mut bytes, "  \"summary\": {\n".len())?;
    add(
        &mut bytes,
        "    \"shard_count\": ,\n".len() + u64_dec_len(plan.summary.shard_count),
    )?;
    add(
        &mut bytes,
        "    \"source_tensor_count\": ,\n".len() + u64_dec_len(plan.summary.source_tensor_count),
    )?;
    add(
        &mut bytes,
        "    \"slice_count\": ,\n".len() + u64_dec_len(plan.summary.slice_count),
    )?;
    add(
        &mut bytes,
        "    \"logical_src_bytes\": ,\n".len() + u64_dec_len(plan.summary.logical_src_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_src_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_src_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_dst_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_dst_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_header_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_header_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_pad_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_pad_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_plan_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_plan_bytes),
    )?;
    add(
        &mut bytes,
        "    \"replication_overhead_bytes\": \n".len()
            + u64_dec_len(plan.summary.replication_overhead_bytes),
    )?;
    add(&mut bytes, "  },\n".len())?;
    add(&mut bytes, "  \"shards\": [\n".len())?;
    // Root object (1) + 4 keys + schema_version (1) + topology (1 + 6) + summary (1 + 20) + shards array (1) = 35
    add_nodes(&mut nodes, 35)?;

    for (si, shard) in plan.shards.iter().enumerate() {
        add(&mut bytes, "    {\n".len())?;
        add(
            &mut bytes,
            "      \"shard_index\": ,\n".len() + usize_dec_len(shard.shard_index),
        )?;
        add(
            &mut bytes,
            "      \"shard_id\": ,\n".len() + escaped_json_str_len(&shard.shard_id)?,
        )?;
        add(
            &mut bytes,
            "      \"pp_rank\": ,\n".len() + u64_dec_len(shard.pp_rank),
        )?;
        add(
            &mut bytes,
            "      \"tp_rank\": ,\n".len() + u64_dec_len(shard.tp_rank),
        )?;
        add(
            &mut bytes,
            "      \"ep_rank\": ,\n".len() + u64_dec_len(shard.ep_rank),
        )?;
        add(
            &mut bytes,
            "      \"order\": ,\n".len() + escaped_json_str_len(shard.order.as_str())?,
        )?;
        add(
            &mut bytes,
            "      \"align_bytes\": ,\n".len() + u64_dec_len(shard.align_bytes),
        )?;
        add(
            &mut bytes,
            "      \"end_align_bytes\": ,\n".len() + u64_dec_len(shard.end_align_bytes),
        )?;
        add(
            &mut bytes,
            "      \"header_bytes\": ,\n".len() + u64_dec_len(shard.header_bytes),
        )?;
        add(
            &mut bytes,
            "      \"budget_bytes\": ,\n".len() + u64_dec_len(shard.budget_bytes),
        )?;
        add(
            &mut bytes,
            "      \"slice_count\": ,\n".len() + u64_dec_len(shard.slice_count),
        )?;
        add(
            &mut bytes,
            "      \"src_bytes\": ,\n".len() + u64_dec_len(shard.src_bytes),
        )?;
        add(
            &mut bytes,
            "      \"payload_bytes\": ,\n".len() + u64_dec_len(shard.payload_bytes),
        )?;
        add(
            &mut bytes,
            "      \"tail_pad_bytes\": ,\n".len() + u64_dec_len(shard.tail_pad_bytes),
        )?;
        add(
            &mut bytes,
            "      \"total_pad_bytes\": ,\n".len() + u64_dec_len(shard.total_pad_bytes),
        )?;
        add(
            &mut bytes,
            "      \"total_bytes\": ,\n".len() + u64_dec_len(shard.total_bytes),
        )?;
        add(
            &mut bytes,
            "      \"budget_headroom_bytes\": ,\n".len() + u64_dec_len(shard.budget_headroom_bytes),
        )?;
        add(&mut bytes, "      \"slices\": [\n".len())?;
        // Shard object (1) + 18 keys + 17 scalars + slices array (1) = 37
        add_nodes(&mut nodes, 37)?;

        for (ti, s) in shard.slices.iter().enumerate() {
            add(&mut bytes, "        {\n".len())?;
            add(
                &mut bytes,
                "          \"slice_name\": ,\n".len() + escaped_json_str_len(&s.slice_name)?,
            )?;
            add(
                &mut bytes,
                "          \"source_tensor\": ,\n".len() + escaped_json_str_len(&s.source_tensor)?,
            )?;
            add(
                &mut bytes,
                "          \"rule_index\": ,\n".len() + usize_dec_len(s.rule_index),
            )?;
            add(
                &mut bytes,
                "          \"strategy\": ,\n".len() + escaped_json_str_len(s.strategy.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"split_axis\": ,\n".len() + opt_u64_json_len(s.split_axis),
            )?;
            add(
                &mut bytes,
                "          \"slice_start\": ,\n".len() + opt_u64_json_len(s.slice_start),
            )?;
            add(
                &mut bytes,
                "          \"slice_end\": ,\n".len() + opt_u64_json_len(s.slice_end),
            )?;
            add(
                &mut bytes,
                "          \"replica_factor\": ,\n".len() + u64_dec_len(s.replica_factor),
            )?;
            add(
                &mut bytes,
                "          \"expert_id\": ,\n".len() + opt_u64_json_len(s.expert_id),
            )?;
            add(
                &mut bytes,
                "          \"src_dtype\": ,\n".len() + escaped_json_str_len(s.src_dtype.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"dst_dtype\": ,\n".len() + escaped_json_str_len(s.dst_dtype.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"cast_applied\": ,\n".len() + bool_json_len(s.cast_applied),
            )?;
            add(
                &mut bytes,
                "          \"src_shape\": ,\n".len() + u64_array_compact_len(&s.src_shape)?,
            )?;
            add(
                &mut bytes,
                "          \"slice_shape\": ,\n".len() + u64_array_compact_len(&s.slice_shape)?,
            )?;
            add(
                &mut bytes,
                "          \"elem_count\": ,\n".len() + u64_dec_len(s.elem_count),
            )?;
            add(
                &mut bytes,
                "          \"src_bytes\": ,\n".len() + u64_dec_len(s.src_bytes),
            )?;
            add(
                &mut bytes,
                "          \"dst_bytes\": ,\n".len() + u64_dec_len(s.dst_bytes),
            )?;
            add(
                &mut bytes,
                "          \"align_bytes\": ,\n".len() + u64_dec_len(s.align_bytes),
            )?;
            add(
                &mut bytes,
                "          \"pad_before_bytes\": ,\n".len() + u64_dec_len(s.pad_before_bytes),
            )?;
            add(
                &mut bytes,
                "          \"offset_bytes\": ,\n".len() + u64_dec_len(s.offset_bytes),
            )?;
            add(
                &mut bytes,
                "          \"end_bytes\": \n".len() + u64_dec_len(s.end_bytes),
            )?;
            if ti + 1 < shard.slices.len() {
                add(&mut bytes, "        },\n".len())?;
            } else {
                add(&mut bytes, "        }\n".len())?;
            }
            // Slice object (1) + 21 keys + 19 scalars + src_shape + slice_shape
            add_nodes(
                &mut nodes,
                41u64
                    .checked_add(shape_retained_node_count(&s.src_shape))?
                    .checked_add(shape_retained_node_count(&s.slice_shape))?,
            )?;
        }

        add(&mut bytes, "      ]\n".len())?;
        if si + 1 < plan.shards.len() {
            add(&mut bytes, "    },\n".len())?;
        } else {
            add(&mut bytes, "    }\n".len())?;
        }
    }

    add(&mut bytes, "  ]\n}\n".len())?;
    Some((bytes, nodes))
}

fn render_reshard_plan_json_with_cap(plan: &CompiledReshardPlan, capacity: usize) -> String {
    let mut out = String::with_capacity(capacity);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", plan.schema_version);
    out.push_str("  \"topology\": {\n");
    let _ = writeln!(out, "    \"pp\": {},", plan.topology.pp);
    let _ = writeln!(out, "    \"tp\": {},", plan.topology.tp);
    let _ = writeln!(out, "    \"ep\": {}", plan.topology.ep);
    out.push_str("  },\n");
    out.push_str("  \"summary\": {\n");
    let _ = writeln!(out, "    \"shard_count\": {},", plan.summary.shard_count);
    let _ = writeln!(
        out,
        "    \"source_tensor_count\": {},",
        plan.summary.source_tensor_count
    );
    let _ = writeln!(out, "    \"slice_count\": {},", plan.summary.slice_count);
    let _ = writeln!(
        out,
        "    \"logical_src_bytes\": {},",
        plan.summary.logical_src_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_src_bytes\": {},",
        plan.summary.total_src_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_dst_bytes\": {},",
        plan.summary.total_dst_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_header_bytes\": {},",
        plan.summary.total_header_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_pad_bytes\": {},",
        plan.summary.total_pad_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_plan_bytes\": {},",
        plan.summary.total_plan_bytes
    );
    let _ = writeln!(
        out,
        "    \"replication_overhead_bytes\": {}",
        plan.summary.replication_overhead_bytes
    );
    out.push_str("  },\n");
    out.push_str("  \"shards\": [\n");

    for (si, shard) in plan.shards.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"shard_index\": {},", shard.shard_index);
        out.push_str("      \"shard_id\": ");
        push_escaped_str(&mut out, &shard.shard_id);
        out.push_str(",\n");
        let _ = writeln!(out, "      \"pp_rank\": {},", shard.pp_rank);
        let _ = writeln!(out, "      \"tp_rank\": {},", shard.tp_rank);
        let _ = writeln!(out, "      \"ep_rank\": {},", shard.ep_rank);
        out.push_str("      \"order\": ");
        push_escaped_str(&mut out, shard.order.as_str());
        out.push_str(",\n");
        let _ = writeln!(out, "      \"align_bytes\": {},", shard.align_bytes);
        let _ = writeln!(out, "      \"end_align_bytes\": {},", shard.end_align_bytes);
        let _ = writeln!(out, "      \"header_bytes\": {},", shard.header_bytes);
        let _ = writeln!(out, "      \"budget_bytes\": {},", shard.budget_bytes);
        let _ = writeln!(out, "      \"slice_count\": {},", shard.slice_count);
        let _ = writeln!(out, "      \"src_bytes\": {},", shard.src_bytes);
        let _ = writeln!(out, "      \"payload_bytes\": {},", shard.payload_bytes);
        let _ = writeln!(out, "      \"tail_pad_bytes\": {},", shard.tail_pad_bytes);
        let _ = writeln!(out, "      \"total_pad_bytes\": {},", shard.total_pad_bytes);
        let _ = writeln!(out, "      \"total_bytes\": {},", shard.total_bytes);
        let _ = writeln!(
            out,
            "      \"budget_headroom_bytes\": {},",
            shard.budget_headroom_bytes
        );
        out.push_str("      \"slices\": [\n");

        for (ti, s) in shard.slices.iter().enumerate() {
            out.push_str("        {\n");
            out.push_str("          \"slice_name\": ");
            push_escaped_str(&mut out, &s.slice_name);
            out.push_str(",\n");
            out.push_str("          \"source_tensor\": ");
            push_escaped_str(&mut out, &s.source_tensor);
            out.push_str(",\n");
            let _ = writeln!(out, "          \"rule_index\": {},", s.rule_index);
            out.push_str("          \"strategy\": ");
            push_escaped_str(&mut out, s.strategy.as_str());
            out.push_str(",\n");
            out.push_str("          \"split_axis\": ");
            push_opt_u64(&mut out, s.split_axis);
            out.push_str(",\n");
            out.push_str("          \"slice_start\": ");
            push_opt_u64(&mut out, s.slice_start);
            out.push_str(",\n");
            out.push_str("          \"slice_end\": ");
            push_opt_u64(&mut out, s.slice_end);
            out.push_str(",\n");
            let _ = writeln!(out, "          \"replica_factor\": {},", s.replica_factor);
            out.push_str("          \"expert_id\": ");
            push_opt_u64(&mut out, s.expert_id);
            out.push_str(",\n");
            out.push_str("          \"src_dtype\": ");
            push_escaped_str(&mut out, s.src_dtype.as_str());
            out.push_str(",\n");
            out.push_str("          \"dst_dtype\": ");
            push_escaped_str(&mut out, s.dst_dtype.as_str());
            out.push_str(",\n");
            let _ = writeln!(
                out,
                "          \"cast_applied\": {},",
                if s.cast_applied { "true" } else { "false" }
            );
            out.push_str("          \"src_shape\": ");
            push_u64_array_compact(&mut out, &s.src_shape);
            out.push_str(",\n");
            out.push_str("          \"slice_shape\": ");
            push_u64_array_compact(&mut out, &s.slice_shape);
            out.push_str(",\n");
            let _ = writeln!(out, "          \"elem_count\": {},", s.elem_count);
            let _ = writeln!(out, "          \"src_bytes\": {},", s.src_bytes);
            let _ = writeln!(out, "          \"dst_bytes\": {},", s.dst_bytes);
            let _ = writeln!(out, "          \"align_bytes\": {},", s.align_bytes);
            let _ = writeln!(
                out,
                "          \"pad_before_bytes\": {},",
                s.pad_before_bytes
            );
            let _ = writeln!(out, "          \"offset_bytes\": {},", s.offset_bytes);
            let _ = writeln!(out, "          \"end_bytes\": {}", s.end_bytes);
            if ti + 1 < shard.slices.len() {
                out.push_str("        },\n");
            } else {
                out.push_str("        }\n");
            }
        }

        out.push_str("      ]\n");
        if si + 1 < plan.shards.len() {
            out.push_str("    },\n");
        } else {
            out.push_str("    }\n");
        }
    }

    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

/// Renders a `CompiledReshardPlan` after enforcing pre-allocation byte and JSON node caps.
pub fn render_reshard_plan_json_checked(
    plan: &CompiledReshardPlan,
) -> Result<String, CompileError> {
    let (exact_bytes, exact_nodes) = match reshard_plan_json_size(plan) {
        Some((b, n)) => (Some(b), Some(n)),
        None => (None, None),
    };
    let cap = check_json_output_caps(exact_bytes, exact_nodes)?;
    Ok(render_reshard_plan_json_with_cap(plan, cap))
}

/// Renders a `CompiledReshardPlan` in byte-canonical, 2-space-indented JSON with fixed key order and trailing LF.
pub fn render_reshard_plan_json(plan: &CompiledReshardPlan) -> String {
    let cap = reshard_plan_json_size(plan).map(|(b, _)| b).unwrap_or(512);
    render_reshard_plan_json_with_cap(plan, cap)
}

/// Renders a canonical reshard verification receipt JSON (`verify-reshard` exit `0`).
pub fn render_reshard_verify_receipt_json(receipt: &ReshardVerifyReceipt) -> String {
    let mut out = String::with_capacity(224);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", receipt.schema_version);
    out.push_str("  \"status\": ");
    push_escaped_str(&mut out, &receipt.status);
    out.push_str(",\n");
    let _ = writeln!(out, "  \"verified_shards\": {},", receipt.verified_shards);
    let _ = writeln!(
        out,
        "  \"verified_source_tensors\": {},",
        receipt.verified_source_tensors
    );
    let _ = writeln!(out, "  \"verified_slices\": {},", receipt.verified_slices);
    let _ = writeln!(out, "  \"total_plan_bytes\": {}", receipt.total_plan_bytes);
    out.push_str("}\n");
    out
}

pub(crate) fn cast_graph_plan_json_size(plan: &CompiledCastGraphPlan) -> Option<(usize, u64)> {
    let add = |acc: &mut usize, n: usize| -> Option<()> {
        *acc = acc.checked_add(n)?;
        Some(())
    };
    let add_nodes = |acc: &mut u64, n: u64| -> Option<()> {
        *acc = acc.checked_add(n)?;
        Some(())
    };

    let mut bytes = 0usize;
    let mut nodes = 0u64;

    add(&mut bytes, "{\n".len())?;
    add(
        &mut bytes,
        "  \"schema_version\": ,\n".len() + u64_dec_len(u64::from(plan.schema_version)),
    )?;
    add(&mut bytes, "  \"summary\": {\n".len())?;
    add(
        &mut bytes,
        "    \"shard_count\": ,\n".len() + u64_dec_len(plan.summary.shard_count),
    )?;
    add(
        &mut bytes,
        "    \"source_tensor_count\": ,\n".len() + u64_dec_len(plan.summary.source_tensor_count),
    )?;
    add(
        &mut bytes,
        "    \"placement_count\": ,\n".len() + u64_dec_len(plan.summary.placement_count),
    )?;
    add(
        &mut bytes,
        "    \"aux_tensor_count\": ,\n".len() + u64_dec_len(plan.summary.aux_tensor_count),
    )?;
    add(
        &mut bytes,
        "    \"logical_src_bytes\": ,\n".len() + u64_dec_len(plan.summary.logical_src_bytes),
    )?;
    add(
        &mut bytes,
        "    \"primary_dst_bytes\": ,\n".len() + u64_dec_len(plan.summary.primary_dst_bytes),
    )?;
    add(
        &mut bytes,
        "    \"aux_dst_bytes\": ,\n".len() + u64_dec_len(plan.summary.aux_dst_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_dst_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_dst_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_header_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_header_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_pad_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_pad_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_plan_bytes\": ,\n".len() + u64_dec_len(plan.summary.total_plan_bytes),
    )?;
    add(
        &mut bytes,
        "    \"effective_millibits_per_elem\": ,\n".len()
            + u64_dec_len(plan.summary.effective_millibits_per_elem),
    )?;
    add(
        &mut bytes,
        "    \"compression_bps\": \n".len() + u64_dec_len(plan.summary.compression_bps),
    )?;
    add(&mut bytes, "  },\n".len())?;
    add(&mut bytes, "  \"cast_paths\": [\n".len())?;
    // Root (1) + 4 keys + schema_version (1) + summary (1 + 26) + cast_paths array (1) + shards array (1) = 35
    add_nodes(&mut nodes, 35)?;

    for (pi, entry) in plan.cast_paths.iter().enumerate() {
        add(&mut bytes, "    {\n".len())?;
        add(
            &mut bytes,
            "      \"path_index\": ,\n".len() + usize_dec_len(entry.path_index),
        )?;
        add(
            &mut bytes,
            "      \"from_node\": ,\n".len() + escaped_json_str_len(&entry.from_node)?,
        )?;
        add(
            &mut bytes,
            "      \"to_node\": ,\n".len() + escaped_json_str_len(&entry.to_node)?,
        )?;
        add(
            &mut bytes,
            "      \"nodes\": \n".len() + str_array_compact_len(&entry.nodes)?,
        )?;
        if pi + 1 < plan.cast_paths.len() {
            add(&mut bytes, "    },\n".len())?;
        } else {
            add(&mut bytes, "    }\n".len())?;
        }
        // Path object (1) + 4 keys + 3 scalars + nodes array (1 + len) = 9 + len
        add_nodes(&mut nodes, 9u64.checked_add(entry.nodes.len() as u64)?)?;
    }

    add(&mut bytes, "  ],\n".len())?;
    add(&mut bytes, "  \"shards\": [\n".len())?;

    for (si, shard) in plan.shards.iter().enumerate() {
        add(&mut bytes, "    {\n".len())?;
        add(
            &mut bytes,
            "      \"shard_index\": ,\n".len() + usize_dec_len(shard.shard_index),
        )?;
        add(
            &mut bytes,
            "      \"shard_id\": ,\n".len() + escaped_json_str_len(&shard.shard_id)?,
        )?;
        add(
            &mut bytes,
            "      \"order\": ,\n".len() + escaped_json_str_len(shard.order.as_str())?,
        )?;
        add(
            &mut bytes,
            "      \"align_bytes\": ,\n".len() + u64_dec_len(shard.align_bytes),
        )?;
        add(
            &mut bytes,
            "      \"end_align_bytes\": ,\n".len() + u64_dec_len(shard.end_align_bytes),
        )?;
        add(
            &mut bytes,
            "      \"header_bytes\": ,\n".len() + u64_dec_len(shard.header_bytes),
        )?;
        add(
            &mut bytes,
            "      \"budget_bytes\": ,\n".len() + u64_dec_len(shard.budget_bytes),
        )?;
        add(
            &mut bytes,
            "      \"placement_count\": ,\n".len() + u64_dec_len(shard.placement_count),
        )?;
        add(
            &mut bytes,
            "      \"primary_count\": ,\n".len() + u64_dec_len(shard.primary_count),
        )?;
        add(
            &mut bytes,
            "      \"aux_count\": ,\n".len() + u64_dec_len(shard.aux_count),
        )?;
        add(
            &mut bytes,
            "      \"src_bytes\": ,\n".len() + u64_dec_len(shard.src_bytes),
        )?;
        add(
            &mut bytes,
            "      \"primary_payload_bytes\": ,\n".len() + u64_dec_len(shard.primary_payload_bytes),
        )?;
        add(
            &mut bytes,
            "      \"aux_payload_bytes\": ,\n".len() + u64_dec_len(shard.aux_payload_bytes),
        )?;
        add(
            &mut bytes,
            "      \"payload_bytes\": ,\n".len() + u64_dec_len(shard.payload_bytes),
        )?;
        add(
            &mut bytes,
            "      \"tail_pad_bytes\": ,\n".len() + u64_dec_len(shard.tail_pad_bytes),
        )?;
        add(
            &mut bytes,
            "      \"total_pad_bytes\": ,\n".len() + u64_dec_len(shard.total_pad_bytes),
        )?;
        add(
            &mut bytes,
            "      \"pad_upper_bound_bytes\": ,\n".len() + u64_dec_len(shard.pad_upper_bound_bytes),
        )?;
        add(
            &mut bytes,
            "      \"total_bytes\": ,\n".len() + u64_dec_len(shard.total_bytes),
        )?;
        add(
            &mut bytes,
            "      \"budget_headroom_bytes\": ,\n".len() + u64_dec_len(shard.budget_headroom_bytes),
        )?;
        add(&mut bytes, "      \"placements\": [\n".len())?;
        // Shard object (1) + 20 keys + 19 scalars + placements array (1) = 41
        add_nodes(&mut nodes, 41)?;

        for (ti, p) in shard.placements.iter().enumerate() {
            add(&mut bytes, "        {\n".len())?;
            add(
                &mut bytes,
                "          \"name\": ,\n".len() + escaped_json_str_len(&p.name)?,
            )?;
            add(
                &mut bytes,
                "          \"parent_tensor\": ,\n".len() + escaped_json_str_len(&p.parent_tensor)?,
            )?;
            add(
                &mut bytes,
                "          \"role\": ,\n".len() + escaped_json_str_len(p.role.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"rule_index\": ,\n".len() + usize_dec_len(p.rule_index),
            )?;
            add(
                &mut bytes,
                "          \"path_index\": ,\n".len() + usize_dec_len(p.path_index),
            )?;
            add(
                &mut bytes,
                "          \"src_dtype\": ,\n".len() + escaped_json_str_len(p.src_dtype.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"dst_repr\": ,\n".len() + escaped_json_str_len(p.dst_repr.as_str())?,
            )?;
            add(
                &mut bytes,
                "          \"cast_applied\": ,\n".len() + bool_json_len(p.cast_applied),
            )?;
            add(
                &mut bytes,
                "          \"block_size\": ,\n".len() + opt_u64_json_len(p.block_size),
            )?;
            add(
                &mut bytes,
                "          \"shape\": ,\n".len() + u64_array_compact_len(&p.shape)?,
            )?;
            add(
                &mut bytes,
                "          \"elem_count\": ,\n".len() + u64_dec_len(p.elem_count),
            )?;
            add(
                &mut bytes,
                "          \"src_bytes\": ,\n".len() + u64_dec_len(p.src_bytes),
            )?;
            add(
                &mut bytes,
                "          \"dst_bytes\": ,\n".len() + u64_dec_len(p.dst_bytes),
            )?;
            add(
                &mut bytes,
                "          \"align_bytes\": ,\n".len() + u64_dec_len(p.align_bytes),
            )?;
            add(
                &mut bytes,
                "          \"pad_before_bytes\": ,\n".len() + u64_dec_len(p.pad_before_bytes),
            )?;
            add(
                &mut bytes,
                "          \"offset_bytes\": ,\n".len() + u64_dec_len(p.offset_bytes),
            )?;
            add(
                &mut bytes,
                "          \"end_bytes\": \n".len() + u64_dec_len(p.end_bytes),
            )?;
            if ti + 1 < shard.placements.len() {
                add(&mut bytes, "        },\n".len())?;
            } else {
                add(&mut bytes, "        }\n".len())?;
            }
            // Placement object (1) + 17 keys + 16 scalars + shape array = 34 + shape_nodes
            add_nodes(
                &mut nodes,
                34u64.checked_add(shape_retained_node_count(&p.shape))?,
            )?;
        }

        add(&mut bytes, "      ]\n".len())?;
        if si + 1 < plan.shards.len() {
            add(&mut bytes, "    },\n".len())?;
        } else {
            add(&mut bytes, "    }\n".len())?;
        }
    }

    add(&mut bytes, "  ]\n}\n".len())?;
    Some((bytes, nodes))
}

fn render_cast_graph_plan_json_with_cap(plan: &CompiledCastGraphPlan, capacity: usize) -> String {
    let mut out = String::with_capacity(capacity);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", plan.schema_version);
    out.push_str("  \"summary\": {\n");
    let _ = writeln!(out, "    \"shard_count\": {},", plan.summary.shard_count);
    let _ = writeln!(
        out,
        "    \"source_tensor_count\": {},",
        plan.summary.source_tensor_count
    );
    let _ = writeln!(
        out,
        "    \"placement_count\": {},",
        plan.summary.placement_count
    );
    let _ = writeln!(
        out,
        "    \"aux_tensor_count\": {},",
        plan.summary.aux_tensor_count
    );
    let _ = writeln!(
        out,
        "    \"logical_src_bytes\": {},",
        plan.summary.logical_src_bytes
    );
    let _ = writeln!(
        out,
        "    \"primary_dst_bytes\": {},",
        plan.summary.primary_dst_bytes
    );
    let _ = writeln!(
        out,
        "    \"aux_dst_bytes\": {},",
        plan.summary.aux_dst_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_dst_bytes\": {},",
        plan.summary.total_dst_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_header_bytes\": {},",
        plan.summary.total_header_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_pad_bytes\": {},",
        plan.summary.total_pad_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_plan_bytes\": {},",
        plan.summary.total_plan_bytes
    );
    let _ = writeln!(
        out,
        "    \"effective_millibits_per_elem\": {},",
        plan.summary.effective_millibits_per_elem
    );
    let _ = writeln!(
        out,
        "    \"compression_bps\": {}",
        plan.summary.compression_bps
    );
    out.push_str("  },\n");
    out.push_str("  \"cast_paths\": [\n");

    for (pi, entry) in plan.cast_paths.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"path_index\": {},", entry.path_index);
        out.push_str("      \"from_node\": ");
        push_escaped_str(&mut out, &entry.from_node);
        out.push_str(",\n");
        out.push_str("      \"to_node\": ");
        push_escaped_str(&mut out, &entry.to_node);
        out.push_str(",\n");
        out.push_str("      \"nodes\": ");
        push_str_array_compact(&mut out, &entry.nodes);
        out.push('\n');
        if pi + 1 < plan.cast_paths.len() {
            out.push_str("    },\n");
        } else {
            out.push_str("    }\n");
        }
    }

    out.push_str("  ],\n");
    out.push_str("  \"shards\": [\n");

    for (si, shard) in plan.shards.iter().enumerate() {
        out.push_str("    {\n");
        let _ = writeln!(out, "      \"shard_index\": {},", shard.shard_index);
        out.push_str("      \"shard_id\": ");
        push_escaped_str(&mut out, &shard.shard_id);
        out.push_str(",\n");
        out.push_str("      \"order\": ");
        push_escaped_str(&mut out, shard.order.as_str());
        out.push_str(",\n");
        let _ = writeln!(out, "      \"align_bytes\": {},", shard.align_bytes);
        let _ = writeln!(out, "      \"end_align_bytes\": {},", shard.end_align_bytes);
        let _ = writeln!(out, "      \"header_bytes\": {},", shard.header_bytes);
        let _ = writeln!(out, "      \"budget_bytes\": {},", shard.budget_bytes);
        let _ = writeln!(out, "      \"placement_count\": {},", shard.placement_count);
        let _ = writeln!(out, "      \"primary_count\": {},", shard.primary_count);
        let _ = writeln!(out, "      \"aux_count\": {},", shard.aux_count);
        let _ = writeln!(out, "      \"src_bytes\": {},", shard.src_bytes);
        let _ = writeln!(
            out,
            "      \"primary_payload_bytes\": {},",
            shard.primary_payload_bytes
        );
        let _ = writeln!(
            out,
            "      \"aux_payload_bytes\": {},",
            shard.aux_payload_bytes
        );
        let _ = writeln!(out, "      \"payload_bytes\": {},", shard.payload_bytes);
        let _ = writeln!(out, "      \"tail_pad_bytes\": {},", shard.tail_pad_bytes);
        let _ = writeln!(out, "      \"total_pad_bytes\": {},", shard.total_pad_bytes);
        let _ = writeln!(
            out,
            "      \"pad_upper_bound_bytes\": {},",
            shard.pad_upper_bound_bytes
        );
        let _ = writeln!(out, "      \"total_bytes\": {},", shard.total_bytes);
        let _ = writeln!(
            out,
            "      \"budget_headroom_bytes\": {},",
            shard.budget_headroom_bytes
        );
        out.push_str("      \"placements\": [\n");

        for (ti, p) in shard.placements.iter().enumerate() {
            out.push_str("        {\n");
            out.push_str("          \"name\": ");
            push_escaped_str(&mut out, &p.name);
            out.push_str(",\n");
            out.push_str("          \"parent_tensor\": ");
            push_escaped_str(&mut out, &p.parent_tensor);
            out.push_str(",\n");
            out.push_str("          \"role\": ");
            push_escaped_str(&mut out, p.role.as_str());
            out.push_str(",\n");
            let _ = writeln!(out, "          \"rule_index\": {},", p.rule_index);
            let _ = writeln!(out, "          \"path_index\": {},", p.path_index);
            out.push_str("          \"src_dtype\": ");
            push_escaped_str(&mut out, p.src_dtype.as_str());
            out.push_str(",\n");
            out.push_str("          \"dst_repr\": ");
            push_escaped_str(&mut out, p.dst_repr.as_str());
            out.push_str(",\n");
            let _ = writeln!(
                out,
                "          \"cast_applied\": {},",
                if p.cast_applied { "true" } else { "false" }
            );
            out.push_str("          \"block_size\": ");
            push_opt_u64(&mut out, p.block_size);
            out.push_str(",\n");
            out.push_str("          \"shape\": ");
            push_u64_array_compact(&mut out, &p.shape);
            out.push_str(",\n");
            let _ = writeln!(out, "          \"elem_count\": {},", p.elem_count);
            let _ = writeln!(out, "          \"src_bytes\": {},", p.src_bytes);
            let _ = writeln!(out, "          \"dst_bytes\": {},", p.dst_bytes);
            let _ = writeln!(out, "          \"align_bytes\": {},", p.align_bytes);
            let _ = writeln!(
                out,
                "          \"pad_before_bytes\": {},",
                p.pad_before_bytes
            );
            let _ = writeln!(out, "          \"offset_bytes\": {},", p.offset_bytes);
            let _ = writeln!(out, "          \"end_bytes\": {}", p.end_bytes);
            if ti + 1 < shard.placements.len() {
                out.push_str("        },\n");
            } else {
                out.push_str("        }\n");
            }
        }

        out.push_str("      ]\n");
        if si + 1 < plan.shards.len() {
            out.push_str("    },\n");
        } else {
            out.push_str("    }\n");
        }
    }

    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

/// Renders a `CompiledCastGraphPlan` after enforcing pre-allocation byte and JSON node caps.
pub fn render_cast_graph_plan_json_checked(
    plan: &CompiledCastGraphPlan,
) -> Result<String, CompileError> {
    let (exact_bytes, exact_nodes) = match cast_graph_plan_json_size(plan) {
        Some((b, n)) => (Some(b), Some(n)),
        None => (None, None),
    };
    let cap = check_json_output_caps(exact_bytes, exact_nodes)?;
    Ok(render_cast_graph_plan_json_with_cap(plan, cap))
}

/// Renders a `CompiledCastGraphPlan` in byte-canonical, 2-space-indented JSON with fixed key order and trailing LF.
pub fn render_cast_graph_plan_json(plan: &CompiledCastGraphPlan) -> String {
    let cap = cast_graph_plan_json_size(plan)
        .map(|(b, _)| b)
        .unwrap_or(512);
    render_cast_graph_plan_json_with_cap(plan, cap)
}

/// Renders a canonical cast-graph verification receipt JSON (`verify-cast-graph` exit `0`).
pub fn render_cast_graph_verify_receipt_json(receipt: &CastGraphVerifyReceipt) -> String {
    let mut out = String::with_capacity(224);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", receipt.schema_version);
    out.push_str("  \"status\": ");
    push_escaped_str(&mut out, &receipt.status);
    out.push_str(",\n");
    let _ = writeln!(out, "  \"verified_shards\": {},", receipt.verified_shards);
    let _ = writeln!(
        out,
        "  \"verified_source_tensors\": {},",
        receipt.verified_source_tensors
    );
    let _ = writeln!(
        out,
        "  \"verified_placements\": {},",
        receipt.verified_placements
    );
    let _ = writeln!(out, "  \"total_plan_bytes\": {}", receipt.total_plan_bytes);
    out.push_str("}\n");
    out
}

pub(crate) fn plan_diff_json_bytes(diff: &PlanDiff) -> Option<usize> {
    let add = |acc: &mut usize, n: usize| -> Option<()> {
        *acc = acc.checked_add(n)?;
        Some(())
    };
    let mut bytes = 0usize;

    add(&mut bytes, "{\n".len())?;
    add(
        &mut bytes,
        "  \"schema_version\": ,\n".len() + u64_dec_len(u64::from(diff.schema_version)),
    )?;
    add(&mut bytes, "  \"cost_params\": {\n".len())?;
    add(
        &mut bytes,
        "    \"block_size\": ,\n".len() + u64_dec_len(diff.cost_params.block_size),
    )?;
    add(
        &mut bytes,
        "    \"read_cost_per_kib\": ,\n".len() + u64_dec_len(diff.cost_params.read_cost_per_kib),
    )?;
    add(
        &mut bytes,
        "    \"write_cost_per_kib\": ,\n".len() + u64_dec_len(diff.cost_params.write_cost_per_kib),
    )?;
    add(
        &mut bytes,
        "    \"cast_cost_per_kib\": ,\n".len() + u64_dec_len(diff.cost_params.cast_cost_per_kib),
    )?;
    add(
        &mut bytes,
        "    \"cross_shard_cost_per_kib\": \n".len()
            + u64_dec_len(diff.cost_params.cross_shard_cost_per_kib),
    )?;
    add(&mut bytes, "  },\n".len())?;

    let s = &diff.summary;
    add(&mut bytes, "  \"summary\": {\n".len())?;
    add(
        &mut bytes,
        "    \"old_shard_count\": ,\n".len() + u64_dec_len(s.old_shard_count),
    )?;
    add(
        &mut bytes,
        "    \"new_shard_count\": ,\n".len() + u64_dec_len(s.new_shard_count),
    )?;
    add(
        &mut bytes,
        "    \"reusable_shards\": ,\n".len() + u64_dec_len(s.reusable_shards),
    )?;
    add(
        &mut bytes,
        "    \"rewritten_shards\": ,\n".len() + u64_dec_len(s.rewritten_shards),
    )?;
    add(
        &mut bytes,
        "    \"removed_shards\": ,\n".len() + u64_dec_len(s.removed_shards),
    )?;
    add(
        &mut bytes,
        "    \"old_tensor_count\": ,\n".len() + u64_dec_len(s.old_tensor_count),
    )?;
    add(
        &mut bytes,
        "    \"new_tensor_count\": ,\n".len() + u64_dec_len(s.new_tensor_count),
    )?;
    add(
        &mut bytes,
        "    \"identical_tensors\": ,\n".len() + u64_dec_len(s.identical_tensors),
    )?;
    add(
        &mut bytes,
        "    \"offset_shifted_tensors\": ,\n".len() + u64_dec_len(s.offset_shifted_tensors),
    )?;
    add(
        &mut bytes,
        "    \"moved_shard_tensors\": ,\n".len() + u64_dec_len(s.moved_shard_tensors),
    )?;
    add(
        &mut bytes,
        "    \"recasted_in_shard_tensors\": ,\n".len() + u64_dec_len(s.recasted_in_shard_tensors),
    )?;
    add(
        &mut bytes,
        "    \"moved_and_recasted_tensors\": ,\n".len() + u64_dec_len(s.moved_and_recasted_tensors),
    )?;
    add(
        &mut bytes,
        "    \"reshaped_tensors\": ,\n".len() + u64_dec_len(s.reshaped_tensors),
    )?;
    add(
        &mut bytes,
        "    \"added_tensors\": ,\n".len() + u64_dec_len(s.added_tensors),
    )?;
    add(
        &mut bytes,
        "    \"removed_tensors\": ,\n".len() + u64_dec_len(s.removed_tensors),
    )?;
    add(
        &mut bytes,
        "    \"old_total_plan_bytes\": ,\n".len() + u64_dec_len(s.old_total_plan_bytes),
    )?;
    add(
        &mut bytes,
        "    \"new_total_plan_bytes\": ,\n".len() + u64_dec_len(s.new_total_plan_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_growth_bytes\": ,\n".len() + u64_dec_len(s.total_growth_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_shrink_bytes\": ,\n".len() + u64_dec_len(s.total_shrink_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_aligned_read_bytes\": ,\n".len() + u64_dec_len(s.total_aligned_read_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_aligned_write_bytes\": ,\n".len() + u64_dec_len(s.total_aligned_write_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_read_blocks\": ,\n".len() + u64_dec_len(s.total_read_blocks),
    )?;
    add(
        &mut bytes,
        "    \"total_write_blocks\": ,\n".len() + u64_dec_len(s.total_write_blocks),
    )?;
    add(
        &mut bytes,
        "    \"total_cast_in_bytes\": ,\n".len() + u64_dec_len(s.total_cast_in_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_cast_out_bytes\": ,\n".len() + u64_dec_len(s.total_cast_out_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_cross_shard_bytes\": ,\n".len() + u64_dec_len(s.total_cross_shard_bytes),
    )?;
    add(
        &mut bytes,
        "    \"total_reclaimed_bytes\": ,\n".len() + u64_dec_len(s.total_reclaimed_bytes),
    )?;
    add(
        &mut bytes,
        "    \"estimated_cost_units\": \n".len() + u64_dec_len(s.estimated_cost_units),
    )?;
    add(&mut bytes, "  },\n".len())?;

    add(&mut bytes, "  \"shards\": [\n".len())?;
    for (si, sh) in diff.shards.iter().enumerate() {
        add(&mut bytes, "    {\n".len())?;
        add(
            &mut bytes,
            "      \"shard_id\": ,\n".len() + escaped_json_str_len(&sh.shard_id)?,
        )?;
        add(
            &mut bytes,
            "      \"status\": ,\n".len() + escaped_json_str_len(sh.status.as_str())?,
        )?;
        add(
            &mut bytes,
            "      \"reusable\": ,\n".len() + bool_json_len(sh.reusable),
        )?;
        add(
            &mut bytes,
            "      \"old_total_bytes\": ,\n".len() + u64_dec_len(sh.old_total_bytes),
        )?;
        add(
            &mut bytes,
            "      \"new_total_bytes\": ,\n".len() + u64_dec_len(sh.new_total_bytes),
        )?;
        add(
            &mut bytes,
            "      \"growth_bytes\": ,\n".len() + u64_dec_len(sh.growth_bytes),
        )?;
        add(
            &mut bytes,
            "      \"shrink_bytes\": ,\n".len() + u64_dec_len(sh.shrink_bytes),
        )?;
        add(
            &mut bytes,
            "      \"old_tensor_count\": ,\n".len() + u64_dec_len(sh.old_tensor_count),
        )?;
        add(
            &mut bytes,
            "      \"new_tensor_count\": \n".len() + u64_dec_len(sh.new_tensor_count),
        )?;
        if si + 1 < diff.shards.len() {
            add(&mut bytes, "    },\n".len())?;
        } else {
            add(&mut bytes, "    }\n".len())?;
        }
    }
    add(&mut bytes, "  ],\n".len())?;

    add(&mut bytes, "  \"tensors\": [\n".len())?;
    for (ti, t) in diff.tensors.iter().enumerate() {
        add(&mut bytes, "    {\n".len())?;
        add(
            &mut bytes,
            "      \"name\": ,\n".len() + escaped_json_str_len(&t.name)?,
        )?;
        add(
            &mut bytes,
            "      \"kind\": ,\n".len() + escaped_json_str_len(t.kind.as_str())?,
        )?;
        add(
            &mut bytes,
            "      \"old_shard\": ,\n".len() + opt_str_json_len(t.old_shard.as_deref())?,
        )?;
        add(
            &mut bytes,
            "      \"new_shard\": ,\n".len() + opt_str_json_len(t.new_shard.as_deref())?,
        )?;
        add(
            &mut bytes,
            "      \"old_dtype\": ,\n".len() + opt_str_json_len(t.old_dtype.map(|d| d.as_str()))?,
        )?;
        add(
            &mut bytes,
            "      \"new_dtype\": ,\n".len() + opt_str_json_len(t.new_dtype.map(|d| d.as_str()))?,
        )?;
        add(
            &mut bytes,
            "      \"old_dst_bytes\": ,\n".len() + u64_dec_len(t.old_dst_bytes),
        )?;
        add(
            &mut bytes,
            "      \"new_dst_bytes\": ,\n".len() + u64_dec_len(t.new_dst_bytes),
        )?;
        add(
            &mut bytes,
            "      \"aligned_read_bytes\": ,\n".len() + u64_dec_len(t.aligned_read_bytes),
        )?;
        add(
            &mut bytes,
            "      \"aligned_write_bytes\": ,\n".len() + u64_dec_len(t.aligned_write_bytes),
        )?;
        add(
            &mut bytes,
            "      \"read_blocks\": ,\n".len() + u64_dec_len(t.read_blocks),
        )?;
        add(
            &mut bytes,
            "      \"write_blocks\": ,\n".len() + u64_dec_len(t.write_blocks),
        )?;
        add(
            &mut bytes,
            "      \"cast_in_bytes\": ,\n".len() + u64_dec_len(t.cast_in_bytes),
        )?;
        add(
            &mut bytes,
            "      \"cast_out_bytes\": ,\n".len() + u64_dec_len(t.cast_out_bytes),
        )?;
        add(
            &mut bytes,
            "      \"cross_shard_bytes\": ,\n".len() + u64_dec_len(t.cross_shard_bytes),
        )?;
        add(
            &mut bytes,
            "      \"reclaimed_bytes\": ,\n".len() + u64_dec_len(t.reclaimed_bytes),
        )?;
        add(
            &mut bytes,
            "      \"shard_rewritten\": ,\n".len() + bool_json_len(t.shard_rewritten),
        )?;
        add(
            &mut bytes,
            "      \"estimated_cost_units\": \n".len() + u64_dec_len(t.estimated_cost_units),
        )?;
        if ti + 1 < diff.tensors.len() {
            add(&mut bytes, "    },\n".len())?;
        } else {
            add(&mut bytes, "    }\n".len())?;
        }
    }
    add(&mut bytes, "  ]\n}\n".len())?;

    Some(bytes)
}

fn render_plan_diff_json_with_cap(diff: &PlanDiff, capacity: usize) -> String {
    let mut out = String::with_capacity(capacity);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", diff.schema_version);
    out.push_str("  \"cost_params\": {\n");
    let _ = writeln!(out, "    \"block_size\": {},", diff.cost_params.block_size);
    let _ = writeln!(
        out,
        "    \"read_cost_per_kib\": {},",
        diff.cost_params.read_cost_per_kib
    );
    let _ = writeln!(
        out,
        "    \"write_cost_per_kib\": {},",
        diff.cost_params.write_cost_per_kib
    );
    let _ = writeln!(
        out,
        "    \"cast_cost_per_kib\": {},",
        diff.cost_params.cast_cost_per_kib
    );
    let _ = writeln!(
        out,
        "    \"cross_shard_cost_per_kib\": {}",
        diff.cost_params.cross_shard_cost_per_kib
    );
    out.push_str("  },\n");

    let s = &diff.summary;
    out.push_str("  \"summary\": {\n");
    let _ = writeln!(out, "    \"old_shard_count\": {},", s.old_shard_count);
    let _ = writeln!(out, "    \"new_shard_count\": {},", s.new_shard_count);
    let _ = writeln!(out, "    \"reusable_shards\": {},", s.reusable_shards);
    let _ = writeln!(out, "    \"rewritten_shards\": {},", s.rewritten_shards);
    let _ = writeln!(out, "    \"removed_shards\": {},", s.removed_shards);
    let _ = writeln!(out, "    \"old_tensor_count\": {},", s.old_tensor_count);
    let _ = writeln!(out, "    \"new_tensor_count\": {},", s.new_tensor_count);
    let _ = writeln!(out, "    \"identical_tensors\": {},", s.identical_tensors);
    let _ = writeln!(
        out,
        "    \"offset_shifted_tensors\": {},",
        s.offset_shifted_tensors
    );
    let _ = writeln!(
        out,
        "    \"moved_shard_tensors\": {},",
        s.moved_shard_tensors
    );
    let _ = writeln!(
        out,
        "    \"recasted_in_shard_tensors\": {},",
        s.recasted_in_shard_tensors
    );
    let _ = writeln!(
        out,
        "    \"moved_and_recasted_tensors\": {},",
        s.moved_and_recasted_tensors
    );
    let _ = writeln!(out, "    \"reshaped_tensors\": {},", s.reshaped_tensors);
    let _ = writeln!(out, "    \"added_tensors\": {},", s.added_tensors);
    let _ = writeln!(out, "    \"removed_tensors\": {},", s.removed_tensors);
    let _ = writeln!(
        out,
        "    \"old_total_plan_bytes\": {},",
        s.old_total_plan_bytes
    );
    let _ = writeln!(
        out,
        "    \"new_total_plan_bytes\": {},",
        s.new_total_plan_bytes
    );
    let _ = writeln!(out, "    \"total_growth_bytes\": {},", s.total_growth_bytes);
    let _ = writeln!(out, "    \"total_shrink_bytes\": {},", s.total_shrink_bytes);
    let _ = writeln!(
        out,
        "    \"total_aligned_read_bytes\": {},",
        s.total_aligned_read_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_aligned_write_bytes\": {},",
        s.total_aligned_write_bytes
    );
    let _ = writeln!(out, "    \"total_read_blocks\": {},", s.total_read_blocks);
    let _ = writeln!(out, "    \"total_write_blocks\": {},", s.total_write_blocks);
    let _ = writeln!(
        out,
        "    \"total_cast_in_bytes\": {},",
        s.total_cast_in_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_cast_out_bytes\": {},",
        s.total_cast_out_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_cross_shard_bytes\": {},",
        s.total_cross_shard_bytes
    );
    let _ = writeln!(
        out,
        "    \"total_reclaimed_bytes\": {},",
        s.total_reclaimed_bytes
    );
    let _ = writeln!(
        out,
        "    \"estimated_cost_units\": {}",
        s.estimated_cost_units
    );
    out.push_str("  },\n");

    out.push_str("  \"shards\": [\n");
    for (si, sh) in diff.shards.iter().enumerate() {
        out.push_str("    {\n");
        out.push_str("      \"shard_id\": ");
        push_escaped_str(&mut out, &sh.shard_id);
        out.push_str(",\n");
        out.push_str("      \"status\": ");
        push_escaped_str(&mut out, sh.status.as_str());
        out.push_str(",\n");
        let _ = writeln!(
            out,
            "      \"reusable\": {},",
            if sh.reusable { "true" } else { "false" }
        );
        let _ = writeln!(out, "      \"old_total_bytes\": {},", sh.old_total_bytes);
        let _ = writeln!(out, "      \"new_total_bytes\": {},", sh.new_total_bytes);
        let _ = writeln!(out, "      \"growth_bytes\": {},", sh.growth_bytes);
        let _ = writeln!(out, "      \"shrink_bytes\": {},", sh.shrink_bytes);
        let _ = writeln!(out, "      \"old_tensor_count\": {},", sh.old_tensor_count);
        let _ = writeln!(out, "      \"new_tensor_count\": {}", sh.new_tensor_count);
        if si + 1 < diff.shards.len() {
            out.push_str("    },\n");
        } else {
            out.push_str("    }\n");
        }
    }
    out.push_str("  ],\n");

    out.push_str("  \"tensors\": [\n");
    for (ti, t) in diff.tensors.iter().enumerate() {
        out.push_str("    {\n");
        out.push_str("      \"name\": ");
        push_escaped_str(&mut out, &t.name);
        out.push_str(",\n");
        out.push_str("      \"kind\": ");
        push_escaped_str(&mut out, t.kind.as_str());
        out.push_str(",\n");
        out.push_str("      \"old_shard\": ");
        push_opt_str(&mut out, t.old_shard.as_deref());
        out.push_str(",\n");
        out.push_str("      \"new_shard\": ");
        push_opt_str(&mut out, t.new_shard.as_deref());
        out.push_str(",\n");
        out.push_str("      \"old_dtype\": ");
        push_opt_str(&mut out, t.old_dtype.map(|d| d.as_str()));
        out.push_str(",\n");
        out.push_str("      \"new_dtype\": ");
        push_opt_str(&mut out, t.new_dtype.map(|d| d.as_str()));
        out.push_str(",\n");
        let _ = writeln!(out, "      \"old_dst_bytes\": {},", t.old_dst_bytes);
        let _ = writeln!(out, "      \"new_dst_bytes\": {},", t.new_dst_bytes);
        let _ = writeln!(
            out,
            "      \"aligned_read_bytes\": {},",
            t.aligned_read_bytes
        );
        let _ = writeln!(
            out,
            "      \"aligned_write_bytes\": {},",
            t.aligned_write_bytes
        );
        let _ = writeln!(out, "      \"read_blocks\": {},", t.read_blocks);
        let _ = writeln!(out, "      \"write_blocks\": {},", t.write_blocks);
        let _ = writeln!(out, "      \"cast_in_bytes\": {},", t.cast_in_bytes);
        let _ = writeln!(out, "      \"cast_out_bytes\": {},", t.cast_out_bytes);
        let _ = writeln!(out, "      \"cross_shard_bytes\": {},", t.cross_shard_bytes);
        let _ = writeln!(out, "      \"reclaimed_bytes\": {},", t.reclaimed_bytes);
        let _ = writeln!(
            out,
            "      \"shard_rewritten\": {},",
            if t.shard_rewritten { "true" } else { "false" }
        );
        let _ = writeln!(
            out,
            "      \"estimated_cost_units\": {}",
            t.estimated_cost_units
        );
        if ti + 1 < diff.tensors.len() {
            out.push_str("    },\n");
        } else {
            out.push_str("    }\n");
        }
    }
    out.push_str("  ]\n");
    out.push_str("}\n");
    out
}

/// Renders a `PlanDiff` after enforcing the pre-allocation `MAX_COMPILED_BYTES` output cap.
pub fn render_plan_diff_json_checked(diff: &PlanDiff) -> Result<String, CompileError> {
    let cap = check_json_bytes_cap(plan_diff_json_bytes(diff))?;
    Ok(render_plan_diff_json_with_cap(diff, cap))
}

/// Renders a `PlanDiff` in byte-canonical, 2-space-indented JSON with fixed key order and trailing LF.
pub fn render_plan_diff_json(diff: &PlanDiff) -> String {
    let cap = plan_diff_json_bytes(diff).unwrap_or(512);
    render_plan_diff_json_with_cap(diff, cap)
}

/// Renders a canonical artifact inspection report JSON (`inspect` exit `0`).
pub fn render_inspect_report_json(report: &ArtifactInspectReport) -> String {
    let mut out = String::with_capacity(512);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", report.schema_version);
    out.push_str("  \"format\": ");
    push_escaped_str(&mut out, report.format.as_str());
    out.push_str(",\n");
    let _ = writeln!(out, "  \"byte_length\": {},", report.byte_length);
    out.push_str("  \"sha256\": ");
    push_escaped_str(&mut out, &report.sha256);
    out.push_str(",\n");
    out.push_str("  \"body_sha256\": ");
    push_opt_str(&mut out, report.body_sha256.as_deref());
    out.push_str(",\n");
    let _ = writeln!(
        out,
        "  \"plan_schema_version\": {},",
        report.plan_schema_version
    );
    let _ = writeln!(out, "  \"shard_count\": {},", report.shard_count);
    let _ = writeln!(out, "  \"tensor_count\": {},", report.tensor_count);
    let _ = writeln!(out, "  \"total_src_bytes\": {},", report.total_src_bytes);
    let _ = writeln!(out, "  \"total_dst_bytes\": {},", report.total_dst_bytes);
    let _ = writeln!(
        out,
        "  \"total_header_bytes\": {},",
        report.total_header_bytes
    );
    let _ = writeln!(out, "  \"total_pad_bytes\": {},", report.total_pad_bytes);
    let _ = writeln!(out, "  \"total_plan_bytes\": {}", report.total_plan_bytes);
    out.push_str("}\n");
    out
}

/// Renders a canonical standalone audit receipt JSON (`audit` exit `0`).
pub fn render_audit_receipt_json(receipt: &AuditReceipt) -> String {
    let mut out = String::with_capacity(320);
    out.push_str("{\n");
    let _ = writeln!(out, "  \"schema_version\": {},", receipt.schema_version);
    out.push_str("  \"status\": ");
    push_escaped_str(&mut out, &receipt.status);
    out.push_str(",\n");
    out.push_str("  \"format\": ");
    push_escaped_str(&mut out, receipt.format.as_str());
    out.push_str(",\n");
    out.push_str("  \"sha256\": ");
    push_escaped_str(&mut out, &receipt.sha256);
    out.push_str(",\n");
    let _ = writeln!(out, "  \"audited_shards\": {},", receipt.audited_shards);
    let _ = writeln!(out, "  \"audited_tensors\": {},", receipt.audited_tensors);
    let _ = writeln!(out, "  \"total_plan_bytes\": {}", receipt.total_plan_bytes);
    out.push_str("}\n");
    out
}

/// Renders a canonical error JSON document (`schema_version = 1`, closed `code`/`stage`/`context` schema).
pub fn render_error_json(err: &CompileError) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\n");
    out.push_str("  \"schema_version\": 1,\n");
    out.push_str("  \"error\": {\n");
    out.push_str("    \"code\": ");
    push_escaped_str(&mut out, err.code.as_str());
    out.push_str(",\n");
    out.push_str("    \"stage\": ");
    push_escaped_str(&mut out, err.stage.as_str());
    out.push_str(",\n");
    out.push_str("    \"message\": ");
    push_escaped_str(&mut out, &err.message);
    out.push_str(",\n");
    if err.context.is_empty() {
        out.push_str("    \"context\": {}\n");
    } else {
        out.push_str("    \"context\": {\n");
        for (i, (k, v)) in err.context.iter().enumerate() {
            out.push_str("      ");
            push_escaped_str(&mut out, k);
            out.push_str(": ");
            match v {
                ContextValue::Str(s) => push_escaped_str(&mut out, s),
                ContextValue::U64(n) => {
                    let _ = write!(out, "{n}");
                }
                ContextValue::U64List(list) => push_u64_array_compact(&mut out, list),
            }
            if i + 1 < err.context.len() {
                out.push_str(",\n");
            } else {
                out.push('\n');
            }
        }
        out.push_str("    }\n");
    }
    out.push_str("  }\n");
    out.push_str("}\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{ErrorCode, ErrorStage, InventoryFormat};
    use crate::{compile_plan, verify_compiled_plan_json};

    #[test]
    fn truncate_error_echo_exact_and_utf8_boundaries() {
        assert!(matches!(truncate_error_echo(""), Cow::Borrowed("")));
        assert!(matches!(truncate_error_echo("k01"), Cow::Borrowed("k01")));

        // Exact 256-byte ASCII string is preserved unchanged
        let exact_ascii = "a".repeat(MAX_ERROR_ECHO_BYTES);
        let res_exact = truncate_error_echo(&exact_ascii);
        assert!(matches!(res_exact, Cow::Borrowed(_)));
        assert_eq!(res_exact.as_ref(), exact_ascii.as_str());

        // Exact 256-byte string ending in a 4-byte UTF-8 char is preserved unchanged
        let mut exact_utf8 = "a".repeat(252);
        exact_utf8.push('🦀');
        assert_eq!(exact_utf8.len(), MAX_ERROR_ECHO_BYTES);
        let res_exact_utf8 = truncate_error_echo(&exact_utf8);
        assert!(matches!(res_exact_utf8, Cow::Borrowed(_)));
        assert_eq!(res_exact_utf8.as_ref(), exact_utf8.as_str());

        // 257-byte ASCII string truncates to 253 'a' + "..." = 256 bytes
        let over_ascii = "a".repeat(257);
        let res_over = truncate_error_echo(&over_ascii);
        assert_eq!(res_over.len(), MAX_ERROR_ECHO_BYTES);
        assert!(res_over.ends_with("..."));
        assert_eq!(res_over.as_ref(), format!("{}...", "a".repeat(253)));

        // 2-byte UTF-8 ('é', 0xC3 0xA9) straddling byte 253 (occupies bytes 252..254)
        let s2 = format!("{}éxxx", "a".repeat(252));
        assert!(s2.len() > MAX_ERROR_ECHO_BYTES);
        let r2 = truncate_error_echo(&s2);
        assert!(r2.len() <= MAX_ERROR_ECHO_BYTES);
        assert_eq!(r2.as_ref(), format!("{}...", "a".repeat(252)));

        // 3-byte UTF-8 ('€', 3 bytes) straddling byte 253 (occupies bytes 251..254)
        let s3 = format!("{}€xxx", "a".repeat(251));
        assert!(s3.len() > MAX_ERROR_ECHO_BYTES);
        let r3 = truncate_error_echo(&s3);
        assert!(r3.len() <= MAX_ERROR_ECHO_BYTES);
        assert_eq!(r3.as_ref(), format!("{}...", "a".repeat(251)));

        // 4-byte UTF-8 ('🦀', 4 bytes) straddling byte 253 (occupies bytes 250..254)
        let s4 = format!("{}🦀xxx", "a".repeat(250));
        assert!(s4.len() > MAX_ERROR_ECHO_BYTES);
        let r4 = truncate_error_echo(&s4);
        assert!(r4.len() <= MAX_ERROR_ECHO_BYTES);
        assert_eq!(r4.as_ref(), format!("{}...", "a".repeat(250)));

        // Pure 4-byte UTF-8 stream (100 * 4 = 400 bytes -> 63 * 4 + 3 = 255 bytes)
        let all_crab = "🦀".repeat(100);
        let r_crab = truncate_error_echo(&all_crab);
        assert_eq!(r_crab.len(), 255);
        assert_eq!(r_crab.as_ref(), format!("{}...", "🦀".repeat(63)));
    }

    #[test]
    fn long_unknown_json_key_and_invalid_name_are_truncated() {
        let plan = "version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n";
        let inv = "{\"schema_version\":1,\"tensors\":[{\"name\":\"a\",\"dtype\":\"u8\",\"shape\":[1]}]}\n";

        // 1. Long unknown root key in compiled JSON with multi-byte UTF-8 straddling byte 253
        let long_key = format!("{}🦀{}", "k".repeat(251), "z".repeat(4096));
        let compiled_unknown = format!("{{\"schema_version\":1,\"{long_key}\":0}}\n");
        let err = verify_compiled_plan_json(plan, inv, InventoryFormat::Json, &compiled_unknown)
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::CompiledJsonSyntax);
        assert_eq!(err.stage, ErrorStage::ParseCompiled);
        let expected_trunc = format!("{}...", "k".repeat(251));
        assert_eq!(
            err.context,
            vec![
                ("reason", ContextValue::Str("unknown_key".to_string())),
                ("key", ContextValue::Str(expected_trunc.clone())),
            ]
        );
        assert!(err.message.contains(&expected_trunc));
        let rendered = render_error_json(&err);
        assert!(rendered.len() < 1024);

        // 2. Long duplicate key in compiled JSON
        let compiled_dup = format!("{{\"{long_key}\":1,\"{long_key}\":2}}\n");
        let err_dup =
            verify_compiled_plan_json(plan, inv, InventoryFormat::Json, &compiled_dup).unwrap_err();
        assert_eq!(err_dup.code, ErrorCode::CompiledJsonSyntax);
        assert_eq!(err_dup.stage, ErrorStage::ParseCompiled);
        assert_eq!(
            err_dup.context,
            vec![
                ("reason", ContextValue::Str("duplicate_key".to_string())),
                ("key", ContextValue::Str(expected_trunc)),
            ]
        );
        assert!(render_error_json(&err_dup).len() < 1024);

        // 3. Long invalid tensor name in inventory JSON with multi-byte UTF-8 boundary
        let long_name = format!("{}€{}", "n".repeat(252), "m".repeat(4096));
        let inv_bad_name = format!(
            "{{\"schema_version\":1,\"tensors\":[{{\"name\":\"{long_name}\",\"dtype\":\"u8\",\"shape\":[1]}}]}}\n"
        );
        let err_name = compile_plan(plan, &inv_bad_name, InventoryFormat::Json).unwrap_err();
        assert_eq!(err_name.code, ErrorCode::InventorySyntax);
        assert_eq!(err_name.stage, ErrorStage::ParseInventory);
        assert!(err_name
            .message
            .contains(&format!("{}...", "n".repeat(252))));
        assert!(render_error_json(&err_name).len() < 1024);

        // 4. Long invalid integer literal in inventory JSON
        let long_digits = "9".repeat(4096);
        let inv_bad_int = format!(
            "{{\"schema_version\":1,\"tensors\":[{{\"name\":\"a\",\"dtype\":\"u8\",\"shape\":[{long_digits}]}}]}}\n"
        );
        let err_int = compile_plan(plan, &inv_bad_int, InventoryFormat::Json).unwrap_err();
        assert_eq!(err_int.code, ErrorCode::InventorySyntax);
        assert_eq!(err_int.stage, ErrorStage::ParseInventory);
        assert!(err_int.message.contains(&format!("{}...", "9".repeat(253))));
        assert!(render_error_json(&err_int).len() < 1024);

        // 5. Long invalid tensor name in TSV inventory
        let long_tsv_name = "x".repeat(4096);
        let tsv_bad = format!("name\tdtype\tshape\n{long_tsv_name}\tu8\t1\n");
        let err_tsv = compile_plan(plan, &tsv_bad, InventoryFormat::Tsv).unwrap_err();
        assert_eq!(err_tsv.code, ErrorCode::InventorySyntax);
        assert_eq!(err_tsv.stage, ErrorStage::ParseInventory);
        assert!(render_error_json(&err_tsv).len() < 1024);

        // 6. Long unknown key in .shardplan
        let long_plan_key = "p".repeat(4096);
        let bad_plan = format!(
            "version 1\nshard s0 budget=65536 {long_plan_key}=1\nassign exact:a shard=s0\n"
        );
        let err_plan = compile_plan(&bad_plan, inv, InventoryFormat::Json).unwrap_err();
        assert_eq!(err_plan.code, ErrorCode::PlanSyntax);
        assert_eq!(err_plan.stage, ErrorStage::ParsePlan);
        assert!(render_error_json(&err_plan).len() < 1024);
    }

    #[test]
    fn reshard_plan_size_predictor_matches_exact_bytes_and_pass1_nodes() {
        let spec = "\
version 1
topology pp=1 tp=2 ep=2
default align=4096 header=64 budget=1048576 order=name_asc
reshard exact:embed.w pp=0 strategy=replicate
reshard exact:attn.q pp=0 strategy=tp_split axis=0 div=balanced cast=bf16
reshard exact:moe.0.w pp=0 strategy=moe_split axis=1 experts=2 expert_segment=1
";
        let inv = "\
name\tdtype\tshape
embed.w\tf32\t4x4
attn.q\tf32\t5x4
moe.0.w\tf32\t2x4
";
        let plan = crate::compile_reshard(spec, inv, InventoryFormat::Tsv).unwrap();
        let (pred_bytes, pred_nodes) = reshard_plan_json_size(&plan).unwrap();
        let rendered = render_reshard_plan_json_checked(&plan).unwrap();
        assert_eq!(rendered.len(), pred_bytes);
        let actual_nodes =
            crate::parse_json::count_compiled_json_nodes(rendered.as_bytes()).unwrap();
        assert_eq!(actual_nodes, pred_nodes);
    }

    #[test]
    fn cast_graph_plan_size_predictor_matches_exact_bytes_and_pass1_nodes() {
        let graph = "\
version 1
default align=4096 header=64 budget=1048576 order=name_asc
node n_f32 repr=f32
node n_bf16 repr=bf16
node n_q4 repr=int4_sym block_size=128 scale_dtype=bf16
node n_q8a repr=int8_asym block_size=64 scale_dtype=f32 zp_dtype=u8
edge n_f32 -> n_bf16 kind=narrow
edge n_bf16 -> n_q4 kind=quantize
edge n_f32 -> n_q8a kind=quantize
shard s0
bind exact:w1 from=n_f32 to=n_q4 shard=s0
bind exact:w2 from=n_f32 to=n_q8a shard=s0
";
        let inv = "name\tdtype\tshape\nw1\tf32\t17x19\nw2\tf32\t100\n";
        let plan = crate::compile_cast_graph(graph, inv, InventoryFormat::Tsv).unwrap();
        let (pred_bytes, pred_nodes) = cast_graph_plan_json_size(&plan).unwrap();
        let rendered = render_cast_graph_plan_json_checked(&plan).unwrap();
        assert_eq!(rendered.len(), pred_bytes);
        let actual_nodes =
            crate::parse_json::count_compiled_json_nodes(rendered.as_bytes()).unwrap();
        assert_eq!(actual_nodes, pred_nodes);
    }

    #[test]
    fn plan_diff_size_predictor_matches_exact_bytes() {
        let p1 = "version 1\nshard s0 budget=65536\nassign exact:a shard=s0\n";
        let i1 = "name\tdtype\tshape\na\tf32\t4\n";
        let p2 = "version 1\nshard s0 budget=65536\nshard s1 budget=65536\nassign exact:a shard=s1 cast=bf16\nassign exact:b shard=s0\n";
        let i2 = "name\tdtype\tshape\na\tf32\t4\nb\tu8\t8\n";
        let c1 = compile_plan(p1, i1, InventoryFormat::Tsv).unwrap();
        let c2 = compile_plan(p2, i2, InventoryFormat::Tsv).unwrap();
        let diff = crate::diff_compiled_plans(
            &c1,
            &c2,
            &crate::model::MigrationCostParams::default(),
            false,
        )
        .unwrap();
        let pred = plan_diff_json_bytes(&diff).unwrap();
        let rendered = render_plan_diff_json_checked(&diff).unwrap();
        assert_eq!(rendered.len(), pred);
    }

    #[test]
    fn plan_json_size_predictor_matches_exact_bytes_and_pass1_nodes() {
        let p = "version 1\nshard s0 budget=65536\nassign exact:a shard=s0 cast=bf16\n";
        let i = "name\tdtype\tshape\na\tf32\t4x8\n";
        let plan = compile_plan(p, i, InventoryFormat::Tsv).unwrap();
        let (pred_bytes, pred_nodes) = plan_json_size(&plan).unwrap();
        let rendered = render_plan_json_checked(&plan).unwrap();
        assert_eq!(rendered.len(), pred_bytes);
        let actual_nodes =
            crate::parse_json::count_compiled_json_nodes(rendered.as_bytes()).unwrap();
        assert_eq!(actual_nodes, pred_nodes);
    }
}
