use std::borrow::Cow;
use std::fmt::Write as _;

use crate::model::{CompileError, CompiledPlan, ContextValue, VerifyReceipt};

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
}
