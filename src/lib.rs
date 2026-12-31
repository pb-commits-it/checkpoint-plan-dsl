#![forbid(unsafe_code)]

mod audit;
mod binary;
mod cast_graph;
mod compiler;
mod diff;
pub mod digest;
mod emit;
pub mod limits;
pub mod model;
mod parse_inventory;
mod parse_json;
mod parse_plan;
mod reshard;
mod verifier;

pub use audit::audit_compiled_plan;
pub use binary::{decode_plan_binary, detect_artifact_format, encode_plan_binary};
pub use compiler::align_up_checked;
pub use diff::{aligned_extent_bytes_checked, diff_compiled_plans};
pub use digest::{
    format_sha256_hex, parse_sha256_hex, sha256_bytes, sha256_hex, verify_expected_sha256,
};
pub use emit::{
    render_audit_receipt_json, render_cast_graph_plan_json, render_cast_graph_plan_json_checked,
    render_cast_graph_verify_receipt_json, render_error_json, render_inspect_report_json,
    render_plan_diff_json, render_plan_diff_json_checked, render_plan_json,
    render_plan_json_checked, render_reshard_plan_json, render_reshard_plan_json_checked,
    render_reshard_verify_receipt_json, render_verify_receipt_json, truncate_error_echo,
    MAX_ERROR_ECHO_BYTES,
};
pub use model::*;
pub use parse_plan::{glob_match, glob_match_counted};

use crate::limits::{MAX_BINARY_BYTES, MAX_COMPILED_BYTES, MAX_INVENTORY_BYTES, MAX_PLAN_BYTES};

fn check_byte_cap(bytes: &[u8], cap: usize, resource: LimitResource) -> Result<(), CompileError> {
    if bytes.len() > cap {
        return Err(CompileError::new(
            ErrorCode::LimitExceeded,
            ErrorStage::IoLimits,
            format!("input exceeded {} limit of {}", resource.as_str(), cap),
            vec![
                ("resource", ContextValue::Str(resource.as_str().to_string())),
                ("limit", ContextValue::U64(cap as u64)),
            ],
        ));
    }
    Ok(())
}

/// Compiles raw `.shardplan` and inventory bytes through byte-cap checks, plan/inventory parsing, definition validation, bijection, cast validation, and layout calculation.
pub fn compile_plan_bytes(
    plan_bytes: &[u8],
    inventory_bytes: &[u8],
    inventory_format: InventoryFormat,
) -> Result<CompiledPlan, CompileError> {
    check_byte_cap(plan_bytes, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
    check_byte_cap(
        inventory_bytes,
        MAX_INVENTORY_BYTES,
        LimitResource::InventoryBytes,
    )?;

    let parsed_plan = parse_plan::parse_plan_bytes(plan_bytes)?;
    let raw_tensors = parse_inventory::parse_inventory_bytes(inventory_bytes, inventory_format)?;
    let defs = compiler::validate_defs(&parsed_plan, &raw_tensors)?;
    compiler::compile_validated(&defs)
}

/// Compiles `.shardplan` and inventory `&str` inputs into a deterministic `CompiledPlan`.
pub fn compile_plan(
    plan_src: &str,
    inventory_src: &str,
    inventory_format: InventoryFormat,
) -> Result<CompiledPlan, CompileError> {
    compile_plan_bytes(
        plan_src.as_bytes(),
        inventory_src.as_bytes(),
        inventory_format,
    )
}

/// Independently verifies raw compiled JSON bytes against `.shardplan` and inventory bytes.
///
/// Executes byte-cap checks, plan/inventory/compiled-JSON parsing, definition validation, and independent `u128` verification.
/// Never invokes compiler bijection, cast, or layout calculation passes.
pub fn verify_compiled_plan_bytes(
    plan_bytes: &[u8],
    inventory_bytes: &[u8],
    inventory_format: InventoryFormat,
    compiled_bytes: &[u8],
) -> Result<VerifyReceipt, CompileError> {
    check_byte_cap(plan_bytes, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
    check_byte_cap(
        inventory_bytes,
        MAX_INVENTORY_BYTES,
        LimitResource::InventoryBytes,
    )?;
    check_byte_cap(
        compiled_bytes,
        MAX_COMPILED_BYTES,
        LimitResource::CompiledBytes,
    )?;

    let parsed_plan = parse_plan::parse_plan_bytes(plan_bytes)?;
    let raw_tensors = parse_inventory::parse_inventory_bytes(inventory_bytes, inventory_format)?;
    let compiled = parse_json::parse_compiled_json(compiled_bytes)?;
    let defs = compiler::validate_defs(&parsed_plan, &raw_tensors)?;
    verifier::verify_compiled_plan(&defs, &compiled)
}

/// Independently verifies a compiled plan JSON string against `.shardplan` and inventory `&str` inputs.
pub fn verify_compiled_plan_json(
    plan_src: &str,
    inventory_src: &str,
    inventory_format: InventoryFormat,
    compiled_json: &str,
) -> Result<VerifyReceipt, CompileError> {
    verify_compiled_plan_bytes(
        plan_src.as_bytes(),
        inventory_src.as_bytes(),
        inventory_format,
        compiled_json.as_bytes(),
    )
}

/// Compiles raw `.reshard` and inventory bytes into a deterministic TP/PP/MoE `CompiledReshardPlan`.
pub fn compile_reshard_bytes(
    spec_bytes: &[u8],
    inventory_bytes: &[u8],
    inventory_format: InventoryFormat,
) -> Result<CompiledReshardPlan, CompileError> {
    check_byte_cap(spec_bytes, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
    check_byte_cap(
        inventory_bytes,
        MAX_INVENTORY_BYTES,
        LimitResource::InventoryBytes,
    )?;

    let parsed = reshard::parse_reshard_bytes(spec_bytes)?;
    let raw_tensors = parse_inventory::parse_inventory_bytes(inventory_bytes, inventory_format)?;
    let defs = reshard::validate_reshard_defs(&parsed, &raw_tensors)?;
    reshard::compile_reshard_validated(&defs)
}

/// Compiles `.reshard` and inventory `&str` inputs into a deterministic `CompiledReshardPlan`.
pub fn compile_reshard(
    spec_src: &str,
    inventory_src: &str,
    inventory_format: InventoryFormat,
) -> Result<CompiledReshardPlan, CompileError> {
    compile_reshard_bytes(
        spec_src.as_bytes(),
        inventory_src.as_bytes(),
        inventory_format,
    )
}

/// Independently verifies raw compiled reshard JSON bytes against `.reshard` and inventory bytes.
pub fn verify_compiled_reshard_bytes(
    spec_bytes: &[u8],
    inventory_bytes: &[u8],
    inventory_format: InventoryFormat,
    compiled_bytes: &[u8],
) -> Result<ReshardVerifyReceipt, CompileError> {
    check_byte_cap(spec_bytes, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
    check_byte_cap(
        inventory_bytes,
        MAX_INVENTORY_BYTES,
        LimitResource::InventoryBytes,
    )?;
    check_byte_cap(
        compiled_bytes,
        MAX_COMPILED_BYTES,
        LimitResource::CompiledBytes,
    )?;

    let parsed = reshard::parse_reshard_bytes(spec_bytes)?;
    let raw_tensors = parse_inventory::parse_inventory_bytes(inventory_bytes, inventory_format)?;
    let compiled = parse_json::parse_compiled_reshard_json(compiled_bytes)?;
    let defs = reshard::validate_reshard_defs(&parsed, &raw_tensors)?;
    reshard::verify_compiled_reshard(&defs, &compiled)
}

/// Independently verifies a compiled reshard JSON string against `.reshard` and inventory `&str` inputs.
pub fn verify_compiled_reshard_json(
    spec_src: &str,
    inventory_src: &str,
    inventory_format: InventoryFormat,
    compiled_json: &str,
) -> Result<ReshardVerifyReceipt, CompileError> {
    verify_compiled_reshard_bytes(
        spec_src.as_bytes(),
        inventory_src.as_bytes(),
        inventory_format,
        compiled_json.as_bytes(),
    )
}

/// Compiles raw `.castgraph` and inventory bytes into a deterministic `CompiledCastGraphPlan`.
pub fn compile_cast_graph_bytes(
    graph_bytes: &[u8],
    inventory_bytes: &[u8],
    inventory_format: InventoryFormat,
) -> Result<CompiledCastGraphPlan, CompileError> {
    check_byte_cap(graph_bytes, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
    check_byte_cap(
        inventory_bytes,
        MAX_INVENTORY_BYTES,
        LimitResource::InventoryBytes,
    )?;

    let parsed = cast_graph::parse_cast_graph_bytes(graph_bytes)?;
    let raw_tensors = parse_inventory::parse_inventory_bytes(inventory_bytes, inventory_format)?;
    let defs = cast_graph::validate_cast_graph_defs(&parsed, &raw_tensors)?;
    cast_graph::compile_cast_graph_validated(&defs)
}

/// Compiles `.castgraph` and inventory `&str` inputs into a deterministic `CompiledCastGraphPlan`.
pub fn compile_cast_graph(
    graph_src: &str,
    inventory_src: &str,
    inventory_format: InventoryFormat,
) -> Result<CompiledCastGraphPlan, CompileError> {
    compile_cast_graph_bytes(
        graph_src.as_bytes(),
        inventory_src.as_bytes(),
        inventory_format,
    )
}

/// Independently verifies raw compiled cast-graph JSON bytes against `.castgraph` and inventory bytes.
pub fn verify_compiled_cast_graph_bytes(
    graph_bytes: &[u8],
    inventory_bytes: &[u8],
    inventory_format: InventoryFormat,
    compiled_bytes: &[u8],
) -> Result<CastGraphVerifyReceipt, CompileError> {
    check_byte_cap(graph_bytes, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
    check_byte_cap(
        inventory_bytes,
        MAX_INVENTORY_BYTES,
        LimitResource::InventoryBytes,
    )?;
    check_byte_cap(
        compiled_bytes,
        MAX_COMPILED_BYTES,
        LimitResource::CompiledBytes,
    )?;

    let parsed = cast_graph::parse_cast_graph_bytes(graph_bytes)?;
    let raw_tensors = parse_inventory::parse_inventory_bytes(inventory_bytes, inventory_format)?;
    let compiled = parse_json::parse_compiled_cast_graph_json(compiled_bytes)?;
    let defs = cast_graph::validate_cast_graph_defs(&parsed, &raw_tensors)?;
    cast_graph::verify_compiled_cast_graph(&defs, &compiled)
}

/// Independently verifies a compiled cast-graph JSON string against `.castgraph` and inventory `&str` inputs.
pub fn verify_compiled_cast_graph_json(
    graph_src: &str,
    inventory_src: &str,
    inventory_format: InventoryFormat,
    compiled_json: &str,
) -> Result<CastGraphVerifyReceipt, CompileError> {
    verify_compiled_cast_graph_bytes(
        graph_src.as_bytes(),
        inventory_src.as_bytes(),
        inventory_format,
        compiled_json.as_bytes(),
    )
}

/// Parses and sanity-checks a compiled plan JSON buffer for incremental diffing.
pub fn parse_compiled_plan_for_diff(bytes: &[u8]) -> Result<CompiledPlan, CompileError> {
    check_byte_cap(bytes, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
    let plan = parse_json::parse_compiled_json(bytes)?;
    diff::sanity_check_plan_for_diff(&plan)?;
    Ok(plan)
}

/// Parses two compiled JSON plans and computes a deterministic incremental migration diff.
pub fn diff_compiled_plan_bytes(
    old_bytes: &[u8],
    new_bytes: &[u8],
    params: &MigrationCostParams,
    require_same_tensors: bool,
) -> Result<PlanDiff, CompileError> {
    let old_plan = parse_compiled_plan_for_diff(old_bytes)?;
    let new_plan = parse_compiled_plan_for_diff(new_bytes)?;
    diff::diff_compiled_plans(&old_plan, &new_plan, params, require_same_tensors)
}

/// Decodes a compiled plan from either JSON or `.cpd` binary bytes (with optional out-of-band SHA-256 check).
pub fn decode_compiled_plan_artifact(
    bytes: &[u8],
    format: ArtifactFormat,
    expected_sha256: Option<&[u8; 32]>,
) -> Result<CompiledPlan, CompileError> {
    match format {
        ArtifactFormat::Json => {
            check_byte_cap(bytes, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
        }
        ArtifactFormat::Binary => {
            check_byte_cap(bytes, MAX_BINARY_BYTES, LimitResource::BinaryBytes)?;
        }
    }
    if let Some(exp) = expected_sha256 {
        verify_expected_sha256(bytes, exp)?;
    }
    match format {
        ArtifactFormat::Json => parse_json::parse_compiled_json(bytes),
        ArtifactFormat::Binary => binary::decode_plan_binary(bytes),
    }
}

/// Decodes and sanity-checks a JSON or `.cpd` compiled plan for incremental diffing.
pub fn parse_compiled_plan_artifact_for_diff(
    bytes: &[u8],
    format: Option<ArtifactFormat>,
) -> Result<CompiledPlan, CompileError> {
    let fmt = format.unwrap_or_else(|| binary::detect_artifact_format(bytes));
    let plan = decode_compiled_plan_artifact(bytes, fmt, None)?;
    diff::sanity_check_plan_for_diff(&plan)?;
    Ok(plan)
}

/// Independently verifies raw compiled JSON or `.cpd` bytes against `.shardplan` and inventory bytes,
/// optionally checking an out-of-band SHA-256 pin over the raw `--compiled` bytes before parsing.
pub fn verify_compiled_plan_artifact_bytes(
    plan_bytes: &[u8],
    inventory_bytes: &[u8],
    inventory_format: InventoryFormat,
    compiled_bytes: &[u8],
    compiled_format: ArtifactFormat,
    expected_sha256: Option<&[u8; 32]>,
) -> Result<VerifyReceipt, CompileError> {
    check_byte_cap(plan_bytes, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
    check_byte_cap(
        inventory_bytes,
        MAX_INVENTORY_BYTES,
        LimitResource::InventoryBytes,
    )?;
    match compiled_format {
        ArtifactFormat::Json => {
            check_byte_cap(
                compiled_bytes,
                MAX_COMPILED_BYTES,
                LimitResource::CompiledBytes,
            )?;
        }
        ArtifactFormat::Binary => {
            check_byte_cap(compiled_bytes, MAX_BINARY_BYTES, LimitResource::BinaryBytes)?;
        }
    }
    if let Some(exp) = expected_sha256 {
        verify_expected_sha256(compiled_bytes, exp)?;
    }

    let parsed_plan = parse_plan::parse_plan_bytes(plan_bytes)?;
    let raw_tensors = parse_inventory::parse_inventory_bytes(inventory_bytes, inventory_format)?;
    let compiled = match compiled_format {
        ArtifactFormat::Json => parse_json::parse_compiled_json(compiled_bytes)?,
        ArtifactFormat::Binary => binary::decode_plan_binary(compiled_bytes)?,
    };
    let defs = compiler::validate_defs(&parsed_plan, &raw_tensors)?;
    verifier::verify_compiled_plan(&defs, &compiled)
}

/// Inspects a JSON or `.cpd` compiled plan artifact and reports its format, byte length, digests, and summary.
pub fn inspect_artifact_bytes(
    bytes: &[u8],
    format: Option<ArtifactFormat>,
    expected_sha256: Option<&[u8; 32]>,
) -> Result<ArtifactInspectReport, CompileError> {
    let fmt = format.unwrap_or_else(|| binary::detect_artifact_format(bytes));
    match fmt {
        ArtifactFormat::Json => {
            check_byte_cap(bytes, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
        }
        ArtifactFormat::Binary => {
            check_byte_cap(bytes, MAX_BINARY_BYTES, LimitResource::BinaryBytes)?;
        }
    }
    if let Some(exp) = expected_sha256 {
        verify_expected_sha256(bytes, exp)?;
    }
    let overall_sha = sha256_hex(bytes);
    let (plan, body_sha256) = match fmt {
        ArtifactFormat::Json => (parse_json::parse_compiled_json(bytes)?, None),
        ArtifactFormat::Binary => {
            let (p, body_digest) = binary::decode_plan_binary_with_body_digest(bytes)?;
            (p, Some(format_sha256_hex(&body_digest)))
        }
    };
    Ok(ArtifactInspectReport {
        schema_version: 1,
        format: fmt,
        byte_length: bytes.len() as u64,
        sha256: overall_sha,
        body_sha256,
        plan_schema_version: plan.schema_version,
        shard_count: plan.summary.shard_count,
        tensor_count: plan.summary.tensor_count,
        total_src_bytes: plan.summary.total_src_bytes,
        total_dst_bytes: plan.summary.total_dst_bytes,
        total_header_bytes: plan.summary.total_header_bytes,
        total_pad_bytes: plan.summary.total_pad_bytes,
        total_plan_bytes: plan.summary.total_plan_bytes,
    })
}

/// Converts a compiled plan artifact between JSON and `.cpd` binary formats with pre-allocation closure checks.
pub fn convert_artifact_bytes(
    bytes: &[u8],
    from: Option<ArtifactFormat>,
    to: ArtifactFormat,
    expected_sha256: Option<&[u8; 32]>,
) -> Result<Vec<u8>, CompileError> {
    let from_fmt = from.unwrap_or_else(|| binary::detect_artifact_format(bytes));
    let plan = decode_compiled_plan_artifact(bytes, from_fmt, expected_sha256)?;
    match to {
        ArtifactFormat::Json => render_plan_json_checked(&plan).map(String::into_bytes),
        ArtifactFormat::Binary => binary::encode_plan_binary(&plan),
    }
}

/// Decodes and runs standalone intrinsic structural self-audit (`A1..A8`) on JSON or `.cpd` bytes.
pub fn audit_compiled_plan_bytes(
    bytes: &[u8],
    format: Option<ArtifactFormat>,
    expected_sha256: Option<&[u8; 32]>,
) -> Result<AuditReceipt, CompileError> {
    let fmt = format.unwrap_or_else(|| binary::detect_artifact_format(bytes));
    let plan = decode_compiled_plan_artifact(bytes, fmt, expected_sha256)?;
    let digest = sha256_hex(bytes);
    audit::audit_compiled_plan(&plan, fmt, digest)
}
