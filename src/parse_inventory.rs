use crate::emit::truncate_error_echo;
use crate::limits::{MAX_RETAINED_SHAPE_DIMS, MAX_TENSORS};
use crate::model::{
    CompileError, ContextValue, ErrorCode, ErrorStage, InventoryFormat, InventorySyntaxReason,
    LimitResource, RawTensorInput,
};
use crate::parse_json::parse_inventory_json;
use crate::parse_plan::{is_valid_ident, is_valid_tensor_name, parse_strict_u64};

#[cfg(feature = "mutants")]
use crate::model::is_mutant;

fn tsv_err(reason: InventorySyntaxReason, line: u64, msg: impl Into<String>) -> CompileError {
    CompileError::new(
        ErrorCode::InventorySyntax,
        ErrorStage::ParseInventory,
        msg,
        vec![
            ("reason", ContextValue::Str(reason.as_str().to_string())),
            ("line", ContextValue::U64(line)),
        ],
    )
}

pub(crate) fn parse_inventory_tsv(bytes: &[u8]) -> Result<Vec<RawTensorInput>, CompileError> {
    #[cfg(feature = "mutants")]
    let forbid_crlf = is_mutant("D15_NO_CRLF");
    #[cfg(not(feature = "mutants"))]
    let forbid_crlf = false;

    // Strict ASCII & CRLF/LF scan
    let mut line: u64 = 1;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            0x20..=0x7E | b'\t' => i += 1,
            b'\n' => {
                line += 1;
                i += 1;
            }
            b'\r' => {
                if !forbid_crlf && i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                    line += 1;
                    i += 2;
                } else {
                    return Err(tsv_err(
                        InventorySyntaxReason::InvalidByte,
                        line,
                        format!("bare CR byte in TSV at line {line}"),
                    ));
                }
            }
            _ => {
                return Err(tsv_err(
                    InventorySyntaxReason::InvalidByte,
                    line,
                    format!("disallowed byte 0x{b:02x} in TSV at line {line}"),
                ));
            }
        }
    }

    if bytes.is_empty() {
        return Err(tsv_err(
            InventorySyntaxReason::InvalidHeader,
            1,
            "empty TSV inventory; missing header 'name\\tdtype\\tshape'",
        ));
    }

    let src = std::str::from_utf8(bytes).map_err(|_| {
        tsv_err(
            InventorySyntaxReason::InvalidByte,
            1,
            "invalid ASCII in TSV inventory",
        )
    })?;

    // Optional single trailing LF (or CRLF) at EOF
    let trimmed = if let Some(s) = src.strip_suffix("\r\n") {
        s
    } else if let Some(s) = src.strip_suffix('\n') {
        s
    } else {
        src
    };

    let mut lines = trimmed.split('\n');
    let first_line = lines.next().unwrap_or("");
    let header = first_line.strip_suffix('\r').unwrap_or(first_line);
    if header != "name\tdtype\tshape" {
        let shown = truncate_error_echo(header);
        return Err(tsv_err(
            InventorySyntaxReason::InvalidHeader,
            1,
            format!("expected TSV header 'name\\tdtype\\tshape', got '{shown}'"),
        ));
    }

    let mut tensors = Vec::new();
    for (idx, raw_line) in lines.enumerate() {
        let line_num = (idx as u64) + 2;
        let row = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        let mut cols = row.split('\t');
        let c0 = cols.next();
        let c1 = cols.next();
        let c2 = cols.next();
        let extra = cols.next();
        let (Some(name), Some(dtype), Some(shape_str), None) = (c0, c1, c2, extra) else {
            return Err(tsv_err(
                InventorySyntaxReason::InvalidColumns,
                line_num,
                format!("TSV line {line_num} must have exactly 3 tab-separated columns"),
            ));
        };

        if !is_valid_tensor_name(name) {
            let shown = truncate_error_echo(name);
            return Err(tsv_err(
                InventorySyntaxReason::InvalidIdentifier,
                line_num,
                format!("invalid tensor name '{shown}' at TSV line {line_num}"),
            ));
        }
        if !is_valid_ident(dtype) {
            let shown = truncate_error_echo(dtype);
            return Err(tsv_err(
                InventorySyntaxReason::InvalidIdentifier,
                line_num,
                format!("invalid dtype identifier '{shown}' at TSV line {line_num}"),
            ));
        }

        let mut shape = Vec::new();
        if shape_str != "scalar" {
            for dim_tok in shape_str.split('x') {
                let d = parse_strict_u64(dim_tok).ok_or_else(|| {
                    let shown = truncate_error_echo(dim_tok);
                    tsv_err(
                        InventorySyntaxReason::InvalidInteger,
                        line_num,
                        format!("invalid shape integer '{shown}' at TSV line {line_num}"),
                    )
                })?;
                if shape.len() < MAX_RETAINED_SHAPE_DIMS {
                    shape.push(d);
                }
            }
        }

        if tensors.len() >= MAX_TENSORS {
            return Err(CompileError::new(
                ErrorCode::LimitExceeded,
                ErrorStage::ParseInventory,
                format!("inventory exceeded tensor limit of {MAX_TENSORS}"),
                vec![
                    (
                        "resource",
                        ContextValue::Str(LimitResource::Tensors.as_str().to_string()),
                    ),
                    ("limit", ContextValue::U64(MAX_TENSORS as u64)),
                ],
            ));
        }

        tensors.push(RawTensorInput {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape,
        });
    }

    Ok(tensors)
}

pub(crate) fn parse_inventory_bytes(
    bytes: &[u8],
    format: InventoryFormat,
) -> Result<Vec<RawTensorInput>, CompileError> {
    match format {
        InventoryFormat::Json => parse_inventory_json(bytes),
        InventoryFormat::Tsv => parse_inventory_tsv(bytes),
    }
}
