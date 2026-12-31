#![forbid(unsafe_code)]
#![deny(clippy::as_conversions)]
#![deny(clippy::cast_possible_truncation)]

use crate::digest::{ct_eq_digest, format_sha256_hex, sha256_bytes};
use crate::limits::{
    MAX_BINARY_BYTES, MAX_RETAINED_SHAPE_DIMS, MAX_SHARD_ID_LEN, MAX_TENSORS, MAX_TENSOR_NAME_LEN,
};
use crate::model::{
    ArtifactFormat, BinarySyntaxReason, CompileError, CompiledPlan, ContextValue, DType, ErrorCode,
    ErrorStage, LimitResource, OrderMode, PlanSummary, ShardLayout, TensorPlacement,
};
use crate::parse_plan::{is_valid_shard_id, is_valid_tensor_name};

pub const CPD_MAGIC: [u8; 4] = *b"CPD\x01";
pub const CPD_HEADER_LEN: usize = 44;
pub const CPD_FORMAT_VERSION: u16 = 1;

// Wire minimum sizes (assuming 1-byte minimum valid shard_id / tensor name):
// Shard: shard_index(8) + shard_id_len(2) + min_id(1) + order(1) + 11*u64(88) + tensors_len(4) = 104
const MIN_SHARD_WIRE_BYTES: usize = 104;
// Placement: name_len(2) + min_name(1) + rule_index(8) + src_dt(1) + dst_dt(1) + cast(1) + shape_len(1) + 7*u64(56) = 71
const MIN_PLACEMENT_WIRE_BYTES: usize = 71;

/// Sniffs artifact format from leading magic bytes (`CPD\x01` -> Binary, else Json).
pub fn detect_artifact_format(bytes: &[u8]) -> ArtifactFormat {
    if bytes.starts_with(&CPD_MAGIC) {
        ArtifactFormat::Binary
    } else {
        ArtifactFormat::Json
    }
}

fn bin_err(stage: ErrorStage, reason: BinarySyntaxReason, msg: impl Into<String>) -> CompileError {
    CompileError::new(
        ErrorCode::BinarySyntax,
        stage,
        msg,
        vec![("reason", ContextValue::Str(reason.as_str().to_string()))],
    )
}

fn limit_err(stage: ErrorStage, resource: LimitResource, limit: usize) -> CompileError {
    let limit_u64 = u64::try_from(limit).unwrap_or(u64::MAX);
    CompileError::new(
        ErrorCode::LimitExceeded,
        stage,
        format!(
            "binary artifact exceeded {} limit of {}",
            resource.as_str(),
            limit
        ),
        vec![
            ("resource", ContextValue::Str(resource.as_str().to_string())),
            ("limit", ContextValue::U64(limit_u64)),
        ],
    )
}

fn encode_order(order: OrderMode) -> u8 {
    match order {
        OrderMode::NameAsc => 0,
        OrderMode::SizeDescNameAsc => 1,
        OrderMode::RuleOrderNameAsc => 2,
    }
}

fn decode_order(code: u8) -> Result<OrderMode, CompileError> {
    match code {
        0 => Ok(OrderMode::NameAsc),
        1 => Ok(OrderMode::SizeDescNameAsc),
        2 => Ok(OrderMode::RuleOrderNameAsc),
        _ => Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::InvalidEnum,
            format!("invalid OrderMode discriminant {code}"),
        )),
    }
}

fn encode_dtype(dt: DType) -> u8 {
    match dt {
        DType::F64 => 0,
        DType::F32 => 1,
        DType::Bf16 => 2,
        DType::F16 => 3,
        DType::I32 => 4,
        DType::I16 => 5,
        DType::I8 => 6,
        DType::U8 => 7,
    }
}

fn decode_dtype(code: u8) -> Result<DType, CompileError> {
    match code {
        0 => Ok(DType::F64),
        1 => Ok(DType::F32),
        2 => Ok(DType::Bf16),
        3 => Ok(DType::F16),
        4 => Ok(DType::I32),
        5 => Ok(DType::I16),
        6 => Ok(DType::I8),
        7 => Ok(DType::U8),
        _ => Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::InvalidEnum,
            format!("invalid DType discriminant {code}"),
        )),
    }
}

/// Encodes a `CompiledPlan` into canonical big-endian `CPD1` binary format with exact 1:1 JSON domain parity.
///
/// Pre-validates schema version, identifiers, shape bounds, cumulative tensor cap, checked wire widths,
/// and exact output byte cap (`<= MAX_BINARY_BYTES`) before allocating the output buffer.
pub fn encode_plan_binary(plan: &CompiledPlan) -> Result<Vec<u8>, CompileError> {
    if plan.schema_version != 1 {
        return Err(CompileError::new(
            ErrorCode::UnsupportedVersion,
            ErrorStage::Emit,
            format!(
                "unsupported CompiledPlan schema_version {} for binary encoding",
                plan.schema_version
            ),
            vec![("version", ContextValue::U64(u64::from(plan.schema_version)))],
        ));
    }

    let shards_len_u32 = u32::try_from(plan.shards.len()).map_err(|_| {
        bin_err(
            ErrorStage::Emit,
            BinarySyntaxReason::InvalidInteger,
            "shards length exceeds u32 wire limit",
        )
    })?;

    // Exact pre-allocation wire-size computation:
    // body = schema_version(4) + summary(7*8 = 56) + shards_len(4) = 64 bytes base
    let mut body_len: usize = 64;
    let mut total_tensors: usize = 0;

    for shard in &plan.shards {
        let _ = u64::try_from(shard.shard_index).map_err(|_| {
            bin_err(
                ErrorStage::Emit,
                BinarySyntaxReason::InvalidInteger,
                "shard_index exceeds u64 wire limit",
            )
        })?;
        if !is_valid_shard_id(&shard.shard_id) {
            return Err(bin_err(
                ErrorStage::Emit,
                BinarySyntaxReason::InvalidIdentifier,
                "invalid shard_id in CompiledPlan",
            ));
        }
        let id_len = shard.shard_id.len();
        let _ = u16::try_from(id_len).map_err(|_| {
            bin_err(
                ErrorStage::Emit,
                BinarySyntaxReason::InvalidIdentifier,
                "shard_id length exceeds u16 wire limit",
            )
        })?;
        let _ = u32::try_from(shard.tensors.len()).map_err(|_| {
            bin_err(
                ErrorStage::Emit,
                BinarySyntaxReason::InvalidInteger,
                "shard tensors length exceeds u32 wire limit",
            )
        })?;

        // shard fixed bytes: shard_index(8) + id_len(2) + id + order(1) + 11*u64(88) + tensors_len(4) = 103 + id_len
        let shard_hdr = 103usize.checked_add(id_len).ok_or_else(|| {
            limit_err(
                ErrorStage::Emit,
                LimitResource::OutputBytes,
                MAX_BINARY_BYTES,
            )
        })?;
        body_len = body_len.checked_add(shard_hdr).ok_or_else(|| {
            limit_err(
                ErrorStage::Emit,
                LimitResource::OutputBytes,
                MAX_BINARY_BYTES,
            )
        })?;

        for t in &shard.tensors {
            total_tensors = total_tensors
                .checked_add(1)
                .ok_or_else(|| limit_err(ErrorStage::Emit, LimitResource::Tensors, MAX_TENSORS))?;
            if total_tensors > MAX_TENSORS {
                return Err(limit_err(
                    ErrorStage::Emit,
                    LimitResource::Tensors,
                    MAX_TENSORS,
                ));
            }
            if !is_valid_tensor_name(&t.name) {
                return Err(bin_err(
                    ErrorStage::Emit,
                    BinarySyntaxReason::InvalidIdentifier,
                    "invalid tensor name in CompiledPlan",
                ));
            }
            let name_len = t.name.len();
            let _ = u16::try_from(name_len).map_err(|_| {
                bin_err(
                    ErrorStage::Emit,
                    BinarySyntaxReason::InvalidIdentifier,
                    "tensor name length exceeds u16 wire limit",
                )
            })?;
            let _ = u64::try_from(t.rule_index).map_err(|_| {
                bin_err(
                    ErrorStage::Emit,
                    BinarySyntaxReason::InvalidInteger,
                    "rule_index exceeds u64 wire limit",
                )
            })?;
            if t.shape.len() > MAX_RETAINED_SHAPE_DIMS {
                return Err(bin_err(
                    ErrorStage::Emit,
                    BinarySyntaxReason::InvalidShapeLen,
                    format!(
                        "shape length {} exceeds retained limit {}",
                        t.shape.len(),
                        MAX_RETAINED_SHAPE_DIMS
                    ),
                ));
            }
            let _ = u8::try_from(t.shape.len()).map_err(|_| {
                bin_err(
                    ErrorStage::Emit,
                    BinarySyntaxReason::InvalidShapeLen,
                    "shape length exceeds u8 wire limit",
                )
            })?;
            let shape_bytes = t.shape.len().checked_mul(8).ok_or_else(|| {
                limit_err(
                    ErrorStage::Emit,
                    LimitResource::OutputBytes,
                    MAX_BINARY_BYTES,
                )
            })?;
            // placement bytes: name_len(2) + name + rule_index(8) + src_dt(1) + dst_dt(1) + cast(1) + shape_len(1) + shape_bytes + 7*u64(56) = 70 + name_len + shape_bytes
            let placement_len = 70usize
                .checked_add(name_len)
                .and_then(|x| x.checked_add(shape_bytes))
                .ok_or_else(|| {
                    limit_err(
                        ErrorStage::Emit,
                        LimitResource::OutputBytes,
                        MAX_BINARY_BYTES,
                    )
                })?;
            body_len = body_len.checked_add(placement_len).ok_or_else(|| {
                limit_err(
                    ErrorStage::Emit,
                    LimitResource::OutputBytes,
                    MAX_BINARY_BYTES,
                )
            })?;
        }
    }

    let total_len = CPD_HEADER_LEN.checked_add(body_len).ok_or_else(|| {
        limit_err(
            ErrorStage::Emit,
            LimitResource::OutputBytes,
            MAX_BINARY_BYTES,
        )
    })?;
    if total_len > MAX_BINARY_BYTES {
        return Err(limit_err(
            ErrorStage::Emit,
            LimitResource::OutputBytes,
            MAX_BINARY_BYTES,
        ));
    }
    let body_len_u32 = u32::try_from(body_len).map_err(|_| {
        limit_err(
            ErrorStage::Emit,
            LimitResource::OutputBytes,
            MAX_BINARY_BYTES,
        )
    })?;

    let mut out = Vec::with_capacity(total_len);
    // Reserve 44-byte header (filled after hashing body)
    out.extend_from_slice(&[0u8; CPD_HEADER_LEN]);

    // Write canonical body
    out.extend_from_slice(&plan.schema_version.to_be_bytes());
    out.extend_from_slice(&plan.summary.shard_count.to_be_bytes());
    out.extend_from_slice(&plan.summary.tensor_count.to_be_bytes());
    out.extend_from_slice(&plan.summary.total_src_bytes.to_be_bytes());
    out.extend_from_slice(&plan.summary.total_dst_bytes.to_be_bytes());
    out.extend_from_slice(&plan.summary.total_header_bytes.to_be_bytes());
    out.extend_from_slice(&plan.summary.total_pad_bytes.to_be_bytes());
    out.extend_from_slice(&plan.summary.total_plan_bytes.to_be_bytes());
    out.extend_from_slice(&shards_len_u32.to_be_bytes());

    for shard in &plan.shards {
        let shard_idx_u64 = u64::try_from(shard.shard_index).expect("pre-validated");
        let id_len_u16 = u16::try_from(shard.shard_id.len()).expect("pre-validated");
        let tensors_len_u32 = u32::try_from(shard.tensors.len()).expect("pre-validated");

        out.extend_from_slice(&shard_idx_u64.to_be_bytes());
        out.extend_from_slice(&id_len_u16.to_be_bytes());
        out.extend_from_slice(shard.shard_id.as_bytes());
        out.push(encode_order(shard.order));
        out.extend_from_slice(&shard.align_bytes.to_be_bytes());
        out.extend_from_slice(&shard.end_align_bytes.to_be_bytes());
        out.extend_from_slice(&shard.header_bytes.to_be_bytes());
        out.extend_from_slice(&shard.budget_bytes.to_be_bytes());
        out.extend_from_slice(&shard.tensor_count.to_be_bytes());
        out.extend_from_slice(&shard.src_bytes.to_be_bytes());
        out.extend_from_slice(&shard.payload_bytes.to_be_bytes());
        out.extend_from_slice(&shard.tail_pad_bytes.to_be_bytes());
        out.extend_from_slice(&shard.total_pad_bytes.to_be_bytes());
        out.extend_from_slice(&shard.total_bytes.to_be_bytes());
        out.extend_from_slice(&shard.budget_headroom_bytes.to_be_bytes());
        out.extend_from_slice(&tensors_len_u32.to_be_bytes());

        for t in &shard.tensors {
            let name_len_u16 = u16::try_from(t.name.len()).expect("pre-validated");
            let rule_idx_u64 = u64::try_from(t.rule_index).expect("pre-validated");
            let shape_len_u8 = u8::try_from(t.shape.len()).expect("pre-validated");

            out.extend_from_slice(&name_len_u16.to_be_bytes());
            out.extend_from_slice(t.name.as_bytes());
            out.extend_from_slice(&rule_idx_u64.to_be_bytes());
            out.push(encode_dtype(t.src_dtype));
            out.push(encode_dtype(t.dst_dtype));
            out.push(u8::from(t.cast_applied));
            out.push(shape_len_u8);
            for &dim in &t.shape {
                out.extend_from_slice(&dim.to_be_bytes());
            }
            out.extend_from_slice(&t.elem_count.to_be_bytes());
            out.extend_from_slice(&t.src_bytes.to_be_bytes());
            out.extend_from_slice(&t.dst_bytes.to_be_bytes());
            out.extend_from_slice(&t.align_bytes.to_be_bytes());
            out.extend_from_slice(&t.pad_before_bytes.to_be_bytes());
            out.extend_from_slice(&t.offset_bytes.to_be_bytes());
            out.extend_from_slice(&t.end_bytes.to_be_bytes());
        }
    }

    debug_assert_eq!(out.len(), total_len);
    let body_digest = sha256_bytes(&out[CPD_HEADER_LEN..]);
    out[0..4].copy_from_slice(&CPD_MAGIC);
    out[4..6].copy_from_slice(&CPD_FORMAT_VERSION.to_be_bytes());
    out[6..8].copy_from_slice(&0u16.to_be_bytes());
    out[8..12].copy_from_slice(&body_len_u32.to_be_bytes());
    out[12..44].copy_from_slice(&body_digest);
    Ok(out)
}

struct BinReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(bytes: &'a [u8], start: usize) -> Self {
        Self { bytes, pos: start }
    }

    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn read_exact(&mut self, n: usize) -> Result<&'a [u8], CompileError> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::TruncatedBody,
                "truncated binary body",
            )
        })?;
        if end > self.bytes.len() {
            return Err(bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::TruncatedBody,
                "unexpected EOF inside binary body",
            ));
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, CompileError> {
        let b = self.read_exact(1)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, CompileError> {
        let b = self.read_exact(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, CompileError> {
        let b = self.read_exact(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, CompileError> {
        let b = self.read_exact(8)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_usize_from_u64(&mut self) -> Result<usize, CompileError> {
        let v = self.read_u64()?;
        usize::try_from(v).map_err(|_| {
            bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::InvalidInteger,
                format!("wire index {v} exceeds platform usize"),
            )
        })
    }

    fn read_utf8_len_prefixed(&mut self, max_len: usize) -> Result<&'a str, CompileError> {
        let len = usize::from(self.read_u16()?);
        if len == 0 || len > max_len {
            return Err(bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::InvalidIdentifier,
                format!("binary identifier length {len} outside 1..={max_len}"),
            ));
        }
        let raw = self.read_exact(len)?;
        std::str::from_utf8(raw).map_err(|_| {
            bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::InvalidUtf8,
                "binary identifier is not valid UTF-8",
            )
        })
    }
}

pub(crate) fn decode_plan_binary_with_body_digest(
    bytes: &[u8],
) -> Result<(CompiledPlan, [u8; 32]), CompileError> {
    if bytes.len() > MAX_BINARY_BYTES {
        return Err(limit_err(
            ErrorStage::ParseBinary,
            LimitResource::BinaryBytes,
            MAX_BINARY_BYTES,
        ));
    }
    if bytes.len() < CPD_HEADER_LEN {
        return Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::TruncatedHeader,
            format!(
                "binary artifact shorter than {CPD_HEADER_LEN}-byte header ({} bytes)",
                bytes.len()
            ),
        ));
    }
    if bytes[0..4] != CPD_MAGIC {
        return Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::InvalidMagic,
            "binary artifact magic does not match CPD\\x01",
        ));
    }
    let fmt_ver = u16::from_be_bytes([bytes[4], bytes[5]]);
    if fmt_ver != CPD_FORMAT_VERSION {
        return Err(CompileError::new(
            ErrorCode::UnsupportedVersion,
            ErrorStage::ParseBinary,
            format!("unsupported .cpd format version {fmt_ver}"),
            vec![("version", ContextValue::U64(u64::from(fmt_ver)))],
        ));
    }
    let flags = u16::from_be_bytes([bytes[6], bytes[7]]);
    if flags != 0 {
        return Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::ReservedFlags,
            format!("non-zero reserved .cpd header flags 0x{flags:04x}"),
        ));
    }
    let declared_body_len = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    let declared_body_usize = usize::try_from(declared_body_len).map_err(|_| {
        bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::LengthMismatch,
            "declared body_len exceeds platform usize",
        )
    })?;
    let actual_body_len = bytes.len() - CPD_HEADER_LEN;
    let max_body_len = MAX_BINARY_BYTES - CPD_HEADER_LEN;
    if declared_body_usize != actual_body_len || declared_body_usize > max_body_len {
        return Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::LengthMismatch,
            format!(
                "declared body_len {declared_body_usize} != actual body length {actual_body_len}"
            ),
        ));
    }

    let mut expected_body_sha = [0u8; 32];
    expected_body_sha.copy_from_slice(&bytes[12..44]);
    let actual_body_sha = sha256_bytes(&bytes[CPD_HEADER_LEN..]);
    if !ct_eq_digest(&actual_body_sha, &expected_body_sha) {
        return Err(CompileError::new(
            ErrorCode::DigestMismatch,
            ErrorStage::Digest,
            "embedded .cpd body_sha256 mismatch (accidental corruption or unverified edit)",
            vec![
                (
                    "expected",
                    ContextValue::Str(format_sha256_hex(&expected_body_sha)),
                ),
                (
                    "actual",
                    ContextValue::Str(format_sha256_hex(&actual_body_sha)),
                ),
            ],
        ));
    }

    let mut reader = BinReader::new(bytes, CPD_HEADER_LEN);
    let schema_version = reader.read_u32()?;
    if schema_version != 1 {
        return Err(CompileError::new(
            ErrorCode::UnsupportedVersion,
            ErrorStage::ParseBinary,
            format!("unsupported compiled plan schema_version {schema_version} in .cpd"),
            vec![("version", ContextValue::U64(u64::from(schema_version)))],
        ));
    }

    let summary = PlanSummary {
        shard_count: reader.read_u64()?,
        tensor_count: reader.read_u64()?,
        total_src_bytes: reader.read_u64()?,
        total_dst_bytes: reader.read_u64()?,
        total_header_bytes: reader.read_u64()?,
        total_pad_bytes: reader.read_u64()?,
        total_plan_bytes: reader.read_u64()?,
    };

    let shards_len = usize::try_from(reader.read_u32()?).map_err(|_| {
        bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::TruncatedBody,
            "shards_len exceeds platform usize",
        )
    })?;
    let min_shards_bytes = shards_len
        .checked_mul(MIN_SHARD_WIRE_BYTES)
        .ok_or_else(|| {
            bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::TruncatedBody,
                "shards_len minimum byte bound overflow",
            )
        })?;
    if reader.remaining() < min_shards_bytes {
        return Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::TruncatedBody,
            format!(
                "remaining {} bytes cannot hold {shards_len} shards (need >= {min_shards_bytes})",
                reader.remaining()
            ),
        ));
    }

    let mut shards = Vec::with_capacity(shards_len);
    let mut total_tensors: usize = 0;

    for _ in 0..shards_len {
        let shard_index = reader.read_usize_from_u64()?;
        let shard_id_str = reader.read_utf8_len_prefixed(MAX_SHARD_ID_LEN)?;
        if !is_valid_shard_id(shard_id_str) {
            return Err(bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::InvalidIdentifier,
                "invalid shard_id in .cpd body",
            ));
        }
        let shard_id = shard_id_str.to_string();
        let order = decode_order(reader.read_u8()?)?;
        let align_bytes = reader.read_u64()?;
        let end_align_bytes = reader.read_u64()?;
        let header_bytes = reader.read_u64()?;
        let budget_bytes = reader.read_u64()?;
        let tensor_count = reader.read_u64()?;
        let src_bytes = reader.read_u64()?;
        let payload_bytes = reader.read_u64()?;
        let tail_pad_bytes = reader.read_u64()?;
        let total_pad_bytes = reader.read_u64()?;
        let total_bytes = reader.read_u64()?;
        let budget_headroom_bytes = reader.read_u64()?;

        let tensors_len = usize::try_from(reader.read_u32()?).map_err(|_| {
            bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::TruncatedBody,
                "tensors_len exceeds platform usize",
            )
        })?;
        let next_total_tensors = total_tensors.checked_add(tensors_len).ok_or_else(|| {
            limit_err(ErrorStage::ParseBinary, LimitResource::Tensors, MAX_TENSORS)
        })?;
        if next_total_tensors > MAX_TENSORS {
            return Err(limit_err(
                ErrorStage::ParseBinary,
                LimitResource::Tensors,
                MAX_TENSORS,
            ));
        }
        let min_tensors_bytes = tensors_len
            .checked_mul(MIN_PLACEMENT_WIRE_BYTES)
            .ok_or_else(|| {
                bin_err(
                    ErrorStage::ParseBinary,
                    BinarySyntaxReason::TruncatedBody,
                    "tensors_len minimum byte bound overflow",
                )
            })?;
        if reader.remaining() < min_tensors_bytes {
            return Err(bin_err(
                ErrorStage::ParseBinary,
                BinarySyntaxReason::TruncatedBody,
                format!(
                    "remaining {} bytes cannot hold {tensors_len} placements (need >= {min_tensors_bytes})",
                    reader.remaining()
                ),
            ));
        }
        total_tensors = next_total_tensors;

        let mut tensors = Vec::with_capacity(tensors_len);
        for _ in 0..tensors_len {
            let name_str = reader.read_utf8_len_prefixed(MAX_TENSOR_NAME_LEN)?;
            if !is_valid_tensor_name(name_str) {
                return Err(bin_err(
                    ErrorStage::ParseBinary,
                    BinarySyntaxReason::InvalidIdentifier,
                    "invalid tensor name in .cpd body",
                ));
            }
            let name = name_str.to_string();
            let rule_index = reader.read_usize_from_u64()?;
            let src_dtype = decode_dtype(reader.read_u8()?)?;
            let dst_dtype = decode_dtype(reader.read_u8()?)?;
            let cast_applied = match reader.read_u8()? {
                0 => false,
                1 => true,
                other => {
                    return Err(bin_err(
                        ErrorStage::ParseBinary,
                        BinarySyntaxReason::InvalidEnum,
                        format!("invalid boolean byte {other} for cast_applied"),
                    ));
                }
            };
            let shape_len = usize::from(reader.read_u8()?);
            if shape_len > MAX_RETAINED_SHAPE_DIMS {
                return Err(bin_err(
                    ErrorStage::ParseBinary,
                    BinarySyntaxReason::InvalidShapeLen,
                    format!(
                        "shape_len {shape_len} exceeds MAX_RETAINED_SHAPE_DIMS ({MAX_RETAINED_SHAPE_DIMS})"
                    ),
                ));
            }
            let min_shape_bytes = shape_len.checked_mul(8).ok_or_else(|| {
                bin_err(
                    ErrorStage::ParseBinary,
                    BinarySyntaxReason::TruncatedBody,
                    "shape byte length overflow",
                )
            })?;
            if reader.remaining() < min_shape_bytes {
                return Err(bin_err(
                    ErrorStage::ParseBinary,
                    BinarySyntaxReason::TruncatedBody,
                    "truncated shape dimensions in .cpd body",
                ));
            }
            let mut shape = Vec::with_capacity(shape_len);
            for _ in 0..shape_len {
                shape.push(reader.read_u64()?);
            }
            let elem_count = reader.read_u64()?;
            let src_bytes = reader.read_u64()?;
            let dst_bytes = reader.read_u64()?;
            let align_bytes = reader.read_u64()?;
            let pad_before_bytes = reader.read_u64()?;
            let offset_bytes = reader.read_u64()?;
            let end_bytes = reader.read_u64()?;

            tensors.push(TensorPlacement {
                name,
                rule_index,
                src_dtype,
                dst_dtype,
                cast_applied,
                shape,
                elem_count,
                src_bytes,
                dst_bytes,
                align_bytes,
                pad_before_bytes,
                offset_bytes,
                end_bytes,
            });
        }

        shards.push(ShardLayout {
            shard_index,
            shard_id,
            order,
            align_bytes,
            end_align_bytes,
            header_bytes,
            budget_bytes,
            tensor_count,
            src_bytes,
            payload_bytes,
            tail_pad_bytes,
            total_pad_bytes,
            total_bytes,
            budget_headroom_bytes,
            tensors,
        });
    }

    if reader.remaining() != 0 {
        return Err(bin_err(
            ErrorStage::ParseBinary,
            BinarySyntaxReason::TrailingBytes,
            format!("{} trailing bytes after .cpd body", reader.remaining()),
        ));
    }

    Ok((
        CompiledPlan {
            schema_version,
            summary,
            shards,
        },
        actual_body_sha,
    ))
}

/// Decodes a canonical `CPD1` binary artifact into a `CompiledPlan` with strict pre-allocation anti-DoS guards.
pub fn decode_plan_binary(bytes: &[u8]) -> Result<CompiledPlan, CompileError> {
    decode_plan_binary_with_body_digest(bytes).map(|(plan, _)| plan)
}
