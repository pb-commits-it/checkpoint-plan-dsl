use std::io::{self, Read};

pub const MAX_PLAN_BYTES: usize = 1_048_576;
pub const MAX_PLAN_LINES: usize = 32_768;
pub const MAX_INVENTORY_BYTES: usize = 16_777_216;
pub const MAX_COMPILED_BYTES: usize = 67_108_864;

pub const MAX_JSON_DEPTH: usize = 16;
pub const MAX_JSON_NODES: u64 = 2_500_000;
pub const MAX_JSON_OBJECT_KEYS: usize = 32;

pub const MAX_SHARDS: usize = 1_024;
pub const MAX_RULES: usize = 16_384;
pub const MAX_GLOB_RULES: usize = 64;
pub const MAX_GLOB_STARS: usize = 4;

pub const MAX_TENSORS: usize = 65_536;
pub const MAX_SHAPE_DIMS: usize = 8;
pub const MAX_RETAINED_SHAPE_DIMS: usize = 9;

pub const MAX_IDENT_LEN: usize = 32;
pub const MAX_SHARD_ID_LEN: usize = 64;
pub const MAX_TENSOR_NAME_LEN: usize = 256;

pub const MAX_RESHARD_SLICES: usize = 32_768;
pub const MAX_SLICE_NAME_LEN: usize = 280;

pub const MAX_CAST_NODES: usize = 1_024;
pub const MAX_CAST_EDGES: usize = 4_096;
pub const MAX_CAST_PATHS: usize = 1_024;
pub const MAX_CAST_PATH_LEN: usize = 16;
pub const MAX_CAST_PLACEMENTS: usize = 49_152;
pub const MAX_SYNTH_TENSOR_NAME_LEN: usize = 272;
pub const MIN_QUANT_BLOCK_SIZE: u64 = 16;
pub const MAX_QUANT_BLOCK_SIZE: u64 = 4_096;

pub const MAX_BINARY_BYTES: usize = 33_554_432;

pub const MAX_ALIGN_BYTES: u64 = 16_777_216;
pub const MAX_HEADER_BYTES: u64 = 67_108_864;

pub const DEFAULT_ALIGN_BYTES: u64 = 4096;
pub const DEFAULT_HEADER_BYTES: u64 = 0;

#[derive(Debug)]
pub enum BoundedReadError {
    Io(io::Error),
    LimitExceeded,
}

/// Reads at most `cap` bytes from `reader`, returning `LimitExceeded` if at least `cap + 1` bytes are available.
pub fn read_bounded<R: Read>(reader: R, cap: usize) -> Result<Vec<u8>, BoundedReadError> {
    let take_limit = (cap as u64).saturating_add(1);
    let mut buf = Vec::new();
    reader
        .take(take_limit)
        .read_to_end(&mut buf)
        .map_err(BoundedReadError::Io)?;
    if buf.len() > cap {
        return Err(BoundedReadError::LimitExceeded);
    }
    Ok(buf)
}
