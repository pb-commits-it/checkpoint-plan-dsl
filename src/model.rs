use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum DType {
    F64,
    F32,
    Bf16,
    F16,
    I32,
    I16,
    I8,
    U8,
}

impl DType {
    pub const ALL: [DType; 8] = [
        DType::F64,
        DType::F32,
        DType::Bf16,
        DType::F16,
        DType::I32,
        DType::I16,
        DType::I8,
        DType::U8,
    ];

    pub const fn byte_size(self) -> u64 {
        match self {
            DType::F64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::Bf16 | DType::F16 | DType::I16 => 2,
            DType::I8 | DType::U8 => 1,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::Bf16 => "bf16",
            DType::F16 => "f16",
            DType::I32 => "i32",
            DType::I16 => "i16",
            DType::I8 => "i8",
            DType::U8 => "u8",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "f64" => Some(DType::F64),
            "f32" => Some(DType::F32),
            "bf16" => Some(DType::Bf16),
            "f16" => Some(DType::F16),
            "i32" => Some(DType::I32),
            "i16" => Some(DType::I16),
            "i8" => Some(DType::I8),
            "u8" => Some(DType::U8),
            _ => None,
        }
    }

    /// 26 legal / 38 illegal v1 cast compatibility matrix.
    ///
    /// Note on cast policy: `f32`/`bf16`/`f16 -> i8` are permitted as offline
    /// layout-reservation casts to allocate 1-byte post-training quantized weight slots
    /// (auxiliary scale/zero-point tensor synthesis is out of scope for v1). `f64 -> i8` and
    /// unscaled `i*/u* -> float` dequantization remain forbidden.
    pub const fn is_legal_cast(self, dst: DType) -> bool {
        if matches!(
            (self, dst),
            (DType::F64, DType::F64)
                | (DType::F32, DType::F32)
                | (DType::Bf16, DType::Bf16)
                | (DType::F16, DType::F16)
                | (DType::I32, DType::I32)
                | (DType::I16, DType::I16)
                | (DType::I8, DType::I8)
                | (DType::U8, DType::U8)
        ) {
            return true;
        }
        matches!(
            (self, dst),
            (DType::F64, DType::F32 | DType::Bf16 | DType::F16)
                | (
                    DType::F32,
                    DType::F64 | DType::Bf16 | DType::F16 | DType::I8
                )
                | (DType::Bf16, DType::F64 | DType::F32 | DType::I8)
                | (DType::F16, DType::F64 | DType::F32 | DType::I8)
                | (DType::I16, DType::I32)
                | (DType::I8, DType::I32 | DType::I16)
                | (DType::U8, DType::I32 | DType::I16)
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrderMode {
    NameAsc,
    SizeDescNameAsc,
    RuleOrderNameAsc,
}

impl OrderMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            OrderMode::NameAsc => "name_asc",
            OrderMode::SizeDescNameAsc => "size_desc_name_asc",
            OrderMode::RuleOrderNameAsc => "rule_order_name_asc",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "name_asc" => Some(OrderMode::NameAsc),
            "size_desc_name_asc" => Some(OrderMode::SizeDescNameAsc),
            "rule_order_name_asc" => Some(OrderMode::RuleOrderNameAsc),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InventoryFormat {
    Json,
    Tsv,
}

impl InventoryFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            InventoryFormat::Json => "json",
            InventoryFormat::Tsv => "tsv",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "json" => Some(InventoryFormat::Json),
            "tsv" => Some(InventoryFormat::Tsv),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Selector {
    Exact(String),
    Prefix(String),
    Glob(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInput {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawTensorInput {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RawDefault {
    pub align: Option<u64>,
    pub end_align: Option<u64>,
    pub header: Option<u64>,
    pub budget: Option<u64>,
    pub order: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawShard {
    pub shard_id: String,
    pub align: Option<u64>,
    pub end_align: Option<u64>,
    pub header: Option<u64>,
    pub budget: Option<u64>,
    pub order: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawRule {
    pub rule_index: usize,
    pub selector: Selector,
    pub target_shard: String,
    pub cast: Option<String>,
    pub align: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedPlan {
    pub default: Option<RawDefault>,
    pub shards: Vec<RawShard>,
    pub rules: Vec<RawRule>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedTensor {
    pub name: String,
    pub src_dtype: DType,
    pub shape: Vec<u64>,
    pub elem_count: u64,
    pub src_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardConfig {
    pub shard_id: String,
    pub align_bytes: u64,
    pub end_align_bytes: u64,
    pub header_bytes: u64,
    pub budget_bytes: u64,
    pub order: OrderMode,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssignRule {
    pub rule_index: usize,
    pub selector: Selector,
    pub target_shard: String,
    pub cast: Option<DType>,
    pub align: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorPlacement {
    pub name: String,
    pub rule_index: usize,
    pub src_dtype: DType,
    pub dst_dtype: DType,
    pub cast_applied: bool,
    pub shape: Vec<u64>,
    pub elem_count: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub align_bytes: u64,
    pub pad_before_bytes: u64,
    pub offset_bytes: u64,
    pub end_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardLayout {
    pub shard_index: usize,
    pub shard_id: String,
    pub order: OrderMode,
    pub align_bytes: u64,
    pub end_align_bytes: u64,
    pub header_bytes: u64,
    pub budget_bytes: u64,
    pub tensor_count: u64,
    pub src_bytes: u64,
    pub payload_bytes: u64,
    pub tail_pad_bytes: u64,
    pub total_pad_bytes: u64,
    pub total_bytes: u64,
    pub budget_headroom_bytes: u64,
    pub tensors: Vec<TensorPlacement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanSummary {
    pub shard_count: u64,
    pub tensor_count: u64,
    pub total_src_bytes: u64,
    pub total_dst_bytes: u64,
    pub total_header_bytes: u64,
    pub total_pad_bytes: u64,
    pub total_plan_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledPlan {
    pub schema_version: u32,
    pub summary: PlanSummary,
    pub shards: Vec<ShardLayout>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyReceipt {
    pub schema_version: u32,
    pub status: String,
    pub verified_shards: u64,
    pub verified_tensors: u64,
    pub total_plan_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TopologySpec {
    pub pp: u64,
    pub tp: u64,
    pub ep: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitDivMode {
    Even,
    Balanced,
}

impl SplitDivMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            SplitDivMode::Even => "even",
            SplitDivMode::Balanced => "balanced",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "even" => Some(SplitDivMode::Even),
            "balanced" => Some(SplitDivMode::Balanced),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReshardStrategy {
    Replicate,
    TpSplit,
    MoeExpert,
    MoeSplit,
}

impl ReshardStrategy {
    pub const fn as_str(self) -> &'static str {
        match self {
            ReshardStrategy::Replicate => "replicate",
            ReshardStrategy::TpSplit => "tp_split",
            ReshardStrategy::MoeExpert => "moe_expert",
            ReshardStrategy::MoeSplit => "moe_split",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "replicate" => Some(ReshardStrategy::Replicate),
            "tp_split" => Some(ReshardStrategy::TpSplit),
            "moe_expert" => Some(ReshardStrategy::MoeExpert),
            "moe_split" => Some(ReshardStrategy::MoeSplit),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReshardedTensorPlacement {
    pub slice_name: String,
    pub source_tensor: String,
    pub rule_index: usize,
    pub strategy: ReshardStrategy,
    pub split_axis: Option<u64>,
    pub slice_start: Option<u64>,
    pub slice_end: Option<u64>,
    pub replica_factor: u64,
    pub expert_id: Option<u64>,
    pub src_dtype: DType,
    pub dst_dtype: DType,
    pub cast_applied: bool,
    pub src_shape: Vec<u64>,
    pub slice_shape: Vec<u64>,
    pub elem_count: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub align_bytes: u64,
    pub pad_before_bytes: u64,
    pub offset_bytes: u64,
    pub end_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReshardShardLayout {
    pub shard_index: usize,
    pub shard_id: String,
    pub pp_rank: u64,
    pub tp_rank: u64,
    pub ep_rank: u64,
    pub order: OrderMode,
    pub align_bytes: u64,
    pub end_align_bytes: u64,
    pub header_bytes: u64,
    pub budget_bytes: u64,
    pub slice_count: u64,
    pub src_bytes: u64,
    pub payload_bytes: u64,
    pub tail_pad_bytes: u64,
    pub total_pad_bytes: u64,
    pub total_bytes: u64,
    pub budget_headroom_bytes: u64,
    pub slices: Vec<ReshardedTensorPlacement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReshardSummary {
    pub shard_count: u64,
    pub source_tensor_count: u64,
    pub slice_count: u64,
    pub logical_src_bytes: u64,
    pub total_src_bytes: u64,
    pub total_dst_bytes: u64,
    pub total_header_bytes: u64,
    pub total_pad_bytes: u64,
    pub total_plan_bytes: u64,
    pub replication_overhead_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledReshardPlan {
    pub schema_version: u32,
    pub topology: TopologySpec,
    pub summary: ReshardSummary,
    pub shards: Vec<ReshardShardLayout>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReshardVerifyReceipt {
    pub schema_version: u32,
    pub status: String,
    pub verified_shards: u64,
    pub verified_source_tensors: u64,
    pub verified_slices: u64,
    pub total_plan_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum QuantScheme {
    Fp8E4m3,
    Fp8E5m2,
    Int8Sym,
    Int8Asym,
    Int4Sym,
    Int4Asym,
    Nf4,
}

impl QuantScheme {
    pub const ALL: [QuantScheme; 7] = [
        QuantScheme::Fp8E4m3,
        QuantScheme::Fp8E5m2,
        QuantScheme::Int8Sym,
        QuantScheme::Int8Asym,
        QuantScheme::Int4Sym,
        QuantScheme::Int4Asym,
        QuantScheme::Nf4,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            QuantScheme::Fp8E4m3 => "fp8_e4m3",
            QuantScheme::Fp8E5m2 => "fp8_e5m2",
            QuantScheme::Int8Sym => "int8_sym",
            QuantScheme::Int8Asym => "int8_asym",
            QuantScheme::Int4Sym => "int4_sym",
            QuantScheme::Int4Asym => "int4_asym",
            QuantScheme::Nf4 => "nf4",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "fp8_e4m3" => Some(QuantScheme::Fp8E4m3),
            "fp8_e5m2" => Some(QuantScheme::Fp8E5m2),
            "int8_sym" => Some(QuantScheme::Int8Sym),
            "int8_asym" => Some(QuantScheme::Int8Asym),
            "int4_sym" => Some(QuantScheme::Int4Sym),
            "int4_asym" => Some(QuantScheme::Int4Asym),
            "nf4" => Some(QuantScheme::Nf4),
            _ => None,
        }
    }

    pub const fn is_four_bit(self) -> bool {
        matches!(
            self,
            QuantScheme::Int4Sym | QuantScheme::Int4Asym | QuantScheme::Nf4
        )
    }

    pub const fn is_asymmetric(self) -> bool {
        matches!(self, QuantScheme::Int8Asym | QuantScheme::Int4Asym)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CastRepr {
    Primitive(DType),
    Quant(QuantScheme),
}

impl CastRepr {
    pub const fn as_str(self) -> &'static str {
        match self {
            CastRepr::Primitive(dt) => dt.as_str(),
            CastRepr::Quant(q) => q.as_str(),
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        if let Some(dt) = DType::parse_str(s) {
            Some(CastRepr::Primitive(dt))
        } else {
            QuantScheme::parse_str(s).map(CastRepr::Quant)
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastEdgeKind {
    Promote,
    Narrow,
    Quantize,
    Dequantize,
}

impl CastEdgeKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            CastEdgeKind::Promote => "promote",
            CastEdgeKind::Narrow => "narrow",
            CastEdgeKind::Quantize => "quantize",
            CastEdgeKind::Dequantize => "dequantize",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "promote" => Some(CastEdgeKind::Promote),
            "narrow" => Some(CastEdgeKind::Narrow),
            "quantize" => Some(CastEdgeKind::Quantize),
            "dequantize" => Some(CastEdgeKind::Dequantize),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CastTensorRole {
    Primary,
    AuxScale,
    AuxZeroPoint,
}

impl CastTensorRole {
    pub const fn as_str(self) -> &'static str {
        match self {
            CastTensorRole::Primary => "primary",
            CastTensorRole::AuxScale => "aux_scale",
            CastTensorRole::AuxZeroPoint => "aux_zp",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "primary" => Some(CastTensorRole::Primary),
            "aux_scale" => Some(CastTensorRole::AuxScale),
            "aux_zp" => Some(CastTensorRole::AuxZeroPoint),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastPathEntry {
    pub path_index: usize,
    pub from_node: String,
    pub to_node: String,
    pub nodes: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastGraphPlacement {
    pub name: String,
    pub parent_tensor: String,
    pub role: CastTensorRole,
    pub rule_index: usize,
    pub path_index: usize,
    pub src_dtype: DType,
    pub dst_repr: CastRepr,
    pub cast_applied: bool,
    pub block_size: Option<u64>,
    pub shape: Vec<u64>,
    pub elem_count: u64,
    pub src_bytes: u64,
    pub dst_bytes: u64,
    pub align_bytes: u64,
    pub pad_before_bytes: u64,
    pub offset_bytes: u64,
    pub end_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastGraphShardLayout {
    pub shard_index: usize,
    pub shard_id: String,
    pub order: OrderMode,
    pub align_bytes: u64,
    pub end_align_bytes: u64,
    pub header_bytes: u64,
    pub budget_bytes: u64,
    pub placement_count: u64,
    pub primary_count: u64,
    pub aux_count: u64,
    pub src_bytes: u64,
    pub primary_payload_bytes: u64,
    pub aux_payload_bytes: u64,
    pub payload_bytes: u64,
    pub tail_pad_bytes: u64,
    pub total_pad_bytes: u64,
    pub pad_upper_bound_bytes: u64,
    pub total_bytes: u64,
    pub budget_headroom_bytes: u64,
    pub placements: Vec<CastGraphPlacement>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastGraphSummary {
    pub shard_count: u64,
    pub source_tensor_count: u64,
    pub placement_count: u64,
    pub aux_tensor_count: u64,
    pub logical_src_bytes: u64,
    pub primary_dst_bytes: u64,
    pub aux_dst_bytes: u64,
    pub total_dst_bytes: u64,
    pub total_header_bytes: u64,
    pub total_pad_bytes: u64,
    pub total_plan_bytes: u64,
    pub effective_millibits_per_elem: u64,
    pub compression_bps: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledCastGraphPlan {
    pub schema_version: u32,
    pub summary: CastGraphSummary,
    pub cast_paths: Vec<CastPathEntry>,
    pub shards: Vec<CastGraphShardLayout>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastGraphVerifyReceipt {
    pub schema_version: u32,
    pub status: String,
    pub verified_shards: u64,
    pub verified_source_tensors: u64,
    pub verified_placements: u64,
    pub total_plan_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MigrationCostParams {
    pub block_size: u64,
    pub read_cost_per_kib: u64,
    pub write_cost_per_kib: u64,
    pub cast_cost_per_kib: u64,
    pub cross_shard_cost_per_kib: u64,
}

impl Default for MigrationCostParams {
    fn default() -> Self {
        Self {
            block_size: 4096,
            read_cost_per_kib: 1,
            write_cost_per_kib: 2,
            cast_cost_per_kib: 4,
            cross_shard_cost_per_kib: 3,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum TensorDiffKind {
    Identical,
    OffsetShifted,
    MovedShard,
    RecastedInShard,
    MovedAndRecasted,
    Reshaped,
    Added,
    Removed,
}

impl TensorDiffKind {
    pub const ALL: [TensorDiffKind; 8] = [
        TensorDiffKind::Identical,
        TensorDiffKind::OffsetShifted,
        TensorDiffKind::MovedShard,
        TensorDiffKind::RecastedInShard,
        TensorDiffKind::MovedAndRecasted,
        TensorDiffKind::Reshaped,
        TensorDiffKind::Added,
        TensorDiffKind::Removed,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            TensorDiffKind::Identical => "identical",
            TensorDiffKind::OffsetShifted => "offset_shifted",
            TensorDiffKind::MovedShard => "moved_shard",
            TensorDiffKind::RecastedInShard => "recasted_in_shard",
            TensorDiffKind::MovedAndRecasted => "moved_and_recasted",
            TensorDiffKind::Reshaped => "reshaped",
            TensorDiffKind::Added => "added",
            TensorDiffKind::Removed => "removed",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShardDiffStatus {
    Unchanged,
    Modified,
    Added,
    Removed,
}

impl ShardDiffStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            ShardDiffStatus::Unchanged => "unchanged",
            ShardDiffStatus::Modified => "modified",
            ShardDiffStatus::Added => "added",
            ShardDiffStatus::Removed => "removed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorDiffEntry {
    pub name: String,
    pub kind: TensorDiffKind,
    pub old_shard: Option<String>,
    pub new_shard: Option<String>,
    pub old_dtype: Option<DType>,
    pub new_dtype: Option<DType>,
    pub old_dst_bytes: u64,
    pub new_dst_bytes: u64,
    pub aligned_read_bytes: u64,
    pub aligned_write_bytes: u64,
    pub read_blocks: u64,
    pub write_blocks: u64,
    pub cast_in_bytes: u64,
    pub cast_out_bytes: u64,
    pub cross_shard_bytes: u64,
    pub reclaimed_bytes: u64,
    pub shard_rewritten: bool,
    pub estimated_cost_units: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShardDiffEntry {
    pub shard_id: String,
    pub status: ShardDiffStatus,
    pub reusable: bool,
    pub old_total_bytes: u64,
    pub new_total_bytes: u64,
    pub growth_bytes: u64,
    pub shrink_bytes: u64,
    pub old_tensor_count: u64,
    pub new_tensor_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDiffSummary {
    pub old_shard_count: u64,
    pub new_shard_count: u64,
    pub reusable_shards: u64,
    pub rewritten_shards: u64,
    pub removed_shards: u64,
    pub old_tensor_count: u64,
    pub new_tensor_count: u64,
    pub identical_tensors: u64,
    pub offset_shifted_tensors: u64,
    pub moved_shard_tensors: u64,
    pub recasted_in_shard_tensors: u64,
    pub moved_and_recasted_tensors: u64,
    pub reshaped_tensors: u64,
    pub added_tensors: u64,
    pub removed_tensors: u64,
    pub old_total_plan_bytes: u64,
    pub new_total_plan_bytes: u64,
    pub total_growth_bytes: u64,
    pub total_shrink_bytes: u64,
    pub total_aligned_read_bytes: u64,
    pub total_aligned_write_bytes: u64,
    pub total_read_blocks: u64,
    pub total_write_blocks: u64,
    pub total_cast_in_bytes: u64,
    pub total_cast_out_bytes: u64,
    pub total_cross_shard_bytes: u64,
    pub total_reclaimed_bytes: u64,
    pub estimated_cost_units: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanDiff {
    pub schema_version: u32,
    pub cost_params: MigrationCostParams,
    pub summary: PlanDiffSummary,
    pub shards: Vec<ShardDiffEntry>,
    pub tensors: Vec<TensorDiffEntry>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactFormat {
    Json,
    Binary,
}

impl ArtifactFormat {
    pub const fn as_str(self) -> &'static str {
        match self {
            ArtifactFormat::Json => "json",
            ArtifactFormat::Binary => "binary",
        }
    }

    pub fn parse_str(s: &str) -> Option<Self> {
        match s {
            "json" => Some(ArtifactFormat::Json),
            "binary" => Some(ArtifactFormat::Binary),
            _ => None,
        }
    }
}

/// Closed `reason` enum for `E_BINARY_SYNTAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinarySyntaxReason {
    TruncatedHeader,
    InvalidMagic,
    ReservedFlags,
    LengthMismatch,
    TruncatedBody,
    TrailingBytes,
    InvalidUtf8,
    InvalidIdentifier,
    InvalidEnum,
    InvalidShapeLen,
    InvalidInteger,
}

impl BinarySyntaxReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            BinarySyntaxReason::TruncatedHeader => "truncated_header",
            BinarySyntaxReason::InvalidMagic => "invalid_magic",
            BinarySyntaxReason::ReservedFlags => "reserved_flags",
            BinarySyntaxReason::LengthMismatch => "length_mismatch",
            BinarySyntaxReason::TruncatedBody => "truncated_body",
            BinarySyntaxReason::TrailingBytes => "trailing_bytes",
            BinarySyntaxReason::InvalidUtf8 => "invalid_utf8",
            BinarySyntaxReason::InvalidIdentifier => "invalid_identifier",
            BinarySyntaxReason::InvalidEnum => "invalid_enum",
            BinarySyntaxReason::InvalidShapeLen => "invalid_shape_len",
            BinarySyntaxReason::InvalidInteger => "invalid_integer",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactInspectReport {
    pub schema_version: u32,
    pub format: ArtifactFormat,
    pub byte_length: u64,
    pub sha256: String,
    pub body_sha256: Option<String>,
    pub plan_schema_version: u32,
    pub shard_count: u64,
    pub tensor_count: u64,
    pub total_src_bytes: u64,
    pub total_dst_bytes: u64,
    pub total_header_bytes: u64,
    pub total_pad_bytes: u64,
    pub total_plan_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AuditReceipt {
    pub schema_version: u32,
    pub status: String,
    pub format: ArtifactFormat,
    pub sha256: String,
    pub audited_shards: u64,
    pub audited_tensors: u64,
    pub total_plan_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    CliUsage,
    IoError,
    LimitExceeded,
    PlanSyntax,
    UnsupportedVersion,
    InventorySyntax,
    CompiledJsonSyntax,
    DuplicateShard,
    InvalidAlign,
    InvalidHeader,
    InvalidBudget,
    MissingBudget,
    InvalidOrder,
    InvalidDtype,
    UnknownShard,
    AlignWeakensShard,
    EmptyInventory,
    DuplicateTensor,
    InvalidShape,
    UnknownTensor,
    BijectionDuplicateMatch,
    BijectionDroppedTensor,
    UnusedRule,
    EmptyShard,
    IllegalCast,
    IntOverflow,
    BudgetOverflow,
    VerifyMismatch,
    InvalidTopology,
    InvalidSplitAxis,
    ReshardDivisibility,
    InvalidExpertId,
    CastGraphCycle,
    IllegalCastEdge,
    UnreachableCastPath,
    AmbiguousCastPath,
    UnknownNode,
    DuplicateNode,
    DuplicateEdge,
    InvalidQuantConfig,
    SynthNameCollision,
    DiffTensorSetMismatch,
    InvalidCostParam,
    BinarySyntax,
    DigestMismatch,
}

impl ErrorCode {
    pub const fn as_str(self) -> &'static str {
        match self {
            ErrorCode::CliUsage => "E_CLI_USAGE",
            ErrorCode::IoError => "E_IO_ERROR",
            ErrorCode::LimitExceeded => "E_LIMIT_EXCEEDED",
            ErrorCode::PlanSyntax => "E_PLAN_SYNTAX",
            ErrorCode::UnsupportedVersion => "E_UNSUPPORTED_VERSION",
            ErrorCode::InventorySyntax => "E_INVENTORY_SYNTAX",
            ErrorCode::CompiledJsonSyntax => "E_COMPILED_JSON_SYNTAX",
            ErrorCode::DuplicateShard => "E_DUPLICATE_SHARD",
            ErrorCode::InvalidAlign => "E_INVALID_ALIGN",
            ErrorCode::InvalidHeader => "E_INVALID_HEADER",
            ErrorCode::InvalidBudget => "E_INVALID_BUDGET",
            ErrorCode::MissingBudget => "E_MISSING_BUDGET",
            ErrorCode::InvalidOrder => "E_INVALID_ORDER",
            ErrorCode::InvalidDtype => "E_INVALID_DTYPE",
            ErrorCode::UnknownShard => "E_UNKNOWN_SHARD",
            ErrorCode::AlignWeakensShard => "E_ALIGN_WEAKENS_SHARD",
            ErrorCode::EmptyInventory => "E_EMPTY_INVENTORY",
            ErrorCode::DuplicateTensor => "E_DUPLICATE_TENSOR",
            ErrorCode::InvalidShape => "E_INVALID_SHAPE",
            ErrorCode::UnknownTensor => "E_UNKNOWN_TENSOR",
            ErrorCode::BijectionDuplicateMatch => "E_BIJECTION_DUPLICATE_MATCH",
            ErrorCode::BijectionDroppedTensor => "E_BIJECTION_DROPPED_TENSOR",
            ErrorCode::UnusedRule => "E_UNUSED_RULE",
            ErrorCode::EmptyShard => "E_EMPTY_SHARD",
            ErrorCode::IllegalCast => "E_ILLEGAL_CAST",
            ErrorCode::IntOverflow => "E_INT_OVERFLOW",
            ErrorCode::BudgetOverflow => "E_BUDGET_OVERFLOW",
            ErrorCode::VerifyMismatch => "E_VERIFY_MISMATCH",
            ErrorCode::InvalidTopology => "E_INVALID_TOPOLOGY",
            ErrorCode::InvalidSplitAxis => "E_INVALID_SPLIT_AXIS",
            ErrorCode::ReshardDivisibility => "E_RESHARD_DIVISIBILITY",
            ErrorCode::InvalidExpertId => "E_INVALID_EXPERT_ID",
            ErrorCode::CastGraphCycle => "E_CAST_GRAPH_CYCLE",
            ErrorCode::IllegalCastEdge => "E_ILLEGAL_CAST_EDGE",
            ErrorCode::UnreachableCastPath => "E_UNREACHABLE_CAST_PATH",
            ErrorCode::AmbiguousCastPath => "E_AMBIGUOUS_CAST_PATH",
            ErrorCode::UnknownNode => "E_UNKNOWN_NODE",
            ErrorCode::DuplicateNode => "E_DUPLICATE_NODE",
            ErrorCode::DuplicateEdge => "E_DUPLICATE_EDGE",
            ErrorCode::InvalidQuantConfig => "E_INVALID_QUANT_CONFIG",
            ErrorCode::SynthNameCollision => "E_SYNTH_NAME_COLLISION",
            ErrorCode::DiffTensorSetMismatch => "E_DIFF_TENSOR_SET_MISMATCH",
            ErrorCode::InvalidCostParam => "E_INVALID_COST_PARAM",
            ErrorCode::BinarySyntax => "E_BINARY_SYNTAX",
            ErrorCode::DigestMismatch => "E_DIGEST_MISMATCH",
        }
    }

    pub const fn exit_code(self) -> u8 {
        match self {
            ErrorCode::CliUsage
            | ErrorCode::IoError
            | ErrorCode::LimitExceeded
            | ErrorCode::PlanSyntax
            | ErrorCode::UnsupportedVersion
            | ErrorCode::InventorySyntax
            | ErrorCode::CompiledJsonSyntax
            | ErrorCode::BinarySyntax => 2,
            ErrorCode::DuplicateShard
            | ErrorCode::InvalidAlign
            | ErrorCode::InvalidHeader
            | ErrorCode::InvalidBudget
            | ErrorCode::MissingBudget
            | ErrorCode::InvalidOrder
            | ErrorCode::InvalidDtype
            | ErrorCode::UnknownShard
            | ErrorCode::AlignWeakensShard
            | ErrorCode::EmptyInventory
            | ErrorCode::DuplicateTensor
            | ErrorCode::InvalidShape
            | ErrorCode::UnknownTensor
            | ErrorCode::BijectionDuplicateMatch
            | ErrorCode::BijectionDroppedTensor
            | ErrorCode::UnusedRule
            | ErrorCode::EmptyShard
            | ErrorCode::IllegalCast
            | ErrorCode::IntOverflow
            | ErrorCode::BudgetOverflow
            | ErrorCode::VerifyMismatch
            | ErrorCode::InvalidTopology
            | ErrorCode::InvalidSplitAxis
            | ErrorCode::ReshardDivisibility
            | ErrorCode::InvalidExpertId
            | ErrorCode::CastGraphCycle
            | ErrorCode::IllegalCastEdge
            | ErrorCode::UnreachableCastPath
            | ErrorCode::AmbiguousCastPath
            | ErrorCode::UnknownNode
            | ErrorCode::DuplicateNode
            | ErrorCode::DuplicateEdge
            | ErrorCode::InvalidQuantConfig
            | ErrorCode::SynthNameCollision
            | ErrorCode::DiffTensorSetMismatch
            | ErrorCode::InvalidCostParam
            | ErrorCode::DigestMismatch => 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorStage {
    Cli,
    IoLimits,
    ParsePlan,
    ParseInventory,
    ParseCompiled,
    ValidateDefs,
    Bijection,
    Cast,
    Layout,
    Emit,
    Verify,
    ParseReshard,
    Reshard,
    ParseCastGraph,
    CastGraph,
    Diff,
    ParseBinary,
    Digest,
    Audit,
}

impl ErrorStage {
    pub const fn as_str(self) -> &'static str {
        match self {
            ErrorStage::Cli => "cli",
            ErrorStage::IoLimits => "io_limits",
            ErrorStage::ParsePlan => "parse_plan",
            ErrorStage::ParseInventory => "parse_inventory",
            ErrorStage::ParseCompiled => "parse_compiled",
            ErrorStage::ValidateDefs => "validate_defs",
            ErrorStage::Bijection => "bijection",
            ErrorStage::Cast => "cast",
            ErrorStage::Layout => "layout",
            ErrorStage::Emit => "emit",
            ErrorStage::Verify => "verify",
            ErrorStage::ParseReshard => "parse_reshard",
            ErrorStage::Reshard => "reshard",
            ErrorStage::ParseCastGraph => "parse_cast_graph",
            ErrorStage::CastGraph => "cast_graph",
            ErrorStage::Diff => "diff",
            ErrorStage::ParseBinary => "parse_binary",
            ErrorStage::Digest => "digest",
            ErrorStage::Audit => "audit",
        }
    }
}

/// Closed `reason` enum for `E_CLI_USAGE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliUsageReason {
    MissingSubcommand,
    UnknownSubcommand,
    MissingFlag,
    UnknownFlag,
    DuplicateFlag,
    DualStdin,
    MissingInventoryFormat,
    InvalidInventoryFormat,
    ExtraPositional,
    InvalidIntegerFlag,
    InvalidArtifactFormat,
    InvalidSha256,
}

impl CliUsageReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            CliUsageReason::MissingSubcommand => "missing_subcommand",
            CliUsageReason::UnknownSubcommand => "unknown_subcommand",
            CliUsageReason::MissingFlag => "missing_flag",
            CliUsageReason::UnknownFlag => "unknown_flag",
            CliUsageReason::DuplicateFlag => "duplicate_flag",
            CliUsageReason::DualStdin => "dual_stdin",
            CliUsageReason::MissingInventoryFormat => "missing_inventory_format",
            CliUsageReason::InvalidInventoryFormat => "invalid_inventory_format",
            CliUsageReason::ExtraPositional => "extra_positional",
            CliUsageReason::InvalidIntegerFlag => "invalid_integer_flag",
            CliUsageReason::InvalidArtifactFormat => "invalid_artifact_format",
            CliUsageReason::InvalidSha256 => "invalid_sha256",
        }
    }
}

/// Closed `reason` enum for `E_IO_ERROR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IoErrorReason {
    NulInPath,
    NotRegularFile,
    SameAsInput,
    OpenFailed,
    ReadFailed,
    WriteFailed,
    RenameFailed,
}

impl IoErrorReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            IoErrorReason::NulInPath => "nul_in_path",
            IoErrorReason::NotRegularFile => "not_regular_file",
            IoErrorReason::SameAsInput => "same_as_input",
            IoErrorReason::OpenFailed => "open_failed",
            IoErrorReason::ReadFailed => "read_failed",
            IoErrorReason::WriteFailed => "write_failed",
            IoErrorReason::RenameFailed => "rename_failed",
        }
    }
}

/// Closed `resource` enum for `E_LIMIT_EXCEEDED`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitResource {
    PlanBytes,
    PlanLines,
    InventoryBytes,
    CompiledBytes,
    JsonDepth,
    JsonNodes,
    JsonObjectKeys,
    Shards,
    Rules,
    GlobRules,
    Tensors,
    ReshardSlices,
    OutputBytes,
    OutputJsonNodes,
    CastNodes,
    CastEdges,
    CastPaths,
    CastPathLen,
    CastPlacements,
    BinaryBytes,
}

impl LimitResource {
    pub const fn as_str(self) -> &'static str {
        match self {
            LimitResource::PlanBytes => "plan_bytes",
            LimitResource::PlanLines => "plan_lines",
            LimitResource::InventoryBytes => "inventory_bytes",
            LimitResource::CompiledBytes => "compiled_bytes",
            LimitResource::JsonDepth => "json_depth",
            LimitResource::JsonNodes => "json_nodes",
            LimitResource::JsonObjectKeys => "json_object_keys",
            LimitResource::Shards => "shards",
            LimitResource::Rules => "rules",
            LimitResource::GlobRules => "glob_rules",
            LimitResource::Tensors => "tensors",
            LimitResource::ReshardSlices => "reshard_slices",
            LimitResource::OutputBytes => "output_bytes",
            LimitResource::OutputJsonNodes => "output_json_nodes",
            LimitResource::CastNodes => "cast_nodes",
            LimitResource::CastEdges => "cast_edges",
            LimitResource::CastPaths => "cast_paths",
            LimitResource::CastPathLen => "cast_path_len",
            LimitResource::CastPlacements => "cast_placements",
            LimitResource::BinaryBytes => "binary_bytes",
        }
    }
}

/// Closed `reason` enum for `E_PLAN_SYNTAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanSyntaxReason {
    InvalidByte,
    InvalidSectionOrder,
    DuplicateKey,
    UnknownKey,
    MissingRequiredKey,
    InvalidInteger,
    InvalidIdentifier,
    TooManyWildcards,
    UnexpectedEof,
    UnexpectedToken,
}

impl PlanSyntaxReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            PlanSyntaxReason::InvalidByte => "invalid_byte",
            PlanSyntaxReason::InvalidSectionOrder => "invalid_section_order",
            PlanSyntaxReason::DuplicateKey => "duplicate_key",
            PlanSyntaxReason::UnknownKey => "unknown_key",
            PlanSyntaxReason::MissingRequiredKey => "missing_required_key",
            PlanSyntaxReason::InvalidInteger => "invalid_integer",
            PlanSyntaxReason::InvalidIdentifier => "invalid_identifier",
            PlanSyntaxReason::TooManyWildcards => "too_many_wildcards",
            PlanSyntaxReason::UnexpectedEof => "unexpected_eof",
            PlanSyntaxReason::UnexpectedToken => "unexpected_token",
        }
    }
}

/// Closed `reason` enum for `E_INVENTORY_SYNTAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InventorySyntaxReason {
    InvalidUtf8,
    InvalidJson,
    DuplicateKey,
    UnknownKey,
    MissingKey,
    InvalidType,
    InvalidInteger,
    InvalidIdentifier,
    InvalidByte,
    InvalidHeader,
    InvalidColumns,
}

impl InventorySyntaxReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            InventorySyntaxReason::InvalidUtf8 => "invalid_utf8",
            InventorySyntaxReason::InvalidJson => "invalid_json",
            InventorySyntaxReason::DuplicateKey => "duplicate_key",
            InventorySyntaxReason::UnknownKey => "unknown_key",
            InventorySyntaxReason::MissingKey => "missing_key",
            InventorySyntaxReason::InvalidType => "invalid_type",
            InventorySyntaxReason::InvalidInteger => "invalid_integer",
            InventorySyntaxReason::InvalidIdentifier => "invalid_identifier",
            InventorySyntaxReason::InvalidByte => "invalid_byte",
            InventorySyntaxReason::InvalidHeader => "invalid_header",
            InventorySyntaxReason::InvalidColumns => "invalid_columns",
        }
    }
}

/// Closed `reason` enum for `E_COMPILED_JSON_SYNTAX`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompiledJsonSyntaxReason {
    InvalidUtf8,
    InvalidJson,
    DuplicateKey,
    UnknownKey,
    MissingKey,
    InvalidType,
    InvalidInteger,
    InvalidIdentifier,
}

impl CompiledJsonSyntaxReason {
    pub const fn as_str(self) -> &'static str {
        match self {
            CompiledJsonSyntaxReason::InvalidUtf8 => "invalid_utf8",
            CompiledJsonSyntaxReason::InvalidJson => "invalid_json",
            CompiledJsonSyntaxReason::DuplicateKey => "duplicate_key",
            CompiledJsonSyntaxReason::UnknownKey => "unknown_key",
            CompiledJsonSyntaxReason::MissingKey => "missing_key",
            CompiledJsonSyntaxReason::InvalidType => "invalid_type",
            CompiledJsonSyntaxReason::InvalidInteger => "invalid_integer",
            CompiledJsonSyntaxReason::InvalidIdentifier => "invalid_identifier",
        }
    }
}

/// Closed `check` enum for `E_VERIFY_MISMATCH` (`O1..O12`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyCheck {
    SchemaShardSet,
    Bijection,
    RuleMatch,
    CastLegality,
    TensorSizing,
    AlignFloor,
    IntraShardOrder,
    Alignment,
    MinimalPadding,
    ContiguousPartition,
    ShardConservation,
    SummaryConservation,
    ReshardTopology,
    ReshardConservation,
    ReshardExpertRouting,
    CastGraphDag,
    CastGraphSynthesis,
    CastGraphOverheadProof,
    AuditConfig,
}

impl VerifyCheck {
    pub const fn as_str(self) -> &'static str {
        match self {
            VerifyCheck::SchemaShardSet => "schema_shard_set",
            VerifyCheck::Bijection => "bijection",
            VerifyCheck::RuleMatch => "rule_match",
            VerifyCheck::CastLegality => "cast_legality",
            VerifyCheck::TensorSizing => "tensor_sizing",
            VerifyCheck::AlignFloor => "align_floor",
            VerifyCheck::IntraShardOrder => "intra_shard_order",
            VerifyCheck::Alignment => "alignment",
            VerifyCheck::MinimalPadding => "minimal_padding",
            VerifyCheck::ContiguousPartition => "contiguous_partition",
            VerifyCheck::ShardConservation => "shard_conservation",
            VerifyCheck::SummaryConservation => "summary_conservation",
            VerifyCheck::ReshardTopology => "reshard_topology",
            VerifyCheck::ReshardConservation => "reshard_conservation",
            VerifyCheck::ReshardExpertRouting => "reshard_expert_routing",
            VerifyCheck::CastGraphDag => "cast_graph_dag",
            VerifyCheck::CastGraphSynthesis => "cast_graph_synthesis",
            VerifyCheck::CastGraphOverheadProof => "cast_graph_overhead_proof",
            VerifyCheck::AuditConfig => "audit_config",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContextValue {
    Str(String),
    U64(u64),
    U64List(Vec<u64>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompileError {
    pub code: ErrorCode,
    pub stage: ErrorStage,
    pub message: String,
    pub context: Vec<(&'static str, ContextValue)>,
}

impl CompileError {
    pub fn new(
        code: ErrorCode,
        stage: ErrorStage,
        message: impl Into<String>,
        context: Vec<(&'static str, ContextValue)>,
    ) -> Self {
        Self {
            code,
            stage,
            message: message.into(),
            context,
        }
    }

    pub const fn exit_code(&self) -> u8 {
        self.code.exit_code()
    }
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} ({}): {}",
            self.code.as_str(),
            self.stage.as_str(),
            self.message
        )
    }
}

impl std::error::Error for CompileError {}

#[cfg(feature = "mutants")]
pub(crate) fn is_mutant(tag: &str) -> bool {
    std::env::var("CPD_TEST_MUTANT").ok().as_deref() == Some(tag)
}
