use std::collections::{BTreeMap, BTreeSet};

use crate::compiler::align_up_checked;
use crate::limits::{MAX_ALIGN_BYTES, MAX_SHARDS};
use crate::model::{
    CompileError, CompiledPlan, ContextValue, ErrorCode, ErrorStage, LimitResource,
    MigrationCostParams, PlanDiff, PlanDiffSummary, ShardDiffEntry, ShardDiffStatus, ShardLayout,
    TensorDiffEntry, TensorDiffKind, TensorPlacement,
};

/// Overflow-free ceiling division for non-zero `d`.
fn ceil_div_u64(n: u64, d: u64) -> u64 {
    debug_assert!(d > 0);
    if n == 0 {
        0
    } else {
        (n - 1) / d + 1
    }
}

/// Computes the block-aligned I/O extent `[floor(offset/bs)*bs, ceil(end/bs)*bs)` in bytes.
///
/// Returns `None` if `block_size` is not a power of two, if `offset > end`, or if rounding
/// `end` up to a multiple of `block_size` overflows `u64`.
pub fn aligned_extent_bytes_checked(offset: u64, end: u64, block_size: u64) -> Option<u64> {
    if block_size == 0 || !block_size.is_power_of_two() || offset > end {
        return None;
    }
    if offset == end {
        return Some(0);
    }
    let aligned_start = offset & !(block_size - 1);
    let (aligned_end, _) = align_up_checked(end, block_size)?;
    aligned_end.checked_sub(aligned_start)
}

fn diff_overflow(operation: &'static str) -> CompileError {
    CompileError::new(
        ErrorCode::IntOverflow,
        ErrorStage::Diff,
        format!("plan diff arithmetic overflow during {operation}"),
        vec![("operation", ContextValue::Str(operation.to_string()))],
    )
}

fn cost_units_checked(
    aligned_read: u64,
    aligned_write: u64,
    cast_in: u64,
    cast_out: u64,
    cross_shard: u64,
    params: &MigrationCostParams,
) -> Result<u64, CompileError> {
    let read_term = ceil_div_u64(aligned_read, 1024)
        .checked_mul(params.read_cost_per_kib)
        .ok_or_else(|| diff_overflow("diff_cost_units"))?;
    let write_term = ceil_div_u64(aligned_write, 1024)
        .checked_mul(params.write_cost_per_kib)
        .ok_or_else(|| diff_overflow("diff_cost_units"))?;
    let cast_total = cast_in
        .checked_add(cast_out)
        .ok_or_else(|| diff_overflow("diff_cost_units"))?;
    let cast_term = ceil_div_u64(cast_total, 1024)
        .checked_mul(params.cast_cost_per_kib)
        .ok_or_else(|| diff_overflow("diff_cost_units"))?;
    let cross_term = ceil_div_u64(cross_shard, 1024)
        .checked_mul(params.cross_shard_cost_per_kib)
        .ok_or_else(|| diff_overflow("diff_cost_units"))?;

    read_term
        .checked_add(write_term)
        .and_then(|x| x.checked_add(cast_term))
        .and_then(|x| x.checked_add(cross_term))
        .ok_or_else(|| diff_overflow("diff_cost_units"))
}

pub(crate) fn sanity_check_plan_for_diff(plan: &CompiledPlan) -> Result<(), CompileError> {
    if plan.shards.len() > MAX_SHARDS {
        return Err(CompileError::new(
            ErrorCode::LimitExceeded,
            ErrorStage::Diff,
            format!(
                "diff input exceeded shards limit of {MAX_SHARDS} (got {})",
                plan.shards.len()
            ),
            vec![
                (
                    "resource",
                    ContextValue::Str(LimitResource::Shards.as_str().to_string()),
                ),
                ("limit", ContextValue::U64(MAX_SHARDS as u64)),
            ],
        ));
    }

    let mut seen_shards: BTreeSet<&str> = BTreeSet::new();
    let mut seen_tensors: BTreeSet<&str> = BTreeSet::new();

    for shard in &plan.shards {
        if !seen_shards.insert(shard.shard_id.as_str()) {
            return Err(CompileError::new(
                ErrorCode::DuplicateShard,
                ErrorStage::Diff,
                format!("duplicate shard_id '{}' in diff input", shard.shard_id),
                vec![("shard_id", ContextValue::Str(shard.shard_id.clone()))],
            ));
        }
        for t in &shard.tensors {
            if !seen_tensors.insert(t.name.as_str()) {
                return Err(CompileError::new(
                    ErrorCode::DuplicateTensor,
                    ErrorStage::Diff,
                    format!("duplicate tensor '{}' in diff input", t.name),
                    vec![("tensor", ContextValue::Str(t.name.clone()))],
                ));
            }
            if t.offset_bytes > t.end_bytes {
                return Err(CompileError::new(
                    ErrorCode::InvalidCostParam,
                    ErrorStage::Diff,
                    format!(
                        "tensor '{}' has invalid byte interval [{}..{})",
                        t.name, t.offset_bytes, t.end_bytes
                    ),
                    vec![("param", ContextValue::Str("tensor_extent".to_string()))],
                ));
            }
        }
    }

    Ok(())
}

fn shards_byte_identical(old: &ShardLayout, new: &ShardLayout) -> bool {
    if old.align_bytes != new.align_bytes
        || old.end_align_bytes != new.end_align_bytes
        || old.header_bytes != new.header_bytes
        || old.order != new.order
        || old.total_bytes != new.total_bytes
        || old.tail_pad_bytes != new.tail_pad_bytes
        || old.tensors.len() != new.tensors.len()
    {
        return false;
    }
    old.tensors.iter().zip(new.tensors.iter()).all(|(a, b)| {
        a.name == b.name
            && a.src_dtype == b.src_dtype
            && a.dst_dtype == b.dst_dtype
            && a.cast_applied == b.cast_applied
            && a.shape == b.shape
            && a.elem_count == b.elem_count
            && a.src_bytes == b.src_bytes
            && a.dst_bytes == b.dst_bytes
            && a.align_bytes == b.align_bytes
            && a.pad_before_bytes == b.pad_before_bytes
            && a.offset_bytes == b.offset_bytes
            && a.end_bytes == b.end_bytes
    })
}

pub fn diff_compiled_plans(
    old: &CompiledPlan,
    new: &CompiledPlan,
    params: &MigrationCostParams,
    require_same_tensors: bool,
) -> Result<PlanDiff, CompileError> {
    if !(1..=MAX_ALIGN_BYTES).contains(&params.block_size) || !params.block_size.is_power_of_two() {
        return Err(CompileError::new(
            ErrorCode::InvalidCostParam,
            ErrorStage::Diff,
            format!(
                "invalid --block-size {} (must be a power of two in 1..={MAX_ALIGN_BYTES})",
                params.block_size
            ),
            vec![("param", ContextValue::Str("block_size".to_string()))],
        ));
    }

    sanity_check_plan_for_diff(old)?;
    sanity_check_plan_for_diff(new)?;

    let mut old_shards: BTreeMap<&str, &ShardLayout> = BTreeMap::new();
    let mut old_tensors: BTreeMap<&str, (&str, &TensorPlacement)> = BTreeMap::new();
    let mut old_total_plan_bytes: u64 = 0;

    for s in &old.shards {
        old_shards.insert(s.shard_id.as_str(), s);
        old_total_plan_bytes = old_total_plan_bytes
            .checked_add(s.total_bytes)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;
        for t in &s.tensors {
            old_tensors.insert(t.name.as_str(), (s.shard_id.as_str(), t));
        }
    }

    let mut new_shards: BTreeMap<&str, &ShardLayout> = BTreeMap::new();
    let mut new_tensors: BTreeMap<&str, (&str, &TensorPlacement)> = BTreeMap::new();
    let mut new_total_plan_bytes: u64 = 0;

    for s in &new.shards {
        new_shards.insert(s.shard_id.as_str(), s);
        new_total_plan_bytes = new_total_plan_bytes
            .checked_add(s.total_bytes)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;
        for t in &s.tensors {
            new_tensors.insert(t.name.as_str(), (s.shard_id.as_str(), t));
        }
    }

    // 1. Per-shard diff & reusability detection
    let mut all_shard_ids: BTreeSet<&str> = BTreeSet::new();
    all_shard_ids.extend(old_shards.keys().copied());
    all_shard_ids.extend(new_shards.keys().copied());

    let mut shard_entries: Vec<ShardDiffEntry> = Vec::with_capacity(all_shard_ids.len());
    let mut shard_unchanged: BTreeMap<&str, bool> = BTreeMap::new();
    let mut reusable_shards: u64 = 0;
    let mut rewritten_shards: u64 = 0;
    let mut removed_shards: u64 = 0;
    let mut total_growth_bytes: u64 = 0;
    let mut total_shrink_bytes: u64 = 0;

    for sid in all_shard_ids {
        let o = old_shards.get(sid).copied();
        let n = new_shards.get(sid).copied();
        let (status, reusable) = match (o, n) {
            (Some(os), Some(ns)) => {
                if shards_byte_identical(os, ns) {
                    reusable_shards += 1;
                    (ShardDiffStatus::Unchanged, true)
                } else {
                    rewritten_shards += 1;
                    (ShardDiffStatus::Modified, false)
                }
            }
            (None, Some(_)) => {
                rewritten_shards += 1;
                (ShardDiffStatus::Added, false)
            }
            (Some(_), None) => {
                removed_shards += 1;
                (ShardDiffStatus::Removed, false)
            }
            (None, None) => unreachable!(),
        };
        shard_unchanged.insert(sid, reusable);

        let old_b = o.map_or(0, |s| s.total_bytes);
        let new_b = n.map_or(0, |s| s.total_bytes);
        let growth = new_b.saturating_sub(old_b);
        let shrink = old_b.saturating_sub(new_b);
        total_growth_bytes = total_growth_bytes
            .checked_add(growth)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;
        total_shrink_bytes = total_shrink_bytes
            .checked_add(shrink)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;

        shard_entries.push(ShardDiffEntry {
            shard_id: sid.to_string(),
            status,
            reusable,
            old_total_bytes: old_b,
            new_total_bytes: new_b,
            growth_bytes: growth,
            shrink_bytes: shrink,
            old_tensor_count: o.map_or(0, |s| s.tensors.len() as u64),
            new_tensor_count: n.map_or(0, |s| s.tensors.len() as u64),
        });
    }

    // 2. Per-tensor precedence-ordered classification & checked aligned I/O cost
    let mut all_tensor_names: BTreeSet<&str> = BTreeSet::new();
    all_tensor_names.extend(old_tensors.keys().copied());
    all_tensor_names.extend(new_tensors.keys().copied());

    let mut tensor_entries: Vec<TensorDiffEntry> = Vec::with_capacity(all_tensor_names.len());
    let mut identical_tensors = 0u64;
    let mut offset_shifted_tensors = 0u64;
    let mut moved_shard_tensors = 0u64;
    let mut recasted_in_shard_tensors = 0u64;
    let mut moved_and_recasted_tensors = 0u64;
    let mut reshaped_tensors = 0u64;
    let mut added_tensors = 0u64;
    let mut removed_tensors = 0u64;

    let mut total_aligned_read_bytes = 0u64;
    let mut total_aligned_write_bytes = 0u64;
    let mut total_read_blocks = 0u64;
    let mut total_write_blocks = 0u64;
    let mut total_cast_in_bytes = 0u64;
    let mut total_cast_out_bytes = 0u64;
    let mut total_cross_shard_bytes = 0u64;
    let mut total_reclaimed_bytes = 0u64;

    let bs = params.block_size;

    for tname in all_tensor_names {
        let o = old_tensors.get(tname).copied();
        let n = new_tensors.get(tname).copied();

        let (
            kind,
            old_shard,
            new_shard,
            old_dtype,
            new_dtype,
            old_dst_bytes,
            new_dst_bytes,
            aligned_read_bytes,
            aligned_write_bytes,
            cast_in_bytes,
            cast_out_bytes,
            cross_shard_bytes,
            reclaimed_bytes,
            shard_rewritten,
        ) = match (o, n) {
            // Precedence 1: Added
            (None, Some((nsid, nt))) => {
                added_tensors += 1;
                let aw = aligned_extent_bytes_checked(nt.offset_bytes, nt.end_bytes, bs)
                    .ok_or_else(|| diff_overflow("aligned_io_extent"))?;
                (
                    TensorDiffKind::Added,
                    None,
                    Some(nsid.to_string()),
                    None,
                    Some(nt.dst_dtype),
                    0,
                    nt.dst_bytes,
                    0,
                    aw,
                    0,
                    0,
                    0,
                    0,
                    true,
                )
            }
            // Precedence 2: Removed
            (Some((osid, ot)), None) => {
                removed_tensors += 1;
                (
                    TensorDiffKind::Removed,
                    Some(osid.to_string()),
                    None,
                    Some(ot.dst_dtype),
                    None,
                    ot.dst_bytes,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    ot.dst_bytes,
                    false,
                )
            }
            // Present in both old and new
            (Some((osid, ot)), Some((nsid, nt))) => {
                let shard_moved = osid != nsid;
                let dtype_changed = ot.dst_dtype != nt.dst_dtype
                    || ot.src_dtype != nt.src_dtype
                    || ot.cast_applied != nt.cast_applied;
                let layout_changed = (
                    ot.offset_bytes,
                    ot.end_bytes,
                    ot.align_bytes,
                    ot.pad_before_bytes,
                    ot.dst_bytes,
                    ot.src_bytes,
                    ot.elem_count,
                ) != (
                    nt.offset_bytes,
                    nt.end_bytes,
                    nt.align_bytes,
                    nt.pad_before_bytes,
                    nt.dst_bytes,
                    nt.src_bytes,
                    nt.elem_count,
                );
                let target_unchanged = *shard_unchanged.get(nsid).unwrap_or(&false);

                let (kind, need_io, ci, co, xs, rewritten) = if ot.shape != nt.shape {
                    // Precedence 3: Reshaped
                    reshaped_tensors += 1;
                    let (ci, co) = if dtype_changed {
                        (ot.dst_bytes, nt.dst_bytes)
                    } else {
                        (0, 0)
                    };
                    let xs = if shard_moved { nt.dst_bytes } else { 0 };
                    (TensorDiffKind::Reshaped, true, ci, co, xs, true)
                } else if shard_moved && dtype_changed {
                    // Precedence 4: MovedAndRecasted
                    moved_and_recasted_tensors += 1;
                    (
                        TensorDiffKind::MovedAndRecasted,
                        true,
                        ot.dst_bytes,
                        nt.dst_bytes,
                        nt.dst_bytes,
                        true,
                    )
                } else if shard_moved {
                    // Precedence 5: MovedShard
                    moved_shard_tensors += 1;
                    (TensorDiffKind::MovedShard, true, 0, 0, nt.dst_bytes, true)
                } else if dtype_changed {
                    // Precedence 6: RecastedInShard
                    recasted_in_shard_tensors += 1;
                    (
                        TensorDiffKind::RecastedInShard,
                        true,
                        ot.dst_bytes,
                        nt.dst_bytes,
                        0,
                        true,
                    )
                } else if layout_changed {
                    // Precedence 7: OffsetShifted
                    offset_shifted_tensors += 1;
                    (TensorDiffKind::OffsetShifted, true, 0, 0, 0, true)
                } else {
                    // Precedence 8: Identical
                    identical_tensors += 1;
                    if target_unchanged {
                        (TensorDiffKind::Identical, false, 0, 0, 0, false)
                    } else {
                        (TensorDiffKind::Identical, true, 0, 0, 0, true)
                    }
                };

                let (ar, aw) = if need_io {
                    let ar = aligned_extent_bytes_checked(ot.offset_bytes, ot.end_bytes, bs)
                        .ok_or_else(|| diff_overflow("aligned_io_extent"))?;
                    let aw = aligned_extent_bytes_checked(nt.offset_bytes, nt.end_bytes, bs)
                        .ok_or_else(|| diff_overflow("aligned_io_extent"))?;
                    (ar, aw)
                } else {
                    (0, 0)
                };

                (
                    kind,
                    Some(osid.to_string()),
                    Some(nsid.to_string()),
                    Some(ot.dst_dtype),
                    Some(nt.dst_dtype),
                    ot.dst_bytes,
                    nt.dst_bytes,
                    ar,
                    aw,
                    ci,
                    co,
                    xs,
                    0,
                    rewritten,
                )
            }
            (None, None) => unreachable!(),
        };

        let read_blocks = aligned_read_bytes / bs;
        let write_blocks = aligned_write_bytes / bs;
        let entry_cost = cost_units_checked(
            aligned_read_bytes,
            aligned_write_bytes,
            cast_in_bytes,
            cast_out_bytes,
            cross_shard_bytes,
            params,
        )?;

        total_aligned_read_bytes = total_aligned_read_bytes
            .checked_add(aligned_read_bytes)
            .ok_or_else(|| diff_overflow("aligned_io_extent"))?;
        total_aligned_write_bytes = total_aligned_write_bytes
            .checked_add(aligned_write_bytes)
            .ok_or_else(|| diff_overflow("aligned_io_extent"))?;
        total_read_blocks = total_read_blocks
            .checked_add(read_blocks)
            .ok_or_else(|| diff_overflow("aligned_io_extent"))?;
        total_write_blocks = total_write_blocks
            .checked_add(write_blocks)
            .ok_or_else(|| diff_overflow("aligned_io_extent"))?;
        total_cast_in_bytes = total_cast_in_bytes
            .checked_add(cast_in_bytes)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;
        total_cast_out_bytes = total_cast_out_bytes
            .checked_add(cast_out_bytes)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;
        total_cross_shard_bytes = total_cross_shard_bytes
            .checked_add(cross_shard_bytes)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;
        total_reclaimed_bytes = total_reclaimed_bytes
            .checked_add(reclaimed_bytes)
            .ok_or_else(|| diff_overflow("diff_cost_units"))?;

        tensor_entries.push(TensorDiffEntry {
            name: tname.to_string(),
            kind,
            old_shard,
            new_shard,
            old_dtype,
            new_dtype,
            old_dst_bytes,
            new_dst_bytes,
            aligned_read_bytes,
            aligned_write_bytes,
            read_blocks,
            write_blocks,
            cast_in_bytes,
            cast_out_bytes,
            cross_shard_bytes,
            reclaimed_bytes,
            shard_rewritten,
            estimated_cost_units: entry_cost,
        });
    }

    if require_same_tensors && (added_tensors > 0 || removed_tensors > 0) {
        return Err(CompileError::new(
            ErrorCode::DiffTensorSetMismatch,
            ErrorStage::Diff,
            format!(
                "tensor sets differ under --require-same-tensors (added={added_tensors}, removed={removed_tensors})"
            ),
            vec![
                ("added", ContextValue::U64(added_tensors)),
                ("removed", ContextValue::U64(removed_tensors)),
            ],
        ));
    }

    let estimated_cost_units = cost_units_checked(
        total_aligned_read_bytes,
        total_aligned_write_bytes,
        total_cast_in_bytes,
        total_cast_out_bytes,
        total_cross_shard_bytes,
        params,
    )?;

    Ok(PlanDiff {
        schema_version: 1,
        cost_params: *params,
        summary: PlanDiffSummary {
            old_shard_count: old.shards.len() as u64,
            new_shard_count: new.shards.len() as u64,
            reusable_shards,
            rewritten_shards,
            removed_shards,
            old_tensor_count: old_tensors.len() as u64,
            new_tensor_count: new_tensors.len() as u64,
            identical_tensors,
            offset_shifted_tensors,
            moved_shard_tensors,
            recasted_in_shard_tensors,
            moved_and_recasted_tensors,
            reshaped_tensors,
            added_tensors,
            removed_tensors,
            old_total_plan_bytes,
            new_total_plan_bytes,
            total_growth_bytes,
            total_shrink_bytes,
            total_aligned_read_bytes,
            total_aligned_write_bytes,
            total_read_blocks,
            total_write_blocks,
            total_cast_in_bytes,
            total_cast_out_bytes,
            total_cross_shard_bytes,
            total_reclaimed_bytes,
            estimated_cost_units,
        },
        shards: shard_entries,
        tensors: tensor_entries,
    })
}
