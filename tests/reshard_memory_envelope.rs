#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::sync::Mutex;

static HEAVY_LOCK: Mutex<()> = Mutex::new(());

use checkpoint_plan_dsl::limits::{
    MAX_COMPILED_BYTES, MAX_JSON_NODES, MAX_RESHARD_SLICES, MAX_TENSORS, MAX_TENSOR_NAME_LEN,
};
use checkpoint_plan_dsl::{
    compile_reshard_bytes, render_reshard_plan_json_checked, verify_compiled_reshard_bytes,
    ContextValue, ErrorCode, ErrorStage, InventoryFormat,
};

#[cfg(target_os = "linux")]
fn read_linux_vm_hwm_kib() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let num = rest.split_whitespace().next()?;
            return num.parse::<u64>().ok();
        }
    }
    None
}

#[test]
fn hostile_65536_tensors_x_1024_ranks_fails_before_slice_allocation_under_256_mib() {
    let _guard = HEAVY_LOCK.lock().unwrap();
    // 65,536 tensors replicated across 1,024 ranks implies 67,108,864 slices.
    // The compiler must reject via checked slice counting before allocating any slice.
    let spec = "\
version 1
topology pp=1 tp=32 ep=32
default align=64 budget=18446744073709551615
reshard prefix:t pp=0 strategy=replicate
";
    let mut inv = String::with_capacity(32 + MAX_TENSORS * 14);
    inv.push_str("name\tdtype\tshape\n");
    for i in 0..MAX_TENSORS {
        let _ = writeln!(inv, "t{i:05}\tu8\t1");
    }

    let err = compile_reshard_bytes(spec.as_bytes(), inv.as_bytes(), InventoryFormat::Tsv)
        .expect_err("65,536 x 1,024 must fail with reshard_slices cap");
    assert_eq!(err.code, ErrorCode::LimitExceeded);
    assert_eq!(err.stage, ErrorStage::Reshard);
    assert_eq!(
        err.context,
        vec![
            ("resource", ContextValue::Str("reshard_slices".to_string())),
            ("limit", ContextValue::U64(MAX_RESHARD_SLICES as u64)),
        ]
    );

    #[cfg(target_os = "linux")]
    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        assert!(
            hwm_kib < 256 * 1024,
            "peak RSS VmHWM {hwm_kib} KiB exceeded 256 MiB ceiling on hostile reshard cap"
        );
    }
}

#[test]
fn worst_case_32768_slice_closure_256b_names_rank8_20digit_offsets_under_256_mib() {
    let _guard = HEAVY_LOCK.lock().unwrap();
    // True worst-case closure test:
    // - 32,768 slices (MAX_RESHARD_SLICES)
    // - 256-byte source tensor names (MAX_TENSOR_NAME_LEN -> 277-byte slice_name)
    // - rank-8 shapes
    // - 20-digit offset_bytes, end_bytes, total_bytes, and budget_bytes
    let spec = "\
version 1
topology pp=1 tp=1 ep=1
default align=4096 end_align=4096 header=0 budget=18446744073709551615 order=name_asc
reshard prefix:w pp=0 strategy=tp_split axis=0 div=even
";
    let pad_prefix = "w".repeat(MAX_TENSOR_NAME_LEN - 6); // 250 + '_' + 5 digits = 256 bytes
    let mut inv = String::with_capacity(32 + MAX_RESHARD_SLICES * 290);
    inv.push_str("name\tdtype\tshape\n");
    // First tensor sets byte cursor to 10^19 (20 digits) so every subsequent slice carries 20-digit offsets.
    let _ = writeln!(
        inv,
        "{pad_prefix}_00000\tu8\t10000000000000000000x1x1x1x1x1x1x1"
    );
    for i in 1..MAX_RESHARD_SLICES {
        let _ = writeln!(inv, "{pad_prefix}_{i:05}\tu8\t4096x1x1x1x1x1x1x1");
    }

    let compiled = compile_reshard_bytes(spec.as_bytes(), inv.as_bytes(), InventoryFormat::Tsv)
        .expect("worst-case 32,768-slice reshard must compile");
    assert_eq!(compiled.summary.slice_count, MAX_RESHARD_SLICES as u64);
    assert_eq!(compiled.shards[0].slices[0].source_tensor.len(), 256);
    assert_eq!(compiled.shards[0].slices[0].slice_name.len(), 277);
    assert_eq!(
        compiled.shards[0].slices[1].offset_bytes,
        10_000_000_000_000_000_000
    );
    assert!(compiled.summary.total_plan_bytes >= 10_000_000_000_000_000_000);

    let json = render_reshard_plan_json_checked(&compiled)
        .expect("worst-case 32,768-slice JSON must pass output caps");
    assert!(
        json.len() <= MAX_COMPILED_BYTES,
        "rendered bytes {} exceeded MAX_COMPILED_BYTES",
        json.len()
    );
    drop(compiled);

    // Consumer closure: verify-reshard must accept the exact rendered artifact under consumer caps
    let receipt = verify_compiled_reshard_bytes(
        spec.as_bytes(),
        inv.as_bytes(),
        InventoryFormat::Tsv,
        json.as_bytes(),
    )
    .expect("verify-reshard must accept worst-case 32,768-slice output");
    assert_eq!(receipt.status, "ok");
    assert_eq!(receipt.verified_slices, MAX_RESHARD_SLICES as u64);
    let _ = MAX_JSON_NODES;

    #[cfg(target_os = "linux")]
    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        assert!(
            hwm_kib < 256 * 1024,
            "peak RSS VmHWM {hwm_kib} KiB exceeded 256 MiB ceiling on worst-case reshard closure"
        );
    }
}
