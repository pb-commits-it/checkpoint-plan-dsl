#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::sync::Mutex;

use checkpoint_plan_dsl::limits::{MAX_COMPILED_BYTES, MAX_TENSORS};
use checkpoint_plan_dsl::{
    compile_plan_bytes, diff_compiled_plans, parse_compiled_plan_for_diff,
    render_plan_diff_json_checked, render_plan_json, InventoryFormat, MigrationCostParams,
};

static HEAVY_LOCK: Mutex<()> = Mutex::new(());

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
fn maximal_65536_tensor_diff_sequential_decode_drop_under_256_mib() {
    let _guard = HEAVY_LOCK.lock().unwrap();

    let plan_old_src = "\
version 1
default align=64 end_align=64 header=0 budget=18446744073709551615 order=name_asc
shard s0
shard s1
assign prefix:a shard=s0
assign prefix:b shard=s1
";
    let plan_new_src = "\
version 1
default align=64 end_align=64 header=0 budget=18446744073709551615 order=name_asc
shard s0
shard s1
assign prefix:a shard=s0
assign prefix:b shard=s1 align=128
";

    // Build 65,536-tensor inventory (~1 MiB TSV)
    let mut inv = String::with_capacity(32 + MAX_TENSORS * 16);
    inv.push_str("name\tdtype\tshape\n");
    for i in 0..(MAX_TENSORS / 2) {
        let _ = writeln!(inv, "a{i:05}\tu8\t8");
    }
    for i in 0..(MAX_TENSORS / 2) {
        let _ = writeln!(inv, "b{i:05}\tu8\t8");
    }

    // Sequential compile -> render -> parse -> drop JSON bytes (mirrors CLI pipeline)
    let old_plan = {
        let compiled = compile_plan_bytes(
            plan_old_src.as_bytes(),
            inv.as_bytes(),
            InventoryFormat::Tsv,
        )
        .expect("compile old 65,536-tensor plan");
        let json = render_plan_json(&compiled);
        drop(compiled);
        assert!(json.len() <= MAX_COMPILED_BYTES);
        parse_compiled_plan_for_diff(json.as_bytes()).expect("parse old plan JSON")
    };
    let new_plan = {
        let compiled = compile_plan_bytes(
            plan_new_src.as_bytes(),
            inv.as_bytes(),
            InventoryFormat::Tsv,
        )
        .expect("compile new 65,536-tensor plan");
        let json = render_plan_json(&compiled);
        drop(compiled);
        assert!(json.len() <= MAX_COMPILED_BYTES);
        parse_compiled_plan_for_diff(json.as_bytes()).expect("parse new plan JSON")
    };
    drop(inv);

    let diff = diff_compiled_plans(&old_plan, &new_plan, &MigrationCostParams::default(), true)
        .expect("diff two maximal 65,536-tensor plans");
    drop(old_plan);
    drop(new_plan);

    assert_eq!(diff.summary.old_tensor_count, MAX_TENSORS as u64);
    assert_eq!(diff.summary.new_tensor_count, MAX_TENSORS as u64);
    assert_eq!(diff.summary.reusable_shards, 1);
    assert_eq!(diff.summary.rewritten_shards, 1);
    assert_eq!(diff.summary.identical_tensors, (MAX_TENSORS / 2) as u64);
    assert_eq!(
        diff.summary.offset_shifted_tensors,
        (MAX_TENSORS / 2) as u64
    );

    let diff_json = render_plan_diff_json_checked(&diff).expect("render maximal diff JSON");
    assert!(
        diff_json.len() <= MAX_COMPILED_BYTES,
        "rendered diff JSON {} exceeded 64 MiB",
        diff_json.len()
    );
    drop(diff);
    drop(diff_json);

    #[cfg(target_os = "linux")]
    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        assert!(
            hwm_kib < 256 * 1024,
            "peak RSS VmHWM {hwm_kib} KiB exceeded 256 MiB ceiling on maximal diff"
        );
    }
}
