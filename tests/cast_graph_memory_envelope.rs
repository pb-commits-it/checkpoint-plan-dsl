#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::sync::Mutex;

use checkpoint_plan_dsl::limits::{
    MAX_CAST_PLACEMENTS, MAX_COMPILED_BYTES, MAX_JSON_NODES, MAX_TENSOR_NAME_LEN,
};
use checkpoint_plan_dsl::{
    compile_cast_graph_bytes, render_cast_graph_plan_json_checked,
    verify_compiled_cast_graph_bytes, InventoryFormat,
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
fn worst_case_49152_placement_closure_256b_names_rank8_20digit_offsets_under_256_mib() {
    let _guard = HEAVY_LOCK.lock().unwrap();

    // True worst-case closure test:
    // - 49,152 placements (MAX_CAST_PLACEMENTS): 3 primitive + 16,383 asymmetric quantized x 3
    // - 256-byte source tensor names (synthesizing 264-byte .__scale and 261-byte .__zp)
    // - rank-8 shapes on every primary tensor
    // - 20-digit offset_bytes, end_bytes, total_bytes, and budget_bytes on 49,151 placements
    let graph = "\
version 1
default align=4096 end_align=4096 header=0 budget=18446744073709551615 order=name_asc
node n_f16 repr=f16
node n_f32 repr=f32
node n_bf16 repr=bf16
node n_q4a repr=int4_asym block_size=128 scale_dtype=bf16 zp_dtype=u8
edge n_f16 -> n_f32 kind=promote
edge n_f32 -> n_bf16 kind=narrow
edge n_bf16 -> n_q4a kind=quantize
shard s0
bind prefix:a from=n_f16 to=n_f32 shard=s0
bind prefix:w from=n_f32 to=n_q4a shard=s0
";

    let a_prefix = "a".repeat(MAX_TENSOR_NAME_LEN - 6); // 250 + '_' + 5 digits = 256B
    let w_prefix = "w".repeat(MAX_TENSOR_NAME_LEN - 6);
    let quant_tensors = (MAX_CAST_PLACEMENTS / 3) - 1; // 16,383 * 3 = 49,149 (+ 3 = 49,152)

    let mut inv = String::with_capacity(64 + (quant_tensors + 3) * 290);
    inv.push_str("name\tdtype\tshape\n");
    // Promoted f16 -> f32 yields 10,400,000,000,000,000,000 bytes (20 digits!) so every subsequent
    // placement carries 20-digit offset_bytes and end_bytes.
    let _ = writeln!(
        inv,
        "{a_prefix}_00000\tf16\t2600000000000000000x1x1x1x1x1x1x1"
    );
    let _ = writeln!(inv, "{a_prefix}_00001\tf16\t16x1x1x1x1x1x1x1");
    let _ = writeln!(inv, "{a_prefix}_00002\tf16\t16x1x1x1x1x1x1x1");
    for i in 0..quant_tensors {
        let _ = writeln!(inv, "{w_prefix}_{i:05}\tf32\t256x1x1x1x1x1x1x1");
    }

    let compiled = compile_cast_graph_bytes(graph.as_bytes(), inv.as_bytes(), InventoryFormat::Tsv)
        .expect("worst-case 49,152-placement cast-graph must compile");
    assert_eq!(compiled.summary.placement_count, MAX_CAST_PLACEMENTS as u64);
    assert_eq!(compiled.shards[0].placements[0].name.len(), 256);
    assert!(compiled.shards[0].placements[1].offset_bytes >= 10_000_000_000_000_000_000);
    assert!(compiled.summary.total_plan_bytes >= 10_000_000_000_000_000_000);

    let json = render_cast_graph_plan_json_checked(&compiled)
        .expect("worst-case 49,152-placement JSON must pass output caps");
    assert!(
        json.len() <= MAX_COMPILED_BYTES,
        "rendered bytes {} exceeded MAX_COMPILED_BYTES",
        json.len()
    );
    drop(compiled);

    let receipt = verify_compiled_cast_graph_bytes(
        graph.as_bytes(),
        inv.as_bytes(),
        InventoryFormat::Tsv,
        json.as_bytes(),
    )
    .expect("verify-cast-graph must accept worst-case 49,152-placement artifact");
    assert_eq!(receipt.status, "ok");
    assert_eq!(receipt.verified_placements, MAX_CAST_PLACEMENTS as u64);
    let _ = MAX_JSON_NODES;

    #[cfg(target_os = "linux")]
    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        assert!(
            hwm_kib < 256 * 1024,
            "peak RSS VmHWM {hwm_kib} KiB exceeded 256 MiB ceiling on worst-case cast-graph closure"
        );
    }
}
