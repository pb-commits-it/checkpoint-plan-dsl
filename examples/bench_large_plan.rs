#![forbid(unsafe_code)]

use std::fmt::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use checkpoint_plan_dsl::{
    audit_compiled_plan_bytes, compile_cast_graph_bytes, compile_plan_bytes, compile_reshard_bytes,
    decode_plan_binary, diff_compiled_plans, encode_plan_binary,
    render_cast_graph_plan_json_checked, render_plan_json, render_reshard_plan_json_checked,
    sha256_hex, verify_compiled_cast_graph_bytes, verify_compiled_plan_bytes,
    verify_compiled_reshard_bytes, ArtifactFormat, InventoryFormat, MigrationCostParams,
};

#[derive(Clone, Copy)]
enum BenchScale {
    Small,
    Medium,
    Large,
}

impl BenchScale {
    fn as_str(self) -> &'static str {
        match self {
            BenchScale::Small => "small",
            BenchScale::Medium => "medium",
            BenchScale::Large => "large",
        }
    }

    fn v1_tensors(self) -> usize {
        match self {
            BenchScale::Small => 256,
            BenchScale::Medium => 2_048,
            BenchScale::Large => 16_384,
        }
    }

    fn moe_layers(self) -> usize {
        match self {
            BenchScale::Small => 1,
            BenchScale::Medium => 4,
            BenchScale::Large => 16,
        }
    }

    fn cast_graph_tensors(self) -> usize {
        match self {
            BenchScale::Small => 128,
            BenchScale::Medium => 1_024,
            BenchScale::Large => 4_096,
        }
    }
}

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

#[cfg(not(target_os = "linux"))]
fn read_linux_vm_hwm_kib() -> Option<u64> {
    None
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut scale = BenchScale::Small;
    let mut emit_json = false;
    let mut max_ms: Option<u64> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--scale" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --scale");
                    return ExitCode::from(2);
                };
                scale = match val.as_str() {
                    "small" => BenchScale::Small,
                    "medium" => BenchScale::Medium,
                    "large" => BenchScale::Large,
                    other => {
                        eprintln!("invalid --scale '{other}'; expected small, medium, or large");
                        return ExitCode::from(2);
                    }
                };
            }
            "--json" => {
                emit_json = true;
            }
            "--max-ms" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("missing value for --max-ms");
                    return ExitCode::from(2);
                };
                match val.parse::<u64>() {
                    Ok(v) => max_ms = Some(v),
                    Err(_) => {
                        eprintln!("invalid --max-ms '{val}'");
                        return ExitCode::from(2);
                    }
                }
            }
            other => {
                eprintln!("unknown argument '{other}'");
                return ExitCode::from(2);
            }
        }
        i += 1;
    }

    let total_start = Instant::now();

    // 1. v1 compile + verify benchmark
    let n_v1 = scale.v1_tensors();
    let mut v1_plan_old = String::from(
        "version 1\ndefault align=4096 end_align=4096 header=256 budget=1099511627776 order=size_desc_name_asc\n",
    );
    let mut v1_plan_new = String::from(
        "version 1\ndefault align=4096 end_align=4096 header=256 budget=1099511627776 order=size_desc_name_asc\n",
    );
    for s in 0..8usize {
        let _ = writeln!(v1_plan_old, "shard shard-{s:03}");
        let _ = writeln!(v1_plan_new, "shard shard-{s:03}");
    }
    for s in 0..8usize {
        let _ = writeln!(
            v1_plan_old,
            "assign prefix:s{s:02}. shard=shard-{s:03} cast=bf16"
        );
        if s == 7 {
            let _ = writeln!(
                v1_plan_new,
                "assign prefix:s{s:02}. shard=shard-{s:03} cast=i8"
            );
        } else {
            let _ = writeln!(
                v1_plan_new,
                "assign prefix:s{s:02}. shard=shard-{s:03} cast=bf16"
            );
        }
    }
    let mut v1_inv = String::with_capacity(32 + n_v1 * 32);
    v1_inv.push_str("name\tdtype\tshape\n");
    for idx in 0..n_v1 {
        let s = idx % 8;
        let _ = writeln!(v1_inv, "s{s:02}.layer{idx:05}.weight\tf32\t128x64");
    }

    let t_v1 = Instant::now();
    let compiled_old = compile_plan_bytes(
        v1_plan_old.as_bytes(),
        v1_inv.as_bytes(),
        InventoryFormat::Tsv,
    )
    .expect("v1 compile");
    let v1_json = render_plan_json(&compiled_old);
    let _ = verify_compiled_plan_bytes(
        v1_plan_old.as_bytes(),
        v1_inv.as_bytes(),
        InventoryFormat::Tsv,
        v1_json.as_bytes(),
    )
    .expect("v1 verify");
    let v1_ms = t_v1.elapsed().as_millis() as u64;

    // 2. Reshard (pp=4 tp=4 ep=4 MoE = 64 ranks) + verify-reshard
    let moe_layers = scale.moe_layers();
    let mut reshard_spec = String::from(
        "version 1\ntopology pp=4 tp=4 ep=4\ndefault align=4096 end_align=4096 header=128 budget=1099511627776 order=name_asc\n",
    );
    let mut reshard_inv = String::from("name\tdtype\tshape\n");
    for p in 0..4usize {
        let _ = writeln!(
            reshard_spec,
            "reshard prefix:pp{p}.norm. pp={p} strategy=replicate cast=bf16"
        );
        let _ = writeln!(
            reshard_spec,
            "reshard prefix:pp{p}.attn. pp={p} strategy=tp_split axis=0 div=even cast=bf16"
        );
        let _ = writeln!(
            reshard_spec,
            "reshard prefix:pp{p}.moe. pp={p} strategy=moe_split axis=0 div=balanced experts=8 expert_segment=2 cast=i8"
        );
        for l in 0..moe_layers {
            let _ = writeln!(reshard_inv, "pp{p}.norm.l{l:02}\tf32\t128");
            let _ = writeln!(reshard_inv, "pp{p}.attn.l{l:02}\tf32\t64x64");
            for e in 0..8usize {
                let _ = writeln!(reshard_inv, "pp{p}.moe.{e}.l{l:02}\tbf16\t35x32");
            }
        }
    }

    let t_reshard = Instant::now();
    let reshard_plan = compile_reshard_bytes(
        reshard_spec.as_bytes(),
        reshard_inv.as_bytes(),
        InventoryFormat::Tsv,
    )
    .expect("reshard compile");
    let reshard_slices = reshard_plan.summary.slice_count;
    let reshard_json = render_reshard_plan_json_checked(&reshard_plan).expect("reshard render");
    let _ = verify_compiled_reshard_bytes(
        reshard_spec.as_bytes(),
        reshard_inv.as_bytes(),
        InventoryFormat::Tsv,
        reshard_json.as_bytes(),
    )
    .expect("reshard verify");
    let reshard_ms = t_reshard.elapsed().as_millis() as u64;

    // 3. Cast-graph (bf16 / int4_sym / fp8_e4m3 / int8_asym) + verify-cast-graph
    let n_cg = scale.cast_graph_tensors();
    let cg_spec = "\
version 1
default align=4096 end_align=4096 header=128 budget=1099511627776 order=name_asc
node n_f32 repr=f32
node n_bf16 repr=bf16
node n_q4 repr=int4_sym block_size=128 scale_dtype=bf16
node n_fp8 repr=fp8_e4m3 block_size=64 scale_dtype=f32
node n_q8a repr=int8_asym block_size=128 scale_dtype=bf16 zp_dtype=u8
edge n_f32 -> n_bf16 kind=narrow
edge n_bf16 -> n_q4 kind=quantize
edge n_f32 -> n_fp8 kind=quantize
edge n_f32 -> n_q8a kind=quantize
shard s0
shard s1
bind prefix:q4. from=n_f32 to=n_q4 shard=s0
bind prefix:fp8. from=n_f32 to=n_fp8 shard=s0
bind prefix:q8a. from=n_f32 to=n_q8a shard=s1
bind prefix:bf16. from=n_f32 to=n_bf16 shard=s1
";
    let mut cg_inv = String::with_capacity(32 + n_cg * 28);
    cg_inv.push_str("name\tdtype\tshape\n");
    for idx in 0..n_cg {
        let prefix = match idx % 4 {
            0 => "q4",
            1 => "fp8",
            2 => "q8a",
            _ => "bf16",
        };
        let _ = writeln!(cg_inv, "{prefix}.w{idx:05}\tf32\t256x64");
    }

    let t_cg = Instant::now();
    let cg_plan =
        compile_cast_graph_bytes(cg_spec.as_bytes(), cg_inv.as_bytes(), InventoryFormat::Tsv)
            .expect("cast-graph compile");
    let cg_placements = cg_plan.summary.placement_count;
    let cg_json = render_cast_graph_plan_json_checked(&cg_plan).expect("cast-graph render");
    let _ = verify_compiled_cast_graph_bytes(
        cg_spec.as_bytes(),
        cg_inv.as_bytes(),
        InventoryFormat::Tsv,
        cg_json.as_bytes(),
    )
    .expect("cast-graph verify");
    let cast_graph_ms = t_cg.elapsed().as_millis() as u64;

    // 4. Incremental diff benchmark
    let compiled_new = compile_plan_bytes(
        v1_plan_new.as_bytes(),
        v1_inv.as_bytes(),
        InventoryFormat::Tsv,
    )
    .expect("v1 new compile");
    let t_diff = Instant::now();
    let diff = diff_compiled_plans(
        &compiled_old,
        &compiled_new,
        &MigrationCostParams::default(),
        true,
    )
    .expect("diff plans");
    let diff_ms = t_diff.elapsed().as_millis() as u64;

    // 5. .cpd binary encode + SHA-256 + decode + standalone audit benchmark
    let t_bin = Instant::now();
    let cpd_bytes = encode_plan_binary(&compiled_old).expect("encode .cpd");
    let cpd_sha = sha256_hex(&cpd_bytes);
    let decoded = decode_plan_binary(&cpd_bytes).expect("decode .cpd");
    assert_eq!(decoded, compiled_old);
    let audit = audit_compiled_plan_bytes(&cpd_bytes, Some(ArtifactFormat::Binary), None)
        .expect("audit .cpd");
    assert_eq!(audit.status, "ok");
    let binary_audit_ms = t_bin.elapsed().as_millis() as u64;

    let total_ms = total_start.elapsed().as_millis() as u64;
    let json_bytes = v1_json.len() as u64;
    let binary_bytes = cpd_bytes.len() as u64;
    let binary_ratio_bps =
        (u128::from(binary_bytes) * 10_000 / u128::from(json_bytes.max(1))) as u64;
    let vm_hwm_kib = read_linux_vm_hwm_kib().unwrap_or(0);

    if emit_json {
        println!("{{");
        println!("  \"schema_version\": 1,");
        println!("  \"scale\": \"{}\",", scale.as_str());
        println!("  \"v1_tensors\": {n_v1},");
        println!("  \"v1_compile_verify_ms\": {v1_ms},");
        println!("  \"reshard_slices\": {reshard_slices},");
        println!("  \"reshard_compile_verify_ms\": {reshard_ms},");
        println!("  \"cast_graph_placements\": {cg_placements},");
        println!("  \"cast_graph_compile_verify_ms\": {cast_graph_ms},");
        println!(
            "  \"diff_reusable_shards\": {},",
            diff.summary.reusable_shards
        );
        println!("  \"diff_ms\": {diff_ms},");
        println!("  \"json_bytes\": {json_bytes},");
        println!("  \"binary_bytes\": {binary_bytes},");
        println!("  \"binary_ratio_bps\": {binary_ratio_bps},");
        println!("  \"cpd_sha256\": \"{cpd_sha}\",");
        println!("  \"binary_audit_ms\": {binary_audit_ms},");
        println!("  \"total_ms\": {total_ms},");
        println!("  \"vm_hwm_kib\": {vm_hwm_kib}");
        println!("}}");
    } else {
        println!(
            "scale={} total_ms={} v1_ms={} reshard_ms={} ({} slices) cast_graph_ms={} ({} placements) diff_ms={} binary_audit_ms={} json={}B cpd={}B ({} bps) vm_hwm_kib={}",
            scale.as_str(),
            total_ms,
            v1_ms,
            reshard_ms,
            reshard_slices,
            cast_graph_ms,
            cg_placements,
            diff_ms,
            binary_audit_ms,
            json_bytes,
            binary_bytes,
            binary_ratio_bps,
            vm_hwm_kib
        );
    }

    if let Some(ceiling) = max_ms {
        if total_ms > ceiling {
            eprintln!("benchmark total_ms {total_ms} exceeded opt-in --max-ms {ceiling}");
            return ExitCode::from(1);
        }
    }

    ExitCode::SUCCESS
}
