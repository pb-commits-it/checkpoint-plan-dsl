#![forbid(unsafe_code)]

use checkpoint_plan_dsl::{decode_plan_binary, sha256_bytes, ContextValue, ErrorCode, ErrorStage};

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

fn wrap_cpd_body(body: &[u8]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(44 + body.len());
    buf.extend_from_slice(b"CPD\x01");
    buf.extend_from_slice(&1u16.to_be_bytes());
    buf.extend_from_slice(&0u16.to_be_bytes());
    buf.extend_from_slice(&(body.len() as u32).to_be_bytes());
    let digest = sha256_bytes(body);
    buf.extend_from_slice(&digest);
    buf.extend_from_slice(body);
    buf
}

#[test]
fn crafted_oom_cpd_counts_rejected_pre_allocation_under_64_mib() {
    // 1. shards_len = u32::MAX in a tiny 64-byte body (valid body_sha256!)
    let mut body_shards = Vec::new();
    body_shards.extend_from_slice(&1u32.to_be_bytes()); // schema_version = 1
    body_shards.extend_from_slice(&[0u8; 56]); // 7 * u64 summary
    body_shards.extend_from_slice(&u32::MAX.to_be_bytes()); // shards_len = 4,294,967,295
    let cpd_shards = wrap_cpd_body(&body_shards);

    let err1 = decode_plan_binary(&cpd_shards).expect_err("must reject u32::MAX shards_len");
    assert_eq!(err1.code, ErrorCode::BinarySyntax);
    assert_eq!(err1.stage, ErrorStage::ParseBinary);
    assert_eq!(
        err1.context,
        vec![("reason", ContextValue::Str("truncated_body".to_string()))]
    );

    // 2. tensors_len = u32::MAX inside shard 0 (valid body_sha256!)
    let mut body_tensors = Vec::new();
    body_tensors.extend_from_slice(&1u32.to_be_bytes());
    body_tensors.extend_from_slice(&[0u8; 56]);
    body_tensors.extend_from_slice(&1u32.to_be_bytes()); // 1 shard
    body_tensors.extend_from_slice(&0u64.to_be_bytes()); // shard_index
    body_tensors.extend_from_slice(&2u16.to_be_bytes());
    body_tensors.extend_from_slice(b"s0");
    body_tensors.push(0u8); // order = NameAsc
    body_tensors.extend_from_slice(&[0u8; 88]); // 11 * u64
    body_tensors.extend_from_slice(&u32::MAX.to_be_bytes()); // tensors_len = u32::MAX
    let cpd_tensors = wrap_cpd_body(&body_tensors);

    let err2 = decode_plan_binary(&cpd_tensors).expect_err("must reject u32::MAX tensors_len");
    assert_eq!(err2.code, ErrorCode::LimitExceeded);
    assert_eq!(err2.stage, ErrorStage::ParseBinary);

    // 3. tensors_len = 50,000 (below MAX_TENSORS, far above remaining bytes) -> truncated_body
    let mut body_tensors2 = body_tensors.clone();
    let len = body_tensors2.len();
    body_tensors2[len - 4..len].copy_from_slice(&50_000u32.to_be_bytes());
    let cpd_tensors2 = wrap_cpd_body(&body_tensors2);

    let err3 = decode_plan_binary(&cpd_tensors2).expect_err("must reject inflated tensors_len");
    assert_eq!(err3.code, ErrorCode::BinarySyntax);
    assert_eq!(err3.stage, ErrorStage::ParseBinary);
    assert_eq!(
        err3.context,
        vec![("reason", ContextValue::Str("truncated_body".to_string()))]
    );

    // 4. shape_len = 255 -> invalid_shape_len
    let mut body_shape = Vec::new();
    body_shape.extend_from_slice(&1u32.to_be_bytes());
    body_shape.extend_from_slice(&[0u8; 56]);
    body_shape.extend_from_slice(&1u32.to_be_bytes());
    body_shape.extend_from_slice(&0u64.to_be_bytes());
    body_shape.extend_from_slice(&2u16.to_be_bytes());
    body_shape.extend_from_slice(b"s0");
    body_shape.push(0u8);
    body_shape.extend_from_slice(&[0u8; 88]);
    body_shape.extend_from_slice(&1u32.to_be_bytes()); // 1 tensor
    body_shape.extend_from_slice(&1u16.to_be_bytes());
    body_shape.extend_from_slice(b"a");
    body_shape.extend_from_slice(&0u64.to_be_bytes()); // rule_index
    body_shape.push(0u8); // src_dtype
    body_shape.push(0u8); // dst_dtype
    body_shape.push(0u8); // cast_applied
    body_shape.push(255u8); // shape_len = 255 (> MAX_RETAINED_SHAPE_DIMS)
    body_shape.extend_from_slice(&[0u8; 56]); // 7 * u64
    let cpd_shape = wrap_cpd_body(&body_shape);

    let err4 = decode_plan_binary(&cpd_shape).expect_err("must reject shape_len=255");
    assert_eq!(err4.code, ErrorCode::BinarySyntax);
    assert_eq!(err4.stage, ErrorStage::ParseBinary);
    assert_eq!(
        err4.context,
        vec![("reason", ContextValue::Str("invalid_shape_len".to_string()))]
    );

    #[cfg(target_os = "linux")]
    if let Some(hwm_kib) = read_linux_vm_hwm_kib() {
        assert!(
            hwm_kib < 64 * 1024,
            "peak RSS VmHWM {hwm_kib} KiB exceeded 64 MiB ceiling on crafted OOM .cpd rejection"
        );
    }
}
