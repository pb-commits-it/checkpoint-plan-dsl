#![forbid(unsafe_code)]

use std::ffi::{OsStr, OsString};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use checkpoint_plan_dsl::limits::{
    read_bounded, BoundedReadError, MAX_COMPILED_BYTES, MAX_INVENTORY_BYTES, MAX_PLAN_BYTES,
};
use checkpoint_plan_dsl::{
    compile_cast_graph_bytes, compile_plan_bytes, compile_reshard_bytes, diff_compiled_plans,
    parse_compiled_plan_for_diff, render_cast_graph_plan_json_checked,
    render_cast_graph_verify_receipt_json, render_error_json, render_plan_diff_json_checked,
    render_plan_json, render_reshard_plan_json_checked, render_reshard_verify_receipt_json,
    render_verify_receipt_json, truncate_error_echo, verify_compiled_cast_graph_bytes,
    verify_compiled_plan_bytes, verify_compiled_reshard_bytes, CliUsageReason, CompileError,
    ContextValue, ErrorCode, ErrorStage, InventoryFormat, IoErrorReason, LimitResource,
    MigrationCostParams,
};

enum CommandMode {
    Compile {
        plan: OsString,
        inventory: OsString,
        inventory_format: InventoryFormat,
        output: Option<OsString>,
    },
    Verify {
        plan: OsString,
        inventory: OsString,
        compiled: OsString,
        inventory_format: InventoryFormat,
    },
    Reshard {
        spec: OsString,
        inventory: OsString,
        inventory_format: InventoryFormat,
        output: Option<OsString>,
    },
    VerifyReshard {
        spec: OsString,
        inventory: OsString,
        compiled: OsString,
        inventory_format: InventoryFormat,
    },
    CastGraph {
        graph: OsString,
        inventory: OsString,
        inventory_format: InventoryFormat,
        output: Option<OsString>,
    },
    VerifyCastGraph {
        graph: OsString,
        inventory: OsString,
        compiled: OsString,
        inventory_format: InventoryFormat,
    },
    Diff {
        old: OsString,
        new: OsString,
        require_same_tensors: bool,
        cost_params: MigrationCostParams,
        output: Option<OsString>,
    },
}

fn cli_err(reason: CliUsageReason, flag: Option<&str>, msg: impl Into<String>) -> CompileError {
    let mut ctx = vec![("reason", ContextValue::Str(reason.as_str().to_string()))];
    if let Some(f) = flag {
        ctx.push((
            "flag",
            ContextValue::Str(truncate_error_echo(f).into_owned()),
        ));
    }
    CompileError::new(ErrorCode::CliUsage, ErrorStage::Cli, msg, ctx)
}

fn io_err(
    stage: ErrorStage,
    path: &str,
    reason: IoErrorReason,
    msg: impl Into<String>,
) -> CompileError {
    CompileError::new(
        ErrorCode::IoError,
        stage,
        msg,
        vec![
            ("path", ContextValue::Str(path.to_string())),
            ("reason", ContextValue::Str(reason.as_str().to_string())),
        ],
    )
}

fn is_stdin_arg(arg: &OsStr) -> bool {
    arg.as_encoded_bytes() == b"-"
}

fn infer_inventory_format(path: &OsStr) -> Option<InventoryFormat> {
    if is_stdin_arg(path) {
        return None;
    }
    let bytes = path.as_encoded_bytes();
    if bytes.ends_with(b".json") {
        Some(InventoryFormat::Json)
    } else if bytes.ends_with(b".tsv") {
        Some(InventoryFormat::Tsv)
    } else {
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Subcommand {
    Compile,
    Verify,
    Reshard,
    VerifyReshard,
    CastGraph,
    VerifyCastGraph,
    Diff,
}

fn parse_cli_strict_u64(raw: &OsStr, flag: &str) -> Result<u64, CompileError> {
    let s = raw.to_str().ok_or_else(|| {
        cli_err(
            CliUsageReason::InvalidIntegerFlag,
            Some(flag),
            format!("non-UTF-8 integer value for '{flag}'"),
        )
    })?;
    let bytes = s.as_bytes();
    if bytes.is_empty()
        || !bytes.iter().all(u8::is_ascii_digit)
        || (bytes.len() > 1 && bytes[0] == b'0')
    {
        let shown = truncate_error_echo(s);
        return Err(cli_err(
            CliUsageReason::InvalidIntegerFlag,
            Some(flag),
            format!("invalid unsigned integer '{shown}' for '{flag}'"),
        ));
    }
    s.parse::<u64>().map_err(|_| {
        let shown = truncate_error_echo(s);
        cli_err(
            CliUsageReason::InvalidIntegerFlag,
            Some(flag),
            format!("integer '{shown}' out of u64 range for '{flag}'"),
        )
    })
}

fn resolve_inventory_format(
    inv_format_raw: Option<OsString>,
    inventory: &OsStr,
) -> Result<InventoryFormat, CompileError> {
    match inv_format_raw {
        Some(raw) => {
            let s = raw.to_str().ok_or_else(|| {
                cli_err(
                    CliUsageReason::InvalidInventoryFormat,
                    Some("--inventory-format"),
                    "non-UTF-8 --inventory-format value",
                )
            })?;
            InventoryFormat::parse_str(s).ok_or_else(|| {
                let shown = truncate_error_echo(s);
                cli_err(
                    CliUsageReason::InvalidInventoryFormat,
                    Some("--inventory-format"),
                    format!("invalid --inventory-format '{shown}'; expected 'json' or 'tsv'"),
                )
            })
        }
        None => infer_inventory_format(inventory).ok_or_else(|| {
            cli_err(
                CliUsageReason::MissingInventoryFormat,
                Some("--inventory-format"),
                "could not infer inventory format; specify '--inventory-format <json|tsv>'",
            )
        }),
    }
}

fn check_single_stdin(inputs: &[&OsStr]) -> Result<(), CompileError> {
    let stdin_count = inputs.iter().filter(|&&a| is_stdin_arg(a)).count();
    if stdin_count >= 2 {
        return Err(cli_err(
            CliUsageReason::DualStdin,
            None,
            "at most one input flag may read from stdin ('-')",
        ));
    }
    Ok(())
}

fn parse_cli(args: &[OsString]) -> Result<CommandMode, CompileError> {
    if args.is_empty() {
        return Err(cli_err(
            CliUsageReason::MissingSubcommand,
            None,
            "missing subcommand; expected 'compile', 'verify', 'reshard', or 'verify-reshard'",
        ));
    }

    let sub = args[0].to_str().ok_or_else(|| {
        cli_err(
            CliUsageReason::UnknownSubcommand,
            None,
            "non-UTF-8 subcommand",
        )
    })?;
    let subcmd = match sub {
        "compile" => Subcommand::Compile,
        "verify" => Subcommand::Verify,
        "reshard" => Subcommand::Reshard,
        "verify-reshard" => Subcommand::VerifyReshard,
        "cast-graph" => Subcommand::CastGraph,
        "verify-cast-graph" => Subcommand::VerifyCastGraph,
        "diff" => Subcommand::Diff,
        other => {
            let shown = truncate_error_echo(other);
            return Err(cli_err(
                CliUsageReason::UnknownSubcommand,
                None,
                format!("unknown subcommand '{shown}'"),
            ));
        }
    };

    let mut plan: Option<OsString> = None;
    let mut spec: Option<OsString> = None;
    let mut graph: Option<OsString> = None;
    let mut inventory: Option<OsString> = None;
    let mut compiled: Option<OsString> = None;
    let mut inv_format_raw: Option<OsString> = None;
    let mut output: Option<OsString> = None;
    let mut diff_old: Option<OsString> = None;
    let mut diff_new: Option<OsString> = None;
    let mut require_same_tensors = false;
    let mut block_size_raw: Option<OsString> = None;
    let mut read_cost_raw: Option<OsString> = None;
    let mut write_cost_raw: Option<OsString> = None;
    let mut cast_cost_raw: Option<OsString> = None;
    let mut cross_shard_cost_raw: Option<OsString> = None;

    let mut i = 1usize;
    while i < args.len() {
        let tok = &args[i];
        let Some(flag_str) = tok.to_str() else {
            if tok.as_encoded_bytes().starts_with(b"-") {
                let lossy = tok.to_string_lossy();
                let shown = truncate_error_echo(&lossy);
                return Err(cli_err(
                    CliUsageReason::UnknownFlag,
                    Some(&shown),
                    format!("non-UTF-8 flag '{shown}'"),
                ));
            }
            return Err(cli_err(
                CliUsageReason::ExtraPositional,
                None,
                "unexpected non-UTF-8 positional argument",
            ));
        };

        if !flag_str.starts_with('-') || flag_str == "-" {
            let shown = truncate_error_echo(flag_str);
            return Err(cli_err(
                CliUsageReason::ExtraPositional,
                None,
                format!("unexpected positional argument '{shown}'"),
            ));
        }

        if subcmd == Subcommand::Diff && flag_str == "--require-same-tensors" {
            if require_same_tensors {
                return Err(cli_err(
                    CliUsageReason::DuplicateFlag,
                    Some(flag_str),
                    "duplicate flag '--require-same-tensors'",
                ));
            }
            require_same_tensors = true;
            i += 1;
            continue;
        }

        let target: &mut Option<OsString> = match (subcmd, flag_str) {
            (Subcommand::Compile | Subcommand::Verify, "--plan") => &mut plan,
            (Subcommand::Reshard | Subcommand::VerifyReshard, "--spec") => &mut spec,
            (Subcommand::CastGraph | Subcommand::VerifyCastGraph, "--graph") => &mut graph,
            (
                Subcommand::Compile
                | Subcommand::Verify
                | Subcommand::Reshard
                | Subcommand::VerifyReshard
                | Subcommand::CastGraph
                | Subcommand::VerifyCastGraph,
                "--inventory",
            ) => &mut inventory,
            (
                Subcommand::Compile
                | Subcommand::Verify
                | Subcommand::Reshard
                | Subcommand::VerifyReshard
                | Subcommand::CastGraph
                | Subcommand::VerifyCastGraph,
                "--inventory-format",
            ) => &mut inv_format_raw,
            (
                Subcommand::Compile
                | Subcommand::Reshard
                | Subcommand::CastGraph
                | Subcommand::Diff,
                "-o",
            ) => &mut output,
            (
                Subcommand::Verify | Subcommand::VerifyReshard | Subcommand::VerifyCastGraph,
                "--compiled",
            ) => &mut compiled,
            (Subcommand::Diff, "--old") => &mut diff_old,
            (Subcommand::Diff, "--new") => &mut diff_new,
            (Subcommand::Diff, "--block-size") => &mut block_size_raw,
            (Subcommand::Diff, "--read-cost-per-kib") => &mut read_cost_raw,
            (Subcommand::Diff, "--write-cost-per-kib") => &mut write_cost_raw,
            (Subcommand::Diff, "--cast-cost-per-kib") => &mut cast_cost_raw,
            (Subcommand::Diff, "--cross-shard-cost-per-kib") => &mut cross_shard_cost_raw,
            _ => {
                let shown = truncate_error_echo(flag_str);
                return Err(cli_err(
                    CliUsageReason::UnknownFlag,
                    Some(&shown),
                    format!("unknown flag '{shown}'"),
                ));
            }
        };

        if target.is_some() {
            return Err(cli_err(
                CliUsageReason::DuplicateFlag,
                Some(flag_str),
                format!("duplicate flag '{flag_str}'"),
            ));
        }
        i += 1;
        if i >= args.len() {
            return Err(cli_err(
                CliUsageReason::MissingFlag,
                Some(flag_str),
                format!("missing value for flag '{flag_str}'"),
            ));
        }
        *target = Some(args[i].clone());
        i += 1;
    }

    match subcmd {
        Subcommand::Compile => {
            let plan = plan.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--plan"),
                    "missing required flag '--plan'",
                )
            })?;
            let inventory = inventory.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--inventory"),
                    "missing required flag '--inventory'",
                )
            })?;
            check_single_stdin(&[plan.as_os_str(), inventory.as_os_str()])?;
            let inventory_format = resolve_inventory_format(inv_format_raw, inventory.as_os_str())?;
            Ok(CommandMode::Compile {
                plan,
                inventory,
                inventory_format,
                output,
            })
        }
        Subcommand::Verify => {
            let plan = plan.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--plan"),
                    "missing required flag '--plan'",
                )
            })?;
            let inventory = inventory.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--inventory"),
                    "missing required flag '--inventory'",
                )
            })?;
            let compiled = compiled.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--compiled"),
                    "missing required flag '--compiled'",
                )
            })?;
            check_single_stdin(&[
                plan.as_os_str(),
                inventory.as_os_str(),
                compiled.as_os_str(),
            ])?;
            let inventory_format = resolve_inventory_format(inv_format_raw, inventory.as_os_str())?;
            Ok(CommandMode::Verify {
                plan,
                inventory,
                compiled,
                inventory_format,
            })
        }
        Subcommand::Reshard => {
            let spec = spec.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--spec"),
                    "missing required flag '--spec'",
                )
            })?;
            let inventory = inventory.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--inventory"),
                    "missing required flag '--inventory'",
                )
            })?;
            check_single_stdin(&[spec.as_os_str(), inventory.as_os_str()])?;
            let inventory_format = resolve_inventory_format(inv_format_raw, inventory.as_os_str())?;
            Ok(CommandMode::Reshard {
                spec,
                inventory,
                inventory_format,
                output,
            })
        }
        Subcommand::VerifyReshard => {
            let spec = spec.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--spec"),
                    "missing required flag '--spec'",
                )
            })?;
            let inventory = inventory.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--inventory"),
                    "missing required flag '--inventory'",
                )
            })?;
            let compiled = compiled.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--compiled"),
                    "missing required flag '--compiled'",
                )
            })?;
            check_single_stdin(&[
                spec.as_os_str(),
                inventory.as_os_str(),
                compiled.as_os_str(),
            ])?;
            let inventory_format = resolve_inventory_format(inv_format_raw, inventory.as_os_str())?;
            Ok(CommandMode::VerifyReshard {
                spec,
                inventory,
                compiled,
                inventory_format,
            })
        }
        Subcommand::CastGraph => {
            let graph = graph.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--graph"),
                    "missing required flag '--graph'",
                )
            })?;
            let inventory = inventory.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--inventory"),
                    "missing required flag '--inventory'",
                )
            })?;
            check_single_stdin(&[graph.as_os_str(), inventory.as_os_str()])?;
            let inventory_format = resolve_inventory_format(inv_format_raw, inventory.as_os_str())?;
            Ok(CommandMode::CastGraph {
                graph,
                inventory,
                inventory_format,
                output,
            })
        }
        Subcommand::VerifyCastGraph => {
            let graph = graph.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--graph"),
                    "missing required flag '--graph'",
                )
            })?;
            let inventory = inventory.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--inventory"),
                    "missing required flag '--inventory'",
                )
            })?;
            let compiled = compiled.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--compiled"),
                    "missing required flag '--compiled'",
                )
            })?;
            check_single_stdin(&[
                graph.as_os_str(),
                inventory.as_os_str(),
                compiled.as_os_str(),
            ])?;
            let inventory_format = resolve_inventory_format(inv_format_raw, inventory.as_os_str())?;
            Ok(CommandMode::VerifyCastGraph {
                graph,
                inventory,
                compiled,
                inventory_format,
            })
        }
        Subcommand::Diff => {
            let old = diff_old.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--old"),
                    "missing required flag '--old'",
                )
            })?;
            let new = diff_new.ok_or_else(|| {
                cli_err(
                    CliUsageReason::MissingFlag,
                    Some("--new"),
                    "missing required flag '--new'",
                )
            })?;
            check_single_stdin(&[old.as_os_str(), new.as_os_str()])?;
            let mut cost_params = MigrationCostParams::default();
            if let Some(ref raw) = block_size_raw {
                cost_params.block_size = parse_cli_strict_u64(raw, "--block-size")?;
            }
            if let Some(ref raw) = read_cost_raw {
                cost_params.read_cost_per_kib = parse_cli_strict_u64(raw, "--read-cost-per-kib")?;
            }
            if let Some(ref raw) = write_cost_raw {
                cost_params.write_cost_per_kib = parse_cli_strict_u64(raw, "--write-cost-per-kib")?;
            }
            if let Some(ref raw) = cast_cost_raw {
                cost_params.cast_cost_per_kib = parse_cli_strict_u64(raw, "--cast-cost-per-kib")?;
            }
            if let Some(ref raw) = cross_shard_cost_raw {
                cost_params.cross_shard_cost_per_kib =
                    parse_cli_strict_u64(raw, "--cross-shard-cost-per-kib")?;
            }
            Ok(CommandMode::Diff {
                old,
                new,
                require_same_tensors,
                cost_params,
                output,
            })
        }
    }
}

fn read_input_bounded(
    arg: &OsStr,
    cap: usize,
    resource: LimitResource,
) -> Result<Vec<u8>, CompileError> {
    let display_path = arg.to_string_lossy().into_owned();
    if is_stdin_arg(arg) {
        let stdin = io::stdin();
        let locked = stdin.lock();
        return read_bounded(locked, cap).map_err(|e| match e {
            BoundedReadError::Io(err) => io_err(
                ErrorStage::IoLimits,
                "-",
                IoErrorReason::ReadFailed,
                format!("failed reading stdin: {err}"),
            ),
            BoundedReadError::LimitExceeded => CompileError::new(
                ErrorCode::LimitExceeded,
                ErrorStage::IoLimits,
                format!("stdin exceeded {} limit of {}", resource.as_str(), cap),
                vec![
                    ("resource", ContextValue::Str(resource.as_str().to_string())),
                    ("limit", ContextValue::U64(cap as u64)),
                ],
            ),
        });
    }

    if arg.as_encoded_bytes().contains(&0) {
        return Err(io_err(
            ErrorStage::IoLimits,
            &display_path,
            IoErrorReason::NulInPath,
            "path contains embedded NUL byte",
        ));
    }

    let path = Path::new(arg);
    // Inspect metadata BEFORE File::open so FIFOs/named pipes fail immediately without blocking.
    let meta_before = fs::metadata(path).map_err(|err| {
        io_err(
            ErrorStage::IoLimits,
            &display_path,
            IoErrorReason::OpenFailed,
            format!("failed to stat '{display_path}': {err}"),
        )
    })?;
    if !meta_before.is_file() {
        return Err(io_err(
            ErrorStage::IoLimits,
            &display_path,
            IoErrorReason::NotRegularFile,
            format!("input '{display_path}' is not a regular file"),
        ));
    }

    let file = File::open(path).map_err(|err| {
        io_err(
            ErrorStage::IoLimits,
            &display_path,
            IoErrorReason::OpenFailed,
            format!("failed to open '{display_path}': {err}"),
        )
    })?;

    // Re-verify opened handle to prevent TOCTOU swaps.
    let meta_after = file.metadata().map_err(|err| {
        io_err(
            ErrorStage::IoLimits,
            &display_path,
            IoErrorReason::OpenFailed,
            format!("failed to inspect opened file '{display_path}': {err}"),
        )
    })?;
    if !meta_after.is_file() {
        return Err(io_err(
            ErrorStage::IoLimits,
            &display_path,
            IoErrorReason::NotRegularFile,
            format!("opened handle '{display_path}' is not a regular file"),
        ));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if meta_before.dev() != meta_after.dev() || meta_before.ino() != meta_after.ino() {
            return Err(io_err(
                ErrorStage::IoLimits,
                &display_path,
                IoErrorReason::NotRegularFile,
                format!("input '{display_path}' changed between stat and open"),
            ));
        }
    }

    read_bounded(file, cap).map_err(|e| match e {
        BoundedReadError::Io(err) => io_err(
            ErrorStage::IoLimits,
            &display_path,
            IoErrorReason::ReadFailed,
            format!("failed reading '{display_path}': {err}"),
        ),
        BoundedReadError::LimitExceeded => CompileError::new(
            ErrorCode::LimitExceeded,
            ErrorStage::IoLimits,
            format!(
                "file '{display_path}' exceeded {} limit of {}",
                resource.as_str(),
                cap
            ),
            vec![
                ("resource", ContextValue::Str(resource.as_str().to_string())),
                ("limit", ContextValue::U64(cap as u64)),
            ],
        ),
    })
}

fn same_file_path(out_path: &Path, input_arg: &OsStr) -> bool {
    if is_stdin_arg(input_arg) {
        return false;
    }
    let in_path = Path::new(input_arg);

    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(m_out), Ok(m_in)) = (fs::metadata(out_path), fs::metadata(in_path)) {
            if m_out.dev() == m_in.dev() && m_out.ino() == m_in.ino() {
                return true;
            }
        }
    }

    if let (Ok(c_out), Ok(c_in)) = (fs::canonicalize(out_path), fs::canonicalize(in_path)) {
        if c_out == c_in {
            return true;
        }
    }

    // Handle case where out_path does not yet exist but canonical parent + filename matches
    if let (Some(fname), Ok(c_in)) = (out_path.file_name(), fs::canonicalize(in_path)) {
        let parent = match out_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        if let Ok(c_parent) = fs::canonicalize(parent) {
            if c_parent.join(fname) == c_in {
                return true;
            }
        }
    }

    false
}

fn write_output_atomic(
    out_arg: &OsStr,
    inputs: &[&OsStr],
    content: &[u8],
) -> Result<(), CompileError> {
    let display_path = out_arg.to_string_lossy().into_owned();
    if out_arg.as_encoded_bytes().contains(&0) {
        return Err(io_err(
            ErrorStage::Emit,
            &display_path,
            IoErrorReason::NulInPath,
            "output path contains embedded NUL byte",
        ));
    }

    let out_path = Path::new(out_arg);
    if out_path.file_name().is_none() {
        return Err(io_err(
            ErrorStage::Emit,
            &display_path,
            IoErrorReason::NotRegularFile,
            format!("output path '{display_path}' is not a regular file path"),
        ));
    }

    if let Ok(meta) = fs::metadata(out_path) {
        if !meta.is_file() {
            return Err(io_err(
                ErrorStage::Emit,
                &display_path,
                IoErrorReason::NotRegularFile,
                format!("output path '{display_path}' is not a regular file"),
            ));
        }
    }

    for &inp in inputs {
        if same_file_path(out_path, inp) {
            return Err(io_err(
                ErrorStage::Emit,
                &display_path,
                IoErrorReason::SameAsInput,
                format!("output path '{display_path}' resolves to an input file"),
            ));
        }
    }

    let parent: PathBuf = match out_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_path_buf(),
        _ => PathBuf::from("."),
    };

    let pid = std::process::id();
    let mut created: Option<(PathBuf, File)> = None;
    for attempt in 0u32..256 {
        let candidate = parent.join(format!(".checkpoint-plan-dsl.{pid}.{attempt}.tmp"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(io_err(
                    ErrorStage::Emit,
                    &display_path,
                    IoErrorReason::WriteFailed,
                    format!("failed creating temp file for '{display_path}': {err}"),
                ));
            }
        }
    }

    let Some((tmp_path, mut tmp_file)) = created else {
        return Err(io_err(
            ErrorStage::Emit,
            &display_path,
            IoErrorReason::WriteFailed,
            format!("could not allocate unique temp file for '{display_path}'"),
        ));
    };

    if let Err(err) = tmp_file.write_all(content).and_then(|()| tmp_file.flush()) {
        drop(tmp_file);
        let _ = fs::remove_file(&tmp_path);
        return Err(io_err(
            ErrorStage::Emit,
            &display_path,
            IoErrorReason::WriteFailed,
            format!("failed writing temp output for '{display_path}': {err}"),
        ));
    }
    drop(tmp_file);

    if let Err(err) = fs::rename(&tmp_path, out_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(io_err(
            ErrorStage::Emit,
            &display_path,
            IoErrorReason::RenameFailed,
            format!("failed atomically renaming temp output to '{display_path}': {err}"),
        ));
    }

    Ok(())
}

fn write_stdout_explicit(bytes: &[u8]) -> Result<(), CompileError> {
    let stdout = io::stdout();
    let mut locked = stdout.lock();
    locked
        .write_all(bytes)
        .and_then(|()| locked.flush())
        .map_err(|err| {
            io_err(
                ErrorStage::Emit,
                "<stdout>",
                IoErrorReason::WriteFailed,
                format!("failed writing stdout: {err}"),
            )
        })
}

fn run() -> Result<(), CompileError> {
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    let mode = parse_cli(&args)?;

    match mode {
        CommandMode::Compile {
            plan,
            inventory,
            inventory_format,
            output,
        } => {
            let plan_bytes = read_input_bounded(&plan, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
            let inv_bytes = read_input_bounded(
                &inventory,
                MAX_INVENTORY_BYTES,
                LimitResource::InventoryBytes,
            )?;
            let compiled = compile_plan_bytes(&plan_bytes, &inv_bytes, inventory_format)?;
            let rendered = render_plan_json(&compiled);
            if let Some(out_arg) = output {
                write_output_atomic(
                    &out_arg,
                    &[plan.as_os_str(), inventory.as_os_str()],
                    rendered.as_bytes(),
                )?;
            } else {
                write_stdout_explicit(rendered.as_bytes())?;
            }
            Ok(())
        }
        CommandMode::Verify {
            plan,
            inventory,
            compiled,
            inventory_format,
        } => {
            let plan_bytes = read_input_bounded(&plan, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
            let inv_bytes = read_input_bounded(
                &inventory,
                MAX_INVENTORY_BYTES,
                LimitResource::InventoryBytes,
            )?;
            let compiled_bytes =
                read_input_bounded(&compiled, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
            let receipt = verify_compiled_plan_bytes(
                &plan_bytes,
                &inv_bytes,
                inventory_format,
                &compiled_bytes,
            )?;
            let rendered = render_verify_receipt_json(&receipt);
            write_stdout_explicit(rendered.as_bytes())?;
            Ok(())
        }
        CommandMode::Reshard {
            spec,
            inventory,
            inventory_format,
            output,
        } => {
            let spec_bytes = read_input_bounded(&spec, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
            let inv_bytes = read_input_bounded(
                &inventory,
                MAX_INVENTORY_BYTES,
                LimitResource::InventoryBytes,
            )?;
            let compiled = compile_reshard_bytes(&spec_bytes, &inv_bytes, inventory_format)?;
            let rendered = render_reshard_plan_json_checked(&compiled)?;
            if let Some(out_arg) = output {
                write_output_atomic(
                    &out_arg,
                    &[spec.as_os_str(), inventory.as_os_str()],
                    rendered.as_bytes(),
                )?;
            } else {
                write_stdout_explicit(rendered.as_bytes())?;
            }
            Ok(())
        }
        CommandMode::VerifyReshard {
            spec,
            inventory,
            compiled,
            inventory_format,
        } => {
            let spec_bytes = read_input_bounded(&spec, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
            let inv_bytes = read_input_bounded(
                &inventory,
                MAX_INVENTORY_BYTES,
                LimitResource::InventoryBytes,
            )?;
            let compiled_bytes =
                read_input_bounded(&compiled, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
            let receipt = verify_compiled_reshard_bytes(
                &spec_bytes,
                &inv_bytes,
                inventory_format,
                &compiled_bytes,
            )?;
            let rendered = render_reshard_verify_receipt_json(&receipt);
            write_stdout_explicit(rendered.as_bytes())?;
            Ok(())
        }
        CommandMode::CastGraph {
            graph,
            inventory,
            inventory_format,
            output,
        } => {
            let graph_bytes = read_input_bounded(&graph, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
            let inv_bytes = read_input_bounded(
                &inventory,
                MAX_INVENTORY_BYTES,
                LimitResource::InventoryBytes,
            )?;
            let compiled = compile_cast_graph_bytes(&graph_bytes, &inv_bytes, inventory_format)?;
            let rendered = render_cast_graph_plan_json_checked(&compiled)?;
            if let Some(out_arg) = output {
                write_output_atomic(
                    &out_arg,
                    &[graph.as_os_str(), inventory.as_os_str()],
                    rendered.as_bytes(),
                )?;
            } else {
                write_stdout_explicit(rendered.as_bytes())?;
            }
            Ok(())
        }
        CommandMode::VerifyCastGraph {
            graph,
            inventory,
            compiled,
            inventory_format,
        } => {
            let graph_bytes = read_input_bounded(&graph, MAX_PLAN_BYTES, LimitResource::PlanBytes)?;
            let inv_bytes = read_input_bounded(
                &inventory,
                MAX_INVENTORY_BYTES,
                LimitResource::InventoryBytes,
            )?;
            let compiled_bytes =
                read_input_bounded(&compiled, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
            let receipt = verify_compiled_cast_graph_bytes(
                &graph_bytes,
                &inv_bytes,
                inventory_format,
                &compiled_bytes,
            )?;
            let rendered = render_cast_graph_verify_receipt_json(&receipt);
            write_stdout_explicit(rendered.as_bytes())?;
            Ok(())
        }
        CommandMode::Diff {
            old,
            new,
            require_same_tensors,
            cost_params,
            output,
        } => {
            // Sequential read-decode-drop keeps peak memory bounded well below 256 MiB.
            let old_plan = {
                let old_bytes =
                    read_input_bounded(&old, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
                parse_compiled_plan_for_diff(&old_bytes)?
            };
            let new_plan = {
                let new_bytes =
                    read_input_bounded(&new, MAX_COMPILED_BYTES, LimitResource::CompiledBytes)?;
                parse_compiled_plan_for_diff(&new_bytes)?
            };
            let diff =
                diff_compiled_plans(&old_plan, &new_plan, &cost_params, require_same_tensors)?;
            drop(old_plan);
            drop(new_plan);
            let rendered = render_plan_diff_json_checked(&diff)?;
            if let Some(out_arg) = output {
                write_output_atomic(
                    &out_arg,
                    &[old.as_os_str(), new.as_os_str()],
                    rendered.as_bytes(),
                )?;
            } else {
                write_stdout_explicit(rendered.as_bytes())?;
            }
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let json = render_error_json(&err);
            let stderr = io::stderr();
            let mut locked = stderr.lock();
            let _ = locked.write_all(json.as_bytes());
            let _ = locked.flush();
            ExitCode::from(err.exit_code())
        }
    }
}
