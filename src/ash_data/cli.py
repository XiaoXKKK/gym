"""Command-line entry point for the version-updatable ash-data pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from ash_core.config import SP_ROOT
from ash_data.diff import diff_ir, render_diff_markdown
from ash_data.pipeline import compile_from_ir_sources, load_ir, save_ir
from ash_data.stronghold_loader import load_stronghold_protocol_dir
from ash_data.version_workflow import audit_stronghold_version, render_version_profile_scaffold

_DEFAULT_SP_ROOT = SP_ROOT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ash-data",
        description="Stronghold Protocol version-updatable data compiler and diff auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    compile_cmd = sub.add_parser("compile", help="Compile local raw bundle into validated IR.")
    compile_cmd.add_argument("--raw-dir", type=Path, required=True)
    compile_cmd.add_argument("--output", type=Path, required=True)
    compile_cmd.add_argument("--game-version", required=True)
    compile_cmd.add_argument("--source-commit", default="local")

    sp_cmd = sub.add_parser(
        "load-sp",
        help="Compile a Stronghold-Protocol data directory into validated IR.",
    )
    sp_cmd.add_argument("--data-dir", type=Path, required=True)
    sp_cmd.add_argument("--output", type=Path, required=True)
    sp_cmd.add_argument("--game-version", default=None)

    diff_cmd = sub.add_parser("diff", help="Diff two compiled IR files and scan mechanic coverage.")
    diff_cmd.add_argument("--old-ir", type=Path, required=True)
    diff_cmd.add_argument("--new-ir", type=Path, required=True)
    diff_cmd.add_argument("--output", type=Path, default=None)

    audit_cmd = sub.add_parser(
        "audit-version",
        help="Run full IR diff + bb-audit.mjs + kit-coverage.mjs between two SP versions.",
    )
    audit_cmd.add_argument(
        "--version", required=True, help="Target version ID (e.g. act3autochess@V3_1_1)"
    )
    audit_cmd.add_argument("--base-version", default="act2autochess")
    audit_cmd.add_argument("--sp-root", type=Path, default=_DEFAULT_SP_ROOT)
    audit_cmd.add_argument("--no-node", action="store_true")
    audit_cmd.add_argument("--output", type=Path, default=None)

    scaffold_cmd = sub.add_parser(
        "scaffold-version",
        help="Generate a Stronghold-Protocol version profile .mjs scaffold for a new patch.",
    )
    scaffold_cmd.add_argument(
        "--version", required=True, help="New version ID (e.g. act3autochess@V3_2)"
    )
    scaffold_cmd.add_argument("--season", default="act3autochess")
    scaffold_cmd.add_argument("--subversion", required=True, help="Subversion key (e.g. V3_2)")
    scaffold_cmd.add_argument(
        "--source", choices=["kengxxiao", "arknightsassets"], default="kengxxiao"
    )
    scaffold_cmd.add_argument("--source-sha", required=True)
    scaffold_cmd.add_argument("--layout", default="regulation")
    scaffold_cmd.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "compile":
        ir = compile_from_ir_sources(
            raw_dir=args.raw_dir,
            game_version=args.game_version,
            source_commit=args.source_commit,
        )
        save_ir(ir, args.output)
        print(f"Compiled IR for {ir.game_version} -> {args.output}")
    elif args.command == "load-sp":
        ir = load_stronghold_protocol_dir(
            data_dir=args.data_dir,
            game_version=args.game_version,
        )
        save_ir(ir, args.output)
        print(
            f"Loaded Stronghold-Protocol IR {ir.game_version} "
            f"({len(ir.operators)} ops, {len(ir.enemies)} enemies, {len(ir.equips)} items) "
            f"-> {args.output}"
        )
    elif args.command == "diff":
        old_ir = load_ir(args.old_ir)
        new_ir = load_ir(args.new_ir)
        md = render_diff_markdown(diff_ir(old_ir, new_ir))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(md, encoding="utf-8")
            print(f"Wrote diff report -> {args.output}")
        else:
            print(md)
    elif args.command == "audit-version":
        res = audit_stronghold_version(
            sp_root=args.sp_root,
            target_version=args.version,
            base_version=args.base_version,
            run_node_tools=not args.no_node,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(res.markdown_report, encoding="utf-8")
            print(f"Wrote version audit report -> {args.output}")
        else:
            print(res.markdown_report)
    elif args.command == "scaffold-version":
        content = render_version_profile_scaffold(
            version_id=args.version,
            season=args.season,
            subversion=args.subversion,
            source_sha=args.source_sha,
            source=args.source,
            layout=args.layout,
        )
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(content, encoding="utf-8")
            print(f"Wrote version profile scaffold -> {args.output}")
        else:
            print(content)


if __name__ == "__main__":
    main()
