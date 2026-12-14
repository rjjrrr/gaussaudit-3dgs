"""The four stable public commands: propose, audit, apply and summarize."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

from .certificate import build_certificate
from .checkpoint import apply_certificate, inspect_checkpoint
from .io import read_json, write_json
from .legacy import run_legacy_audit
from .multihorizon import (
    build_multihorizon_certificate, evidence_from_summaries)
from .providers import (
    external_ranked_proposal,
    proposal_from_scores,
    random_proposal,
    read_numeric_column,
    spare_runtime_proposal,
)
from .summarize import markdown, summarize_replays
from .reproducibility import (
    build_runtime_action_certificate, runtime_markdown,
    summarize_runtime_manifest)


def _checkpoint_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--iteration", type=int)
    parser.add_argument("--gaussian-count", type=int)


def _checkpoint_metadata(args: argparse.Namespace, score_count: int | None = None):
    try:
        metadata = inspect_checkpoint(args.checkpoint)
    except Exception:
        # Portable fixtures and non-Graphdeco providers may use an opaque
        # checkpoint artifact. Explicit metadata remains mandatory in that
        # case; real Graphdeco checkpoints are always introspected.
        if args.iteration is None or (args.gaussian_count is None and score_count is None):
            raise ValueError(
                "checkpoint inspection failed; --iteration and "
                "--gaussian-count are required for an opaque artifact")
        from .io import hash_file
        metadata = {
            "sha256": hash_file(args.checkpoint),
            "iteration": args.iteration,
            "gaussian_count": args.gaussian_count or score_count,
        }
    if args.iteration is not None and args.iteration != metadata["iteration"]:
        raise ValueError("--iteration does not match checkpoint")
    if args.gaussian_count is not None and args.gaussian_count != metadata["gaussian_count"]:
        raise ValueError("--gaussian-count does not match checkpoint")
    if score_count is not None and score_count != metadata["gaussian_count"]:
        raise ValueError("provider rows do not match checkpoint Gaussian count")
    return metadata


def _propose(args: argparse.Namespace) -> int:
    if args.provider == "random":
        metadata = _checkpoint_metadata(args)
        proposal = random_proposal(
            provider_commit=args.provider_commit,
            checkpoint_sha256=metadata["sha256"],
            checkpoint_iteration=metadata["iteration"],
            gaussian_count=metadata["gaussian_count"],
            budget=args.budget,
            seed=args.seed,
            operation=args.operation,
        )
    elif args.provider == "external":
        source = read_json(args.provider_json)
        metadata = _checkpoint_metadata(args)
        proposal = external_ranked_proposal(
            payload=source,
            provider=args.external_provider,
            provider_commit=args.provider_commit,
            checkpoint_sha256=metadata["sha256"],
            checkpoint_iteration=metadata["iteration"],
            gaussian_count=metadata["gaussian_count"],
            budget=args.budget,
            seed=args.seed,
            operation=args.operation,
        )
        proposal["config"]["source"] = str(Path(args.provider_json).resolve())
    elif args.provider == "spare":
        weights = read_numeric_column(args.provider_csv, args.weight_column)
        gradients = read_numeric_column(args.provider_csv, args.gradient_column)
        metadata = _checkpoint_metadata(args, len(weights))
        proposal = spare_runtime_proposal(
            provider_commit=args.provider_commit,
            checkpoint_sha256=metadata["sha256"],
            checkpoint_iteration=metadata["iteration"],
            densify_weight=weights,
            gradient_norm=gradients,
            budget=args.budget,
            seed=args.seed,
            operation=args.operation,
            config={
                "source": str(Path(args.provider_csv).resolve()),
                "weight_column": args.weight_column,
                "gradient_column": args.gradient_column,
                "official_semantics": "gradient_norm * get_densify_weight",
            },
        )
    else:
        scores = read_numeric_column(args.provider_csv, args.score_column)
        metadata = _checkpoint_metadata(args, len(scores))
        proposal = proposal_from_scores(
            provider=args.provider,
            provider_commit=args.provider_commit,
            checkpoint_sha256=metadata["sha256"],
            checkpoint_iteration=metadata["iteration"],
            scores=scores,
            budget=args.budget,
            seed=args.seed,
            operation=args.operation,
            config={"source": str(Path(args.provider_csv).resolve())},
        )
    # Revalidate after CLI-level provenance enrichment so proposal_id always
    # hashes the exact payload written to disk.
    from .schema import validate_proposal
    proposal = validate_proposal(proposal)
    write_json(proposal, args.output)
    print(json.dumps(proposal, indent=2, ensure_ascii=False))
    return 0


def _audit(args: argparse.Namespace) -> int:
    if args.legacy_root:
        return run_legacy_audit(args.legacy_root, args.legacy_args)
    proposal = read_json(args.proposal)
    if args.runtime_manifest:
        manifest = read_json(args.runtime_manifest)
        if manifest.get("proposal_id") != proposal.get("proposal_id"):
            raise ValueError(
                "runtime manifest proposal_id does not match proposal")
        runtime_certificate = summarize_runtime_manifest(manifest)
        certificate = build_runtime_action_certificate(
            proposal, runtime_certificate, operation=args.operation)
        write_json(certificate, args.output)
        print(json.dumps(certificate, indent=2, ensure_ascii=False))
        return 0
    if args.horizon_summary:
        summaries = {}
        for specification in args.horizon_summary:
            try:
                horizon_text, path = specification.split("=", 1)
                horizon = int(horizon_text)
            except (ValueError, TypeError):
                raise ValueError(
                    "--horizon-summary must use STEPS=PATH")
            if horizon in summaries:
                raise ValueError("duplicate horizon summary")
            summaries[horizon] = read_json(path)
        evidence = evidence_from_summaries(
            summaries, scene=args.scene, comparison=args.comparison)
        certificate = build_multihorizon_certificate(
            proposal,
            evidence,
            operation=args.operation,
            minimum_gain_db=args.minimum_gain_db,
            required_outer_runs=args.required_outer_runs,
        )
        write_json(certificate, args.output)
        print(json.dumps(certificate, indent=2, ensure_ascii=False))
        return 0
    if args.legacy_outer_results:
        observations = _legacy_outer_observations(args.legacy_outer_results)
    else:
        observations_payload = read_json(args.observations)
        observations = (
            observations_payload["observations"]
            if isinstance(observations_payload, dict) else observations_payload)
    certificate = build_certificate(
        proposal,
        observations,
        minimum_gain_db=args.minimum_gain_db,
        required_outer_runs=args.required_outer_runs,
    )
    write_json(certificate, args.output)
    print(json.dumps(certificate, indent=2, ensure_ascii=False))
    return 0


def _legacy_outer_observations(root: str) -> list[dict]:
    """Import one-packet summaries from process-isolated outer directories."""
    directories = sorted(
        path for path in Path(root).glob("outer_*") if path.is_dir())
    if not directories:
        raise ValueError("legacy outer result root has no outer_* directories")
    observations = []
    for outer_run, directory in enumerate(directories):
        path = directory / "audit_summary.json"
        if not path.is_file():
            raise ValueError(f"missing legacy audit summary: {path}")
        summary = read_json(path)
        if summary.get("status") != "pass" or summary.get("packet_count") != 1:
            raise ValueError("legacy import requires a passing one-packet audit")
        for operation in ("clone", "split"):
            operation_data = summary.get("operations", {}).get(operation)
            gain = (operation_data or {}).get("gain", {}).get("mean")
            if gain is None:
                raise ValueError(f"legacy summary lacks {operation} gain")
            observations.append({
                "operation": operation,
                "outer_run": outer_run,
                "psnr_gain_db": float(gain),
            })
    return observations


def _apply(args: argparse.Namespace) -> int:
    result = apply_certificate(
        graphdeco_root=args.graphdeco_root,
        checkpoint_path=args.checkpoint,
        certificate_path=args.certificate,
        output_path=args.output_checkpoint,
    )
    write_json(result, args.receipt)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def _summarize(args: argparse.Namespace) -> int:
    if args.runtime_manifest:
        manifest = read_json(args.runtime_manifest)
        summary = summarize_runtime_manifest(manifest)
        write_json(summary, args.output_json)
        target = Path(args.output_markdown)
        target.parent.mkdir(parents=True, exist_ok=True)
        # ``Path.write_text(newline=...)`` is Python 3.10-incompatible.
        # The generated Markdown contains explicit ``\n`` separators already.
        target.write_text(runtime_markdown(summary), encoding="utf-8")
        print(f"wrote {args.output_json} and {args.output_markdown}")
        return 0
    paths = sorted({
        match for pattern in args.inputs for match in glob.glob(pattern)})
    if not paths:
        raise ValueError("no replay files matched --inputs")
    rows = [read_json(path) for path in paths]
    summary = summarize_replays(rows)
    write_json(summary, args.output_json)
    target = Path(args.output_markdown)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(markdown(summary), encoding="utf-8")
    print(f"wrote {args.output_json} and {args.output_markdown}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gaussaudit",
        description="Proposal-preserving counterfactual auditing for 3DGS")
    sub = parser.add_subparsers(dest="command", required=True)

    propose = sub.add_parser("propose", help="normalize a provider ranking")
    propose.add_argument(
        "--provider", choices=("gradient", "multiview", "spare", "random", "external"),
        required=True)
    propose.add_argument("--provider-commit", required=True)
    _checkpoint_args(propose)
    propose.add_argument("--provider-csv")
    propose.add_argument("--provider-json")
    propose.add_argument("--external-provider", default="external")
    propose.add_argument("--score-column", default="score")
    propose.add_argument("--weight-column", default="densify_weight")
    propose.add_argument("--gradient-column", default="gradient_norm")
    propose.add_argument("--budget", type=int, required=True)
    propose.add_argument("--seed", type=int, default=3407)
    propose.add_argument("--operation", choices=("clone", "split"), default="clone")
    propose.add_argument("--output", required=True)
    propose.set_defaults(handler=_propose)

    audit = sub.add_parser("audit", help="build a risk-aware decision certificate")
    audit.add_argument("--proposal")
    audit.add_argument("--observations")
    audit.add_argument("--legacy-outer-results")
    audit.add_argument(
        "--runtime-manifest",
        help="bind replicated runtime evidence to the proposed action")
    audit.add_argument(
        "--horizon-summary", action="append",
        help="paired replay summary as STEPS=PATH; repeat for each horizon")
    audit.add_argument("--scene")
    audit.add_argument("--comparison", default="direct_minus_no_op")
    audit.add_argument("--operation", choices=("clone", "split"), default="clone")
    audit.add_argument("--minimum-gain-db", type=float, default=0.0)
    audit.add_argument("--required-outer-runs", type=int, default=3)
    audit.add_argument("--output")
    audit.add_argument("--legacy-root")
    audit.add_argument("legacy_args", nargs=argparse.REMAINDER)
    audit.set_defaults(handler=_audit)

    apply = sub.add_parser("apply", help="immutably apply an accepted certificate")
    apply.add_argument("--graphdeco-root", required=True)
    apply.add_argument("--checkpoint", required=True)
    apply.add_argument("--certificate", required=True)
    apply.add_argument("--output-checkpoint", required=True)
    apply.add_argument("--receipt", required=True)
    apply.set_defaults(handler=_apply)

    summarize = sub.add_parser("summarize", help="aggregate long-horizon evidence")
    summarize_source = summarize.add_mutually_exclusive_group(required=True)
    summarize_source.add_argument("--inputs", nargs="+")
    summarize_source.add_argument("--runtime-manifest")
    summarize.add_argument("--output-json", required=True)
    summarize.add_argument("--output-markdown", required=True)
    summarize.set_defaults(handler=_summarize)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "propose":
        if args.provider in {"gradient", "multiview", "spare"} and not args.provider_csv:
            parser.error("--provider-csv is required for the selected provider")
        if args.provider == "external" and not args.provider_json:
            parser.error("--provider-json is required for external")
    if args.command == "audit":
        if args.legacy_root:
            if not args.legacy_args:
                parser.error("legacy audit requires arguments after --")
        elif not (args.proposal and args.output and
                  (args.observations or args.legacy_outer_results
                   or args.runtime_manifest
                   or args.horizon_summary)):
            parser.error(
                "certificate audit requires --proposal, --output, and either "
                "--observations or --legacy-outer-results")
        if args.horizon_summary and not args.scene:
            parser.error("--scene is required with --horizon-summary")
    try:
        return int(args.handler(args))
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.error(str(error))
        return 2


if __name__ == "__main__":
    sys.exit(main())
