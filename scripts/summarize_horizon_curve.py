"""Generate JSON and Markdown evidence from paired horizon replays."""

import argparse
import json
from pathlib import Path

from gaussaudit.horizon import summarize_horizon_pairs


def load_branch(root, branch):
    paths = sorted((root / branch).glob("seed_*/result.json"))
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]


def markdown(summary):
    lines = [
        "# Multi-horizon paired replay summary",
        "",
        ("Statistical unit: process-isolated outer seed; repeated horizons "
         "within a seed are one correlated trajectory."),
        "",
        "| Step | Mean PSNR delta | Worst | Positive seeds | Sign agreement with final | Gate |",
        "|---:|---:|---:|---:|---:|---|",
    ]
    for item in summary["horizons"]:
        lines.append(
            f"| {item['step']} | {item['mean_psnr_delta_db']:+.6f} dB | "
            f"{item['worst_psnr_delta_db']:+.6f} dB | "
            f"{item['positive_seed_count']}/{item['outer_seed_count']} | "
            f"{item['sign_agreement_with_final_count']}/{item['outer_seed_count']} | "
            f"{'accept' if item['all_seed_gate_accepts'] else 'abstain'} |")
    resource = summary["resource_delta_mean"]
    lines.extend([
        "",
        "## Mean resource deltas (direct - no-op)",
        "",
        f"- Gaussians: {resource['gaussian_count']:+.1f}",
        f"- Training time: {resource['training_seconds']:+.3f} s",
        f"- Peak memory: {resource['peak_memory_mb']:+.1f} MiB",
        (f"- LPIPS: {resource['lpips']:+.6f}"
         if resource["lpips"] is not None else
         "- LPIPS: not collected in this replay"),
        (f"- Median FPS: {resource['fps_median']:+.3f}"
         if resource["fps_median"] is not None else
         ("- Median FPS: excluded because no paired run passed the "
          "predefined 1.20x within-run stability check")),
        (f"- Stable FPS pairs: "
         f"{summary['throughput_stable_pair_count']}/"
         f"{len(summary['outer_seeds'])}"),
        "",
    ])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-markdown", required=True)
    parser.add_argument("--margin-db", type=float, default=0.0)
    args = parser.parse_args()
    root = Path(args.root)
    summary = summarize_horizon_pairs(
        load_branch(root, "no_op"), load_branch(root, "direct"),
        margin_db=args.margin_db)
    output_json = Path(args.output_json)
    output_markdown = Path(args.output_markdown)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_markdown.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8")
    output_markdown.write_text(markdown(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
