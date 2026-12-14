# GaussAudit

**Proposal-preserving counterfactual densification auditing for
resource-bounded 3D Gaussian Splatting.**

3DGS methods usually propose high-gradient Gaussians and mutate topology in the
same step. GaussAudit asks a different question: *does this exact clone or split
remain beneficial on matched future trajectories?* It accepts the operation
only when every required process-isolated outer run clears the risk margin;
otherwise it abstains.

Version 0.5 validates the same control plane as a **resource-aware autonomous
densification decision framework**: it evaluates nested action budgets,
rejects persistently negative candidates early, and selects only among
risk-certified Pareto points. Proposal ranking, counterfactual replay,
runtime calibration and certificate-based apply remain unchanged.

> Status: engineering-complete control plane, real Graphdeco writeback, official
> SPARE-GS provider and frozen Chair/Ship/Bonsai GPU evidence. This is a
> risk-control result, not a reconstruction SOTA claim.

## Why this is different

- Proposal methods stay external: gradient, multiview, SPARE-GS or another
  method can supply the exact parent set.
- `action_hash` detects when nominally different methods realize the same
  topology mutation.
- A content-bound certificate prevents stale proposal/checkpoint writeback.
- A successive multi-horizon certificate rejects short-term gains that reverse
  later; incomplete long-horizon coverage always abstains.
- A runtime-replicated certificate estimates an empirical no-op drift floor
  and rejects effects that do not survive seed, process and execution-schedule
  variation.
- Frozen no-op controls can be reused across pre-registered action budgets;
  split-root manifests retain provenance while avoiding redundant GPU runs.
- `apply` never overwrites a source checkpoint and reloads its temporary output
  before publication.
- A real Ship checkpoint writeback was verified at 91,853 -> 91,981 Gaussians
  and continued training in a fresh CUDA process.
- The accepted Bonsai runtime certificate was also written back at
  250,000 -> 252,048 Gaussians; the source hash stayed unchanged and the new
  checkpoint completed 10 optimizer steps in a fresh CUDA process.
- CPU schema and evidence tests do not require CUDA or Graphdeco.

## Ten-minute CPU demo

```bash
python -m pip install -e ".[test]"

gaussaudit propose \
  --provider spare \
  --provider-commit fixture \
  --checkpoint examples/opaque_checkpoint.txt \
  --iteration 3000 --gaussian-count 4 \
  --provider-csv examples/spare_runtime.csv \
  --budget 2 --output demo/proposal.json

gaussaudit audit \
  --proposal demo/proposal.json \
  --observations examples/observations.json \
  --output demo/certificate.json

python -m pytest
```

The demo uses an opaque text checkpoint so it is dependency-free. Real
Graphdeco `.pth` files are introspected and hashed directly.

Replay manifests use portable roots:

```bash
export GAUSSAUDIT_DATA_ROOT=/datasets
export GAUSSAUDIT_ARTIFACT_ROOT=/artifacts
```

## GPU workflow

1. Export SPARE-GS's real runtime state by calling
   `integrations/spare_gs/export_runtime.py` immediately before densification.
2. Run `gaussaudit propose` against the matching Graphdeco checkpoint.
3. Use the already process-isolated runner:

```bash
gaussaudit audit --legacy-root /path/to/gaussaudit-graphdeco -- \
  -s /data/scene \
  --checkpoint /models/chkpnt3000.pth \
  --proposal_file /artifacts/proposal.json \
  --packet_mode direct_ranked \
  --packet_count 1 --packet_size 128 \
  --repeats 3 --shadow_steps 500 \
  -o /artifacts/audit
```

4. Convert complete outer observations to a certificate and apply it:

```bash
gaussaudit apply \
  --graphdeco-root /path/to/gaussaudit-graphdeco \
  --checkpoint /models/chkpnt3000.pth \
  --certificate /artifacts/certificate.json \
  --output-checkpoint /artifacts/chkpnt3000_audited.pth \
  --receipt /artifacts/apply_receipt.json
```

5. Continue no-op/direct/audited branches using identical cameras and outer
   seeds, then aggregate:

```bash
gaussaudit summarize \
  --inputs "/artifacts/replay/*.json" \
  --output-json /artifacts/summary.json \
  --output-markdown /artifacts/summary.md
```

For nondeterministic long trajectories, aggregate registered runtime
replicates and execution schedules instead of trusting one replay:

```bash
gaussaudit summarize \
  --runtime-manifest configs/ship_runtime_replicates.json \
  --output-json /artifacts/runtime_certificate.json \
  --output-markdown /artifacts/runtime_certificate.md
```

## Frozen v0.5 validation

All decisions below use four independent runtime blocks, three outer seeds per block, a 3,000-step fixed-topology continuation, all standard test views, and the unchanged max same-seed no-op drift gate.

| Scene | Action | Budget | Mean ΔPSNR | Worst ΔPSNR | Decision |
|---|---|---:|---:|---:|---|
| Bonsai | SPARE clone | 2048 | +0.0474 | +0.0378 | accept |
| Bonsai | Gradient clone | 2048 | +0.0615 | +0.0503 | accept |
| Bonsai | Random clone | 2048 | +0.0125 | +0.0021 | abstain |
| Ship | SPARE clone | 512 | -0.1586 | -1.2323 | abstain |
| Ship | SPARE clone | 1024 | +0.1006 | -0.9269 | abstain |
| Ship | SPARE clone | 2048 | -0.1827 | -1.0003 | abstain |
| Bonsai | SPARE split | 2048 | +0.0431 | +0.0136 | abstain |

Bonsai's measured drift floor is `0.0192 dB`. The stronger v0.5 protocol supersedes historical v0.4 action decisions; in particular, Gradient is now accepted rather than rejected. Ship is an existing frozen development scene, not untouched validation.

Reproduce the evidence with the registered manifests under `configs/v0_5/`; compact raw JSON, hashes, summaries, and figures are under `results/v0_5/`. Large checkpoints and worker outputs are intentionally external.

![Risk-certified decision margin](results/v0_5/figures/decision_margin.png)

Final deliverables: [中文论文初稿](论文初稿.md), [最终实验报告](最终实验报告.md), and the canonical [results table](results/v0_5/final_results.csv).

## Exact reproduction and integrity check

The frozen evidence is reproducible at three levels:

1. **Evidence replay without a GPU.** Verify every retained JSON/CSV/figure,
   all proposal identities and all registered manifests:

```powershell
python scripts/verify_release.py
python -m pytest
python scripts/generate_v0_5_figures.py --output build/reproduced_figures
python scripts/verify_release.py
```

The regeneration command writes outside the frozen evidence directory. Its
machine-readable `build/final_results.csv` can be compared directly with the
canonical CSV; PDF metadata is not treated as scientific evidence.

2. **Local artifact verification.** With the two checkpoints and the retained
   Graphdeco runtime in the parent directory:

```powershell
python scripts/verify_release.py `
  --artifact-root /path/to/artifacts `
  --graphdeco-root /path/to/gaussian-splatting
```

3. **Full GPU replay.** The PowerShell launchers are resumable and start one
   CUDA process for every scene/action/seed:

```powershell
.\scripts\run_v0_5_confirmation.ps1
.\scripts\run_v0_5_scene_validation.ps1
.\scripts\run_v0_5_split_validation.ps1
```

The exact Windows/CUDA/package versions, checkpoint SHA256 values and hashes of
the seven retained Graphdeco runtime files are frozen in
`configs/v0_5/environment_rtx4060.json`. The historical SPARE runtime CSV path
remains inside each content-bound proposal because changing that field would
change `proposal_id`; replay does not require the CSV because the exact ordered
candidate indices and scores are embedded in the proposal. The CSV can be
regenerated from a matching checkpoint with
`integrations/spare_gs/export_runtime.py`.

## Repository map

- `gaussaudit/`: schemas, identities, providers, budget/adaptive/calibration
  logic, certificates, immutable apply, reporting and CLI.
- `integrations/spare_gs/`: official-runtime exporter; SPARE-GS remains an
  external dependency with its own license.
- `integrations/graphdeco/replay_worker.py`: minimal fixed-topology GPU worker
  used by all retained v0.5 launchers.
- `configs/v0_5/`: frozen manifests and exact proposal controls.
- `tests/`: dependency-free control-plane and end-to-end fixture tests.
- `results/v0_5/`: 108 compact raw GPU records, decision evidence, one canonical
  CSV table, SHA256 manifest and paper figures.
- `scripts/verify_release.py`: one-command integrity check for evidence,
  proposals, manifests and optional external checkpoints/runtime files.
- `论文初稿.md` / `最终实验报告.md`: the only paper and experiment narratives.

## Attribution

This repository does not redistribute Graphdeco or SPARE-GS source code.
GPU integration requires their separately obtained repositories and licenses.
Please cite the original 3DGS work and
[SPARE-GS](https://github.com/ZhangChen2022/SPARE-GS-code). The SPARE adapter
uses the official `OnlineBudgetManager.get_densify_weight` semantics; regional
budgeting is not claimed as a GaussAudit contribution.
