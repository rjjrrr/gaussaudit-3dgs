# Third-party integration

GaussAudit's dependency-free core is MIT licensed. It does not redistribute
the following projects:

- **3D Gaussian Splatting**, Graphdeco/Inria. GPU execution uses a separately
  obtained checkout under its non-commercial research/evaluation license.
- **SPARE-GS**, Zhang Chen et al. The adapter calls the separately obtained
  `OnlineBudgetManager.get_densify_weight` implementation and records its Git
  commit. Regional budgeting remains SPARE-GS's contribution.
- **LPIPS**, Richard Zhang et al. Evaluation uses the AlexNet LPIPS weights and
  their upstream licensing terms.

Users must review and comply with each upstream license. GaussAudit's MIT
license applies only to original files in this repository.

