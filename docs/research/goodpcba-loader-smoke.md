# GOOD-PCBA loader and smoke test

**Status:** split-preserving loader and CPU smoke runner implemented; the pinned-data one-epoch CPU smoke passed on 2026-12-06. Dataset-scale and confirmatory experiments remain pending.

## Loader

`build_goodpcba_loaders` consumes the extracted processed training and OOD-validation files plus the JSON outputs from `rid-goodpcba-preflight`. It checks the pinned archive identity, expected processed file sizes, expected validation source, complete non-overlapping discovery/validation indices, actual scaffold-group IDs, and train-versus-validation group disjointness. It constructs three loaders:

- training: official scaffold/covariate training split;
- discovery: first half of OOD-validation scaffold groups from the deterministic preflight partition;
- validation: disjoint second half of those OOD-validation scaffold groups.

The official OOD test file is never opened by the loader. Optional graph limits create deterministic smoke subsets.

## Smoke command

```bash
rid-goodpcba-smoke --preflight-dir goodpcba-preflight-results \
  --output goodpcba-smoke-results --seed 2026 \
  --train-graphs 256 --eval-graphs 128 --epochs 1
```

The smoke run verifies data loading, a forward/backward training pass, and masked multi-label metrics. It is not a confirmatory experiment and must not be used to claim that RID improves performance. A preregistered multi-seed comparison against matched baselines is still required.


## Executed smoke evidence

GitHub Actions run [47642110528](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47642110528)
completed successfully. A second run [47643303672](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47643303672)
repeated the smoke and verified that artifacts contain only summaries and
split indices, not extracted graph tensors. After loader-level scaffold-group
revalidation merged, run [47644978583](https://github.com/abeezfaulad/Recursive-Intelligence-Development/actions/runs/47644978583)
passed again and recorded 83,440 training scaffold groups, 9,796 OOD-validation
groups, and disjoint 4,898-group discovery and validation partitions. Seed 2026; CPU; one epoch; batch size 32; 256
training graphs; 128 discovery graphs; 128 validation graphs; 9 input channels;
128 assay tasks. Training loss was 0.6541. Discovery macro average precision
was 0.1551 across 60 evaluable tasks; validation macro average precision was
0.1214 across 46 evaluable tasks.

This confirms that the pinned data can be loaded, a forward/backward pass can
run, and masked metrics can be computed. These metrics are not a model
comparison, not a RID intervention result, and not evidence of generalization.
The official OOD test split was not loaded by the model loader or evaluated.

The uploaded artifact is retained for 30 days. Subsequent workflow runs now
remove extracted graph tensors before uploading metadata and smoke summaries,
so raw processed datasets are not retained as workflow artifacts.
