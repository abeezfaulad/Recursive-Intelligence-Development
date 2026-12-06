# GOOD-PCBA loader and smoke test

**Status:** split-preserving loader and small CPU smoke runner implemented; dataset-scale and confirmatory experiments remain pending.

## Loader

`build_goodpcba_loaders` consumes the extracted processed training and OOD-validation files plus the JSON outputs from `rid-goodpcba-preflight`. It checks the pinned archive identity, expected processed file sizes, expected validation source, and non-overlap of discovery/validation indices. It constructs three loaders:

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
