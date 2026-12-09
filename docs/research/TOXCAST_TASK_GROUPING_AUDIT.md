# Provisional ToxCast assay-family grouping

**Status: provisional, not independently reviewed. Do not treat this map as a preregistered independent-task partition.**

## Source

The task-name universe is pinned to DeepChem's `TOXCAST_TASKS` list in `deepchem/molnet/load_function/toxcast_datasets.py` at commit `455d07f3e17e880a4d980b5b0365e4a02b417e14`. The mapping covers 617 assay task names and currently yields 378 provisional groups.

## Grouping rules

The mapping is generated without assay outcome labels. It conservatively co-groups task-name variants that appear to represent the same assay family:

- Tanguay zebrafish endpoints are grouped under `Tanguay_ZF`; NHEERL zebrafish endpoints under `NHEERL_ZF`.
- TOX21 AutoFluor cell/media and color-channel variants are grouped by cell model; TOX21 p53 BLA channel/ratio/viability variants are grouped under `TOX21_p53_BLA`.
- Terminal direction/readout variants are stripped: `Negative`, `Positive`, `dn`, `up`, `down`, `Agonist`, `Antagonist`, `ch1`, `ch2`, `ratio`, `viability`, `blue`, and `green`.
- Terminal timepoint suffixes (for example `24h`, `80hr`, `120hpf`, and four-digit assay time codes) are stripped so repeated timepoints remain in one group.
- Other task names remain distinct after this normalization; in particular, different NVS target names are not collapsed into one broad platform group.

## Important limitations

This is a naming-convention heuristic, not an EPA-curated biological/assay ontology. It can both over-group and under-group related assays. Before confirmatory use, independently crosswalk the task names to the matching ToxCast/invitrodb assay-component and endpoint metadata, review every group, and record any corrections in a versioned mapping. The grouped preflight is only a sensitivity analysis until that review is complete.

The preflight manifest stores the full task-to-group mapping and its SHA-256, so the exact allocation is reproducible.

## Provisional grouped preflight observation

The map produced 378 groups over 617 task names. Its canonical JSON mapping SHA-256, as recorded by the preflight manifest, is `fe5439f58d35ec36b50659d6d7bbc787b4501fa516bcfa36d3366b6166635815`. The grouped real-data preflight (workflow run 48236135897) allocated 189/94/95 groups to meta-training/development/confirmatory and 332/137/148 assay tasks to those roles. All 137 development and 148 confirmatory assay tasks met the ten-distinct-training-scaffold support rule.

This result establishes only that the *provisional mapping* is executable and has enough training-side support under the current threshold. It does not validate biological independence or the correctness of family assignments. The map must be crosswalked to official EPA/invitrodb assay-component and endpoint metadata and reviewed before the confirmatory task population can be frozen.