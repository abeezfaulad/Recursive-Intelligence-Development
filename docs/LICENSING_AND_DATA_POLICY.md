# RID software licensing and third-party data policy

**Scope:** RID/RIDPy software distribution and research datasets.
**Policy status:** operational restriction; not a legal opinion.

## 1. RID software license

RID's original software is distributed under the Apache License, Version 2.0
(Apache-2.0).

The authoritative repository-level indicators must remain aligned:

- Root `LICENSE`: full Apache License 2.0 text.
- `pyproject.toml`: `license = "Apache-2.0"` and `license-files = ["LICENSE"]`.
- `CITATION.cff`: `license: Apache-2.0`.
- README and package documentation: describe the RID software license as Apache-2.0.

Do not change the distribution's license to GPL merely because a separately
licensed dataset or tool is used in research. Conversely, the Apache license
for RID code does not relicense third-party material.

## 2. GOOD benchmark: code and dataset are distinct

The GOOD project README states that GOOD datasets are MIT-licensed and GOOD
code is GPL-3.0-licensed. These are separate claims about separate materials.
RID's GOOD-PCBA adapter must remain independently implemented: do not copy,
vendor, import, or incorporate GOOD's GPL-licensed loader implementation into
the Apache-licensed RID runtime.

The GOOD dataset-license document linked from the project has not yet been
independently inspected. The README statement is recorded as the project's
published assertion, not as a completed legal verification of every record
inside GOOD-PCBA.

## 3. GOOD-PCBA and PubChem provenance boundary

GOOD-PCBA is derived from MoleculeNet PCBA and PubChem BioAssay records.
PubChem identifies source-specific contributor terms and directs users to
check the relevant contributing source. Therefore the GOOD project's general
MIT dataset statement alone is not treated by this repository as sufficient
clearance for every upstream assay record, tested substance, or downstream
redistribution.

The repository has an exact inventory of 128 PubChem assay identifiers, but
that inventory is not equivalent to 128 completed source/licence checks.
One source-level spot check does not clear the remaining records. The source
terms for molecular structures and tested substances also require review.

Primary records to consult:

- GOOD project: https://github.com/divelab/GOOD
- GOOD-PCBA dataset implementation documentation:
  https://good.readthedocs.io/en/latest/_modules/GOOD/data/good_datasets/good_pcba.html
- Pinned GOOD mirror snapshot:
  https://huggingface.co/datasets/citrinegui/GOOD/tree/29cf40c24604cefaf95f9bd8eb055608ad09da86
- PubChem download and contributor licensing guidance:
  https://pubchem.ncbi.nlm.nih.gov/docs/downloads
- PubChem data-source provenance:
  https://pubchem.ncbi.nlm.nih.gov/docs/data-sources

The detailed preliminary audit and AID inventory are tracked in
[the GOOD-PCBA licensing audit PR](https://github.com/abeezfaulad/Recursive-Intelligence-Development/pull/67).
That audit remains preliminary.

## 4. Current operational restrictions

Until the upstream terms and attribution are resolved:

1. Do not bundle GOOD-PCBA archives in RIDPy wheels or source distributions.
2. Do not commit the archive, extracted graph records, or dataset-derived
   tensors to the repository.
3. Do not upload those materials as public CI artifacts or publish a mirror.
4. Keep any permitted internal research copy outside the software package and
   restrict access to the project research environment.
5. Do not redistribute dataset-derived artifacts unless a separate review
   establishes that the relevant source terms permit it.
6. Preserve the pinned dataset snapshot, checksum, retrieval details, and
   provenance notes in experiment manifests.
7. Cite GOOD and MoleculeNet in research outputs, and add source-level
   attribution when the assay/source register establishes it.
8. Recheck terms before commercial use, public release, or redistribution.

These are conservative project controls. They do not assert that every form of
local use is legally permitted, nor do they substitute for legal advice.

## 5. Required clearance evidence

The dataset gate may be reconsidered only after the project records:

- the exact linked GOOD dataset-license text and its version/source;
- a source/depositor and licence/terms disposition for each of the 128 AIDs;
- provenance and applicable terms for molecular structures/tested substances;
- required attribution and citation text;
- a record of unresolved/ambiguous sources and the decision for each;
- independent review of any intended redistribution or publication artifact.

A public AID, downloadable record, checksum, or dataset-card label is not by
itself evidence of redistribution permission.

## 6. Release checklist

Before each RIDPy release:

- Confirm `pyproject.toml`, `CITATION.cff`, README, and root `LICENSE`
  consistently identify Apache-2.0 for RID's own software.
- Inspect the built wheel and source distribution contents.
- Confirm no dataset archive, extracted dataset, graph tensor, or local
  experiment output is packaged.
- Confirm third-party notices and dependency licences are reviewed separately.
- Keep dataset clearance separate from software package release readiness.

**Current decision:** RIDPy software remains Apache-2.0. GOOD-PCBA and its
redistribution remain **not cleared**. No dataset is included in the package.
