# GOOD-PCBA licensing and provenance audit

**Status:** preliminary source-based technical audit, 2026-12-07. This is not legal advice or an independent legal opinion. The dataset is approved for local research use only as a working assumption; redistribution and publication of dataset-derived artifacts remain gated.

## Executive finding

RID can keep its Apache-2.0 software license separate from the GOOD project's GPL-3.0 loader code, provided RID continues to use its independently written adapter and does not copy, vendor, import, or otherwise incorporate GOOD's GPL-licensed implementation.

The GOOD project README explicitly distinguishes its dataset license from its software license: it states that GOOD datasets are under MIT and GOOD code is under GPLv3. This is strong evidence for the terms GOOD's maintainers assert for the GOOD dataset collection. It is not, by itself, proof that every upstream record embedded in GOOD-PCBA is free of additional source-specific conditions.

The PCBA data are based on PubChem BioAssay / MoleculeNet. PubChem states that data come from hundreds of contributors, that licensing can be source-specific, and that users should check the relevant source for current terms. Consequently, we cannot conclude from the GOOD MIT statement alone that every PCBA assay record, or every downstream redistribution of the combined archive, is unconditionally covered by MIT.

**Operational decision:** continue local experiments using the pinned GOOD-PCBA archive and the independently written RID loader; do not commit dataset files, upload graph tensors, bundle the archive in RIDPy distributions, or redistribute extracted data. Before any redistribution, public dataset mirror, or release containing data-derived artifacts, resolve the upstream source-specific terms and attribution obligations.

## Evidence examined

### 1. GOOD distinguishes dataset and code licenses

The GOOD repository README says:

- GOOD datasets: MIT license.
- GOOD code: GPLv3 license.

Source: https://github.com/divelab/GOOD (License section).

The linked dataset-license file is hosted on Google Drive:
https://drive.google.com/file/d/1xA-5q3YHXLGLz7xV2tT69a9dcVmiJmiV/view

The file could not be independently inspected in this audit because the public web view returned a login page. The repository's explicit license statement is recorded, but the underlying linked license document should be archived or independently checked before redistribution.

The GOOD code license is visible in the repository:
https://github.com/divelab/GOOD/blob/main/LICENSE

The GOOD-PCBA loader source describes the dataset as adapted from MoleculeNet and downloads a processed archive from Google Drive:
https://good.readthedocs.io/en/latest/_modules/GOOD/data/good_datasets/good_pcba.html

### 2. Pinned archive provenance

RID's existing dataset assessment pins the GOOD mirror snapshot:

- Dataset mirror: https://huggingface.co/datasets/citrinegui/GOOD
- Snapshot: `29cf40c24604cefaf95f9bd8eb055608ad09da86`
- Archive: `GOODPCBA.zip`
- Compressed size: 437,884,944 bytes
- SHA-256: `fea58cf7450da618768bb739c381acd2d059aa49285257deecaa739800b0e234`

The pinned manifest identifies the original GOOD repository, source revision, dataset mirror, and a separate dataset-license source URL:
https://huggingface.co/datasets/citrinegui/GOOD/blob/29cf40c24604cefaf95f9bd8eb055608ad09da86/dataset-manifest.json

This establishes reproducible archive provenance. A checksum does not establish copyright ownership, licensing permission, or redistribution rights.

### 3. PCBA and PubChem source terms remain source-specific

GOOD-PCBA documentation says it is adapted from MoleculeNet. The MoleculeNet paper describes PCBA as a subset of 128 PubChem BioAssays over more than 400,000 compounds:
https://pubs.rsc.org/en/content/articlepdf/2019/Xo/c7sc02664a#page=4

The article itself states that the paper is licensed under Creative Commons Attribution-NonCommercial 3.0 Unported. That is the article's publication license; it must not be misrepresented as the dataset license.

PubChem's official download guidance explains that its records originate from many contributors, that some contributors' licensing agreements can restrict bulk downloads, and that users should consult the specific data source for current license information:
https://pubchem.ncbi.nlm.nih.gov/docs/downloads

PubChem also explains that record pages identify the contributing sources and that source-level pages may contain license information:
https://pubchem.ncbi.nlm.nih.gov/docs/data-sources

Therefore, the remaining upstream check is to identify the provenance of the 128 PCBA assay tasks and the molecular records in the exact MoleculeNet/GOOD release, then inspect applicable source terms and attribution. A blanket assumption that all PubChem data are public domain or all PCBA data inherit the MoleculeNet paper's license would be unsound.

A third-party Hugging Face MoleculeNet-PCBA card currently labels its license as unknown. It describes 128 tasks and 437,929 samples, but it is not the canonical GOOD archive or a definitive rights statement:
https://huggingface.co/datasets/scikit-fingerprints/MoleculeNet_PCBA

## RID software boundary

Repository files inspected:

- Root `LICENSE`: Apache License 2.0.
- `pyproject.toml`: `ridpy` distribution declares Apache-2.0.
- `src/rid/benchmarks/gnn_lab/goodpcba_preflight.py`: standalone archive verification and PyG metadata inspection; it does not import GOOD's package.
- GOOD-PCBA loader and smoke documentation: the RID loader consumes extracted PyG processed files; the official OOD test file is not opened by the model loader.

The RID adapter should remain independently implemented. Do not copy GOOD loader functions, classes, or code snippets into RID. A reference to GOOD's dataset format, citation, and provenance is not the same as incorporating its GPL implementation. This is a technical separation assessment, not a categorical legal determination about every possible form of interaction.

Apache-2.0 remains the license for RID's own code. It does not relicense third-party datasets, grant rights in upstream records, or override source-specific data terms.

## Attribution and redistribution policy

Until the source-specific audit is complete:

1. Cite the GOOD benchmark paper and the MoleculeNet paper in any report using this dataset.
2. Identify GOOD-PCBA and the exact pinned archive snapshot/checksum in experiment manifests.
3. Attribute the original PCBA/PubChem data sources when assay-level provenance can be resolved.
4. Do not include GOOD's GPL loader code in RIDPy.
5. Do not bundle the archive or extracted graph tensors in the Python wheel, source distribution, Git repository, or ordinary CI artifacts.
6. Do not publish a redistributed dataset mirror or extracted data package.
7. Keep experiment outputs to aggregate metrics, protocol metadata, and split indices unless a separate review confirms that any more detailed artifact is safe to publish.
8. Recheck the applicable terms before commercial use or redistribution.

Suggested citations:

- Gui, S., Li, X., Wang, L., and Ji, S. (2022). GOOD: A Graph Out-of-Distribution Benchmark. NeurIPS 2022 Datasets and Benchmarks Track. https://openreview.net/forum?id=8hHg-zs_p-h
- Wu, Z. et al. (2018). MoleculeNet: a benchmark for molecular machine learning. Chemical Science, 9, 513–530. https://doi.org/10.1039/C7SC02664A
- PubChem BioAssay / relevant contributing source records, once the assay-level provenance is resolved.

## Remaining gates

- [ ] Inspect the exact linked GOOD dataset-license text rather than relying only on the README's summary.
- [ ] Map the 128 assay identifiers to their PubChem depositor/source records and record source-specific terms.
- [ ] Verify whether any molecular structure/record source imposes additional attribution, bulk-download, or redistribution conditions.
- [ ] Decide whether the intended research use is local-only or whether any dataset-derived artifact will be redistributed.
- [ ] Obtain legal review only if the project intends to redistribute the archive/data or if source terms remain materially ambiguous.

## Current decision

**Local research use:** proceed cautiously with the pinned archive, attribution, and independent RID loader, while keeping all data out of RID software distributions and public artifacts.

**Redistribution / dataset bundling:** not cleared.

**Apache-2.0 RID software:** no evidence found in the inspected RID code path that it incorporates GOOD's GPL loader; maintain the current separation and do not describe this as a formal legal clearance.

**Publication:** cite GOOD and MoleculeNet and include provenance. Resolve assay-level attribution before final publication. This audit does not establish that dataset redistribution is permitted.
