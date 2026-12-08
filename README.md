# 2D-LRMQ manuscript evidence and candidate source snapshots

This package supports review of the reported results. Its archived evidence can be inspected without training or running a benchmark. It is a local review candidate. A public release and persistent identifier are pending.

## Inspect the evidence

Run `python verify_archive.py` after extracting the ZIP. This checks the file manifest and opens no executable artifact. It only reads files and verifies byte lengths and SHA-256 digests.

| Path | Contents and scope |
|---|---|
| `evidence/E6-corrected/` | Corrected Regular/Extreme benchmark, verification and routing-only CSV files for SST and nine GRF settings. SST and GRF main figures use the configurations reported in the paper. |
| `evidence/E4-certified-SST/` | Archived certified index payload and certificate audit CSV. The model is data for the reference engine. The input matrix is external to the index and is identified by digest in `upstream-inputs.tsv`. |
| `evidence/supplement/` | Existing ablation, coverages and counters, geometric count, lookup-only, shape sweeps, sensitivity, quantization, and the historical adversarial controls. File-level origin and status are in `manifest.tsv`. |
| `source/frozen-candidate/` | Frozen source snapshot, with Ridge multiplier `1e-3`. Its exporter and query header differ from the behavior in the corrected logs. |
| `source/local-candidate/` | Local source snapshot with the saturation guard and Ridge multiplier `1e-6` in the standalone C++ exporter. Its SHA-256 identifies the enclosed files. |
| `source/preparation-candidates/` | SST and synthetic-data preparation scripts. The SST script selects index zero of the 2024 daily file. The available records do not establish that this exact script revision generated the archived benchmark array. |
| `preflight-comparison.tsv` | Per-file comparison of available source snapshots with the MD5 values in the master preflight script. A matching entry binds only those bytes to the declared preflight digest. |

## Version lineage

The master continuation log shows a `FIXVER=6.4` marker preflight, a skipped E4 stage resuming a pre-existing certified SST model, and a subsequent E6 run. The E6 archive describes independent certified GRF training and reuse paths depending on the dataset and available cached artifacts. The marker identifies the continuation environment. It cannot determine which earlier code trained the reused model or which final executable was linked. The exact E4 and E6 source revisions and build environment remain pending. The packaged variants preserve this distinction and must be cited by their own file identities if discussed.

The paper reports the archived C++17 CPU benchmark and Python/PyTorch CPU exporter. Original compiler settings are `g++ 11.4.0`, `-O3 -march=native`, from the methods table. No dependency lockfile for the original environment was recovered. The candidate scripts document their imports. Before publishing a replication release, bind the exact compiled sources and exporter to a commit and document their environment and inputs. Include a README, an author-approved license or rights statement for files being published, and a version-specific reference. The ZIP contains neither unpublished executables nor the full input matrices.

## Citing and hosting

For SEA 2027 review, use an anonymous link with the same evidence and version manifest. Use a public repository and a permanent release link in the proceedings version, once the release is authorized. See `CITATION.md` for the citation fields and the location to update in the manuscript. The authors should check ancillary artifact metadata before any public release.
