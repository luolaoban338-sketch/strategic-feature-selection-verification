# Attribution and data notes

## Starting point

- Paper [Strategic Feature Selection](https://arxiv.org/abs/2606.18867v2).
- Upstream code by Jivat Neet Kaur, [strategic-feature-selection, revision 9ca0c91](https://github.com/jivatneet/strategic-feature-selection/tree/9ca0c91dd2d3757b1522a6b5be0feecc37aee406).
- The [annotated replication notebooks](outputs/sfs_fig34_20261218/notebooks/) retain the upstream code cells with Chinese explanations. The [original copyright and MIT permission notice](outputs/sfs_fig34_20261218/LICENSE) accompanies the notebooks and applies to upstream material used here. No additional license is granted here for the separate research contributions.
- The subsequent simulations, comparisons and interpretations are independent extensions. They do not represent an endorsement by the upstream authors.

## Inputs

The [Stage II guide](STAGE_TWO.md) describes the separate benchmark inputs. The [download script](scripts/download_data.py) lists the upstream revision, source URLs and SHA-256 values for the simulated CMS-HCC inputs, UCI Taiwan default data and 2018 Census ACS person files. Generated sidecars record the transformations and source attribution. These data remain external to this repository.

The raw input archive and coefficient file are excluded. The [upstream data directory](https://github.com/jivatneet/strategic-feature-selection/tree/9ca0c91dd2d3757b1522a6b5be0feecc37aee406/data/upcoding) is the source for the Figure 4 inputs. Check the source terms before using them. [Recorded hashes](outputs/sfs_b13_20261225/upstream.json) cover the two data files and the Figure 4 notebook. Preserve original line endings when checking out those files. The loader reads data in memory and parses literal definitions from the notebook without executing it.

For the two early replication notebooks, use a separate working copy of the matching upstream revision and its environment. Put the annotated files in the upstream notebooks directory. Their original code writes outputs and may recreate a temporary extraction folder. The seven later analysis notebooks need only the published result tables and metadata.

## Snapshot conventions

The exported CSVs retain their original bytes. The public copies of protocols use `local-archive/` as a placeholder for unavailable run directories. Some administrative wording was removed. Checks that directly consume edited protocols use the public file hashes. Historical hashes inside protocols or results can refer to the original, larger bundles. [SHA256SUMS](SHA256SUMS) identifies the public files, excluding itself.

The public source adapts the original numerical routines for use outside the batch environment. In particular, the B13 entry point accepts an explicit upstream directory and exposes one block at a time. The independent checks recompute published contrasts from existing data. They do not prove that every historical run could be regenerated bit for bit on another machine.

The public copies omit two introductory PDFs. Document properties, notebook execution metadata and PNG metadata have been removed from the distributed copies. The Figure 3 and Figure 4 notebook code cells are unchanged.
