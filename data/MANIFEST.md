# BLP automobile panel

VERIFIED 2026-12-30 against the raw CSV files in [blp-silicon, revision a9903a24](https://github.com/deluair/blp-silicon/tree/a9903a24b0017aeeeae2b307de9477fc5235b428/data). The staged copies and the linked files have identical SHA-256 digests. These are [PyBLP](https://github.com/jeffgortmaker/pyblp) data distributed with the [upstream notice](../benchmarks/PYBLP-LICENSE.txt) and [blp-silicon license](https://github.com/deluair/blp-silicon/blob/a9903a24b0017aeeeae2b307de9477fc5235b428/LICENSE). The pinned revision identifies the snapshot. An upstream PyBLP package version was not confirmed.

| File and source | Market years | Rows excluding header | Columns | SHA-256 |
|---|---|---:|---:|---|
| [blp_products.csv](https://raw.githubusercontent.com/deluair/blp-silicon/a9903a24b0017aeeeae2b307de9477fc5235b428/data/blp_products.csv) | 1971–1990 | 2,217 | 33 | `d203985e5caf6fbcf518ef4ca81748b06f749a3822277dddf8e77bc004859a01` |
| [blp_agents.csv](https://raw.githubusercontent.com/deluair/blp-silicon/a9903a24b0017aeeeae2b307de9477fc5235b428/data/blp_agents.csv) | 1971–1990 | 4,000 | 8 | `40d0c6c0fcdaf6ae2b238f89d4ae7674f9419c81191908bd5c0cf86605a05cc8` |

Products are unique by `(market_ids, car_ids)`. Agent rows are integration nodes. Each year's 200 rows have positive weights totaling approximately 0.15407041388014. The mixed-logit example divides each weight by its annual total. This changes the integration convention and leaves the raw files intact. The within-market Cartesian product contains 443,400 choices across integration nodes. Prices stay in source units. No missing cells were found.
