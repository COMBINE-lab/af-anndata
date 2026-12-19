# af-anndata

[![crates.io](https://img.shields.io/crates/v/af-anndata.svg)](https://crates.io/crates/af-anndata)

A Rust library for converting [alevin-fry] / [simpleaf] single-cell and
single-nucleus quantification output into the [AnnData] (`.h5ad`) format.

For the command-line tool built on this library, see [`convert-af`](../convert-af).

## What it does

Point it at an `af_quant` directory and it produces one HDF5-backed AnnData file:

| Input | Becomes |
|---|---|
| `alevin/quants_mat.mtx` | `X` (and, in USA mode, the layers below) |
| `alevin/quants_mat_rows.txt` | the `obs` index (cell barcodes) |
| `alevin/quants_mat_cols.txt` | the `var` index and `var["gene_ids"]` (gene ids) |
| `gene_id_to_name.tsv` | `var["gene_names"]`, if present |
| `featureDump.txt` | per-cell QC metrics in `obs` |
| `*.json` run metadata | `uns` entries |

The gene names are joined onto the matrix columns by gene id (a left join).
Ids in `gene_id_to_name.tsv` that are not matrix columns are ignored; a Flex
index has such ids. A column with no name gets a missing value.

In USA mode the feature axis holds unspliced, spliced and ambiguous counts for
each gene. These are split into the `unspliced`, `spliced` and `ambiguous`
layers, and `X` is set to their sum, over a `var` axis of just the genes.

All arrays are written with gzip (the HDF5 deflate filter), level 4. Every HDF5
library has this filter, so h5py, anndata and R read the file without an extra
plugin such as `hdf5plugin`.

Multiplexed runs, whose barcodes look like `<sample_name>_<CB>`, are split into
separate `sample_name` and `cell_barcode` columns in `obs`.

## Probe matrix

`alevin-fry quant-probe --probe-mtx` (10x Flex) also writes a probe matrix,
`alevin/probe_quants_mat.mtx` (cells x probes).
`convert_probe_csr_to_anndata` converts it to a second file:

| Input | Becomes |
|---|---|
| `alevin/probe_quants_mat.mtx` | `X` (cells x probes) |
| `alevin/probe_quants_mat_rows.txt` | the `obs` index; it must be the same as `quants_mat_rows.txt` |
| `alevin/probe_quants_mat_cols.txt` | the `var` index (probe ids) |
| the 10x probe-set CSV | all `var` columns, as in the CSV (for example `gene_id`, `probe_seq`, `probe_id`, `included`, `region`, `gene_name`) |
| `featureDump.txt`, `*.json` | `obs` columns and `uns`, as in the gene file |

The CSV is the argument `probe_set`, or else `<af_quant>/probe_set.csv`.
It is an error if there is no CSV, or if a matrix probe is not in the CSV.
`var` is the CSV as it is: every column with its name and the type that the
CSV reader gives (`included` becomes a bool), and the rows of the matrix probes
in matrix column order. The `#` lines before the header are skipped.
The CSV must have a `probe_id` column, and a `probe_id` must not occur two times.
The gene file uses `gene_ids` and `gene_names`; the probe file keeps the CSV
names `gene_id` and `gene_name`.
The probe columns are in the order of the RAD header, not of the CSV, so join
on `probe_id`, not on position.

```rust
use af_anndata::{convert_probe_csr_to_anndata, ConvertOpts};
use std::path::Path;

# fn main() -> anyhow::Result<()> {
convert_probe_csr_to_anndata(
    Path::new("af_quant"),
    Path::new("af_quant/alevin/probe_quants.h5ad"),
    Some(Path::new("probe_set.csv")),
    ConvertOpts::default(),
)?;
# Ok(())
# }
```

## Installing

```toml
[dependencies]
af-anndata = "0.6"
```

## Usage

```rust
use af_anndata::{convert_csr_to_anndata, convert_csr_to_anndata_with_opts, ConvertOpts};
use std::path::Path;

# fn main() -> anyhow::Result<()> {
convert_csr_to_anndata(Path::new("af_quant"), Path::new("out.h5ad"))?;

// Or, to get output that is directly comparable across runs:
convert_csr_to_anndata_with_opts(
    Path::new("af_quant"),
    Path::new("out.h5ad"),
    ConvertOpts { sort_index: true },
)?;
# Ok(())
# }
```

`sort_index` sorts `obs` by barcode and `var` by gene id. It is a pure
permutation: `X`, every layer, and the `obs`/`var` annotations move together.

## Keeping the dependency versions aligned

`anndata` does **not** re-export `polars` or `sprs`, but both cross its API
boundary — `DataFrame`s go into `set_obs`/`set_var`, and `sprs::CsMatI` comes
out of `DynSparseMatrix`. This crate must therefore declare *exactly* the
versions `anndata` itself requires, currently `polars 0.55.2` and `sprs 0.11`.

Upgrading either past what `anndata` wants resolves two copies of the crate and
fails with nominally-identical type mismatches (this was [#2]). CI builds
without a lockfile specifically to catch it. If that job fails, realign the
pins — do not relax them.

## Upgrading from 0.5 to 0.6

The `var` columns have new names, the same names that pyroe `load_fry` uses:

| 0.5 | 0.6 |
|---|---|
| `var["gene_id"]` | `var["gene_ids"]` |
| `var["gene_symbol"]` | `var["gene_names"]` |

Code that reads these columns must use the new names.
The `obs` columns (`barcodes`, `cell_barcode`, `sample_name`, and the
`featureDump.txt` metrics) do not change.

## Related projects

- [convert-af](../convert-af) — the CLI wrapper.
- [simpleaf] — calls this library at the end of its quantification workflow.

## License

BSD 3-Clause; see [LICENSE](LICENSE).

[alevin-fry]: https://github.com/COMBINE-lab/alevin-fry
[simpleaf]: https://github.com/COMBINE-lab/simpleaf
[AnnData]: https://anndata.readthedocs.io/en/stable/
[#2]: https://github.com/COMBINE-lab/af-anndata/issues/2
