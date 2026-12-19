# Changelog

All notable changes to this project are documented here. The format follows
[conventional commits](https://www.conventionalcommits.org); entries are
generated from commit messages by [git-cliff](https://git-cliff.org).

## [convert-af-v0.5.0](https://github.com/COMBINE-lab/af-anndata/compare/convert-af-v0.4.1...convert-af-v0.5.0) (2026-12-19)


### Features

* Add `--probe` and `--probe-ref` CLI options for writing probe-level h5ad files ([4a524ed](https://github.com/COMBINE-lab/af-anndata/commit/4a524ed))
* Built on `af-anndata` 0.6.0 (`anndata` 0.9.0, `polars` 0.55.2, gzip level 4 HDF5 output, and parallel two-pass MatrixMarket reader)

## [af-anndata-v0.6.0](https://github.com/COMBINE-lab/af-anndata/compare/af-anndata-v0.5.1...af-anndata-v0.6.0) (2026-12-19)


### Breaking Changes

* Update to `anndata` 0.9.0, `anndata-hdf5` 0.6.0, `sprs` 0.11, and `polars` 0.55.2 ([73575a9](https://github.com/COMBINE-lab/af-anndata/commit/73575a9))
* Rename `var` columns to `gene_ids` and `gene_names`, matching `pyroe` ([da6af49](https://github.com/COMBINE-lab/af-anndata/commit/da6af49))
* Probe `var` exposes the 10x probe-set CSV columns directly ([690de32](https://github.com/COMBINE-lab/af-anndata/commit/690de32))

### Features

* Write a probe-level h5ad from `probe_quants_mat.*` and the 10x probe-set CSV ([4a40392](https://github.com/COMBINE-lab/af-anndata/commit/4a40392))
* Add `--probe` and `--probe-ref` CLI options to `convert-af` ([4a524ed](https://github.com/COMBINE-lab/af-anndata/commit/4a524ed))

### Bug Fixes

* Join `gene_id_to_name.tsv` onto matrix columns instead of panicking on extra IDs ([4bf4cca](https://github.com/COMBINE-lab/af-anndata/commit/4bf4cca))
* Write h5ad arrays with gzip (deflate) level 4 instead of Blosc so plain `h5py`, `anndata`, and R can read them without `hdf5plugin` ([29fe4e9](https://github.com/COMBINE-lab/af-anndata/commit/29fe4e9))

### Performance

* Read MatrixMarket files into `X` with ~12 B per entry via a two-pass reader ([39a8a0f](https://github.com/COMBINE-lab/af-anndata/commit/39a8a0f))
* Parallelize plain MatrixMarket reading across byte ranges ([4c16787](https://github.com/COMBINE-lab/af-anndata/commit/4c16787))
* Remove unused Polars JSON support ([c2f34a2](https://github.com/COMBINE-lab/af-anndata/commit/c2f34a2))

### Build & CI

* Add tag-triggered crates.io publish workflow for `af-anndata` and `convert-af`

## [af-anndata-v0.5.1](https://github.com/COMBINE-lab/af-anndata/compare/af-anndata-v0.5.0...af-anndata-v0.5.1) (2026-08-10)


### Bug Fixes

* Request the zlib-rs flate2 backend explicitly ([9fbb851](https://github.com/COMBINE-lab/af-anndata/commit/9fbb851b6819ebf4c351a3f8d327128d37987d76))

## [af-anndata-v0.5.0](https://github.com/COMBINE-lab/af-anndata/compare/af-anndata-v0.4.3...af-anndata-v0.5.0) (2026-08-10)


### Bug Fixes

* Pin hdf5-metno-src so unlocked builds work ([d9385e7](https://github.com/COMBINE-lab/af-anndata/commit/d9385e714f91a43f00d157dc27372cbbc2de8702))

### Build & CI

* Bring the release script in line with the rest of the ecosystem ([099a61a](https://github.com/COMBINE-lab/af-anndata/commit/099a61a86f1c9026e3a20b5625d1f6c9c6b041cb))

### Documentation

* Add CI and real documentation ([50e82cb](https://github.com/COMBINE-lab/af-anndata/commit/50e82cbf814e1a464e4714c56ae49018e776f637))

### Features

* Anndata 0.7, polars 0.53, and a --sort-index option ([bfbac25](https://github.com/COMBINE-lab/af-anndata/commit/bfbac2589e42e1cf72434b60a10a90659f5def21))

## [af-anndata-v0.4.3](https://github.com/COMBINE-lab/af-anndata/compare/af-anndata-v0.4.2...af-anndata-v0.4.3) (2026-05-20)


### Bug Fixes

* Pin CB and sample_name to String in featureDump schema ([ee205b1](https://github.com/COMBINE-lab/af-anndata/commit/ee205b16f039950040a316a250cc352ee724ce7c))

## [af-anndata-v0.4.2](https://github.com/COMBINE-lab/af-anndata/compare/af-anndata-v0.4.1...af-anndata-v0.4.2) (2026-05-17)


### Bug Fixes

* Use Float64 for DeduplicatedReads in featureDump schema ([f942b47](https://github.com/COMBINE-lab/af-anndata/commit/f942b471807fd1a77f694ca067454a815b050732))

## [af-anndata-v0.4.0](https://github.com/COMBINE-lab/af-anndata/releases/tag/af-anndata-v0.4.0) (2026-03-23)



