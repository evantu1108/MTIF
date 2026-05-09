## Quick Start

This vendored LibMTL copy is used by the MTIF release for Office-31 and Office-Home image benchmarks. The repository-level `README.md` contains the supported reproduction commands.

### Download Dataset

Place Office datasets under the release data layout:

```text
data/
  office-31/
  OfficeHomeDataset_10072016/
```

The split files consumed by LibMTL are stored in `LibMTL/examples/office/data_txt/`.

### Run a Model

Use the release runner from the repository root, for example:

```shell
python scripts/run_image_experiments.py --config config_office_31.json --stage baseline
python scripts/run_image_experiments.py --config config_office_home.json --stage baseline
```
