## Dataset Customization

This release keeps the vendored LibMTL components needed by the MTIF image benchmarks. Office-31 and Office-Home dataloaders live in `LibMTL/examples/office/create_dataset.py`, while the MTIF wrapper constructs task dictionaries in `mtl_attrib/train.py`.

To add another dataset, implement a PyTorch dataloader for each task, define the corresponding `task_dict` entries with a loss and metric, and register the dataset in the MTIF trainer wrapper.
