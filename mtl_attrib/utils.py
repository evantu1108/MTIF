"""Data and configuration utilities for the released MTIF experiments.

This module supports the paper's main-text image benchmarks: CelebA10,
Office-31, and Office-Home. Dataset-specific utilities for appendix-only or
removed datasets are intentionally excluded from the public release surface.
"""

from __future__ import annotations

import json
import os
from copy import deepcopy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from LibMTL.examples.office.create_dataset import office_dataloader


def set_seed(seed: int, method: str | None = None) -> None:
    """Seed PyTorch and CUDA backends for reproducible image experiments.

    Args:
        seed: Random seed used by PyTorch.
        method: Optional dataset or method name retained for caller
            compatibility; it does not change seeding behavior.
    """
    del method
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("high")


def load_config(config_path: str = "config.json") -> dict[str, Any]:
    """Load a JSON experiment configuration.

    Args:
        config_path: Path to a JSON configuration file.
    """
    with open(config_path, encoding="utf-8") as file:
        return json.load(file)


def save_config(config: dict[str, Any], config_path: str = "config.json") -> None:
    """Write a JSON experiment configuration with stable indentation.

    Args:
        config: Configuration dictionary to serialize.
        config_path: Destination path for the JSON file.
    """
    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(config, file, indent=4)


def _sample_indices(dataset_size: int, sample_size: int, seed: int) -> torch.Tensor:
    """Return deterministic random indices for a dataset split."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    return torch.randperm(dataset_size, generator=generator)[:sample_size]


def get_dataloaders_celeba(
    celeba_train,
    celeba_val,
    celeba_test,
    task_names: list[str],
    task_labels: list[int] | torch.Tensor,
    training_size: int,
    test_size: int,
    val_size: int,
    seed: int,
    batch_size: int = 512,
    mask: torch.Tensor | None = None,
    adversarial: bool = False,
    adversarial_size: float = 0.1,
    shuffle: bool = True,
) -> tuple[dict[str, DataLoader], dict[str, DataLoader], dict[str, DataLoader]]:
    """Build task-specific CelebA dataloaders.

    Each CelebA attribute is exposed as a binary task by cloning the base split
    and replacing its ``attr`` field with the selected column.

    Args:
        celeba_train: Torchvision CelebA training split.
        celeba_val: Torchvision CelebA validation split.
        celeba_test: Torchvision CelebA test split.
        task_names: Attribute names used as task identifiers.
        task_labels: Column indices for the selected CelebA attributes.
        training_size: Number of training examples sampled per task.
        test_size: Number of test examples sampled per task.
        val_size: Number of validation examples sampled per task.
        seed: Base seed for deterministic per-task sampling.
        batch_size: Batch size for all dataloaders.
        mask: Optional boolean keep-mask with shape ``[num_tasks, training_size]``.
        adversarial: Whether to corrupt a fraction of training labels.
        adversarial_size: Fraction of training labels to flip when corrupting.
        shuffle: Whether to shuffle the training dataloaders.
    """
    train_dataloaders: dict[str, DataLoader] = {}
    val_dataloaders: dict[str, DataLoader] = {}
    test_dataloaders: dict[str, DataLoader] = {}

    base_train_attr = deepcopy(celeba_train.attr)
    base_val_attr = deepcopy(celeba_val.attr)
    base_test_attr = deepcopy(celeba_test.attr)

    for task_index, (task_name, task_label) in enumerate(zip(task_names, task_labels)):
        train_split = deepcopy(celeba_train)
        val_split = deepcopy(celeba_val)
        test_split = deepcopy(celeba_test)

        train_split.attr = base_train_attr[:, task_label].reshape(-1, 1)
        val_split.attr = base_val_attr[:, task_label].reshape(-1, 1)
        test_split.attr = base_test_attr[:, task_label].reshape(-1, 1)

        if adversarial:
            np.random.seed(seed)
            num_to_corrupt = int(adversarial_size * len(train_split.attr))
            corrupt_indices = np.random.choice(len(train_split.attr), num_to_corrupt, replace=False)
            train_split.attr[corrupt_indices] = 1 - train_split.attr[corrupt_indices]

        train_indices = _sample_indices(len(train_split.attr), training_size, seed + task_index)
        if mask is not None:
            train_indices = train_indices[mask[task_index].cpu().bool()]

        val_indices = _sample_indices(len(val_split.attr), val_size, seed + len(task_names) + task_index)
        test_indices = _sample_indices(len(test_split.attr), test_size, seed + 2 * len(task_names) + task_index)

        generator = torch.Generator()
        generator.manual_seed(42)
        train_dataloaders[task_name] = DataLoader(
            Subset(train_split, train_indices),
            batch_size=batch_size,
            generator=generator,
            num_workers=2,
            shuffle=shuffle,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True,
        )
        val_dataloaders[task_name] = DataLoader(
            Subset(val_split, val_indices),
            batch_size=batch_size,
            num_workers=2,
            shuffle=False,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True,
        )
        test_dataloaders[task_name] = DataLoader(
            Subset(test_split, test_indices),
            batch_size=batch_size,
            num_workers=2,
            shuffle=False,
            pin_memory=True,
            prefetch_factor=2,
            persistent_workers=True,
        )

    return train_dataloaders, val_dataloaders, test_dataloaders


def get_dataloaders_office(
    dataset_name: str,
    batch_size: int,
    training_size: list[int],
    val_size: list[int],
    task_names: list[str],
    mask: list[torch.Tensor] | None = None,
    shuffle: bool = True,
    corrupt_ratio: float = 0.0,
    num_classes: int | None = None,
    seed: int = 0,
) -> tuple[dict[str, DataLoader], dict[str, DataLoader], dict[str, DataLoader]]:
    """Build Office-31 or Office-Home domain dataloaders.

    Args:
        dataset_name: Either ``office-31`` or ``office-home``.
        batch_size: Batch size for all dataloaders.
        training_size: Expected training split sizes from the config.
        val_size: Expected validation split sizes from the config.
        task_names: Domain names used as tasks.
        mask: Optional per-task boolean keep masks for MTIF removal.
        shuffle: Whether to shuffle training dataloaders.
        corrupt_ratio: Fraction of training labels to corrupt.
        num_classes: Number of classes, required for corruption.
        seed: Seed used by deterministic corruption.
    """
    del training_size, val_size, task_names
    if dataset_name == "office-31":
        root_path = "./data/office-31/"
    elif dataset_name == "office-home":
        root_path = "./data/OfficeHomeDataset_10072016/"
    else:
        raise NotImplementedError(f"Dataset {dataset_name} is not supported by the release utilities")

    return office_dataloader(
        dataset_name,
        batch_size,
        root_path,
        mask,
        shuffle,
        corrupt_ratio=corrupt_ratio,
        num_classes=num_classes,
        seed=seed,
    )


def process_with_resnet(
    data_loaders: dict[str, DataLoader],
    feature_extractor: nn.Module,
    device: str | torch.device = "cuda",
    dataset_name: str = "CelebA",
) -> dict[str, DataLoader]:
    """Materialize dataloaders of ResNet features for a dataset split.

    Args:
        data_loaders: Task dataloaders yielding ``(image, label)`` batches.
        feature_extractor: Image feature extractor without classification head.
        device: Device used for feature extraction.
        dataset_name: Name printed in progress messages.
    """
    feature_extractor = feature_extractor.to(device)
    feature_extractor.eval()
    print(f"Processing {dataset_name} dataset at device {device}")

    processed_loaders: dict[str, DataLoader] = {}
    for task_name, data_loader in data_loaders.items():
        features_by_batch = []
        labels_by_batch = []
        num_processed = 0

        with torch.no_grad():
            for images, labels in data_loader:
                images = images.to(device)
                features = feature_extractor(images)
                features_by_batch.append(features.view(features.size(0), -1).cpu())
                labels_by_batch.append(labels.cpu())
                num_processed += len(labels)

        print(f"Processed {num_processed} samples for {task_name} task.")
        dataset = TensorDataset(
            torch.cat(features_by_batch, dim=0),
            torch.cat(labels_by_batch, dim=0),
        )
        processed_loaders[task_name] = DataLoader(
            dataset,
            batch_size=data_loader.batch_size,
            shuffle=False,
        )

    return processed_loaders
