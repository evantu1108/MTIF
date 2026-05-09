"""Training wrapper for the released MTIF image experiments.

The wrapper configures LibMTL for the main-text CelebA10, Office-31, and
Office-Home experiments and provides helpers for MTIF-guided sample removal.
"""

from __future__ import annotations

import os
from copy import deepcopy
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models

from LibMTL.LibMTL import Trainer
from LibMTL.LibMTL.loss import CELoss
from LibMTL.LibMTL.metrics import AccMetric

from .dataloader import get_celeba
from .nn_models import get_model
from .utils import (
    get_dataloaders_celeba,
    get_dataloaders_office,
    process_with_resnet,
    set_seed,
)


FIXED_SIZE_DATASETS = {"CelebA"}
VARIABLE_SIZE_DATASETS = {"office-home", "office-31"}
RELEASE_DATASETS = FIXED_SIZE_DATASETS | VARIABLE_SIZE_DATASETS


class MTLTrainerWrapper:
    """High-level orchestration around LibMTL training and evaluation."""

    def __init__(self, config: dict[str, Any]) -> None:
        """Initialize trainer state from a JSON experiment configuration.

        Args:
            config: Experiment configuration loaded from one of the release
                ``config_*.json`` files.
        """
        self.num_epochs = config["num_epochs"]
        self.batch_size = config["batch_size"]
        self.seed = config["seed"]
        self.optim_param = config["optim_param"]
        self.scheduler_param = config["scheduler_param"]
        self.kwargs = config["kwargs"]

        self.dataset = config["dataset"]
        if self.dataset not in RELEASE_DATASETS:
            raise NotImplementedError(f"Dataset {self.dataset} is not part of the public release")

        self.training_size = config["training_size"]
        self.val_size = config["val_size"]
        self.test_size = config["test_size"]
        self.num_classes = config["num_classes"]
        self.random_select = config["random_select"]
        self.adversarial = config["adversarial"]
        self.adversarial_size = config["adversarial_size"]
        self.device = torch.device(f"cuda:{config['device']}" if torch.cuda.is_available() else "cpu")

        if self.random_select:
            self.task_num = config["task_num"]
            self.task_names = config["task_names"][: self.task_num]
            self.task_label = torch.arange(len(self.task_names))
        else:
            self.task_num = config["task_num"]
            self.task_names = config["tasks"]
            self.task_label = [config["task_names"].index(task) for task in self.task_names]

        print(f"Start training on {self.device}")

    def prepare_dataloaders(
        self,
        random_removal: bool = False,
        early_stopping: bool = False,
        is_feature_extractor: bool = True,
        remove_ratio: float = 0.05,
        task: str | None = None,
        remove: bool = False,
        method: str = "autograd",
        shuffle: bool = True,
    ) -> bool:
        """Prepare train, validation, and test dataloaders.

        Args:
            random_removal: Whether to remove samples uniformly at random.
            early_stopping: Retained for caller compatibility.
            is_feature_extractor: Whether to materialize ResNet features first.
            remove_ratio: Fraction of training samples to remove.
            task: Retained for caller compatibility with older scripts.
            remove: Whether to apply a removal mask.
            method: Attribution method suffix used to load MTIF scores.
            shuffle: Whether to shuffle training dataloaders.

        Returns:
            Always ``False``; older callers used this as an empty-task sentinel.
        """
        del early_stopping, task
        mask = self._create_removal_mask(random_removal, remove_ratio, method, remove)
        if mask is not None:
            mask_sum = [int(single_mask.sum().item()) for single_mask in mask]
            print(f"Mask sum: {mask_sum}")

        set_seed(self.seed, method=self.dataset)
        self._prepare_dataset_loaders(mask, shuffle)

        if is_feature_extractor:
            self._process_data_with_feature_extractor()

        return False

    def _create_removal_mask(
        self,
        random_removal: bool,
        remove_ratio: float,
        method: str,
        remove: bool,
    ) -> torch.Tensor | list[torch.Tensor] | None:
        """Create a boolean keep-mask for MTIF-guided or random removal."""
        if not remove:
            return None
        if random_removal:
            return self._create_random_removal_mask(remove_ratio)
        if self.dataset in FIXED_SIZE_DATASETS:
            return self._create_fixed_size_mask(remove_ratio, method)
        if self.dataset in VARIABLE_SIZE_DATASETS:
            return self._create_variable_size_mask(remove_ratio, method)
        raise NotImplementedError(f"Dataset {self.dataset} is not implemented")

    def _create_random_removal_mask(self, remove_ratio: float) -> torch.Tensor | list[torch.Tensor]:
        """Create a keep-mask by removing a random fraction of training samples."""
        if self.dataset in FIXED_SIZE_DATASETS:
            mask = torch.ones(self.task_num, self.training_size, dtype=torch.bool)
            total_samples = self.training_size * self.task_num
            num_remove = int(remove_ratio * total_samples)
            remove_idx = torch.randperm(total_samples)[:num_remove]
            mask.view(-1)[remove_idx] = False
            return mask

        size_list = list(self.training_size)
        total_samples = sum(size_list)
        num_remove = int(remove_ratio * total_samples)
        remove_flat_idx = torch.randperm(total_samples, device=self.device)[:num_remove]
        return self._flat_indices_to_mask(size_list, remove_flat_idx)

    def _create_fixed_size_mask(self, remove_ratio: float, method: str) -> torch.Tensor:
        """Create a CelebA keep-mask from saved attribution scores."""
        attr_file_path = (
            f"./results/attrs/seed_{self.seed}_size_{self.training_size}_val_{self.val_size}_"
            f"tasks_{self.task_num}_epoch_{self.num_epochs}_bs_{self.batch_size}_{method}.pt"
        )
        attr_score = torch.load(attr_file_path, map_location=self.device)
        if "trak" in method:
            attr_score = torch.stack([torch.stack(task_scores, dim=0) for task_scores in attr_score], dim=0)

        total_samples = self.training_size * self.task_num
        num_remove = int(remove_ratio * total_samples)
        remove_idx = torch.argsort(attr_score.min(dim=1)[0].reshape(-1))[:num_remove]

        mask = torch.ones(self.task_num, self.training_size, dtype=torch.bool)
        mask.view(-1)[remove_idx.cpu()] = False
        return mask

    def _create_variable_size_mask(self, remove_ratio: float, method: str) -> list[torch.Tensor]:
        """Create an Office keep-mask from variable-length attribution scores."""
        attr_file_path = (
            f"./results/attrs/{self.dataset}_seed_{self.seed}_epoch_{self.num_epochs}_"
            f"bs_{self.batch_size}_{method}.pt"
        )
        attr_score_loaded = torch.load(attr_file_path, map_location=self.device)
        if not isinstance(attr_score_loaded, list):
            raise TypeError(f"Expected a list of attribution tensors, got {type(attr_score_loaded)}")

        attr_score_list = [torch.stack(task_scores).mean(dim=0).to(self.device) for task_scores in attr_score_loaded]
        size_list = [task_scores.shape[0] for task_scores in attr_score_list]
        total_samples = sum(size_list)
        num_remove = min(int(remove_ratio * total_samples), total_samples)
        if num_remove <= 0:
            return [torch.ones(size, dtype=torch.bool, device=self.device) for size in size_list]

        flat_scores = torch.cat(attr_score_list, dim=0)
        _, remove_flat_idx = torch.topk(flat_scores, num_remove, largest=False, sorted=False)
        return self._flat_indices_to_mask(size_list, remove_flat_idx)

    def _flat_indices_to_mask(self, size_list: list[int], remove_flat_idx: torch.Tensor) -> list[torch.Tensor]:
        """Convert flattened removal indices into per-task boolean masks."""
        cum_size = torch.cumsum(torch.tensor(size_list, device=self.device), dim=0)
        masks = [torch.ones(size, dtype=torch.bool, device=self.device) for size in size_list]
        if remove_flat_idx.numel() == 0:
            return masks

        task_idx = torch.searchsorted(cum_size, remove_flat_idx.to(self.device), right=True)
        prev_cum_size = torch.cat([torch.tensor([0], device=self.device), cum_size[:-1]])
        sample_idx_in_task = remove_flat_idx.to(self.device) - prev_cum_size[task_idx]

        unique_tasks, task_inverse_indices = torch.unique(task_idx, return_inverse=True)
        for index, task_index_tensor in enumerate(unique_tasks):
            task_index = task_index_tensor.item()
            task_sample_indices = sample_idx_in_task[task_inverse_indices == index]
            masks[task_index][task_sample_indices.long()] = False
        return masks

    def _prepare_dataset_loaders(
        self,
        mask: torch.Tensor | list[torch.Tensor] | None,
        shuffle: bool,
    ) -> None:
        """Dispatch dataset-specific dataloader construction."""
        print(f"Processing {self.dataset} dataset")

        if self.dataset == "CelebA":
            celeba_train, celeba_val, celeba_test = get_celeba(224, fuzzy=False)
            self.train_dataloaders, self.val_dataloaders, self.test_dataloaders = get_dataloaders_celeba(
                celeba_train,
                celeba_val,
                celeba_test,
                self.task_names,
                self.task_label,
                self.training_size,
                self.test_size,
                self.val_size,
                self.seed,
                self.batch_size,
                mask,
                self.adversarial,
                self.adversarial_size,
                shuffle=shuffle,
            )
            return

        if self.dataset in VARIABLE_SIZE_DATASETS:
            self.train_dataloaders, self.val_dataloaders, self.test_dataloaders = get_dataloaders_office(
                self.dataset,
                self.batch_size,
                self.training_size,
                self.val_size,
                self.task_names,
                mask,
                shuffle,
                corrupt_ratio=self.adversarial_size if self.adversarial else 0.0,
                num_classes=self.num_classes,
                seed=self.seed,
            )
            return

        raise NotImplementedError(f"Dataset {self.dataset} is not implemented")

    def _process_data_with_feature_extractor(self) -> None:
        """Replace image dataloaders with ResNet feature dataloaders."""
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        feature_extractor = nn.Sequential(*list(resnet.children())[:-1]).to(self.device)
        feature_extractor.eval()

        self.train_dataloaders = process_with_resnet(
            self.train_dataloaders,
            feature_extractor,
            self.device,
            self.dataset,
        )
        if self.val_dataloaders is not None:
            self.val_dataloaders = process_with_resnet(
                self.val_dataloaders,
                feature_extractor,
                self.device,
                self.dataset,
            )
        if self.test_dataloaders is not None:
            self.test_dataloaders = process_with_resnet(
                self.test_dataloaders,
                feature_extractor,
                self.device,
                self.dataset,
            )

        del feature_extractor
        torch.cuda.empty_cache()

    def prepare_model(
        self,
        weighting: str = "EW",
        model_name: str = "Encoder",
        checkpoint_freq: int = 49,
        **kwargs: Any,
    ) -> None:
        """Instantiate the LibMTL trainer for the configured dataset.

        Args:
            weighting: LibMTL task-weighting strategy name.
            model_name: Encoder registry key from ``mtl_attrib.nn_models``.
            checkpoint_freq: Epoch interval for LibMTL checkpoint bookkeeping.
            **kwargs: Optional encoder registry compatibility arguments.
        """
        decoder_initials, task_dict = self._get_model_components()
        self.MTLmodel = Trainer(
            task_dict=task_dict,
            weighting=weighting,
            architecture="HPS",
            encoder_class=get_model(model_name, **kwargs),
            decoders=deepcopy(decoder_initials),
            rep_grad=False,
            multi_input=True,
            optim_param=self.optim_param,
            scheduler_param=self.scheduler_param,
            device=self.device,
            save_path=None,
            dataset=self.dataset,
            checkpoint_freq=checkpoint_freq,
            **self.kwargs,
        )

    def train_model(
        self,
        early_stopping: bool = False,
        save_test_acc: bool = False,
        save: bool = True,
        num_checkpoints: int = 1,
        weighting: str = "EW",
        model_name: str = "Encoder",
        benchmark: bool = False,
        **kwargs: Any,
    ) -> tuple[list[Any], Any]:
        """Train one or more seeded LibMTL models.

        Args:
            early_stopping: Whether to stop after validation patience expires.
            save_test_acc: Retained for compatibility with older scripts.
            save: Whether to save checkpoints for TRAK attribution.
            num_checkpoints: Number of independently seeded models to train.
            weighting: LibMTL weighting method name.
            model_name: Encoder registry key.
            benchmark: Whether to load existing checkpoints instead of training.
            **kwargs: Optional encoder registry compatibility arguments.
        """
        del save_test_acc
        rand_seeds = torch.randint(0, 1_000_000, (num_checkpoints,))
        results = []
        for checkpoint_idx in range(num_checkpoints):
            print(f"Training model {checkpoint_idx + 1} of {num_checkpoints} with seed {rand_seeds[checkpoint_idx]}")
            set_seed(rand_seeds[checkpoint_idx].item(), method=self.dataset)
            self.prepare_model(weighting=weighting, model_name=model_name, **kwargs)

            checkpoint_path = self._checkpoint_path(checkpoint_idx)
            if benchmark and os.path.exists(checkpoint_path):
                print(f"Loading checkpoint {checkpoint_idx} from {checkpoint_path}")
                self.MTLmodel.model.load_state_dict(torch.load(checkpoint_path, map_location=self.device))
                continue

            results.append(
                self.MTLmodel.train(
                    seed=rand_seeds[checkpoint_idx],
                    early_stopping=early_stopping,
                    train_dataloaders=self.train_dataloaders,
                    test_dataloaders=self.test_dataloaders,
                    val_dataloaders=self.val_dataloaders,
                    epochs=self.num_epochs,
                )
            )
            if save:
                os.makedirs(f"./checkpoints/{self.dataset}", exist_ok=True)
                self.save_model(checkpoint_path)

        def load_checkpoints(idx: int) -> dict[str, torch.Tensor]:
            """Load a saved checkpoint by index for TRAK."""
            return torch.load(self._checkpoint_path(idx), map_location=self.device)

        return results, load_checkpoints

    def test(self, test_dataloaders: dict[str, DataLoader] | None = None) -> list[float]:
        """Evaluate the current model on task dataloaders."""
        test_dataloaders = test_dataloaders or self.test_dataloaders
        results = self.MTLmodel.test(test_dataloaders)
        self.pretty_print(results)
        return list(results.values())

    def save_model(self, path: str) -> None:
        """Save the wrapped LibMTL model state dictionary."""
        torch.save(self.MTLmodel.model.state_dict(), path)
        print(f"Model saved to {path}")

    def load_model(self, path: str) -> None:
        """Load model parameters into the wrapped LibMTL model."""
        self.MTLmodel.model.load_state_dict(torch.load(path, map_location=self.device))

    def eval(self) -> None:
        """Switch the wrapped LibMTL model to evaluation mode."""
        self.MTLmodel.model.eval()

    @staticmethod
    def pretty_print(results: dict[str, Any]) -> None:
        """Print the last metric from each task in a compact row."""
        values = results.values()
        output = " ".join(f"{value[-1]:.4f}" for value in values)
        border = "-" * len(output)
        print(border)
        print(output)
        print(border)

    def _make_dataloader_unshuffled(self) -> None:
        """Rebuild dataloaders without training shuffle for attribution order."""
        self._prepare_dataset_loaders(mask=None, shuffle=False)

    def _get_model_components(self) -> tuple[nn.ModuleDict, dict[str, dict[str, Any]]]:
        """Return task decoders and LibMTL task metadata for the dataset."""
        if self.dataset == "CelebA":
            decoder_width = 64
        elif self.dataset in VARIABLE_SIZE_DATASETS:
            decoder_width = 512
        else:
            raise NotImplementedError(f"Dataset {self.dataset} is not implemented")

        decoder_initials = nn.ModuleDict(
            {task: nn.Linear(decoder_width, self.num_classes) for task in self.task_names}
        )
        task_dict = {
            task: {
                "metrics": ["Acc"],
                "metrics_fn": AccMetric(),
                "loss_fn": CELoss(),
                "weight": [1],
            }
            for task in self.task_names
        }
        return decoder_initials, task_dict

    def _checkpoint_path(self, checkpoint_idx: int) -> str:
        """Return the checkpoint path used by training and TRAK loading."""
        return (
            f"./checkpoints/{self.dataset}/seed_{self.seed}_size_{self.training_size}_"
            f"val_{self.val_size}_tasks_{self.task_num}_epoch_{self.num_epochs}_"
            f"bs_{self.batch_size}_checkpoints_{checkpoint_idx}.pt"
        )
