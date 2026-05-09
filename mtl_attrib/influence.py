"""Influence-score computation for MTIF data attribution.

The release exposes the classification objectives used by CelebA10,
Office-31, and Office-Home and saves scores in the paths consumed by the
main experiment runner.
"""

from __future__ import annotations

import gc
import os
import time
import traceback
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

from torchinfluence.torch_influence.base import BaseObjective
from torchinfluence.torch_influence.modules import AutogradInfluenceModule, TrakInfluenceModule

torch.use_deterministic_algorithms(False)


class MyObjective(BaseObjective):
    """Cross-entropy objective for multitask classification influence scores."""

    def settn(self, tn: str) -> None:
        """Set the task name used by the objective callbacks."""
        self.tn = tn

    def train_outputs(self, model: torch.nn.Module, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """Return model logits for the active training task."""
        return model(batch[0])[self.tn].squeeze()

    def train_loss_on_outputs(
        self,
        outputs: torch.Tensor,
        batch: tuple[torch.Tensor, torch.Tensor],
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute the training loss for precomputed logits."""
        return F.cross_entropy(outputs, batch[1].squeeze(), reduction=reduction)

    def train_regularization(self, params: dict[str, torch.Tensor]) -> float:
        """Return the objective regularization term."""
        del params
        return 0.0

    def test_loss(
        self,
        model: torch.nn.Module,
        params: dict[str, torch.Tensor],
        batch: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Compute the validation loss for the active task."""
        del params
        return F.cross_entropy(model(batch[0])[self.tn].squeeze(), batch[1].squeeze())


class InfluenceHandler:
    """Compute and persist MTIF influence scores for a trained wrapper model."""

    def __init__(self, model: Any) -> None:
        """Initialize handler state from ``MTLTrainerWrapper``.

        Args:
            model: Trained wrapper exposing ``MTLmodel``, dataloaders, and
                experiment metadata.
        """
        self.model = model.MTLmodel.model
        self.task_num = model.task_num
        self.task_names = model.task_names
        self.training_size = model.training_size
        self.val_size = model.val_size
        self.batch_size = model.batch_size
        self.seed = model.seed
        self.device = model.device
        self.epoch = model.num_epochs
        self.begin_time = time.time()
        self.train_dataloaders = model.train_dataloaders
        self.val_dataloaders = model.val_dataloaders
        self.dataset = model.dataset

    def _save_scores(self, scores: torch.Tensor | list[list[torch.Tensor]], method: str = "") -> None:
        """Save influence scores under the runner-compatible path."""
        os.makedirs("results/attrs", exist_ok=True)
        end_time = time.time()
        print(f"Time used: {end_time - self.begin_time}")

        if self.dataset == "CelebA":
            save_path = (
                f"results/attrs/seed_{self.seed}_size_{self.training_size}_val_{self.val_size}_"
                f"tasks_{self.task_num}_epoch_{self.epoch}_bs_{self.batch_size}_{method}.pt"
            )
        else:
            save_path = (
                f"results/attrs/{self.dataset}_seed_{self.seed}_epoch_{self.epoch}_"
                f"bs_{self.batch_size}_{method}.pt"
            )

        torch.save(scores, save_path)

    def _compute_scores(self, module: AutogradInfluenceModule) -> torch.Tensor:
        """Compute exact/autograd influences for every train-test task pair."""
        if self.dataset in {"office-home", "office-31"}:
            max_training_size = torch.tensor(self.training_size).max().item()
            scores = torch.zeros(self.task_num, self.task_num, max_training_size)
            for train_idx, train_task in enumerate(self.task_names):
                for val_idx, val_task in enumerate(self.task_names):
                    influence = module.influences(
                        torch.arange(self.training_size[train_idx]),
                        train_task,
                        torch.arange(self.val_size[val_idx]),
                        val_task,
                    )
                    scores[train_idx][val_idx][: self.training_size[train_idx]] = influence
            return scores

        scores = torch.zeros(self.task_num, self.task_num, self.training_size)
        for train_idx, train_task in enumerate(self.task_names):
            for val_idx, val_task in enumerate(self.task_names):
                influence = module.influences(
                    torch.arange(self.training_size),
                    train_task,
                    torch.arange(self.val_size),
                    val_task,
                )
                scores[train_idx][val_idx] = influence
        return scores

    def run_autograd(self, save: bool = True) -> torch.Tensor | None:
        """Compute influence scores with the exact autograd backend."""
        self.model.eval()
        module = AutogradInfluenceModule(
            model=self.model.to(self.device),
            objective=MyObjective(),
            train_loader=self.train_dataloaders,
            test_loader=self.val_dataloaders,
            device=self.device,
            tns=self.task_names,
            damp=0.01,
            check_eigvals=True,
        )

        torch.cuda.empty_cache()
        gc.collect()

        scores = self._compute_scores(module)
        if save:
            self._save_scores(scores, "autograd")
            return None
        return scores

    def run_trak(
        self,
        save: bool = True,
        proj_dim: int = 512,
        normalize_grads: bool = True,
        seed: int = 42,
        task_name: str | None = None,
        load_checkpoints: Callable[[int], dict[str, torch.Tensor]] | None = None,
        num_checkpoints: int = 1,
    ) -> tuple[list[list[torch.Tensor]], list[str]]:
        """Compute MTIF scores with TRAK-style random projections.

        Args:
            save: Whether to persist scores to ``results/attrs``.
            proj_dim: Dimension of the TRAK random projection.
            normalize_grads: Retained for compatibility with older scripts.
            seed: Retained for compatibility with older scripts.
            task_name: Retained for compatibility; all tasks are processed.
            load_checkpoints: Callback returning model checkpoints.
            num_checkpoints: Number of checkpoints exposed through the callback.
        """
        del normalize_grads, seed, task_name
        print("Initializing TRAK module...")
        self.model.eval()

        try:
            trak_module = TrakInfluenceModule(
                model=self.model,
                objective=MyObjective(),
                train_loader=self.train_dataloaders,
                test_loader=self.val_dataloaders,
                device=self.device,
                tns=self.task_names,
                load_checkpoints=load_checkpoints,
                num_checkpoints=num_checkpoints,
                proj_dim=proj_dim,
            )

            print("\nComputing influences")
            influences = trak_module.influences()
            influences_by_task: list[list[torch.Tensor]] = []
            task_names_list: list[str] = []
            current_train_length = 0

            for train_task in self.task_names:
                current_test_length = 0
                train_length = len(self.train_dataloaders[train_task].dataset)
                train_task_scores = []

                for val_task in self.task_names:
                    test_length = len(self.val_dataloaders[val_task].dataset)
                    train_task_scores.append(
                        influences[
                            current_train_length : current_train_length + train_length,
                            current_test_length : current_test_length + test_length,
                        ].mean(dim=1)
                    )
                    current_test_length += test_length

                task_names_list.append(train_task)
                current_train_length += train_length
                influences_by_task.append(train_task_scores)

            if save:
                self._save_scores(influences_by_task, f"trak_dim_{proj_dim}")

            torch.cuda.empty_cache()
            gc.collect()
            return influences_by_task, task_names_list

        except Exception as exc:
            print(f"Error computing TRAK influences: {exc.__class__.__name__}: {exc}")
            traceback.print_exc()
            return [], []

    run = run_autograd
