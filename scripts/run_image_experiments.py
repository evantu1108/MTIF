"""Run the main-text MTIF data-selection experiments.

This script covers the image benchmarks in Section 4.2:
CelebA10, Office-Home, Office-31, and corrupted Office-31.
Run it from the repository root after `conda activate dattri`.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mtl_attrib.influence import InfluenceHandler
from mtl_attrib.train import MTLTrainerWrapper
from mtl_attrib.utils import load_config


DEFAULT_WEIGHTINGS = [
    "EW",
    "CAGrad",
    "UW",
    "RLW",
    "STCH",
    "GradNorm",
    "DB_MTL",
    # "ExcessMTL",
    "PCGrad",
    
]

DEFAULT_REMOVAL_RATIOS = [0.0, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015]


def parse_args() -> argparse.Namespace:
    """Parse command-line options for image benchmark reproduction."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Path to a JSON config file.")
    parser.add_argument("--stage", choices=["baseline", "attribution", "mtif", "all"], default="all")
    parser.add_argument("--seeds", nargs="+", type=int, default=[9, 99, 999, 564, 976])
    parser.add_argument("--device", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--weightings", nargs="+", default=DEFAULT_WEIGHTINGS)
    parser.add_argument("--removal-ratios", nargs="+", type=float, default=DEFAULT_REMOVAL_RATIOS)
    parser.add_argument("--corrupt-ratio", type=float, default=0.0, help="Training-label corruption ratio.")
    parser.add_argument(
        "--num-checkpoints",
        type=int,
        default=None,
        help="TRAK ensemble checkpoints. Overrides 'num_checkpoints' from the config.",
    )
    parser.add_argument(
        "--trak-proj-dim",
        type=int,
        default=None,
        help="TRAK random-projection dimension. Overrides 'trak_proj_dim' from the config.",
    )
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--output-dir", default="results/main_text")
    return parser.parse_args()


def apply_overrides(config: dict[str, Any], args: argparse.Namespace, seed: int) -> dict[str, Any]:
    """Return a config copy with CLI overrides applied for one seed."""
    config = deepcopy(config)
    config["seed"] = seed
    if args.device is not None:
        config["device"] = args.device
    if args.epochs is not None:
        config["num_epochs"] = args.epochs
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.num_checkpoints is not None:
        config["num_checkpoints"] = args.num_checkpoints
    if args.trak_proj_dim is not None:
        config["trak_proj_dim"] = args.trak_proj_dim
    config["adversarial"] = args.corrupt_ratio > 0
    config["adversarial_size"] = args.corrupt_ratio
    return config


def trak_method_tag(config: dict[str, Any]) -> str:
    """Build the attribution-method file tag matching ``InfluenceHandler.run_trak``."""
    return f"trak_dim_{config['trak_proj_dim']}"


def result_path(config: dict[str, Any], args: argparse.Namespace, tag: str) -> Path:
    """Return the output file path for a result artifact."""
    dataset = config["dataset"]
    corrupt = f"_corrupt_{args.corrupt_ratio:g}" if args.corrupt_ratio else ""
    out_dir = ROOT / args.output_dir / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / (
        f"seed_{config['seed']}_epoch_{config['num_epochs']}_"
        f"bs_{config['batch_size']}{corrupt}_{tag}.pt"
    )


def train_once(
    config: dict[str, Any],
    weighting: str,
    *,
    remove: bool,
    remove_ratio: float,
    method: str,
    save_checkpoint: bool,
    early_stopping: bool,
    num_checkpoints: int,
) -> tuple[list[Any], Any, MTLTrainerWrapper, float]:
    """Train one model configuration and report elapsed training time."""
    trainer = MTLTrainerWrapper(config)
    trainer.prepare_dataloaders(
        is_feature_extractor=False,
        remove=remove,
        random_removal=False,
        early_stopping=early_stopping,
        remove_ratio=remove_ratio,
        method=method,
    )
    start = time.time()
    results, load_checkpoints = trainer.train_model(
        model_name=config["model_name"],
        weighting=weighting,
        early_stopping=early_stopping,
        num_checkpoints=num_checkpoints,
        save=save_checkpoint,
    )
    return results, load_checkpoints, trainer, time.time() - start


def run_baselines(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Run all configured LibMTL weighting baselines for one seed."""
    all_results = {}
    method_tag = trak_method_tag(config)
    for weighting in args.weightings:
        print(f"\n=== Baseline: {weighting} ===")
        results, _, _, elapsed = train_once(
            config,
            weighting,
            remove=False,
            remove_ratio=0.0,
            method=method_tag,
            save_checkpoint=False,
            early_stopping=args.early_stopping,
            num_checkpoints=1,
        )
        all_results[weighting] = {"results": results, "runtime_sec": elapsed}
    torch.save(all_results, result_path(config, args, "baselines"))


def run_attribution(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Train an EW model and compute MTIF attribution scores."""
    print("\n=== Initial EW training for MTIF scores ===")
    num_checkpoints = config["num_checkpoints"]
    proj_dim = config["trak_proj_dim"]
    _, load_checkpoints, trainer, elapsed = train_once(
        config,
        "EW",
        remove=False,
        remove_ratio=0.0,
        method=trak_method_tag(config),
        save_checkpoint=True,
        early_stopping=args.early_stopping,
        num_checkpoints=num_checkpoints,
    )
    trainer._make_dataloader_unshuffled()
    influence = InfluenceHandler(trainer)
    influence.run_trak(
        load_checkpoints=load_checkpoints,
        num_checkpoints=num_checkpoints,
        proj_dim=proj_dim,
        save=True,
    )
    torch.save({"initial_training_runtime_sec": elapsed}, result_path(config, args, "mtif_initial"))


def run_mtif_retraining(config: dict[str, Any], args: argparse.Namespace) -> None:
    """Retrain EW models after removing MTIF-selected samples."""
    all_results = {}
    method_tag = trak_method_tag(config)
    for remove_ratio in args.removal_ratios:
        print(f"\n=== MTIF retraining: remove_ratio={remove_ratio:g} ===")
        results, _, _, elapsed = train_once(
            config,
            "EW",
            remove=remove_ratio > 0,
            remove_ratio=remove_ratio,
            method=method_tag,
            save_checkpoint=False,
            early_stopping=args.early_stopping,
            num_checkpoints=1,
        )
        all_results[remove_ratio] = {"results": results, "runtime_sec": elapsed}
    torch.save(all_results, result_path(config, args, "mtif_retrain"))


def main() -> None:
    """Run the selected experiment stage for every requested seed."""
    args = parse_args()
    base_config = load_config(args.config)
    for seed in args.seeds:
        config = apply_overrides(base_config, args, seed)
        
        if args.stage in {"attribution", "all"}:
            run_attribution(config, args)
        if args.stage in {"mtif", "all"}:
            run_mtif_retraining(config, args)
        if args.stage in {"baseline", "all"}:
            run_baselines(config, args)
        
        


if __name__ == "__main__":
    main()
