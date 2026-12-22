import json
import random
import re
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from utils import load
from utils.candidate_config import CandidateCropConfig
from utils.datasets import RealIADVarietyDataset
from utils.feature_cache import build_or_reuse_feature_cache
from utils.tips import PromptLearner
from utils.training_config import load_training_config
from utils.training_utils import (
    BinaryDiceLoss,
    FocalLoss,
    atomic_torch_save,
    autocast_context,
    configure_runtime,
    file_sha256,
    make_transforms,
    resolve_amp_dtype,
    resolve_device,
    seed_everything,
    split_hash,
)
from utils.zero_shot_selection import (
    limit_validation_subset,
    stratified_source_split,
    validate_and_select,
)

PROJECT_DIR = Path(__file__).resolve().parent


def build_models(args, device):
    settings = {"head": "dual_patch_prototype_v1", "prototype_count": 2}
    model = load(device=device, model_path=args.model_path)
    model = model.cpu()
    prompt_learner = PromptLearner(model)
    model = model.to(device).eval()
    prompt_learner = prompt_learner.to(device).train()
    return model, prompt_learner, settings


def _checkpoint_payload(
    prompt_learner,
    optimizer,
    scaler,
    *,
    epoch,
    batch_in_epoch,
    global_step,
    best_selection_score,
    epochs_without_improvement,
    args,
    settings,
    validation,
    train_split_sha256,
):
    return {
        "prompt_learner": prompt_learner.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "step": global_step,
        "best_selection_score": best_selection_score,
        "checkpoint_selection_metric": "raw_pixel_average_precision",
        "localization_protocol": "fixed_relative_postprocessing_v1",
        "epochs_without_improvement": epochs_without_improvement,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all()
            if torch.cuda.is_available()
            else None,
        },
        "dataset": "real-iad-variety",
        "backbone": "tipsv2-l14",
        "prototype_head": "dual_patch_prototype_v1",
        "hyperparameters": settings,
        "resume_contract": {
            "train_split_sha256": train_split_sha256,
            "image_size": args.image_size,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "source_val_ratio": args.source_val_ratio,
            "source_split_seed": args.source_split_seed,
            "patch_loss_weight": args.patch_loss_weight,
            "precision": args.resolved_precision,
        },
        "training_optimizations": {
            "precision": args.resolved_precision,
            "allow_tf32": args.allow_tf32,
            "cudnn_benchmark": args.cudnn_benchmark,
            "fused_adam": args.fused_adam and args.device_type == "cuda",
            "cache_frozen_features": args.cache_frozen_features,
            "feature_cache_dtype": (
                args.feature_cache_dtype if args.cache_frozen_features else None
            ),
            "feature_cache_checkpoint_interval": (
                args.feature_cache_checkpoint_interval
                if args.cache_frozen_features
                else None
            ),
        },
        "source_validation": validation,
    }


def _latest_epoch_checkpoint(output_dir):
    candidates = []
    pattern = re.compile(r"epoch_(\d+)\.pth$")
    for path in output_dir.glob("epoch_*.pth"):
        match = pattern.fullmatch(path.name)
        if match:
            candidates.append((int(match.group(1)), path))
    return max(candidates, default=(None, None))[1]


def _resolve_resume_path(resume, output_dir):
    if resume is None:
        return None
    if resume == "auto":
        latest = output_dir / "latest.pth"
        epoch_checkpoint = _latest_epoch_checkpoint(output_dir)
        candidates = [
            path
            for path in (latest, epoch_checkpoint)
            if path is not None and path.is_file()
        ]
        return max(candidates, key=lambda path: path.stat().st_mtime_ns, default=None)
    path = Path(resume).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {path}")
    return path


def _validate_resume_checkpoint(checkpoint, settings, args, train_split_sha256):
    if checkpoint.get("dataset") != "real-iad-variety":
        raise RuntimeError("Resume checkpoint has a different dataset")
    if checkpoint.get("backbone") != "tipsv2-l14":
        raise RuntimeError("Resume checkpoint has a different backbone")
    if checkpoint.get("prototype_head") != "dual_patch_prototype_v1":
        raise RuntimeError(
            "Checkpoint predates the two-prototype head; set resume=null or "
            "choose a new save_path in train_config.json"
        )
    if checkpoint.get("hyperparameters") != settings:
        raise RuntimeError("Resume checkpoint has incompatible TIPS hyperparameters")
    contract = checkpoint.get("resume_contract")
    if contract is None:
        return
    expected = {
        "train_split_sha256": train_split_sha256,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "source_val_ratio": args.source_val_ratio,
        "source_split_seed": args.source_split_seed,
        "patch_loss_weight": args.patch_loss_weight,
        "precision": args.resolved_precision,
    }
    mismatches = [key for key, value in expected.items() if contract.get(key) != value]
    if mismatches:
        raise RuntimeError(
            "Resume checkpoint is incompatible with the current run: "
            + ", ".join(mismatches)
        )


def _restore_rng_state(rng_state):
    random.setstate(rng_state["python"])
    np.random.set_state(rng_state["numpy"])
    torch.set_rng_state(rng_state["torch"].cpu())
    cuda_state = rng_state.get("cuda")
    if cuda_state is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_state)


def _load_reusable_validation(path, *, epoch, expected_samples):
    if not path.is_file():
        return None
    try:
        validation = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    required = {
        "selection_score",
        "pixel_metrics",
        "source_validation_samples",
    }
    if (
        validation.get("epoch") != epoch
        or validation.get("source_validation_samples") != expected_samples
        or validation.get("checkpoint_selection_metric")
        != "raw_pixel_average_precision"
        or not required.issubset(validation)
    ):
        return None
    return validation


def train(args):
    if args.image_size % 14:
        raise ValueError("image_size must be divisible by the TIPSv2 patch size 14")
    if args.max_steps < 0:
        raise ValueError("max_steps must be non-negative")
    if args.checkpoint_interval_steps < 1:
        raise ValueError("checkpoint_interval_steps must be positive")
    if not 0.0 < args.source_val_ratio < 1.0:
        raise ValueError("source_val_ratio must be in (0, 1)")
    if args.source_val_batch_size < 1:
        raise ValueError("source validation batch size must be positive")
    if args.early_stopping_patience < 1:
        raise ValueError("early_stopping_patience must be positive")
    if args.feature_cache_dtype not in {"float16", "float32"}:
        raise ValueError("feature_cache_dtype must be float16 or float32")

    device = resolve_device(args.device)
    configure_runtime(args, device)
    amp_dtype = resolve_amp_dtype(device, args.precision)
    precision_name = (
        str(amp_dtype).removeprefix("torch.") if amp_dtype is not None else "fp32"
    )
    args.resolved_precision = precision_name
    args.device_type = device.type
    print(
        f"Training runtime: device={device} precision={precision_name} "
        f"tf32={args.allow_tf32 and device.type == 'cuda'} "
        f"cudnn_benchmark={args.cudnn_benchmark and device.type == 'cuda'}"
    )
    image_transform, mask_transform = make_transforms(args.image_size)
    data_root = Path(args.train_data_path).expanduser().resolve()
    dataset = RealIADVarietyDataset(data_root, image_transform, mask_transform)
    train_subset, source_validation_subset = stratified_source_split(
        dataset,
        args.source_val_ratio,
        args.source_split_seed,
    )
    selected_validation_subset = limit_validation_subset(
        source_validation_subset,
        args.source_val_max_samples,
        args.source_split_seed,
    )
    train_generator = torch.Generator()
    loader = torch.utils.data.DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    model, prompt_learner, settings = build_models(args, device)
    train_split_sha256 = split_hash(train_subset)
    validation_split_sha256 = split_hash(selected_validation_subset)
    output_dir = Path(args.save_path).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    resume_path = _resolve_resume_path(args.resume, output_dir)
    resume_checkpoint = None
    if resume_path is not None:
        resume_checkpoint = torch.load(
            resume_path, map_location="cpu", weights_only=False
        )
        _validate_resume_checkpoint(
            resume_checkpoint, settings, args, train_split_sha256
        )
        training_state = resume_checkpoint.get(
            "training_prompt_learner", resume_checkpoint["prompt_learner"]
        )
        prompt_learner.load_state_dict(training_state, strict=True)
    if args.cache_frozen_features:
        cached_train_dataset = build_or_reuse_feature_cache(
            subset=train_subset,
            model=model,
            model_path=args.model_path,
            cache_root=args.feature_cache_path,
            train_split_sha256=train_split_sha256,
            image_size=args.image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            amp_dtype=amp_dtype,
            cache_dtype=args.feature_cache_dtype,
            checkpoint_interval=args.feature_cache_checkpoint_interval,
            cache_name="training",
        )
        loader = torch.utils.data.DataLoader(
            cached_train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            generator=train_generator,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        validation_dataset = build_or_reuse_feature_cache(
            subset=selected_validation_subset,
            model=model,
            model_path=args.model_path,
            cache_root=args.feature_cache_path,
            train_split_sha256=validation_split_sha256,
            image_size=args.image_size,
            batch_size=args.source_val_batch_size,
            num_workers=args.num_workers,
            device=device,
            amp_dtype=amp_dtype,
            cache_dtype=args.feature_cache_dtype,
            checkpoint_interval=args.feature_cache_checkpoint_interval,
            cache_name="source validation",
        )
    else:
        validation_dataset = selected_validation_subset
    validation_loader = torch.utils.data.DataLoader(
        validation_dataset,
        batch_size=args.source_val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    focal_loss = FocalLoss()
    dice_loss = BinaryDiceLoss()
    trainable_parameters = list(prompt_learner.parameters())
    if len(trainable_parameters) != 2:
        raise RuntimeError(
            "Prototype head must expose exactly two trainable parameters; "
            f"got {len(trainable_parameters)}"
        )
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("TIPSv2 must be completely frozen")
    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=args.learning_rate,
        betas=(0.5, 0.999),
        fused=args.fused_adam and device.type == "cuda",
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and amp_dtype == torch.float16,
    )
    if resume_checkpoint is not None and "optimizer" in resume_checkpoint:
        optimizer.load_state_dict(resume_checkpoint["optimizer"])
        for state in optimizer.state.values():
            for key, value in state.items():
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        if "scaler" in resume_checkpoint:
            scaler.load_state_dict(resume_checkpoint["scaler"])
    log_path = output_dir / "train.log"
    split_metadata = {
        "source_dataset": "real-iad-variety",
        "source_data_root": str(data_root),
        "validation_ratio": args.source_val_ratio,
        "split_seed": args.source_split_seed,
        "train_samples": len(train_subset),
        "validation_samples": len(source_validation_subset),
        "evaluated_validation_samples": len(selected_validation_subset),
        "validation_split_sha256": split_hash(source_validation_subset),
        "evaluated_validation_split_sha256": validation_split_sha256,
    }
    (output_dir / "source_split.json").write_text(
        json.dumps(split_metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Source split: train={len(train_subset)} "
        f"validation={len(source_validation_subset)} "
        f"evaluated={len(selected_validation_subset)}"
    )

    start_epoch = 0
    resume_batch_in_epoch = 0
    global_step = 0
    stop_training = False
    stop_reason = "max_epochs"
    best_selection_score = float("-inf")
    epochs_without_improvement = 0
    completed_epochs = 0
    if resume_checkpoint is not None:
        start_epoch = int(resume_checkpoint.get("epoch", 0))
        resume_batch_in_epoch = int(resume_checkpoint.get("batch_in_epoch", 0))
        completed_epochs = start_epoch
        global_step = int(resume_checkpoint.get("step", 0))
        best_selection_score = float(
            resume_checkpoint.get("best_selection_score", float("-inf"))
        )
        epochs_without_improvement = int(
            resume_checkpoint.get("epochs_without_improvement", 0)
        )
        selection_metric_changed = (
            resume_checkpoint.get("checkpoint_selection_metric")
            != "raw_pixel_average_precision"
        )
        if selection_metric_changed:
            best_selection_score = float("-inf")
            epochs_without_improvement = 0
            print(
                "Checkpoint used an older model-selection metric; resetting "
                "the best baseline for raw pixel AP."
            )
        if best_selection_score == float("-inf") and not selection_metric_changed:
            best_config_path = output_dir / "best_zero_shot_config.json"
            if best_config_path.is_file():
                best_config = json.loads(best_config_path.read_text(encoding="utf-8"))
                if (
                    best_config.get("source_validation_metrics", {}).get(
                        "checkpoint_selection_metric"
                    )
                    == "raw_pixel_average_precision"
                ):
                    best_selection_score = float(best_config["selection_score"])
                    epochs_without_improvement = max(
                        0, start_epoch - int(best_config["selected_epoch"])
                    )
        if "optimizer" not in resume_checkpoint:
            print(
                "WARNING: legacy checkpoint has no optimizer/scaler/RNG state; "
                "model state and epoch were restored, but optimizer state starts "
                "fresh."
            )
        elif "rng_state" in resume_checkpoint:
            _restore_rng_state(resume_checkpoint["rng_state"])
        print(
            f"Resumed training from {resume_path}: completed_epoch={start_epoch} "
            f"batch_in_epoch={resume_batch_in_epoch} global_step={global_step} "
            f"best_selection={best_selection_score:.6f}"
        )

    if args.max_steps > 0 and global_step >= args.max_steps:
        stop_training = True
        stop_reason = "max_steps"
        print(
            f"Checkpoint already reached max_steps={args.max_steps}; "
            "increase MAX_STEPS or set it to 0 to continue."
        )
    elif epochs_without_improvement >= args.early_stopping_patience:
        stop_training = True
        stop_reason = "early_stopping"
        print(
            "Checkpoint already reached the early-stopping patience; "
            "increase EARLY_STOPPING_PATIENCE to continue."
        )

    end_epoch = start_epoch if stop_training else args.epochs
    for epoch in range(start_epoch, end_epoch):
        train_generator.manual_seed(args.seed + epoch)
        running = {"patch": []}
        progress = tqdm(
            enumerate(loader, start=1),
            total=len(loader),
            desc=f"epoch {epoch + 1}/{args.epochs}",
        )
        for batch_in_epoch, items in progress:
            if epoch == start_epoch and batch_in_epoch <= resume_batch_in_epoch:
                continue
            masks = (
                items["img_mask"].squeeze(1).to(device, non_blocking=True) > 0.5
            ).float()
            if "patch_features" in items:
                if amp_dtype is None:
                    patch_features = [
                        items["patch_features"].to(
                            device=device,
                            dtype=model.dtype,
                            non_blocking=True,
                        )
                    ]
                else:
                    patch_features = [
                        items["patch_features"].to(device, non_blocking=True)
                    ]
            else:
                images = items["img"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp_dtype):
                if "patch_features" not in items:
                    patch_features = model.encode_image(images)
                patch_loss = torch.zeros((), device=device)
                for patch_feature in patch_features:
                    probability_map = prompt_learner.probability_map(
                        patch_feature, args.image_size
                    )
                    patch_loss = (
                        patch_loss
                        + focal_loss(probability_map, masks)
                        + dice_loss(probability_map[:, 1], masks)
                        + dice_loss(probability_map[:, 0], 1.0 - masks)
                    )

                loss = args.patch_loss_weight * patch_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            global_step += 1

            for name, value in (("patch", patch_loss),):
                running[name].append(float(value.detach()))
            progress.set_postfix(
                step=global_step,
                loss=f"{float(loss.detach()):.4f}",
                patch=f"{np.mean(running['patch']):.4f}",
            )
            if global_step % args.checkpoint_interval_steps == 0:
                progress_checkpoint = _checkpoint_payload(
                    prompt_learner,
                    optimizer,
                    scaler,
                    epoch=epoch,
                    batch_in_epoch=batch_in_epoch,
                    global_step=global_step,
                    best_selection_score=best_selection_score,
                    epochs_without_improvement=epochs_without_improvement,
                    args=args,
                    settings=settings,
                    validation=None,
                    train_split_sha256=train_split_sha256,
                )
                atomic_torch_save(progress_checkpoint, output_dir / "latest.pth")
            if args.max_steps > 0 and global_step >= args.max_steps:
                stop_training = True
                break

        validation_path = output_dir / f"epoch_{epoch + 1}_source_validation.json"

        pre_validation_checkpoint = _checkpoint_payload(
            prompt_learner,
            optimizer,
            scaler,
            epoch=epoch,
            batch_in_epoch=len(loader),
            global_step=global_step,
            best_selection_score=best_selection_score,
            epochs_without_improvement=epochs_without_improvement,
            args=args,
            settings=settings,
            validation=None,
            train_split_sha256=train_split_sha256,
        )
        atomic_torch_save(pre_validation_checkpoint, output_dir / "latest.pth")

        validation = None
        if (
            resume_checkpoint is not None
            and epoch == start_epoch
            and resume_batch_in_epoch > 0
        ):
            validation = _load_reusable_validation(
                validation_path,
                epoch=epoch + 1,
                expected_samples=len(selected_validation_subset),
            )
        if validation is None:
            validation = validate_and_select(
                model=model,
                prompt_learner=prompt_learner,
                loader=validation_loader,
                device=device,
                args=args,
                epoch=epoch + 1,
            )
            validation_path.write_text(
                json.dumps(validation, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        else:
            print(f"Reusing completed source validation: {validation_path}")
        completed_epochs = epoch + 1

        improved = (
            validation["selection_score"]
            > best_selection_score + args.early_stopping_min_delta
        )
        if improved:
            best_selection_score = validation["selection_score"]
            epochs_without_improvement = 0
            zero_shot_config = {
                "protocol": "strict_localization_v7_fixed_postprocessing",
                "backbone": "tipsv2-l14",
                "checkpoint": "best.pth",
                "checkpoint_sha256": None,
                "selected_epoch": epoch + 1,
                "selection_score": best_selection_score,
                "source_split": split_metadata,
                "model_path": str(Path(args.model_path).expanduser().resolve()),
                "image_size": args.image_size,
                "hyperparameters": settings,
                "seed": args.seed,
                "candidate_crop_config": asdict(CandidateCropConfig()),
                "source_validation_metrics": validation,
                "selection_policy": {
                    "model_metric": "raw_pixel_average_precision",
                    "candidate_postprocessing": "fixed_not_optimized",
                },
                "early_stopping": {
                    "patience": args.early_stopping_patience,
                    "min_delta": args.early_stopping_min_delta,
                    "epochs_without_improvement": 0,
                },
                "training_code_sha256": {
                    "train.py": file_sha256(Path(__file__)),
                    "utils/zero_shot_selection.py": file_sha256(
                        PROJECT_DIR / "utils/zero_shot_selection.py"
                    ),
                },
            }
            print(
                f"new best epoch={epoch + 1} selection_score={best_selection_score:.4f}"
            )
        else:
            epochs_without_improvement += 1
            print(
                f"no source-validation improvement for "
                f"{epochs_without_improvement}/"
                f"{args.early_stopping_patience} epoch(s)"
            )
        checkpoint_payload = _checkpoint_payload(
            prompt_learner,
            optimizer,
            scaler,
            epoch=epoch + 1,
            batch_in_epoch=0,
            global_step=global_step,
            best_selection_score=best_selection_score,
            epochs_without_improvement=epochs_without_improvement,
            args=args,
            settings=settings,
            validation=validation,
            train_split_sha256=train_split_sha256,
        )
        checkpoint_path = output_dir / f"epoch_{epoch + 1}.pth"
        atomic_torch_save(checkpoint_payload, checkpoint_path)
        atomic_torch_save(checkpoint_payload, output_dir / "latest.pth")
        if improved:
            best_checkpoint_path = output_dir / "best.pth"
            atomic_torch_save(checkpoint_payload, best_checkpoint_path)
            zero_shot_config["checkpoint_sha256"] = file_sha256(best_checkpoint_path)
            (output_dir / "best_zero_shot_config.json").write_text(
                json.dumps(zero_shot_config, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        summary = " ".join(
            f"{name}={np.mean(values):.6f}" for name, values in running.items()
        )
        with log_path.open("a", encoding="utf-8") as file:
            file.write(
                f"{datetime.now().isoformat(timespec='seconds')} "
                f"epoch={epoch + 1} {summary} "
                f"source_selection={validation['selection_score']:.6f}\n"
            )
        print(f"saved: {checkpoint_path} and {validation_path}")
        if (
            epochs_without_improvement >= args.early_stopping_patience
            and not stop_training
        ):
            stop_reason = "early_stopping"
            print(
                f"early stopping at epoch {epoch + 1}; "
                f"best source checkpoint remains {output_dir / 'best.pth'}"
            )
            break
        if stop_training:
            stop_reason = "max_steps"
            break

    best_config_path = output_dir / "best_zero_shot_config.json"
    best_config = json.loads(best_config_path.read_text(encoding="utf-8"))
    training_summary = {
        "stop_reason": stop_reason,
        "completed_epochs": completed_epochs,
        "configured_max_epochs": args.epochs,
        "early_stopping_patience": args.early_stopping_patience,
        "early_stopping_min_delta": args.early_stopping_min_delta,
        "best_epoch": best_config["selected_epoch"],
        "best_selection_score": best_selection_score,
        "best_checkpoint": str(output_dir / "best.pth"),
        "frozen_zero_shot_config": str(best_config_path),
        "training_optimizations": {
            "precision": args.resolved_precision,
            "allow_tf32": args.allow_tf32,
            "cudnn_benchmark": args.cudnn_benchmark,
            "fused_adam": args.fused_adam and device.type == "cuda",
            "cache_frozen_features": args.cache_frozen_features,
            "feature_cache_dtype": (
                args.feature_cache_dtype if args.cache_frozen_features else None
            ),
            "feature_cache_checkpoint_interval": (
                args.feature_cache_checkpoint_interval
                if args.cache_frozen_features
                else None
            ),
        },
    }
    (output_dir / "training_summary.json").write_text(
        json.dumps(training_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"training stopped: {stop_reason}; best epoch={best_config['selected_epoch']}"
    )


if __name__ == "__main__":
    arguments = load_training_config("direct_prototype")
    seed_everything(arguments.seed)
    train(arguments)
