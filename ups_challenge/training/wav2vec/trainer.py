import ast
import os
import time
from contextlib import nullcontext
from dataclasses import dataclass

import torch
import yaml
from tqdm import tqdm
from transformers import (
    AutoFeatureExtractor,
    Wav2Vec2Config,
    Wav2Vec2ForPreTraining,
    get_polynomial_decay_schedule_with_warmup,
)

from ups_challenge.dataloaders.base import build_wds_dataset, collate_fn
from .objectives import build_objective
from .prep import build_pretraining_labels

try:
    import mlflow
except ImportError:
    mlflow = None


def load_wac2vec_hparams(config_path="./wac2vec.yml"):
    """Load optimizer/scheduler hyperparameters from a Wav2Vec YAML file.

    Args:
        config_path (str): Path to the YAML config file.

    Returns:
        dict[str, float | int | tuple[float, float]]: Resolved hyperparameters
        with keys ``learning_rate``, ``max_update``, ``adam_betas``,
        ``adam_eps``, ``weight_decay``, and ``warmup_updates``.
    """
    defaults = {
        "learning_rate": 5e-4,
        "max_update": 400000,
        "adam_betas": (0.9, 0.98),
        "adam_eps": 1e-6,
        "weight_decay": 0.01,
        "warmup_updates": 32000,
    }

    if not os.path.exists(config_path):
        return defaults

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    optimization_cfg = cfg.get("optimization", {})
    optimizer_cfg = cfg.get("optimizer", {})
    scheduler_cfg = cfg.get("lr_scheduler", {})

    lr_value = optimization_cfg.get("lr", [defaults["learning_rate"]])
    if isinstance(lr_value, list):
        lr_value = lr_value[0] if lr_value else defaults["learning_rate"]

    adam_betas = optimizer_cfg.get("adam_betas", defaults["adam_betas"])
    if isinstance(adam_betas, str):
        adam_betas = ast.literal_eval(adam_betas)
    adam_betas = tuple(float(v) for v in adam_betas)

    return {
        "learning_rate": float(lr_value),
        "max_update": int(optimization_cfg.get("max_update", defaults["max_update"])),
        "adam_betas": adam_betas,
        "adam_eps": float(optimizer_cfg.get("adam_eps", defaults["adam_eps"])),
        "weight_decay": float(
            optimizer_cfg.get("weight_decay", defaults["weight_decay"])
        ),
        "warmup_updates": int(
            scheduler_cfg.get("warmup_updates", defaults["warmup_updates"])
        ),
    }


@dataclass
class TrainingConfig:
    """Configuration for Wav2Vec2 pretraining.

    Most fields are scalar training settings. The tensor-related values are
    produced during ``train_pretraining``:

    - model ``input_values``: ``torch.FloatTensor`` with shape
      ``[batch_size, num_audio_samples]``.
    - model ``attention_mask`` (optional): ``torch.LongTensor`` with shape
      ``[batch_size, num_audio_samples]``.
    - ``mask_time_indices``: ``torch.BoolTensor`` with shape
      ``[batch_size, frame_length]``.
    - ``sampled_negative_indices``: ``torch.LongTensor`` with shape
      ``[batch_size, frame_length, num_negatives]``.

    Here ``frame_length`` is the Wav2Vec2 feature-sequence length after the
    convolutional encoder, not the raw sample length.
    """
    model_name: str = "facebook/wav2vec2-base"
    batch_size: int = 4
    num_workers: int = 1
    num_epochs: int = 1
    learning_rate: float | None = None
    device: torch.device | None = None
    langs: list[str] | None = None
    index_path: str = "./data/lid_index_train.pkl"
    hf_token: str | None = None
    max_steps: int | None = None
    max_samples: int | None = None
    mask_time_prob: float = 0.065
    mask_time_length: int = 10
    num_negatives: int = 100
    config_path: str = "./wav2vec.yml"
    adam_betas: tuple[float, float] | None = None
    adam_eps: float | None = None
    weight_decay: float | None = None
    warmup_updates: int | None = None
    objective: str = "contrastive"
    contrastive_weight: float = 1.0
    diversity_weight: float = 1.0
    masked_weight: float = 1.0
    mlflow_enabled: bool = True
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "wav2vec_pretraining"
    mlflow_run_name: str | None = None
    mlflow_log_every_n_steps: int = 1
    mlflow_log_model: bool = False


def _resolve_training_hparams(config: TrainingConfig):
    """Fill missing training hyperparameters from YAML defaults.

    Args:
        config (TrainingConfig): User-provided training configuration.

    Returns:
        TrainingConfig: Same config object with missing fields populated.
    """
    hparams = load_wac2vec_hparams(config_path=config.config_path)
    if config.learning_rate is None:
        config.learning_rate = hparams["learning_rate"]
    if config.adam_betas is None:
        config.adam_betas = hparams["adam_betas"]
    if config.adam_eps is None:
        config.adam_eps = hparams["adam_eps"]
    if config.weight_decay is None:
        config.weight_decay = hparams["weight_decay"]
    if config.warmup_updates is None:
        config.warmup_updates = hparams["warmup_updates"]
    if config.max_steps is None:
        config.max_steps = hparams["max_update"]
    if config.langs is None:
        config.langs = []
    if config.mlflow_log_every_n_steps < 1:
        raise ValueError("mlflow_log_every_n_steps must be >= 1")
    return config


def _build_model_stack(config: TrainingConfig):
    """Instantiate pretraining model and feature extractor.

    Args:
        config (TrainingConfig): Training configuration containing model name
            and masking/negative-sampling settings.

    Returns:
        tuple[Wav2Vec2ForPreTraining, AutoFeatureExtractor]:
            - Model that consumes ``input_values`` with shape
              ``[batch_size, num_audio_samples]``.
            - Feature extractor that converts raw 1-D waveforms into padded
              batched tensors.
    """
    wav2vec_config = Wav2Vec2Config.from_pretrained(config.model_name)
    wav2vec_config.apply_spec_augment = False
    wav2vec_config.mask_time_prob = config.mask_time_prob
    wav2vec_config.mask_time_length = config.mask_time_length
    wav2vec_config.num_negatives = config.num_negatives

    model = Wav2Vec2ForPreTraining.from_pretrained(
        config.model_name,
        config=wav2vec_config,
    )
    feature_extractor = AutoFeatureExtractor.from_pretrained(config.model_name)
    return model, feature_extractor


def _build_optimizer_scheduler(model, config: TrainingConfig):
    """Create Adam optimizer and polynomial decay scheduler.

    Args:
        model (torch.nn.Module): Pretraining model whose parameters are
            optimized.
        config (TrainingConfig): Training configuration with optimizer and
            scheduler hyperparameters.

    Returns:
        tuple[torch.optim.Adam, torch.optim.lr_scheduler.LambdaLR]:
            Configured optimizer and learning-rate scheduler.
    """
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        betas=config.adam_betas,
        eps=config.adam_eps,
        weight_decay=config.weight_decay,
    )
    scheduler = get_polynomial_decay_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(config.warmup_updates, config.max_steps),
        num_training_steps=config.max_steps,
        lr_end=0.0,
        power=1.0,
    )
    return optimizer, scheduler


def train_pretraining(config: TrainingConfig):
    """Run Wav2Vec2 pretraining loop.

    Args:
        config (TrainingConfig): End-to-end training configuration.

    Returns:
        None

    Tensor I/O in the training step:
        - Input batch ``batch["input_values"]``: list of 1-D tensors,
          each ``[num_audio_samples_i]`` before padding.
        - ``inputs.input_values``: ``torch.FloatTensor`` with shape
          ``[batch_size, num_audio_samples]`` after feature extraction.
        - ``inputs.attention_mask`` (optional): ``torch.LongTensor`` with shape
          ``[batch_size, num_audio_samples]``.
        - ``mask_time_indices``: ``torch.BoolTensor`` with shape
          ``[batch_size, frame_length]``.
        - ``sampled_negative_indices``: ``torch.LongTensor`` with shape
          ``[batch_size, frame_length, num_negatives]``.
        - ``outputs.projected_states`` / ``outputs.projected_quantized_states``:
          ``torch.FloatTensor`` with shape
          ``[batch_size, frame_length, proj_dim]``.
        - Returned ``loss`` from objective: scalar tensor with shape ``[]``.
    """
    config = _resolve_training_hparams(config)

    if config.device is None:
        config.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {config.device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")

    print(f"Loading model: {config.model_name}")
    model, feature_extractor = _build_model_stack(config)
    model.to(config.device)
    model.train()

    optimizer, scheduler = _build_optimizer_scheduler(model, config)
    objective = build_objective(
        objective_name=config.objective,
        contrastive_weight=config.contrastive_weight,
        diversity_weight=config.diversity_weight,
        masked_weight=config.masked_weight,
    )

    print(
        "Optimizer: Adam "
        f"(lr={config.learning_rate}, betas={config.adam_betas}, "
        f"eps={config.adam_eps}, weight_decay={config.weight_decay})"
    )
    print(
        "Scheduler: polynomial_decay "
        f"(warmup_updates={config.warmup_updates}, max_updates={config.max_steps})"
    )
    print(
        "Objective: "
        f"{config.objective} (contrastive_w={config.contrastive_weight}, "
        f"diversity_w={config.diversity_weight}, masked_w={config.masked_weight})"
    )

    if config.mlflow_enabled:
        if mlflow is None:
            raise ImportError(
                "MLflow is not installed. Install `mlflow` or set mlflow_enabled=False."
            )

        # Backward-compatible auth env aliases.
        if not os.getenv("MLFLOW_TRACKING_USERNAME") and os.getenv("MLFLOW_USERNAME"):
            os.environ["MLFLOW_TRACKING_USERNAME"] = os.environ["MLFLOW_USERNAME"]
        if not os.getenv("MLFLOW_TRACKING_PASSWORD") and os.getenv("MLFLOW_PASSWORD"):
            os.environ["MLFLOW_TRACKING_PASSWORD"] = os.environ["MLFLOW_PASSWORD"]
        if not os.getenv("MLFLOW_TRACKING_TOKEN") and os.getenv("MLFLOW_TOKEN"):
            os.environ["MLFLOW_TRACKING_TOKEN"] = os.environ["MLFLOW_TOKEN"]

        mlflow_uri = os.getenv("MLFLOW_URI")
        if not mlflow_uri:
            raise ValueError(
                "MLFLOW_URI environment variable must be set when mlflow_enabled=True"
            )
        mlflow.set_tracking_uri(mlflow_uri)
        print(f"MLflow tracking URI: {mlflow_uri}")
        has_basic_auth = bool(os.getenv("MLFLOW_TRACKING_USERNAME")) and bool(
            os.getenv("MLFLOW_TRACKING_PASSWORD")
        )
        has_token_auth = bool(os.getenv("MLFLOW_TRACKING_TOKEN"))
        print(
            "MLflow auth detected: "
            f"basic_auth={has_basic_auth}, token_auth={has_token_auth}"
        )
        mlflow.set_experiment(config.mlflow_experiment_name)

    print("Building pretraining dataset...")
    if config.max_samples is not None:
        print(f"Limiting to {config.max_samples} samples per epoch")

    dataset = build_wds_dataset(
        langs=config.langs,
        index_path=config.index_path,
        hf_token=config.hf_token,
        max_samples=config.max_samples,
    )
    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        collate_fn=collate_fn,
    )

    print("Starting training...")

    def _to_float(value):
        if isinstance(value, torch.Tensor):
            if value.numel() == 1:
                return float(value.item())
            return float(value.detach().mean().item())
        return float(value)

    global_step = 0
    run_ctx = (
        mlflow.start_run(run_name=config.mlflow_run_name)
        if config.mlflow_enabled
        else nullcontext()
    )

    with run_ctx:
        if config.mlflow_enabled:
            print(
                "MLflow step metric logging frequency: "
                f"every {config.mlflow_log_every_n_steps} step(s)"
            )
            mlflow.log_params(
                {
                    "model_name": config.model_name,
                    "batch_size": config.batch_size,
                    "num_workers": config.num_workers,
                    "num_epochs": config.num_epochs,
                    "learning_rate": config.learning_rate,
                    "max_steps": config.max_steps,
                    "max_samples": config.max_samples,
                    "mask_time_prob": config.mask_time_prob,
                    "mask_time_length": config.mask_time_length,
                    "num_negatives": config.num_negatives,
                    "adam_betas": str(config.adam_betas),
                    "adam_eps": config.adam_eps,
                    "weight_decay": config.weight_decay,
                    "warmup_updates": config.warmup_updates,
                    "objective": config.objective,
                    "contrastive_weight": config.contrastive_weight,
                    "diversity_weight": config.diversity_weight,
                    "masked_weight": config.masked_weight,
                    "langs": ",".join(config.langs),
                }
            )
            mlflow.set_tags(
                {
                    "trainer": "wav2vec_pretraining",
                    "device": str(config.device),
                    "objective": config.objective,
                    "run_status": "running",
                }
            )

        samples_seen = 0
        train_start_time = time.perf_counter()
        last_step_time = train_start_time
        stop_training = False
        model_logged = False
        for epoch in range(config.num_epochs):
            epoch_loss = 0.0
            num_batches = 0
            epoch_start_time = time.perf_counter()

            progress_bar = tqdm(data_loader, desc=f"Epoch {epoch + 1}/{config.num_epochs}")
            for batch in progress_bar:
                if batch is None:
                    continue

                waveforms = [x.cpu().numpy() for x in batch["input_values"]]
                inputs = feature_extractor(
                    waveforms,
                    sampling_rate=feature_extractor.sampling_rate,
                    padding=True,
                    return_tensors="pt",
                ).to(config.device)

                mask_time_indices, sampled_negative_indices = build_pretraining_labels(
                    model=model,
                    input_values=inputs.input_values,
                    attention_mask=getattr(inputs, "attention_mask", None),
                    mask_time_prob=config.mask_time_prob,
                    mask_time_length=config.mask_time_length,
                    num_negatives=config.num_negatives,
                    device=config.device,
                )

                outputs = model(
                    input_values=inputs.input_values,
                    attention_mask=getattr(inputs, "attention_mask", None),
                    mask_time_indices=mask_time_indices,
                    sampled_negative_indices=sampled_negative_indices,
                )
                loss, metrics = objective.compute(
                    outputs=outputs,
                    mask_time_indices=mask_time_indices,
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()

                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1
                samples_seen += len(batch["input_values"])
                avg_loss = epoch_loss / num_batches
                current_lr = optimizer.param_groups[0]["lr"]
                now = time.perf_counter()
                step_time_sec = now - last_step_time
                elapsed_time_sec = now - train_start_time
                steps_per_sec = 1.0 / step_time_sec if step_time_sec > 0 else 0.0
                last_step_time = now

                progress_bar.set_postfix(
                    {
                        "loss": metrics["loss"],
                        "avg_loss": avg_loss,
                        "contrastive": metrics["contrastive"],
                        "diversity": metrics["diversity"],
                        "masked": metrics["masked"],
                        "lr": current_lr,
                    }
                )

                if (
                    config.mlflow_enabled
                    and global_step % config.mlflow_log_every_n_steps == 0
                ):
                    step_metrics = {
                        "train/loss": _to_float(metrics["loss"]),
                        "train/avg_loss": _to_float(avg_loss),
                        "train/contrastive": _to_float(metrics["contrastive"]),
                        "train/diversity": _to_float(metrics["diversity"]),
                        "train/masked": _to_float(metrics["masked"]),
                        "train/lr": _to_float(current_lr),
                        "train/epoch": _to_float(epoch + 1),
                        "train/step": _to_float(global_step),
                        "train/samples_seen": _to_float(samples_seen),
                        "train/step_time_sec": _to_float(step_time_sec),
                        "train/steps_per_sec": _to_float(steps_per_sec),
                        "train/elapsed_time_sec": _to_float(elapsed_time_sec),
                    }
                    if torch.cuda.is_available():
                        step_metrics["system/gpu_mem_allocated_mb"] = _to_float(
                            torch.cuda.memory_allocated(config.device) / (1024**2)
                        )
                        step_metrics["system/gpu_mem_reserved_mb"] = _to_float(
                            torch.cuda.memory_reserved(config.device) / (1024**2)
                        )
                    mlflow.log_metrics(step_metrics, step=global_step)

                if config.max_steps is not None and global_step >= config.max_steps:
                    print(f"\nReached max_steps ({config.max_steps}), stopping training.")
                    if config.mlflow_enabled and config.mlflow_log_model:
                        mlflow.pytorch.log_model(model, "model")
                        model_logged = True
                    stop_training = True
                    break

            if num_batches == 0:
                print(f"Epoch {epoch + 1} completed with 0 batches.")
                if stop_training:
                    break
                continue

            epoch_avg_loss = epoch_loss / num_batches
            epoch_duration_sec = time.perf_counter() - epoch_start_time
            print(f"Epoch {epoch + 1} completed. Average loss: {epoch_avg_loss:.4f}")
            if config.mlflow_enabled:
                mlflow.log_metrics(
                    {
                        "epoch/avg_loss": _to_float(epoch_avg_loss),
                        "epoch/num_batches": _to_float(num_batches),
                        "epoch/duration_sec": _to_float(epoch_duration_sec),
                    },
                    step=global_step,
                )

            if stop_training:
                break

        if config.mlflow_enabled and config.mlflow_log_model and not model_logged:
            mlflow.pytorch.log_model(model, "model")
        if config.mlflow_enabled:
            mlflow.set_tag("run_status", "finished")

    print("Training completed!")
