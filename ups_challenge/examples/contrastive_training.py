import os
import ast
import torch
import yaml
from dotenv import load_dotenv
from transformers import (
    AutoFeatureExtractor,
    Wav2Vec2Config,
    Wav2Vec2ForPreTraining,
    get_polynomial_decay_schedule_with_warmup,
)
from transformers.models.wav2vec2.modeling_wav2vec2 import (
    _compute_mask_indices,
    _sample_negative_indices,
)
from tqdm import tqdm

from ups_challenge.dataloaders.base import build_wds_dataset, collate_fn

load_dotenv()


def load_wac2vec_hparams(config_path="./wac2vec.yml"):
    """Load optimizer and scheduler defaults from wac2vec YAML config."""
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


def build_pretraining_labels(
    model,
    input_values,
    attention_mask,
    mask_time_prob,
    mask_time_length,
    num_negatives,
    device,
):
    """Build mask and negative indices expected by Wav2Vec2ForPreTraining."""
    batch_size, raw_sequence_length = input_values.shape

    feature_sequence_length = model._get_feat_extract_output_lengths(raw_sequence_length)
    feature_sequence_length = int(feature_sequence_length)

    if attention_mask is None:
        attention_mask = torch.ones_like(input_values, dtype=torch.long, device=device)

    feature_attention_mask = model._get_feature_vector_attention_mask(
        feature_sequence_length, attention_mask
    )

    mask_time_indices = _compute_mask_indices(
        shape=(batch_size, feature_sequence_length),
        mask_prob=mask_time_prob,
        mask_length=mask_time_length,
        attention_mask=feature_attention_mask.cpu().numpy(),
        min_masks=1,
    )
    sampled_negative_indices = _sample_negative_indices(
        features_shape=(batch_size, feature_sequence_length),
        num_negatives=num_negatives,
        mask_time_indices=mask_time_indices,
    )

    return (
        torch.tensor(mask_time_indices, dtype=torch.bool, device=device),
        torch.tensor(sampled_negative_indices, dtype=torch.long, device=device),
    )


def train_pretraining(
    model_name="facebook/wav2vec2-base",
    batch_size=4,
    num_workers=1,
    num_epochs=1,
    learning_rate=None,
    device=None,
    langs=None,
    index_path="./data/lid_index_train.pkl",
    hf_token=None,
    max_steps=None,
    max_samples=None,
    mask_time_prob=0.065,
    mask_time_length=10,
    num_negatives=100,
    config_path="./wac2vec.yml",
    adam_betas=None,
    adam_eps=None,
    weight_decay=None,
    warmup_updates=None,
):
    """
    Train Wav2Vec2ForPreTraining with wav2vec2 pretraining loss.
    
    Args:
        model_name: HuggingFace model name
        batch_size: Batch size for training
        num_workers: Number of dataloader workers
        num_epochs: Number of training epochs
        learning_rate: Learning rate for optimizer (defaults to YAML)
        device: torch device (auto-detected if None)
        langs: List of language codes to use (None for all)
        index_path: Path to language ID index
        hf_token: HuggingFace token
        max_steps: Maximum number of training steps (defaults to YAML max_update)
        max_samples: Maximum number of samples per epoch (None for unlimited)
        mask_time_prob: Probability of masking feature timesteps
        mask_time_length: Mask span length over feature timesteps
        num_negatives: Number of negatives per masked timestep
        config_path: Path to wac2vec YAML config
        adam_betas: Adam beta coefficients (defaults to YAML)
        adam_eps: Adam epsilon (defaults to YAML)
        weight_decay: Adam weight decay (defaults to YAML)
        warmup_updates: Warmup steps for polynomial scheduler (defaults to YAML)
    """
    hparams = load_wac2vec_hparams(config_path=config_path)
    if learning_rate is None:
        learning_rate = hparams["learning_rate"]
    if adam_betas is None:
        adam_betas = hparams["adam_betas"]
    if adam_eps is None:
        adam_eps = hparams["adam_eps"]
    if weight_decay is None:
        weight_decay = hparams["weight_decay"]
    if warmup_updates is None:
        warmup_updates = hparams["warmup_updates"]
    if max_steps is None:
        max_steps = hparams["max_update"]

    # Setup device
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
    
    # Load model and feature extractor
    print(f"Loading model: {model_name}")
    config = Wav2Vec2Config.from_pretrained(model_name)
    config.apply_spec_augment = False
    config.mask_time_prob = mask_time_prob
    config.mask_time_length = mask_time_length
    config.num_negatives = num_negatives

    model = Wav2Vec2ForPreTraining.from_pretrained(model_name, config=config)
    feature_extractor = AutoFeatureExtractor.from_pretrained(model_name)
    model.to(device)
    model.train()

    # Setup optimizer and scheduler (wac2vec.yml defaults)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        betas=adam_betas,
        eps=adam_eps,
        weight_decay=weight_decay,
    )
    scheduler = get_polynomial_decay_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(warmup_updates, max_steps),
        num_training_steps=max_steps,
        lr_end=0.0,
        power=1.0,
    )

    print(
        "Optimizer: Adam "
        f"(lr={learning_rate}, betas={adam_betas}, eps={adam_eps}, weight_decay={weight_decay})"
    )
    print(
        "Scheduler: polynomial_decay "
        f"(warmup_updates={warmup_updates}, max_updates={max_steps})"
    )

    # Build dataset and dataloader
    print("Building pretraining dataset...")
    if max_samples is not None:
        print(f"Limiting to {max_samples} samples per epoch")
    dataset = build_wds_dataset(
        langs=langs,
        index_path=index_path,
        hf_token=hf_token,
        max_samples=max_samples,
    )

    data_loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    # Training loop
    print("Starting training...")
    global_step = 0
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_batches = 0
        
        progress_bar = tqdm(data_loader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch in progress_bar:
            if batch is None:
                continue

            waveforms = [x.cpu().numpy() for x in batch["input_values"]]
            inputs = feature_extractor(
                waveforms,
                sampling_rate=feature_extractor.sampling_rate,
                padding=True,
                return_tensors="pt",
            ).to(device)

            mask_time_indices, sampled_negative_indices = build_pretraining_labels(
                model=model,
                input_values=inputs.input_values,
                attention_mask=getattr(inputs, "attention_mask", None),
                mask_time_prob=mask_time_prob,
                mask_time_length=mask_time_length,
                num_negatives=num_negatives,
                device=device,
            )

            outputs = model(
                input_values=inputs.input_values,
                attention_mask=getattr(inputs, "attention_mask", None),
                mask_time_indices=mask_time_indices,
                sampled_negative_indices=sampled_negative_indices,
            )
            loss = outputs.loss

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            scheduler.step()

            # Update metrics
            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

            # Update progress bar
            progress_bar.set_postfix(
                {
                    "loss": loss.item(),
                    "avg_loss": epoch_loss / num_batches,
                    "contrastive": outputs.contrastive_loss.item(),
                    "diversity": outputs.diversity_loss.item(),
                    "lr": optimizer.param_groups[0]["lr"],
                }
            )

            # Check max_steps
            if max_steps is not None and global_step >= max_steps:
                print(f"\nReached max_steps ({max_steps}), stopping training.")
                return

        print(f"Epoch {epoch+1} completed. Average loss: {epoch_loss / num_batches:.4f}")

    print("Training completed!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train Wav2Vec2 with pretraining loss")
    parser.add_argument("--model_name", type=str, default="facebook/wav2vec2-base",
                        help="HuggingFace model name")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--num_workers", type=int, default=1, help="Number of dataloader workers")
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--langs", type=str, nargs="*", default=None,
                        help="Language codes to use (empty for all)")
    parser.add_argument("--index_path", type=str, default="./data/lid_index_train.pkl",
                        help="Path to language ID index")
    parser.add_argument("--hf_token", type=str, default=None,
                        help="HuggingFace token (or set HF_TOKEN env var)")
    parser.add_argument("--max_steps", type=int, default=None,
                        help="Maximum number of training steps")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples per epoch")
    parser.add_argument("--mask_time_prob", type=float, default=0.065,
                        help="Probability of masking feature timesteps")
    parser.add_argument("--mask_time_length", type=int, default=10,
                        help="Mask span length over feature timesteps")
    parser.add_argument("--num_negatives", type=int, default=100,
                        help="Number of negatives per masked timestep")
    parser.add_argument("--config_path", type=str, default="./wac2vec.yml",
                        help="Path to wav2vec YAML config")
    parser.add_argument("--adam_betas", type=float, nargs=2, default=None,
                        help="Adam betas override, e.g. --adam_betas 0.9 0.98")
    parser.add_argument("--adam_eps", type=float, default=None,
                        help="Adam epsilon override")
    parser.add_argument("--weight_decay", type=float, default=None,
                        help="Weight decay override")
    parser.add_argument("--warmup_updates", type=int, default=None,
                        help="Warmup updates override")
    
    args = parser.parse_args()
    
    # Get HF token from env if not provided
    hf_token = args.hf_token or os.getenv("HF_TOKEN")
    
    train_pretraining(
        model_name=args.model_name,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_epochs=args.num_epochs,
        learning_rate=args.learning_rate,
        langs=args.langs,
        index_path=args.index_path,
        hf_token=hf_token,
        max_steps=args.max_steps,
        max_samples=args.max_samples,
        mask_time_prob=args.mask_time_prob,
        mask_time_length=args.mask_time_length,
        num_negatives=args.num_negatives,
        config_path=args.config_path,
        adam_betas=tuple(args.adam_betas) if args.adam_betas is not None else None,
        adam_eps=args.adam_eps,
        weight_decay=args.weight_decay,
        warmup_updates=args.warmup_updates,
    )
