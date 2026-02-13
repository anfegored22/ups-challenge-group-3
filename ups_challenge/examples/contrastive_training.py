import argparse
import os

from dotenv import load_dotenv

from ups_challenge.training.wav2vec import TrainingConfig, train_pretraining as run_pretraining

load_dotenv()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train Wav2Vec2 with modular pretraining objectives"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="facebook/wav2vec2-base",
        help="HuggingFace model name",
    )
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument(
        "--num_workers", type=int, default=1, help="Number of dataloader workers"
    )
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of epochs")
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=None,
        help="Learning rate override (uses wac2vec.yml when omitted)",
    )
    parser.add_argument(
        "--langs",
        type=str,
        nargs="*",
        default=None,
        help="Language codes to use (empty for all)",
    )
    parser.add_argument(
        "--index_path",
        type=str,
        default="./data/lid_index_train.pkl",
        help="Path to language ID index",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="HuggingFace token (or set HF_TOKEN env var)",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Maximum number of training steps (defaults to YAML)",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Maximum number of samples per epoch",
    )
    parser.add_argument(
        "--mask_time_prob",
        type=float,
        default=0.065,
        help="Probability of masking feature timesteps",
    )
    parser.add_argument(
        "--mask_time_length",
        type=int,
        default=10,
        help="Mask span length over feature timesteps",
    )
    parser.add_argument(
        "--num_negatives",
        type=int,
        default=100,
        help="Number of negatives per masked timestep",
    )
    parser.add_argument(
        "--config_path",
        type=str,
        default="./wac2vec.yml",
        help="Path to wav2vec YAML config",
    )
    parser.add_argument(
        "--adam_betas",
        type=float,
        nargs=2,
        default=None,
        help="Adam betas override, e.g. --adam_betas 0.9 0.98",
    )
    parser.add_argument(
        "--adam_eps",
        type=float,
        default=None,
        help="Adam epsilon override",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=None,
        help="Weight decay override",
    )
    parser.add_argument(
        "--warmup_updates",
        type=int,
        default=None,
        help="Warmup updates override",
    )
    parser.add_argument(
        "--objective",
        type=str,
        choices=["contrastive", "masked_pred", "hybrid"],
        default="contrastive",
        help="Training objective to optimize",
    )
    parser.add_argument(
        "--contrastive_weight",
        type=float,
        default=1.0,
        help="Weight for contrastive loss",
    )
    parser.add_argument(
        "--diversity_weight",
        type=float,
        default=1.0,
        help="Weight for diversity loss",
    )
    parser.add_argument(
        "--masked_weight",
        type=float,
        default=1.0,
        help="Weight for masked prediction loss",
    )
    return parser.parse_args()


def train_pretraining(**kwargs):
    """Backward-compatible wrapper around modular wav2vec trainer."""
    config = TrainingConfig(**kwargs)
    return run_pretraining(config)


def main():
    args = parse_args()
    hf_token = args.hf_token or os.getenv("HF_TOKEN")

    config = TrainingConfig(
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
        objective=args.objective,
        contrastive_weight=args.contrastive_weight,
        diversity_weight=args.diversity_weight,
        masked_weight=args.masked_weight,
    )
    run_pretraining(config)


if __name__ == "__main__":
    main()
