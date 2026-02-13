import argparse
import os

from ups_challenge.training.wav2vec.trainer import TrainingConfig, train_pretraining


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run wav2vec pretraining on a streamed UPS subset"
    )
    parser.add_argument(
        "--langs",
        type=str,
        nargs="*",
        default=["en"],
        help="Language codes to include (empty to include all)",
    )
    parser.add_argument(
        "--index_path",
        type=str,
        default="./data/lid_index_train.pkl",
        help="Path to train index pickle",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=2000,
        help="Max samples per epoch",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=500,
        help="Max total optimization steps",
    )
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument(
        "--model_name",
        type=str,
        default="facebook/wav2vec2-base",
    )
    parser.add_argument(
        "--hf_token",
        type=str,
        default=None,
        help="Hugging Face token (or use HF_TOKEN env var)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hf_token = args.hf_token or os.getenv("HF_TOKEN")

    config = TrainingConfig(
        model_name=args.model_name,
        langs=args.langs,
        index_path=args.index_path,
        hf_token=hf_token,
        max_samples=args.max_samples,
        max_steps=args.max_steps,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    train_pretraining(config)


if __name__ == "__main__":
    main()
