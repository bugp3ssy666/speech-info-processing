import argparse

from asr_config import DEFAULT_MODEL_CONFIG, DEFAULT_TRAIN_CONFIG
from evaluate import evaluate_checkpoint
from train import train


def parse_args():
    parser = argparse.ArgumentParser(description="基于AI Coding的语音识别")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_TRAIN_CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN_CONFIG["epochs"])
    parser.add_argument("--lr", type=float, default=DEFAULT_TRAIN_CONFIG["lr"])
    parser.add_argument("--grad_clip", type=float, default=DEFAULT_TRAIN_CONFIG["grad_clip"])
    parser.add_argument("--num_workers", type=int, default=DEFAULT_TRAIN_CONFIG["num_workers"])
    parser.add_argument("--num_threads", type=int, default=DEFAULT_TRAIN_CONFIG["num_threads"])
    parser.add_argument("--output_dir", type=str, default=DEFAULT_TRAIN_CONFIG["output_dir"])
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_CONFIG["seed"])
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_dev_batches", type=int, default=None)
    parser.add_argument("--max_eval_batches", type=int, default=None)
    parser.add_argument("--eval_split", type=str, choices=["dev", "test"], default="test")
    parser.add_argument("--dev_decode", type=str, choices=["greedy", "beam"], default=DEFAULT_TRAIN_CONFIG["dev_decode"])
    parser.add_argument("--dev_beam_size", type=int, default=DEFAULT_TRAIN_CONFIG["dev_beam_size"])
    parser.add_argument("--dev_beam_topk", type=int, default=DEFAULT_TRAIN_CONFIG["dev_beam_topk"])
    parser.add_argument("--eval_decode", type=str, choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--eval_beam_size", type=int, default=10)
    parser.add_argument("--eval_beam_topk", type=int, default=25)

    parser.add_argument("--d_model", type=int, default=DEFAULT_MODEL_CONFIG["d_model"])
    parser.add_argument("--nhead", type=int, default=DEFAULT_MODEL_CONFIG["nhead"])
    parser.add_argument("--num_encoder_layers", type=int, default=DEFAULT_MODEL_CONFIG["num_encoder_layers"])
    parser.add_argument("--dim_feedforward", type=int, default=DEFAULT_MODEL_CONFIG["dim_feedforward"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_MODEL_CONFIG["dropout"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    config = vars(args)
    checkpoint_path = train(config)
    evaluate_checkpoint(
        checkpoint_path=checkpoint_path,
        split=args.eval_split,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_eval_batches,
        decode=args.eval_decode,
        beam_size=args.eval_beam_size,
        beam_topk=args.eval_beam_topk,
    )
