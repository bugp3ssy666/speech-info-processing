import argparse
from pathlib import Path

from asr_config import DEFAULT_TRAIN_CONFIG
from infer import predict_split


def edit_distance_stats(ref_tokens, hyp_tokens):
    """
    返回 CTC 识别常用 WER 所需的 S/D/I。
    这里的 word 是空格分隔的拼音 token。
    """
    rows = len(ref_tokens) + 1
    cols = len(hyp_tokens) + 1
    dp = [[(0, 0, 0, 0) for _ in range(cols)] for _ in range(rows)]

    for i in range(1, rows):
        cost, s, d, ins = dp[i - 1][0]
        dp[i][0] = (cost + 1, s, d + 1, ins)
    for j in range(1, cols):
        cost, s, d, ins = dp[0][j - 1]
        dp[0][j] = (cost + 1, s, d, ins + 1)

    for i in range(1, rows):
        for j in range(1, cols):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                match = dp[i - 1][j - 1]
            else:
                cost, s, d, ins = dp[i - 1][j - 1]
                match = (cost + 1, s + 1, d, ins)

            cost, s, d, ins = dp[i - 1][j]
            delete = (cost + 1, s, d + 1, ins)

            cost, s, d, ins = dp[i][j - 1]
            insert = (cost + 1, s, d, ins + 1)

            dp[i][j] = min(match, delete, insert, key=lambda x: x[0])

    _, s, d, ins = dp[-1][-1]
    return s, d, ins


def compute_wer(predictions):
    total_s = 0
    total_d = 0
    total_i = 0
    total_ref = 0

    for _, ref, hyp in predictions:
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()
        s, d, ins = edit_distance_stats(ref_tokens, hyp_tokens)
        total_s += s
        total_d += d
        total_i += ins
        total_ref += len(ref_tokens)

    wer = (total_s + total_d + total_i) / max(total_ref, 1)
    return {
        "wer": wer,
        "S": total_s,
        "D": total_d,
        "I": total_i,
        "N": total_ref,
    }


def evaluate_checkpoint(
    checkpoint_path,
    split="test",
    output_dir="exp/basic_asr",
    batch_size=8,
    num_workers=0,
    max_batches=None,
    decode="greedy",
    beam_size=10,
    beam_topk=25,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pred_path = output_dir / f"{split}_predictions.tsv"
    result_path = output_dir / f"{split}_wer.txt"

    predictions = predict_split(
        checkpoint_path=checkpoint_path,
        split=split,
        output_path=pred_path,
        batch_size=batch_size,
        num_workers=num_workers,
        max_batches=max_batches,
        decode=decode,
        beam_size=beam_size,
        beam_topk=beam_topk,
    )
    stats = compute_wer(predictions)

    with open(result_path, "w", encoding="utf-8") as f:
        f.write(f"split\t{split}\n")
        f.write(f"WER\t{stats['wer']:.6f}\n")
        f.write(f"S\t{stats['S']}\n")
        f.write(f"D\t{stats['D']}\n")
        f.write(f"I\t{stats['I']}\n")
        f.write(f"N\t{stats['N']}\n")

    print(f"{split} WER: {stats['wer'] * 100:.2f}% | decode={decode} | S={stats['S']} D={stats['D']} I={stats['I']} N={stats['N']}")
    print(f"预测结果: {pred_path}")
    print(f"评测结果: {result_path}")
    return stats


def parse_args():
    parser = argparse.ArgumentParser(description="计算 ASR 拼音识别 WER")
    parser.add_argument("--checkpoint", type=str, default="exp/basic_asr/best.pt")
    parser.add_argument("--split", type=str, choices=["train", "dev", "test"], default="test")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_TRAIN_CONFIG["output_dir"])
    parser.add_argument("--batch_size", type=int, default=DEFAULT_TRAIN_CONFIG["batch_size"])
    parser.add_argument("--num_workers", type=int, default=DEFAULT_TRAIN_CONFIG["num_workers"])
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--decode", type=str, choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam_size", type=int, default=10)
    parser.add_argument("--beam_topk", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        split=args.split,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_batches,
        decode=args.decode,
        beam_size=args.beam_size,
        beam_topk=args.beam_topk,
    )
