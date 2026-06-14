import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def align_tokens(ref_tokens, hyp_tokens):
    """
    对 ref/hyp 做编辑距离回溯，返回操作序列。
    操作格式: (op, ref_token, hyp_token)，op 为 eq/sub/del/ins。
    """
    rows = len(ref_tokens) + 1
    cols = len(hyp_tokens) + 1
    dp = [[0] * cols for _ in range(rows)]
    back = [[None] * cols for _ in range(rows)]

    for i in range(1, rows):
        dp[i][0] = i
        back[i][0] = "del"
    for j in range(1, cols):
        dp[0][j] = j
        back[0][j] = "ins"

    for i in range(1, rows):
        for j in range(1, cols):
            if ref_tokens[i - 1] == hyp_tokens[j - 1]:
                choices = [(dp[i - 1][j - 1], "eq")]
            else:
                choices = [(dp[i - 1][j - 1] + 1, "sub")]
            choices.append((dp[i - 1][j] + 1, "del"))
            choices.append((dp[i][j - 1] + 1, "ins"))
            dp[i][j], back[i][j] = min(choices, key=lambda x: x[0])

    ops = []
    i = len(ref_tokens)
    j = len(hyp_tokens)
    while i > 0 or j > 0:
        op = back[i][j]
        if op == "eq":
            ops.append(("eq", ref_tokens[i - 1], hyp_tokens[j - 1]))
            i -= 1
            j -= 1
        elif op == "sub":
            ops.append(("sub", ref_tokens[i - 1], hyp_tokens[j - 1]))
            i -= 1
            j -= 1
        elif op == "del":
            ops.append(("del", ref_tokens[i - 1], ""))
            i -= 1
        elif op == "ins":
            ops.append(("ins", "", hyp_tokens[j - 1]))
            j -= 1
        else:
            break

    ops.reverse()
    return ops


def read_predictions(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            yield row["id"], row["ref"], row["hyp"]


def analyze(path):
    pair_counter = Counter()
    ref_counter = Counter()
    hyp_counter = Counter()
    del_counter = Counter()
    ins_counter = Counter()
    confusions_by_ref = defaultdict(Counter)

    total_ref = 0
    total_sub = 0
    total_del = 0
    total_ins = 0
    total_samples = 0

    for _, ref, hyp in read_predictions(path):
        total_samples += 1
        ref_tokens = ref.split()
        hyp_tokens = hyp.split()
        total_ref += len(ref_tokens)

        for op, ref_token, hyp_token in align_tokens(ref_tokens, hyp_tokens):
            if op == "sub":
                pair_counter[(ref_token, hyp_token)] += 1
                ref_counter[ref_token] += 1
                hyp_counter[hyp_token] += 1
                confusions_by_ref[ref_token][hyp_token] += 1
                total_sub += 1
            elif op == "del":
                del_counter[ref_token] += 1
                total_del += 1
            elif op == "ins":
                ins_counter[hyp_token] += 1
                total_ins += 1

    return {
        "samples": total_samples,
        "N": total_ref,
        "S": total_sub,
        "D": total_del,
        "I": total_ins,
        "pairs": pair_counter,
        "refs": ref_counter,
        "hyps": hyp_counter,
        "deletions": del_counter,
        "insertions": ins_counter,
        "confusions_by_ref": confusions_by_ref,
    }


def write_report(stats, output_path, top_k):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wer = (stats["S"] + stats["D"] + stats["I"]) / max(stats["N"], 1)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("ASR substitution analysis\n")
        f.write(f"samples: {stats['samples']}\n")
        f.write(f"N: {stats['N']}\n")
        f.write(f"S: {stats['S']}\n")
        f.write(f"D: {stats['D']}\n")
        f.write(f"I: {stats['I']}\n")
        f.write(f"WER: {wer:.6f}\n")
        f.write(f"sub_rate: {stats['S'] / max(stats['N'], 1):.6f}\n")
        f.write(f"del_rate: {stats['D'] / max(stats['N'], 1):.6f}\n")
        f.write(f"ins_rate: {stats['I'] / max(stats['N'], 1):.6f}\n\n")

        f.write(f"Top {top_k} substitution pairs (ref -> hyp):\n")
        for (ref_token, hyp_token), count in stats["pairs"].most_common(top_k):
            f.write(f"{ref_token}\t{hyp_token}\t{count}\n")

        f.write(f"\nTop {top_k} substituted reference tokens:\n")
        for token, count in stats["refs"].most_common(top_k):
            confusions = ", ".join(
                f"{hyp}:{c}" for hyp, c in stats["confusions_by_ref"][token].most_common(5)
            )
            f.write(f"{token}\t{count}\t{confusions}\n")

        f.write(f"\nTop {top_k} predicted tokens in substitutions:\n")
        for token, count in stats["hyps"].most_common(top_k):
            f.write(f"{token}\t{count}\n")

        f.write(f"\nTop {top_k} deletions:\n")
        for token, count in stats["deletions"].most_common(top_k):
            f.write(f"{token}\t{count}\n")

        f.write(f"\nTop {top_k} insertions:\n")
        for token, count in stats["insertions"].most_common(top_k):
            f.write(f"{token}\t{count}\n")


def parse_args():
    parser = argparse.ArgumentParser(description="统计 ASR 预测结果中的高频替换错误")
    parser.add_argument("--predictions", default="exp/basic_asr/test_predictions.tsv")
    parser.add_argument("--output", default="exp/basic_asr/substitution_analysis.txt")
    parser.add_argument("--top_k", type=int, default=30)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    stats = analyze(args.predictions)
    write_report(stats, args.output, args.top_k)
    print(f"分析完成: {args.output}")
    print(f"Top substitutions:")
    for (ref_token, hyp_token), count in stats["pairs"].most_common(10):
        print(f"{ref_token} -> {hyp_token}: {count}")
