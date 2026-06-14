import argparse
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from asr_config import DATA_CONFIG, DEFAULT_TRAIN_CONFIG
from dataprocess.dataset import ASRDataset, collate_fn
from dataprocess.vocab import Vocab
from model import ASRTransformerCTC


SPLIT_FILES = {
    "train": (DATA_CONFIG["train_wav_scp"], DATA_CONFIG["train_text"]),
    "dev": (DATA_CONFIG["dev_wav_scp"], DATA_CONFIG["dev_text"]),
    "test": (DATA_CONFIG["test_wav_scp"], DATA_CONFIG["test_text"]),
}


def load_model(checkpoint_path, device="cpu"):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    vocab = Vocab(checkpoint["vocab_tokens"])
    model = ASRTransformerCTC(vocab_size=vocab.vocab_size, **checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, vocab, checkpoint


def greedy_decode(log_probs, output_lengths, vocab):
    pred_ids = torch.argmax(log_probs, dim=-1).transpose(0, 1)
    results = []
    for i, length in enumerate(output_lengths.tolist()):
        ids = pred_ids[i, :length].cpu().tolist()
        results.append(vocab.idx2text(ids, remove_blank=True))
    return results


def log_add(*values):
    values = [v for v in values if v != -float("inf")]
    if not values:
        return -float("inf")
    max_value = max(values)
    return max_value + math.log(sum(math.exp(v - max_value) for v in values))


def ctc_beam_search_single(log_probs, vocab, beam_size=10, beam_topk=25):
    """
    CTC prefix beam search。
    beam 中保存 prefix -> (p_blank, p_non_blank)，最终选择总概率最高的 prefix。
    """
    blank_id = vocab.blank_id
    beam = {(): (0.0, -float("inf"))}

    for frame in log_probs:
        topk = min(beam_topk, frame.size(0))
        values, indices = torch.topk(frame, k=topk)
        next_beam = {}

        for prefix, (p_blank, p_non_blank) in beam.items():
            prefix_total = log_add(p_blank, p_non_blank)
            for log_p, token_id in zip(values.tolist(), indices.tolist()):
                if token_id == blank_id:
                    nb_blank, nb_non_blank = next_beam.get(prefix, (-float("inf"), -float("inf")))
                    nb_blank = log_add(nb_blank, prefix_total + log_p)
                    next_beam[prefix] = (nb_blank, nb_non_blank)
                    continue

                last_token = prefix[-1] if prefix else None
                if token_id == last_token:
                    # 重复 token 不扩展 prefix，除非前一帧以 blank 结尾。
                    nb_blank, nb_non_blank = next_beam.get(prefix, (-float("inf"), -float("inf")))
                    nb_non_blank = log_add(nb_non_blank, p_non_blank + log_p)
                    next_beam[prefix] = (nb_blank, nb_non_blank)

                    new_prefix = prefix + (token_id,)
                    nb_blank, nb_non_blank = next_beam.get(new_prefix, (-float("inf"), -float("inf")))
                    nb_non_blank = log_add(nb_non_blank, p_blank + log_p)
                    next_beam[new_prefix] = (nb_blank, nb_non_blank)
                else:
                    new_prefix = prefix + (token_id,)
                    nb_blank, nb_non_blank = next_beam.get(new_prefix, (-float("inf"), -float("inf")))
                    nb_non_blank = log_add(nb_non_blank, prefix_total + log_p)
                    next_beam[new_prefix] = (nb_blank, nb_non_blank)

        beam = dict(
            sorted(
                next_beam.items(),
                key=lambda item: log_add(item[1][0], item[1][1]),
                reverse=True,
            )[:beam_size]
        )

    best_prefix = max(beam.items(), key=lambda item: log_add(item[1][0], item[1][1]))[0]
    return " ".join(vocab.itos[idx] for idx in best_prefix)


def beam_decode(log_probs, output_lengths, vocab, beam_size=10, beam_topk=25):
    batch_log_probs = log_probs.transpose(0, 1).cpu()
    results = []
    for i, length in enumerate(output_lengths.tolist()):
        results.append(
            ctc_beam_search_single(
                batch_log_probs[i, :length],
                vocab,
                beam_size=beam_size,
                beam_topk=beam_topk,
            )
        )
    return results


@torch.no_grad()
def predict_split(
    checkpoint_path,
    split="test",
    output_path=None,
    batch_size=8,
    num_workers=0,
    max_batches=None,
    decode="greedy",
    beam_size=10,
    beam_topk=25,
):
    if split not in SPLIT_FILES:
        raise ValueError(f"未知数据划分: {split}")

    device = torch.device("cpu")
    model, vocab, _ = load_model(checkpoint_path, device=device)
    wav_scp, text_path = SPLIT_FILES[split]
    dataset = ASRDataset(wav_scp, text_path, vocab, data_root=DATA_CONFIG["data_root"], return_meta=True)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )

    predictions = []
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"infer-{split}"), start=1):
        if max_batches is not None and batch_idx > max_batches:
            break

        wav_ids, features, feature_lengths, _, _, refs = batch
        features = features.to(device)
        feature_lengths = feature_lengths.to(device)

        log_probs, output_lengths = model(features, feature_lengths)
        if decode == "beam":
            hyps = beam_decode(log_probs, output_lengths, vocab, beam_size=beam_size, beam_topk=beam_topk)
        elif decode == "greedy":
            hyps = greedy_decode(log_probs, output_lengths, vocab)
        else:
            raise ValueError(f"未知解码方式: {decode}")
        predictions.extend(zip(wav_ids, refs, hyps))

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("id\tref\thyp\n")
            for wav_id, ref, hyp in predictions:
                f.write(f"{wav_id}\t{ref}\t{hyp}\n")

    return predictions


def parse_args():
    parser = argparse.ArgumentParser(description="使用已训练 ASR 模型进行拼音识别")
    parser.add_argument("--checkpoint", type=str, default="exp/basic_asr/best.pt")
    parser.add_argument("--split", type=str, choices=["train", "dev", "test"], default="test")
    parser.add_argument("--output_path", type=str, default="exp/basic_asr/test_predictions.tsv")
    parser.add_argument("--batch_size", type=int, default=DEFAULT_TRAIN_CONFIG["batch_size"])
    parser.add_argument("--num_workers", type=int, default=DEFAULT_TRAIN_CONFIG["num_workers"])
    parser.add_argument("--max_batches", type=int, default=None)
    parser.add_argument("--decode", type=str, choices=["greedy", "beam"], default="greedy")
    parser.add_argument("--beam_size", type=int, default=10)
    parser.add_argument("--beam_topk", type=int, default=25)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_split(
        checkpoint_path=args.checkpoint,
        split=args.split,
        output_path=args.output_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        max_batches=args.max_batches,
        decode=args.decode,
        beam_size=args.beam_size,
        beam_topk=args.beam_topk,
    )
