import argparse
import os
import random
from pathlib import Path

import torch
import torch.nn as nn
from tqdm import tqdm

from asr_config import DATA_CONFIG, DEFAULT_MODEL_CONFIG, DEFAULT_TRAIN_CONFIG
from dataprocess import build_asr_dataloaders
from evaluate import compute_wer
from infer import beam_decode, greedy_decode
from model import ASRTransformerCTC


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def build_model(vocab_size, model_config):
    return ASRTransformerCTC(vocab_size=vocab_size, **model_config)


def run_one_epoch(model, dataloader, criterion, optimizer, device, grad_clip, max_batches=None):
    model.train()
    total_loss = 0.0
    total_batches = 0

    for batch_idx, batch in enumerate(tqdm(dataloader, desc="train", leave=False), start=1):
        if max_batches is not None and batch_idx > max_batches:
            break

        features, feature_lengths, labels, label_lengths = batch
        features = features.to(device)
        labels = labels.to(device)
        feature_lengths = feature_lengths.to(device)
        label_lengths = label_lengths.to(device)

        optimizer.zero_grad()
        log_probs, output_lengths = model(features, feature_lengths)
        loss = criterion(log_probs, labels, output_lengths, label_lengths)
        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()
        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def validate_loss(model, dataloader, criterion, device, max_batches=None):
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for batch_idx, batch in enumerate(tqdm(dataloader, desc="dev", leave=False), start=1):
        if max_batches is not None and batch_idx > max_batches:
            break

        features, feature_lengths, labels, label_lengths = batch
        features = features.to(device)
        labels = labels.to(device)
        feature_lengths = feature_lengths.to(device)
        label_lengths = label_lengths.to(device)

        log_probs, output_lengths = model(features, feature_lengths)
        loss = criterion(log_probs, labels, output_lengths, label_lengths)
        total_loss += loss.item()
        total_batches += 1

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def validate_wer(model, dataloader, vocab, device, max_batches=None, decode="greedy", beam_size=5, beam_topk=25):
    model.eval()
    predictions = []

    for batch_idx, batch in enumerate(tqdm(dataloader, desc="dev-wer", leave=False), start=1):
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

    return compute_wer(predictions)


def save_checkpoint(path, model, optimizer, epoch, best_dev_loss, best_dev_wer, vocab, model_config, train_config):
    checkpoint = {
        "epoch": epoch,
        "best_dev_loss": best_dev_loss,
        "best_dev_wer": best_dev_wer,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "vocab_tokens": vocab.itos[1:],
        "model_config": model_config,
        "train_config": train_config,
    }
    torch.save(checkpoint, path)


def train(config=None):
    train_config = dict(DEFAULT_TRAIN_CONFIG)
    if config:
        train_config.update({k: v for k, v in config.items() if v is not None})

    model_config = dict(DEFAULT_MODEL_CONFIG)
    for key in list(model_config.keys()):
        if key in train_config:
            model_config[key] = train_config.pop(key)

    if train_config["num_threads"] and train_config["num_threads"] > 0:
        torch.set_num_threads(train_config["num_threads"])

    set_seed(train_config["seed"])
    device = torch.device("cpu")
    output_dir = Path(train_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets, dataloaders, vocab = build_asr_dataloaders(
        train_wav_scp=DATA_CONFIG["train_wav_scp"],
        train_text=DATA_CONFIG["train_text"],
        dev_wav_scp=DATA_CONFIG["dev_wav_scp"],
        dev_text=DATA_CONFIG["dev_text"],
        test_wav_scp=None,
        test_text=None,
        batch_size=train_config["batch_size"],
        num_workers=train_config["num_workers"],
        data_root=DATA_CONFIG["data_root"],
    )

    _, dev_wer_dataloaders, _ = build_asr_dataloaders(
        train_wav_scp=DATA_CONFIG["train_wav_scp"],
        train_text=DATA_CONFIG["train_text"],
        dev_wav_scp=DATA_CONFIG["dev_wav_scp"],
        dev_text=DATA_CONFIG["dev_text"],
        test_wav_scp=None,
        test_text=None,
        vocab=vocab,
        batch_size=train_config["batch_size"],
        num_workers=train_config["num_workers"],
        shuffle_train=False,
        data_root=DATA_CONFIG["data_root"],
        return_meta=True,
    )

    model = build_model(vocab.vocab_size, model_config).to(device)
    criterion = nn.CTCLoss(blank=vocab.blank_id, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=train_config["lr"])

    best_dev_loss = float("inf")
    best_dev_wer = float("inf")
    best_path = output_dir / "best.pt"
    best_loss_path = output_dir / "best_loss.pt"
    best_wer_path = output_dir / "best_wer.pt"
    last_path = output_dir / "last.pt"

    print(f"训练样本: {len(datasets['train'])}, 验证样本: {len(datasets['dev'])}")
    print(f"词表大小: {vocab.vocab_size}, blank_id: {vocab.blank_id}")
    print(f"设备: {device}, 输出目录: {output_dir}")

    for epoch in range(1, train_config["epochs"] + 1):
        train_loss = run_one_epoch(
            model,
            dataloaders["train"],
            criterion,
            optimizer,
            device,
            train_config["grad_clip"],
            train_config["max_train_batches"],
        )
        dev_loss = validate_loss(
            model,
            dataloaders["dev"],
            criterion,
            device,
            train_config["max_dev_batches"],
        )
        dev_wer_stats = validate_wer(
            model,
            dev_wer_dataloaders["dev"],
            vocab,
            device,
            train_config["max_dev_batches"],
            decode=train_config["dev_decode"],
            beam_size=train_config["dev_beam_size"],
            beam_topk=train_config["dev_beam_topk"],
        )
        dev_wer = dev_wer_stats["wer"]

        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            save_checkpoint(best_loss_path, model, optimizer, epoch, best_dev_loss, best_dev_wer, vocab, model_config, train_config)
        if dev_wer < best_dev_wer:
            best_dev_wer = dev_wer
            save_checkpoint(best_wer_path, model, optimizer, epoch, best_dev_loss, best_dev_wer, vocab, model_config, train_config)
            save_checkpoint(best_path, model, optimizer, epoch, best_dev_loss, best_dev_wer, vocab, model_config, train_config)
        save_checkpoint(last_path, model, optimizer, epoch, best_dev_loss, best_dev_wer, vocab, model_config, train_config)

        print(
            f"Epoch {epoch:02d}/{train_config['epochs']} | "
            f"train_loss={train_loss:.4f} | dev_loss={dev_loss:.4f} | "
            f"dev_wer={dev_wer * 100:.2f}% | "
            f"best_dev_loss={best_dev_loss:.4f} | best_dev_wer={best_dev_wer * 100:.2f}%"
        )

    return str(best_path)


def parse_args():
    parser = argparse.ArgumentParser(description="训练 Transformer Encoder + CTC ASR 模型")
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
    parser.add_argument("--dev_decode", type=str, choices=["greedy", "beam"], default=DEFAULT_TRAIN_CONFIG["dev_decode"])
    parser.add_argument("--dev_beam_size", type=int, default=DEFAULT_TRAIN_CONFIG["dev_beam_size"])
    parser.add_argument("--dev_beam_topk", type=int, default=DEFAULT_TRAIN_CONFIG["dev_beam_topk"])

    parser.add_argument("--d_model", type=int, default=DEFAULT_MODEL_CONFIG["d_model"])
    parser.add_argument("--nhead", type=int, default=DEFAULT_MODEL_CONFIG["nhead"])
    parser.add_argument("--num_encoder_layers", type=int, default=DEFAULT_MODEL_CONFIG["num_encoder_layers"])
    parser.add_argument("--dim_feedforward", type=int, default=DEFAULT_MODEL_CONFIG["dim_feedforward"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_MODEL_CONFIG["dropout"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(vars(args))
