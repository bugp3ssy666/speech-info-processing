DEFAULT_MODEL_CONFIG = {
    "input_dim": 80,
    "d_model": 256,
    "nhead": 4,
    "num_encoder_layers": 4,
    "dim_feedforward": 256,
    "dropout": 0.1,
}

DEFAULT_TRAIN_CONFIG = {
    "batch_size": 8,
    "epochs": 16,
    "lr": 1e-4,
    "grad_clip": 5.0,
    "num_workers": 0,
    "num_threads": 0,
    "output_dir": "exp/basic_asr",
    "seed": 42,
    "max_train_batches": None,
    "max_dev_batches": None,
    "dev_decode": "greedy",
    "dev_beam_size": 5,
    "dev_beam_topk": 25,
}

DATA_CONFIG = {
    "data_root": "dataset",
    "train_wav_scp": "dataset/split/train/wav.scp",
    "train_text": "dataset/split/train/pinyin",
    "dev_wav_scp": "dataset/split/dev/wav.scp",
    "dev_text": "dataset/split/dev/pinyin",
    "test_wav_scp": "dataset/split/test/wav.scp",
    "test_text": "dataset/split/test/pinyin",
}
