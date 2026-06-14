import wave

import torch
import torchaudio


def load_wav(audio_path):
    """
    使用标准库读取 PCM wav，避免新版 torchaudio.load 对 torchcodec 的额外依赖。
    :return: waveform [channels, samples], sample_rate
    """
    with wave.open(audio_path, "rb") as wav_file:
        num_channels = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = wav_file.getframerate()
        num_frames = wav_file.getnframes()
        raw_audio = wav_file.readframes(num_frames)

    raw_audio = bytearray(raw_audio)
    if sample_width == 2:
        waveform = torch.frombuffer(raw_audio, dtype=torch.int16).clone().float() / 32768.0
    elif sample_width == 1:
        waveform = torch.frombuffer(raw_audio, dtype=torch.uint8).clone().float()
        waveform = (waveform - 128.0) / 128.0
    elif sample_width == 4:
        waveform = torch.frombuffer(raw_audio, dtype=torch.int32).clone().float() / 2147483648.0
    else:
        raise ValueError(f"暂不支持 {sample_width * 8} bit wav: {audio_path}")

    waveform = waveform.view(-1, num_channels).t().contiguous()
    return waveform, sample_rate

def extract_fbank(audio_path, target_sample_rate=16000, num_mel_bins=80):
    """
    提取80维Fbank特征（标准语音识别流程）
    :param audio_path: str, 音频文件路径（.wav格式）
    :param target_sample_rate: int, 目标采样率，默认16000Hz（语音识别标准）
    :param num_mel_bins: int, Fbank特征维度，默认80
    :return: torch.Tensor, Fbank特征，形状为 [num_frames, 80]
    """
    # --------------------------
    # 1. 加载音频文件
    # --------------------------
    # waveform: [num_channels, num_samples], sample_rate: 原始采样率
    waveform, sample_rate = load_wav(audio_path)
    
    # --------------------------
    # 2. 预处理：统一采样率 & 单声道
    # --------------------------
    # 重采样到目标采样率（16000Hz）
    if sample_rate != target_sample_rate:
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=target_sample_rate)
        waveform = resampler(waveform)
    
    # 转为单声道（如果是多声道，取平均）
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
    
    # --------------------------
    # 3. 提取Fbank特征（Kaldi标准参数）
    # --------------------------
    # 使用torchaudio的Kaldi兼容接口，参数完全对齐Kaldi
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform,
        sample_frequency=target_sample_rate,
        frame_length=25.0,       # 帧长25ms（标准）
        frame_shift=10.0,         # 帧移10ms（标准）
        num_mel_bins=num_mel_bins, # 80维
        window_type="hamming",    # 汉明窗
        preemphasis_coefficient=0.97, # 预加重系数
        use_energy=False          # 不单独输出能量（将能量替换为第0维Fbank）
    )
    
    # --------------------------
    # 4. 特征归一化（CMN：倒谱均值归一化，简单有效）
    # --------------------------
    # 对每个特征维度减去均值（消除通道/环境偏移）
    mean = torch.mean(fbank, dim=0, keepdim=True)
    fbank_normalized = fbank - mean
    
    return fbank_normalized


if __name__ == "__main__":
    # 替换为你的一个真实wav文件路径测试
    test_audio_path = "dataset/Wave/008001.wav"
    
    try:
        fbank_feat = extract_fbank(test_audio_path)
        print(f"Fbank提取成功！")
        print(f"特征形状: {fbank_feat.shape}  -> [帧数, 80维]")
        print(f"特征数据类型: {fbank_feat.dtype}")
        print(f"特征均值（归一化后接近0）: {torch.mean(fbank_feat):.4f}")
    except Exception as e:
        print(f"提取失败，请检查音频路径: {e}")
