import numpy as np
import soundfile as sf
from scipy import signal


def load_mono_wav(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, always_2d=True)
    # 複数チャンネルの場合は平均（必要に応じてRMSが大きいchを選択する運用も可能）
    mono = np.mean(data, axis=1).astype(np.float64)
    return mono, sr


def extract_inverter_curve(
    audio: np.ndarray,
    sr: int,
    f_min: float = 80.0,
    f_max: float = 4000.0,
    n_fft: int = 8192,
    hop_length: int = 512,
    max_df_per_frame: float = 35.0,
    smooth_penalty: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    走行音からインバータ周波数カーブの候補軌跡を抽出する。
    戻り値: (times_sec, tracked_freqs_hz, snr_db_spec)
    """
    freqs, times, Zxx = signal.stft(
        audio,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
        boundary=None,
        padded=False,
    )
    mag = np.abs(Zxx)
    power = mag**2 + 1e-20
    power_db = 10.0 * np.log10(power)

    # 1. 各周波数ビンの背景雑音フロア推定（時間方向の低パーセンタイル）
    noise_floor_db = np.percentile(power_db, 25, axis=1, keepdims=True)
    snr_db = power_db - noise_floor_db

    # 2. ジョイント音など広帯域突発ノイズの抑制
    # 全帯域の平均SNRが急上昇するフレームを検出し、ペナルティを与える
    frame_mean_snr = np.mean(np.maximum(snr_db, 0.0), axis=0)
    frame_median_snr = np.median(frame_mean_snr)
    impulse_mask = frame_mean_snr > (frame_median_snr * 2.2 + 3.0)

    # 対象周波数帯域に制限
    band_mask = (freqs >= f_min) & (freqs <= f_max)
    sub_freqs = freqs[band_mask]
    sub_snr = np.maximum(snr_db[band_mask, :], 0.0).copy()
    sub_snr[:, impulse_mask] *= 0.25

    n_bins, n_frames = sub_snr.shape
    df = sub_freqs[1] - sub_freqs[0] if n_bins > 1 else 1.0
    max_step_bins = max(1, int(np.round(max_df_per_frame / df)))

    # 3. 動的計画法（DP）による連続性のある周波数カーブ抽出
    # スコアが高いほど「強い調波成分かつ滑らかな周波数変化」
    dp_score = np.zeros((n_bins, n_frames), dtype=np.float64)
    backptr = np.full((n_bins, n_frames), -1, dtype=np.int32)

    dp_score[:, 0] = sub_snr[:, 0]

    for t in range(1, n_frames):
        prev_scores = dp_score[:, t - 1]
        for i in range(n_bins):
            j_start = max(0, i - max_step_bins)
            j_end = min(n_bins, i + max_step_bins + 1)

            candidates = prev_scores[j_start:j_end]
            if candidates.size == 0:
                continue

            j_indices = np.arange(j_start, j_end)
            freq_diff = np.abs(sub_freqs[i] - sub_freqs[j_indices])
            transition_cost = smooth_penalty * freq_diff

            total_prev = candidates - transition_cost
            best_local = int(np.argmax(total_prev))
            best_j = int(j_indices[best_local])

            # 現在のSNRを加算（SNRが極端に低い場所は弱い寄与）
            dp_score[i, t] = total_prev[best_local] + sub_snr[i, t]
            backptr[i, t] = best_j

    # 終端フレームから逆辿りして1本のカーブを復元
    tracked_idx = np.zeros(n_frames, dtype=np.int32)
    tracked_idx[-1] = int(np.argmax(dp_score[:, -1]))
    for t in range(n_frames - 1, 0, -1):
        tracked_idx[t - 1] = backptr[tracked_idx[t], t]

    tracked_freqs = sub_freqs[tracked_idx]
    return times, tracked_freqs, snr_db


if __name__ == "__main__":
    wav_path = "20261009_2031R_3160F-95xxF_NarumiHorita_mod-1.wav"
    audio, sr = load_mono_wav(wav_path)
    t, f_curve, _ = extract_inverter_curve(audio, sr, f_min=80.0, f_max=3500.0)

    out = np.column_stack([t, f_curve])
    np.savetxt("inverter_freq_curve.csv", out, delimiter=",", header="time_sec,freq_hz", comments="")
    print(f"完了: {len(t)} フレーム出力 (sr={sr} Hz)")
