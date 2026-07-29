import os
import numpy as np
from .logger import setup_logger

logger = setup_logger("AudioProcessor")

class AudioProcessor:
    """
    Handles audio demuxing from video containers using MoviePy
    and acoustic feature extraction (MFCCs & Mel Spectrograms) via Librosa.
    """

    def __init__(self, sample_rate=16000, n_mfcc=20, n_fft=2048, hop_length=512):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        self.n_fft = n_fft
        self.hop_length = hop_length

    def extract_audio_from_video(self, video_path, output_wav_path):
        """Demuxes audio track from video file and saves as 16kHz WAV."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        os.makedirs(os.path.dirname(output_wav_path), exist_ok=True)

        try:
            from moviepy.editor import VideoFileClip
            video = VideoFileClip(video_path)
            
            if video.audio is None:
                logger.warning(f"No audio track present in video: {video_path}")
                video.close()
                return {'has_audio': False, 'wav_path': None}

            # Export audio stream as 16kHz mono WAV
            video.audio.write_audiofile(
                output_wav_path,
                fps=self.sample_rate,
                nbytes=2,
                buffersize=2000,
                codec='pcm_s16le',
                ffmpeg_params=["-ac", "1"],  # Force single-channel Mono
                logger=None
            )
            video.close()
            logger.info(f"Extracted audio track saved to: {output_wav_path}")
            return {'has_audio': True, 'wav_path': output_wav_path}

        except Exception as e:
            logger.error(f"Error during audio extraction with MoviePy: {e}")
            # Attempt subprocess ffmpeg fallback if moviepy encounters codec issue
            return self._fallback_ffmpeg_extract(video_path, output_wav_path)

    def _fallback_ffmpeg_extract(self, video_path, output_wav_path):
        """Subprocess fallback for audio demuxing."""
        import subprocess
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-vn", "-acodec", "pcm_s16le",
            "-ar", str(self.sample_rate), "-ac", "1",
            output_wav_path
        ]
        try:
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            logger.info(f"FFmpeg fallback audio extraction succeeded: {output_wav_path}")
            return {'has_audio': True, 'wav_path': output_wav_path}
        except Exception as err:
            logger.warning(f"Audio demuxing fallback failed or FFmpeg not found: {err}")
            return {'has_audio': False, 'wav_path': None}

    def compute_acoustic_features(self, wav_path, output_dir):
        """
        Computes 20-dimensional MFCCs and STFT Log-Mel Spectrogram arrays from WAV signal.
        Saves resulting matrices as NumPy .npy files.
        """
        if not wav_path or not os.path.exists(wav_path):
            logger.warning("Invalid or missing WAV path. Skipping acoustic feature computation.")
            return {'status': False, 'reason': 'Missing WAV file'}

        os.makedirs(output_dir, exist_ok=True)

        try:
            import librosa

            # 1. Load audio signal (resampled to target rate)
            y, sr = librosa.load(wav_path, sr=self.sample_rate, mono=True)

            if len(y) == 0:
                return {'status': False, 'reason': 'Empty audio signal'}

            # 2. Compute 20-dimensional MFCCs
            mfccs = librosa.feature.mfcc(
                y=y, sr=sr, n_mfcc=self.n_mfcc, n_fft=self.n_fft, hop_length=self.hop_length
            )

            # 3. Compute Short-Time Fourier Transform Log-Mel Spectrogram
            mel_spec = librosa.feature.melspectrogram(
                y=y, sr=sr, n_fft=self.n_fft, hop_length=self.hop_length, n_mels=128
            )
            log_mel_spec = librosa.power_to_db(mel_spec, ref=np.max)

            # 4. Save numpy matrices
            mfcc_file = os.path.join(output_dir, "mfcc_features.npy")
            spectrogram_file = os.path.join(output_dir, "mel_spectrogram.npy")

            np.save(mfcc_file, mfccs)
            np.save(spectrogram_file, log_mel_spec)

            duration = len(y) / sr
            logger.info(f"Extracted MFCC shape: {mfccs.shape}, Spectrogram shape: {log_mel_spec.shape}")

            return {
                'status': True,
                'audio_duration_sec': round(duration, 2),
                'mfcc_shape': mfccs.shape,
                'spectrogram_shape': log_mel_spec.shape,
                'mfcc_path': mfcc_file,
                'spectrogram_path': spectrogram_file
            }

        except Exception as e:
            logger.error(f"Librosa acoustic processing error: {e}")
            return {'status': False, 'reason': str(e)}
