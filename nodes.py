from typing_extensions import override
import torch
import numpy as np
import librosa
from comfy_api.latest import ComfyExtension, io

class MCAudioInfo(io.ComfyNode):
    """
    Audio Info: estrae tutte le informazioni audio + rilevamento BPM e tonalità.
    forked from https://github.com/ryanontheinside/ComfyUI_RyanOnTheInside
    """

    # Krumhansl-Kessler key profiles
    MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    
    # Lista completa per combo (24 tonalità + Unknown)
    KEY_OPTIONS = [f"{note} major" for note in NOTE_NAMES] + [f"{note} minor" for note in NOTE_NAMES] + ["Unknown"]

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MCAudioInfo",
            display_name="MC Audio Info",
            category="MC nodi/Audio",
            inputs=[
                io.Audio.Input("audio"),
                io.Float.Input("frame_rate", default=30.0, min=0.1, max=120.0, step=0.1),
            ],
            outputs=[
                io.Int.Output("total_frames"),
                io.Int.Output("frames_per_beat"),
                io.Int.Output("frames_per_bar"),
                io.Int.Output("frames_per_quarter"),
                io.Int.Output("frames_per_eighth"),
                io.Float.Output("audio_duration"),
                io.Float.Output("beats_per_second"),
                io.Float.Output("detected_bpm"),
                io.Int.Output("detected_bpm_rounded"),
                io.Int.Output("sample_rate"),
                io.Int.Output("num_channels"),
                io.Int.Output("num_samples"),
                io.Float.Output("max_amplitude"),
                io.Float.Output("mean_amplitude"),
                io.Float.Output("rms_amplitude"),
                io.String.Output("bit_depth"),
                io.Combo.Output("detected_key", options=cls.KEY_OPTIONS),  # ← COMBO
            ],
        )

    @classmethod
    def _detect_key(cls, audio_mono, sample_rate):
        """Detect musical key using chromagram e Krumhansl-Kessler."""
        try:
            chromagram = librosa.feature.chroma_cqt(y=audio_mono, sr=sample_rate, n_chroma=12)
            chroma_profile = np.mean(chromagram, axis=1)
            chroma_profile = chroma_profile / (np.linalg.norm(chroma_profile) + 1e-8)

            best_correlation = -1
            best_key = "Unknown"

            for i in range(12):
                major_rotated = np.roll(cls.MAJOR_PROFILE, i)
                minor_rotated = np.roll(cls.MINOR_PROFILE, i)
                
                major_rotated = major_rotated / (np.linalg.norm(major_rotated) + 1e-8)
                minor_rotated = minor_rotated / (np.linalg.norm(minor_rotated) + 1e-8)

                major_corr = np.corrcoef(chroma_profile, major_rotated)[0, 1]
                if major_corr > best_correlation:
                    best_correlation = major_corr
                    best_key = f"{cls.NOTE_NAMES[i]} major"

                minor_corr = np.corrcoef(chroma_profile, minor_rotated)[0, 1]
                if minor_corr > best_correlation:
                    best_correlation = minor_corr
                    best_key = f"{cls.NOTE_NAMES[i]} minor"
            
            return best_key
        except Exception as e:
            print(f"Key detection error: {e}")
            return "Unknown"

    @classmethod
    def execute(cls, audio: io.Audio, frame_rate: float) -> io.NodeOutput:
        waveform = audio["waveform"]
        sample_rate = audio["sample_rate"]

        # Info base audio
        num_channels = waveform.shape[1] if len(waveform.shape) > 2 else 1
        num_samples = waveform.shape[-1]
        audio_duration = num_samples / sample_rate
        total_frames = int(audio_duration * frame_rate)

        # Rileva BPM con librosa
        audio_mono = waveform.mean(dim=1) if num_channels > 1 else waveform
        audio_mono = audio_mono.squeeze(0).cpu().numpy()
        
        tempo, _ = librosa.beat.beat_track(y=audio_mono, sr=sample_rate)
        tempo_scalar = float(tempo)
        detected_bpm_rounded = int(round(tempo_scalar))
        beats_per_second = tempo_scalar / 60.0

        # Calcola frames per battuta
        frames_per_beat = int(frame_rate / beats_per_second)
        frames_per_bar = frames_per_beat * 4
        frames_per_quarter = frames_per_beat
        frames_per_eighth = max(1, frames_per_beat // 2)

        # Statistiche ampiezza
        max_amplitude = float(torch.max(torch.abs(waveform)))
        mean_amplitude = float(torch.mean(torch.abs(waveform)))
        rms_amplitude = float(torch.sqrt(torch.mean(waveform ** 2)))

        bit_depth = str(waveform.dtype)
        detected_key = cls._detect_key(audio_mono, sample_rate)

        return io.NodeOutput(
            total_frames,
            frames_per_beat,
            frames_per_bar,
            frames_per_quarter,
            frames_per_eighth,
            float(audio_duration),
            float(beats_per_second),
            float(tempo_scalar),
            detected_bpm_rounded,
            int(sample_rate),
            int(num_channels),
            int(num_samples),
            float(max_amplitude),
            float(mean_amplitude),
            float(rms_amplitude),
            bit_depth,
            detected_key  # ← Funziona con Combo.Output
        )

class MC_AudioInfo_Extension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [MCAudioInfo]

async def comfy_entrypoint() -> MC_AudioInfo_Extension:
    return MC_AudioInfo_Extension()
