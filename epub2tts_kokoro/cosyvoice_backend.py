from pathlib import Path

import torch
import torchaudio
from cosyvoice.cli.cosyvoice import AutoModel


MODEL_DIR = "/workspace/CosyVoice/pretrained_models/Fun-CosyVoice3-0.5B"

REFERENCE_WAV = "/mnt/e/Audiobooks/female_reference.wav"

PROMPT = (
    "You are a professional audio book voice actor.<|endofprompt|>"
    "»Fliegen Sie auch zum ersten Mal nach London?« Die Frage der Frau neben mir reißt mich aus meinen Gedanken." 
    "Sie muss um die sechzig sein, und sie spricht Deutsch." 
    "Weil ihre wasserblauen Augen so sanftmütig aussehen, versuche ich mich an einem wohlwollenden Lächeln."
)

class CosyVoiceBackend:
    def __init__(self):
        self.model = AutoModel(model_dir=MODEL_DIR)

    def synthesize(self, text: str, output_file: str) -> None:
        results = self.model.inference_zero_shot(
            text,
            PROMPT,
            REFERENCE_WAV,
            stream=False,
            speed=1.05,
        )

        audio_segments = []

        for result in results:
            audio = result["tts_speech"].detach().cpu()
            audio = torch.clamp(audio, -1.0, 1.0)
            audio_segments.append(audio)

        if not audio_segments:
            raise RuntimeError("CosyVoice produced no audio.")

        audio = torch.cat(audio_segments, dim=-1)

        Path(output_file).parent.mkdir(parents=True, exist_ok=True)

        torchaudio.save(
            output_file,
            audio,
            self.model.sample_rate,
        )