from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel


MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

REFERENCE_AUDIO = "/data/reference/narrator.wav"
REFERENCE_TEXT = "/data/reference/narrator.txt"

def estimate_max_new_tokens(text, chars_per_second=15.0, fps=12.5,
                             safety_margin=1.5, floor_tokens=32):
    est_seconds = len(text) / chars_per_second
    est_frames = est_seconds * fps
    return max(floor_tokens, int(est_frames * safety_margin))


class QwenBackend:
    """
    Qwen3-TTS backend for audiobook generation.

    The model and voice-clone prompt are created once and then reused
    for every paragraph/chapter in the book.
    """

    def __init__(
        self,
        reference_audio=REFERENCE_AUDIO,
        reference_text=REFERENCE_TEXT,
    ):
        self.reference_audio = reference_audio
        self.reference_text_path = reference_text

        print("=" * 70)
        print("Loading Qwen3-TTS")
        print("=" * 70)
        print(f"Model:     {MODEL_ID}")
        print(f"Reference: {reference_audio}")
        print()

        if not Path(reference_audio).is_file():
            raise FileNotFoundError(
                f"Reference audio not found: {reference_audio}"
            )

        if not Path(reference_text).is_file():
            raise FileNotFoundError(
                f"Reference transcript not found: {reference_text}"
            )

        self.model = Qwen3TTSModel.from_pretrained(
            MODEL_ID,
            device_map="cuda:0",
            dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
        )
        
        self.reference_text = Path(reference_text).read_text(
            encoding="utf-8"
        ).strip()

        if not self.reference_text:
            raise ValueError("Reference transcript is empty.")

        print("Model loaded.")
        print("Creating reusable voice-clone prompt...")

        self.voice_clone_prompt = self.model.create_voice_clone_prompt(
            ref_audio=self.reference_audio,
            ref_text=self.reference_text,
            x_vector_only_mode=False,
        )

        print("Voice-clone prompt ready.")
        print("=" * 70)

        #self._benchmark_batching()

    def _benchmark_batching(self, batch_size=16):
        import time

        # Pull real paragraphs from the actual reference text rather than
        # hardcoding — more representative of production chunk lengths.
        sample_texts = [
            "Über Vermeers Leben wissen wir nur wenig. Überliefert ist, dass er in Delft als zweites Kind und einziger Sohn des Reynier...",
            "John Michael Montias hat herausgefunden, dass Vermeers Großvater mütterlicherseits...",
            "1641 erwarb Vermeers Vater, der, wie man aus einem Registereintrag...",
            "Aus einem Dokument des Jahres 1640 ist bekannt, dass Reynier Beziehungen...",
            "Über Vermeers Leben wissen wir nur wenig. Überliefert ist, dass er in Delft als zweites Kind und einziger Sohn des Reynier...",
            "John Michael Montias hat herausgefunden, dass Vermeers Großvater mütterlicherseits...",
            "1641 erwarb Vermeers Vater, der, wie man aus einem Registereintrag...",
            "Aus einem Dokument des Jahres 1640 ist bekannt, dass Reynier Beziehungen...",
            "Über Vermeers Leben wissen wir nur wenig. Überliefert ist, dass er in Delft als zweites Kind und einziger Sohn des Reynier...",
            "John Michael Montias hat herausgefunden, dass Vermeers Großvater mütterlicherseits...",
            "1641 erwarb Vermeers Vater, der, wie man aus einem Registereintrag...",
            "Aus einem Dokument des Jahres 1640 ist bekannt, dass Reynier Beziehungen...",
            "Über Vermeers Leben wissen wir nur wenig. Überliefert ist, dass er in Delft als zweites Kind und einziger Sohn des Reynier...",
            "John Michael Montias hat herausgefunden, dass Vermeers Großvater mütterlicherseits...",
            "1641 erwarb Vermeers Vater, der, wie man aus einem Registereintrag...",
            "Aus einem Dokument des Jahres 1640 ist bekannt, dass Reynier Beziehungen...",
        ][:batch_size]

        print(f"\n[benchmark] Running batching test (n={len(sample_texts)})...")

        t0 = time.perf_counter()
        for t in sample_texts:
            self.model.generate_voice_clone(
                text=t, language="German", voice_clone_prompt=self.voice_clone_prompt,
            )
        sequential_time = time.perf_counter() - t0

        t0 = time.perf_counter()
        self.model.generate_voice_clone(
            text=sample_texts,
            language=["German"] * len(sample_texts),
            voice_clone_prompt=self.voice_clone_prompt,
        )
        batched_time = time.perf_counter() - t0

        print(f"[benchmark] Sequential: {sequential_time:.1f}s | "
              f"Batched: {batched_time:.1f}s | "
              f"Speedup: {sequential_time / batched_time:.2f}x")
        print("[benchmark] Done — exiting, this was a diagnostic run.\n")
        raise SystemExit(0)

    def synthesize(self, text, filename):
        """
        Generate one paragraph/chunk into a WAV file.

        The same voice-clone prompt is reused for the entire book.
        """

        text = text.strip()

        if not text:
            raise ValueError("Cannot synthesize empty text.")

        print(f"Qwen: {text[:120]!r}")

        wavs, sample_rate = self.model.generate_voice_clone(
            text=text,
            language="German",
            voice_clone_prompt=self.voice_clone_prompt,
            temperature=0.75,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.05,
        )

        if not wavs:
            raise RuntimeError("Qwen produced no audio.")

        audio = np.asarray(wavs[0], dtype=np.float32)

        if audio.size == 0:
            raise RuntimeError("Qwen produced empty audio.")

        audio = np.clip(audio, -1.0, 1.0)

        sf.write(
            filename,
            audio,
            sample_rate,
            format="WAV",
            subtype="PCM_16",
        )

        print(
            f"Written: {filename} "
            f"({len(audio) / sample_rate:.2f}s)"
        )

    def synthesize_batch_raw(self, texts, language="German", max_new_tokens=None):
        """
        Low-level batched generation over a flat list of text chunks.
        Returns (wavs, sample_rate, truncated_flags) without writing any
        files -- callers that need to regroup multi-chunk paragraphs
        (like qwen_read_batch) write the final files themselves.
        """
        texts = [t.strip() for t in texts]
        if any(not t for t in texts):
            raise ValueError("Cannot synthesize empty text in a batch")

        if max_new_tokens is None:
            max_new_tokens = max(estimate_max_new_tokens(t) for t in texts)

        wavs, sample_rate = self.model.generate_voice_clone(
            text=texts,
            language=[language] * len(texts),
            voice_clone_prompt=self.voice_clone_prompt,
            temperature=0.75,
            top_p=0.95,
            top_k=50,
            repetition_penalty=1.05,
            max_new_tokens=max_new_tokens,
        )

        if not wavs or len(wavs) != len(texts):
            raise RuntimeError(f"Expected {len(texts)} outputs, got {len(wavs) if wavs else 0}")

        budget_seconds = max_new_tokens / 12.5
        truncated_flags = [
            (len(wav) / sample_rate) >= 0.95 * budget_seconds for wav in wavs
        ]

        return wavs, sample_rate, truncated_flags
