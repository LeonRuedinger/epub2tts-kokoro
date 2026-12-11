import argparse
import os
import torch
from ebooklib import epub
import shutil
import tempfile
from pathlib import Path

from epub2tts_kokoro.epub2tts_kokoro import (
    ensure_punkt,
    export,
    get_book,
    generate_metadata,
    make_m4b,
    add_cover,
    conditional_sentence_case,
    process_large_text,
    append_silence,
)

from epub2tts_kokoro.qwen_backend import QwenBackend


REFERENCE_DIR = "/data/reference"

VOICE_REFERENCES = {
    "female": {
        "audio": os.path.join(REFERENCE_DIR, "narrator_female.wav"),
        "text": os.path.join(REFERENCE_DIR, "narrator_female.txt"),
    },
    "male": {
        "audio": os.path.join(REFERENCE_DIR, "narrator_male.wav"),
        "text": os.path.join(REFERENCE_DIR, "narrator_male.txt"),
    },
}

# How many paragraphs to submit to Qwen in a single batched
# generate_voice_clone() call. Tune with the _benchmark_batching
# harness in QwenBackend before raising this -- GPU util at your
# current setting tells you if there's headroom to go higher.
BATCH_SIZE = int(os.environ.get("QWEN_BATCH_SIZE", "4"))

# Keep normal paragraphs completely intact; only unusually long ones split.
MAX_CHUNK_CHARS = 3500


def split_into_chunks(paragraph, max_chunk_chars=MAX_CHUNK_CHARS):
    """
    Split a paragraph into TTS-sized chunks at sentence boundaries only.

    Shared by both the single-paragraph path (qwen_read) and the batched
    path (qwen_read_batch) so the splitting behavior never drifts between
    the two.
    """
    import re

    if len(paragraph) <= max_chunk_chars:
        return [paragraph]

    # Keep sentence punctuation and split only between sentences.
    sentences = re.split(r'(?<=[.!?…])\s+', paragraph)

    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue

        candidate = sentence if not current else f"{current} {sentence}"

        if len(candidate) <= max_chunk_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            # Do NOT split a very long sentence at commas.
            current = sentence

    if current:
        chunks.append(current)

    return chunks


def qwen_read(paragraph, filename, backend):
    """
    Generate a complete paragraph with Qwen, one chunk at a time.

    This is the sequential fallback path -- used directly for the
    chapter title (a one-off, not worth batching) and as the retry
    path when a batched item comes back looking truncated.
    """
    import numpy as np
    import soundfile as sf

    paragraph = conditional_sentence_case(paragraph.strip())

    if not paragraph:
        raise ValueError("Empty paragraph.")

    chunks = split_into_chunks(paragraph)

    temp_files = []

    try:
        for index, chunk in enumerate(chunks, start=1):
            temp_filename = f"_qwen_chunk_{index}.wav"

            print(
                f"Qwen chunk {index}/{len(chunks)} "
                f"({len(chunk)} chars)"
            )

            backend.synthesize(
                chunk,
                temp_filename,
            )

            temp_files.append(temp_filename)

        if not temp_files:
            raise RuntimeError("Qwen generated no audio.")

        audio_segments = []
        sample_rate = None

        for temp_filename in temp_files:
            audio, sr = sf.read(
                temp_filename,
                dtype="float32",
            )

            if sample_rate is None:
                sample_rate = sr
            elif sr != sample_rate:
                raise RuntimeError(
                    f"Sample rate mismatch: {sr} != {sample_rate}"
                )

            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)

            audio_segments.append(audio)

        final_audio = np.concatenate(audio_segments)

        sf.write(
            filename,
            final_audio,
            sample_rate,
            subtype="PCM_16",
        )

    finally:
        for temp_filename in temp_files:
            try:
                os.remove(temp_filename)
            except FileNotFoundError:
                pass


def qwen_read_batch(items, backend):
    """
    Generate audio for multiple paragraphs in a single batched Qwen call.

    items: list of dicts, each {"paragraph": str, "filename": str}.
    Writes the final stitched wav for each item to its own filename --
    same contract as qwen_read, so callers downstream (silence padding,
    flac export) don't need to know batching happened.

    A paragraph over MAX_CHUNK_CHARS still gets split into multiple
    sentence-boundary chunks first; all chunks from all paragraphs in
    this batch are flattened into one generate_voice_clone() call, then
    regrouped back into per-paragraph audio afterward.

    If Qwen's per-batch token cap causes a paragraph to come back
    looking truncated, that single paragraph is retried sequentially
    via qwen_read rather than re-running the whole batch.
    """
    import numpy as np
    import soundfile as sf

    flat_texts = []
    chunk_owner = []  # index into `items`, one entry per flat_texts entry

    for item_index, item in enumerate(items):
        paragraph = conditional_sentence_case(item["paragraph"].strip())
        if not paragraph:
            raise ValueError(f"Empty paragraph for {item['filename']}.")
        for chunk in split_into_chunks(paragraph):
            flat_texts.append(chunk)
            chunk_owner.append(item_index)

    print(f"Qwen batch: {len(items)} paragraphs -> {len(flat_texts)} chunks")

    wavs, sample_rate, truncated_flags = backend.synthesize_batch_raw(flat_texts)

    per_item_audio = [[] for _ in items]
    per_item_truncated = [False] * len(items)

    for owner_index, wav, was_truncated in zip(chunk_owner, wavs, truncated_flags):
        audio = np.asarray(wav, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        per_item_audio[owner_index].append(np.clip(audio, -1.0, 1.0))
        per_item_truncated[owner_index] = per_item_truncated[owner_index] or was_truncated

    for item_index, item in enumerate(items):
        if per_item_truncated[item_index]:
            print(f"[warn] batch item looked truncated, retrying sequentially: {item['filename']}")
            qwen_read(item["paragraph"], item["filename"], backend)
            continue

        final_audio = np.concatenate(per_item_audio[item_index])
        sf.write(item["filename"], final_audio, sample_rate, subtype="PCM_16")


def read_book_qwen(
    book_contents,
    paragraphpause,
    notitles,
    backend,
    voice,
):
    """
    Generate audiobook with voice-specific resume checkpoints.

    Each voice gets its own cache directory so switching between
    male and female voices never reuses audio from the other voice.
    """

    from tqdm import tqdm
    from pydub import AudioSegment

    # ----------------------------------------------------------
    # Voice-specific resume directory
    # ----------------------------------------------------------
    resume_dir = os.path.join(os.getcwd(), f".resume_{voice}")
    os.makedirs(resume_dir, exist_ok=True)

    print(f"Resume directory: {resume_dir}")

    segments = []

    for chapter_index, chapter in enumerate(
        book_contents,
        start=1,
    ):
        print("\n")
        print("=" * 70)
        print(f"CHAPTER {chapter_index}: {chapter['title']}")
        print("=" * 70)

        # ----------------------------------------------------------
        # Voice-specific chapter checkpoint
        # ----------------------------------------------------------
        partname = os.path.join(
            resume_dir,
            f"part{chapter_index}.flac",
        )

        # ----------------------------------------------------------
        # Resume: complete chapter already exists
        # ----------------------------------------------------------
        if os.path.isfile(partname):
            print(
                f"{partname} exists, skipping entire chapter."
            )
            segments.append(partname)
            continue

        files = []

        chapter_title = chapter["title"]

        if not chapter_title:
            chapter_title = "blank"
            chapter["title"] = chapter_title

        # ----------------------------------------------------------
        # Chapter title
        # ----------------------------------------------------------
        if chapter_title != "Title" and not notitles:
            title_temp = os.path.join(
                resume_dir,
                "title.flac",
            )

            if os.path.isfile(title_temp):
                print("title.flac exists, reusing it.")
            else:
                wav_filename = os.path.join(
                    resume_dir,
                    "title_temp.wav",
                )

                qwen_read(
                    chapter_title + ".",
                    wav_filename,
                    backend,
                )

                append_silence(
                    wav_filename,
                    paragraphpause,
                )

                audio = AudioSegment.from_file(
                    wav_filename
                )

                audio.export(
                    title_temp,
                    format="flac",
                )

                os.remove(wav_filename)

            files.append(title_temp)

        # ----------------------------------------------------------
        # Paragraphs (batched)
        #
        # Resume-completed paragraphs are recorded immediately, in
        # their original position. Paragraphs still needing audio are
        # accumulated into a pending batch and flushed together, but
        # every result is written back into files_by_index at its own
        # paragraph_index -- so processing order (batched, out of
        # strict sequence) never affects the final chapter's audio
        # order, and a crash mid-chapter still leaves completed
        # paragraph .flac files on disk for the next run to skip.
        # ----------------------------------------------------------
        num_paragraphs = len(chapter["paragraphs"])
        files_by_index = [None] * num_paragraphs
        progress_bar = tqdm(
            total=num_paragraphs,
            desc="Generating paragraphs",
            unit="pg",
        )

        pending_batch = []  # list of {"index", "paragraph", "filename"}

        def flush_pending():
            if not pending_batch:
                return

            qwen_read_batch(
                [
                    {"paragraph": p["paragraph"], "filename": p["filename"]}
                    for p in pending_batch
                ],
                backend,
            )

            for pending_item in pending_batch:
                idx = pending_item["index"]
                wav_filename = pending_item["filename"]

                append_silence(wav_filename, paragraphpause)

                audio = AudioSegment.from_file(wav_filename)

                paragraph_filename = os.path.join(
                    resume_dir, f"pgraphs{idx}.flac"
                )
                audio.export(paragraph_filename, format="flac")
                os.remove(wav_filename)

                files_by_index[idx] = paragraph_filename
                progress_bar.update(1)

            pending_batch.clear()

        for paragraph_index, paragraph in enumerate(chapter["paragraphs"]):
            paragraph_filename = os.path.join(
                resume_dir, f"pgraphs{paragraph_index}.flac"
            )

            # ------------------------------------------------------
            # Resume: paragraph already exists
            # ------------------------------------------------------
            if os.path.isfile(paragraph_filename):
                print(f"{paragraph_filename} exists, skipping paragraph.")
                files_by_index[paragraph_index] = paragraph_filename
                progress_bar.update(1)
                continue

            # Unique per-paragraph temp filename -- required now that
            # multiple paragraphs' audio can be in flight/written within
            # the same flush_pending() call.
            wav_filename = os.path.join(
                resume_dir, f"paragraph_temp_{paragraph_index}.wav"
            )
            pending_batch.append({
                "index": paragraph_index,
                "paragraph": paragraph,
                "filename": wav_filename,
            })

            if len(pending_batch) >= BATCH_SIZE:
                flush_pending()

        flush_pending()  # final partial batch, if any
        progress_bar.close()

        # ----------------------------------------------------------
        # Order sanity check -- cheap, always on. A gap here means a
        # paragraph was silently skipped or double-claimed by two
        # different batch flushes; better to fail loudly now than
        # assemble a chapter with paragraphs missing or out of order.
        # ----------------------------------------------------------
        for idx, path in enumerate(files_by_index):
            if path is None:
                raise RuntimeError(
                    f"Paragraph {idx} was never written -- resume state "
                    f"or batching logic dropped it. Aborting before "
                    f"assembling chapter {chapter_index}."
                )
            expected_name = f"pgraphs{idx}.flac"
            if not path.endswith(expected_name):
                raise RuntimeError(
                    f"Paragraph {idx} maps to unexpected file {path} "
                    f"(expected {expected_name}) -- ordering bug."
                )

        files.extend(files_by_index)

        if not files:
            print(
                "Chapter contained no audio."
            )
            continue

        # ----------------------------------------------------------
        # Final chapter pause
        # ----------------------------------------------------------
        append_silence(
            files[-1],
            2000,
        )

        # ----------------------------------------------------------
        # Combine chapter
        # ----------------------------------------------------------
        combined = AudioSegment.empty()

        for filename in files:
            combined += AudioSegment.from_file(
                filename
            )

        combined.export(
            partname,
            format="flac",
        )

        # ----------------------------------------------------------
        # Completed chapter = resume checkpoint
        # ----------------------------------------------------------
        for filename in files:
            try:
                os.remove(filename)
            except FileNotFoundError:
                pass

        segments.append(partname)

        print(
            f"Finished chapter {chapter_index}: "
            f"{partname}"
        )

    return segments

def main():
    # --------------------------------------------------------------
    # Check for GPU
    # --------------------------------------------------------------
    if torch.cuda.is_available():
        print("Nvidia GPU available. Setting as default device.")
        torch.set_default_device("cuda")
    elif torch.xpu.is_available():
        print("Intel XPU (GPU) available. Setting as default device.")
        torch.set_default_device("xpu")
    elif torch.backends.mps.is_available():
        print("Apple MPS GPU available. Setting as default device.")
        torch.set_default_device("mps")
    elif torch.backends.rocm.is_available():
        print("AMD ROCm GPU available. Setting as default device.")
        torch.set_default_device("rocm")
    elif torch.is_vulkan_available():
        print("Vulkan GPU available. Setting as default device.")
        torch.set_default_device("vulkan")
    else:
        print("No GPU available. Using CPU.")
        torch.set_default_device("cpu")

    # --------------------------------------------------------------
    # Command-line arguments
    # --------------------------------------------------------------
    parser = argparse.ArgumentParser(
        prog="epub2tts-qwen",
        description="Convert EPUB/TXT books to audiobooks using Qwen3-TTS",
    )

    parser.add_argument(
        "sourcefile",
        type=str,
        help="The EPUB or text file to process",
    )

    parser.add_argument(
        "--voice",
        choices=["female", "male"],
        default="female",
        help="Reference voice to use"
    )

    parser.add_argument(
        "--paragraphpause",
        type=int,
        default=600,
        help="Pause after paragraphs in milliseconds (default: 600)",
    )

    parser.add_argument(
        "--notitles",
        action="store_true",
        help="Do not read chapter titles",
    )

    parser.add_argument(
        "--speaker",
        type=str,
        default="qwen",
        help="Name used in output filename (default: qwen)",
    )

    args = parser.parse_args()

    print(args)
    

    voice = VOICE_REFERENCES[args.voice]

    reference_audio = voice["audio"]
    reference_text = voice["text"]

    sourcefile = os.path.abspath(args.sourcefile)

    if not os.path.isfile(sourcefile):
        raise FileNotFoundError(
            f"Source file not found: {sourcefile}"
        )

    # --------------------------------------------------------------
    # NLTK sentence tokenizer
    # --------------------------------------------------------------
    ensure_punkt()

    # --------------------------------------------------------------
    # EPUB -> TXT
    # --------------------------------------------------------------
    #
    # Preserve the existing epub2tts framework:
    # EPUB is exported to TXT first, then the TXT structure is loaded.
    #
    # --------------------------------------------------------------
    if sourcefile.lower().endswith(".epub"):
        print(f"Reading EPUB: {sourcefile}")

        book = epub.read_epub(sourcefile)

        export(
            book,
            sourcefile,
        )

        sourcefile = sourcefile[:-5] + ".txt"

        print(f"EPUB exported to: {sourcefile}")

    # --------------------------------------------------------------
    # Load book structure
    # --------------------------------------------------------------
    (
        book_contents,
        book_title,
        book_author,
        chapter_titles,
    ) = get_book(sourcefile)

    print()
    print(f"Title:    {book_title}")
    print(f"Author:   {book_author}")
    print(f"Chapters: {len(book_contents)}")
    print()

    # --------------------------------------------------------------
    # Load Qwen ONCE
    # --------------------------------------------------------------
    #
    # The Qwen model and reusable voice-clone prompt are kept alive
    # for the entire audiobook generation.
    #
    # Intermediate files remain in the current working directory,
    # preserving epub2tts' native resume behavior.
    #
    # --------------------------------------------------------------
    backend = QwenBackend(
        reference_audio=reference_audio,
        reference_text=reference_text,
    )

    # --------------------------------------------------------------
    # Generate audiobook chapters
    # --------------------------------------------------------------
    files = read_book_qwen(
        book_contents,
        args.paragraphpause,
        args.notitles,
        backend,
        args.voice
    )

    if not files:
        raise RuntimeError(
            "No audio chapters were generated."
        )

    # --------------------------------------------------------------
    # Generate M4B metadata
    # --------------------------------------------------------------
    generate_metadata(
        files,
        book_author,
        book_title,
        chapter_titles,
    )

    # --------------------------------------------------------------
    # Build M4B
    # --------------------------------------------------------------
    m4bfilename = make_m4b(
        files,
        sourcefile,
        args.speaker,
    )

    # --------------------------------------------------------------
    # Add EPUB cover
    # --------------------------------------------------------------
    cover_path = sourcefile[:-4] + ".png"

    if os.path.isfile(cover_path):
        add_cover(
            cover_path,
            m4bfilename,
        )
    else:
        print(
            f"No cover found at {cover_path}"
        )

    print()
    print("=" * 70)
    print("AUDIOBOOK COMPLETE")
    print("=" * 70)
    print(f"Output: {m4bfilename}")


if __name__ == "__main__":
    main()
