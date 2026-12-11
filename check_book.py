#!/usr/bin/env python3

import argparse
import json
import re
import subprocess
from pathlib import Path

import whisperx


def detect_silences(audio_file, min_silence=2.0):
    """Use ffmpeg to find periods of silence."""
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-i", str(audio_file),
        "-af", f"silencedetect=noise=-35dB:d={min_silence}",
        "-f", "null",
        "-"
    ]

    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )

    silences = []

    current_start = None

    for line in result.stderr.splitlines():

        m = re.search(r"silence_start:\s*([\d.]+)", line)
        if m:
            current_start = float(m.group(1))

        m = re.search(r"silence_end:\s*([\d.]+)", line)
        if m and current_start is not None:
            end = float(m.group(1))
            duration = end - current_start

            silences.append({
                "start": current_start,
                "end": end,
                "duration": duration
            })

            current_start = None

    return silences


def timestamp(seconds):
    minutes = int(seconds // 60)
    secs = seconds % 60
    hours = minutes // 60

    return f"{hours:02d}:{minutes % 60:02d}:{secs:06.3f}"


def suspicious_text(text):
    issues = []

    words = text.split()

    if len(words) < 2:
        return issues

    # Same word repeated many times
    for i in range(len(words) - 3):
        if (
            words[i].lower() == words[i + 1].lower()
            == words[i + 2].lower()
        ):
            issues.append("repeated word")

    # Repeated phrase
    if len(words) >= 6:
        for n in (2, 3, 4):
            for i in range(len(words) - 2 * n + 1):
                a = [w.lower() for w in words[i:i+n]]
                b = [w.lower() for w in words[i+n:i+2*n]]

                if a == b:
                    issues.append("repeated phrase")
                    return issues

    # Excessive weird characters
    weird = re.findall(r"[^A-Za-zÄÖÜäöüßÀ-ÿ0-9\s.,!?;:'\"„“»«()\-]", text)

    if len(weird) > 3:
        issues.append("unusual characters")

    return list(set(issues))


def main():

    parser = argparse.ArgumentParser(
        description="Transcribe and check an audiobook with WhisperX."
    )

    parser.add_argument("audio", help="Input M4B")
    parser.add_argument(
        "--model",
        default="medium",
        help="Whisper model (default: large-v3)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16
    )
    parser.add_argument(
        "--silence",
        type=float,
        default=3.0,
        help="Flag silence longer than this many seconds"
    )

    args = parser.parse_args()

    audio = Path(args.audio)
    stem = audio.with_suffix("")

    transcript_file = stem.with_name(stem.name + "_transcript.txt")
    json_file = stem.with_name(stem.name + "_whisperx.json")
    issues_file = stem.with_name(stem.name + "_issues.txt")

    print("=" * 60)
    print("Loading WhisperX")
    print("=" * 60)

    device = "cuda"
    compute_type = "float16"

    model = whisperx.load_model(
        args.model,
        device,
        compute_type=compute_type,
        language="de"
    )

    print("\nTranscribing:")
    print(audio)
    print()

    result = model.transcribe(
        str(audio),
        batch_size=args.batch_size,
        language="de"
    )

    # ---------------------------------------------------------
    # Save full JSON
    # ---------------------------------------------------------

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    # ---------------------------------------------------------
    # Save readable transcript
    # ---------------------------------------------------------

    with open(transcript_file, "w", encoding="utf-8") as f:

        for segment in result["segments"]:
            start = timestamp(segment["start"])
            end = timestamp(segment["end"])
            text = segment["text"].strip()

            f.write(f"[{start} --> {end}] {text}\n")

    # ---------------------------------------------------------
    # Analyze Whisper segments
    # ---------------------------------------------------------

    issues = []

    for i, segment in enumerate(result["segments"]):

        start = segment["start"]
        end = segment["end"]
        text = segment["text"].strip()

        duration = end - start

        avg_logprob = segment.get("avg_logprob")
        no_speech = segment.get("no_speech_prob")

        # Very low confidence
        if avg_logprob is not None and avg_logprob < -1.2:
            issues.append({
                "type": "LOW CONFIDENCE",
                "start": start,
                "end": end,
                "details": f"avg_logprob={avg_logprob:.2f}",
                "text": text
            })

        # Whisper thinks this may actually be silence
        if no_speech is not None and no_speech > 0.6:
            issues.append({
                "type": "POSSIBLE SILENCE",
                "start": start,
                "end": end,
                "details": f"no_speech_prob={no_speech:.2f}",
                "text": text
            })

        # Suspicious text
        for reason in suspicious_text(text):
            issues.append({
                "type": "SUSPICIOUS TEXT",
                "start": start,
                "end": end,
                "details": reason,
                "text": text
            })

    # ---------------------------------------------------------
    # Detect actual audio silence with ffmpeg
    # ---------------------------------------------------------

    print("\nScanning audio for silence...")

    silences = detect_silences(
        audio,
        min_silence=args.silence
    )

    for silence in silences:
        issues.append({
            "type": "AUDIO SILENCE",
            "start": silence["start"],
            "end": silence["end"],
            "details": f"{silence['duration']:.1f}s silence",
            "text": ""
        })

    # ---------------------------------------------------------
    # Sort by timestamp
    # ---------------------------------------------------------

    issues.sort(key=lambda x: x["start"])

    # ---------------------------------------------------------
    # Write issue report
    # ---------------------------------------------------------

    with open(issues_file, "w", encoding="utf-8") as f:

        f.write("AUDIOBOOK QUALITY REPORT\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Audio: {audio}\n")
        f.write(f"Total issues: {len(issues)}\n\n")

        for issue in issues:

            f.write(
                f"[{timestamp(issue['start'])} --> "
                f"{timestamp(issue['end'])}] "
                f"{issue['type']}\n"
            )

            f.write(f"  {issue['details']}\n")

            if issue["text"]:
                f.write(f"  {issue['text']}\n")

            f.write("\n")

    print()
    print("=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Transcript : {transcript_file}")
    print(f"JSON       : {json_file}")
    print(f"Issues     : {issues_file}")
    print(f"Silences   : {len(silences)}")
    print(f"Total flags: {len(issues)}")


if __name__ == "__main__":
    main()
