#!/usr/bin/env python3
import sys
import subprocess
from pathlib import Path

folder = Path(sys.argv[1])
output = Path(sys.argv[2]) if len(sys.argv) > 2 else folder.with_suffix(".m4b")

files = sorted(folder.glob("*.flac"))

if not files:
    print("No FLAC files found.")
    sys.exit(1)

# Create ffmpeg concat list
concat_file = folder / "_concat.txt"
concat_file.write_text(
    "\n".join(f"file '{f.resolve()}'" for f in files),
    encoding="utf-8"
)

subprocess.run([
    "ffmpeg", "-y",
    "-f", "concat",
    "-safe", "0",
    "-i", str(concat_file),
    "-c:a", "aac",
    "-b:a", "128k",
    "-movflags", "+faststart",
    str(output)
], check=True)

concat_file.unlink()

print(f"Created: {output}")
