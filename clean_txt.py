#!/usr/bin/env python3
import re
import sys
from pathlib import Path

input_file = Path(sys.argv[1])
output_file = Path(sys.argv[2]) if len(sys.argv) > 2 else input_file.with_name(
    input_file.stem + "_cleaned.txt"
)

text = input_file.read_text(encoding="utf-8")

# "Abb." -> "Abbildung"
text = re.sub(r"\bAbb\.", "Abbildung", text)
text = re.sub(r"\bVgl\.", "Vergleiche", text)
text = re.sub(r"\bvgl\.", "vergleiche", text)
# Date ranges:
# 1653-1695       -> 1653 bis 1695
# 1653–1695       -> 1653 bis 1695
# 1653 - 1695     -> 1653 bis 1695
# 1653–95         -> 1653 bis 95
# um 1631-1688    -> um 1631 bis 1688
text = re.sub(
    r"(\b\d{4})\s*[-–]\s*(\d{2,4}\b)",
    r"\1 bis \2",
    text
)
# "S." -> "Seite" when it looks like a page-number reference:
# S. 12, S. 123, etc.
text = re.sub(r"\bS\.\s*(?=\d+)", "Seite ", text)

output_file.write_text(text, encoding="utf-8")

print(f"Created: {output_file}")
