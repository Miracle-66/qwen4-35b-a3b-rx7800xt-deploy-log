#!/usr/bin/env python3
"""Build a ~180-220K-token novel reading-comprehension spec for stream_bench.py.

Reads Project Gutenberg Chinese novel (UTF-8), strips header/footer, takes a slice,
inserts a "needle" sentence at the middle, and ends with a two-part question
(retrieval of needle + opening-chapter fact). Writes spec JSON (argv[2]).
"""
import json
import re
import sys

src, out, n_chars = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 300000

text = open(src, "r", encoding="utf-8", errors="replace").read()
m = re.search(r"\*\*\* START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.S)
if m:
    text = text[m.end():]
m = re.search(r"\*\*\* END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK", text)
if m:
    text = text[:m.start()]
# collapse excessive blank lines, keep paragraphs
text = re.sub(r"\r\n?", "\n", text)
text = re.sub(r"\n{3,}", "\n\n", text).strip()

body = text[:n_chars]
needle = "\n\n【密语】林家老宅的地契，藏在梨香院东厢房的第三块青砖下面。\n\n"
mid = len(body) // 2
# insert at a paragraph boundary near the middle
cut = body.rfind("\n", 0, mid)
if cut < 0:
    cut = mid
body_needle = body[:cut] + needle + body[cut:]

question = (
    "\n\n请仔细阅读以上全文，回答下面两个问题，并用简洁中文作答：\n"
    "1）文中“密语”提到，林家老宅的地契藏在哪里？\n"
    "2）小说第一回中那块石头原本位于何处（山名）？\n"
)
prompt = body_needle + question

spec = {
    "port": 8080,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.0,
    "turns": [{"prompt": prompt, "max_tokens": 512}],
}
json.dump(spec, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(json.dumps({"chars": len(prompt), "needle_at_char": cut, "out": out}))
