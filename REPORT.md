# TinyASR — FLEURS en_us test (CPU)

tinyasr @ c2e03f2, model `en-ru-uk.tzf`, lang `en`, default beam (4), 1 thread.
CPU: Intel Core i3-6006U @ 2.00GHz (2 cores / 4 threads, AVX2).

| metric | value |
|---|---|
| clips | 647 (full test split) |
| audio | 1.774 h |
| WER (Whisper EnglishTextNormalizer) | **9.23** |
| CER (Whisper EnglishTextNormalizer) | **4.81** |
| WER (lowercase + punctuation removed) | 8.53 |
| CER (lowercase + punctuation removed) | 3.60 |
| speed | 13.6x realtime (ASR time only, 1 thread) |
| peak RAM | 160 MB (whole Python process RSS) |

Corpus-level jiwer scores. Published result: 7.8 WER / 3.4 CER → +1.4 / +1.4 (inside the 2-point band).

## The gap: the normaliser removes words in parentheses
Whisper's `EnglishTextNormalizer` deletes text inside `(...)` / `[...]`. In FLEURS, 76 of the 647 references
contain parentheses whose words are actually spoken (e.g. "(motorcycle taxi)", "(31 miles)"). Those words are
removed from the reference but stay in the output, so they count as insertions. As a diagnostic only, if the bracket
characters are swapped for spaces before normalising, the scores are **7.53 WER / 3.20 CER**, in line with the
published numbers. The headline figures above use the normaliser unmodified, as specified.
Regenerate the worst-clip list with `python worst_clips.py results/en_us_en.jsonl`.
