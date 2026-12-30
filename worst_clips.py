"""Print the N worst clips (per-clip WER after normalisation) from an eval_fleurs.py results file."""
import argparse
import json

import jiwer
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

ap = argparse.ArgumentParser()
ap.add_argument("results", help="results/<config>_<lang>.jsonl")
ap.add_argument("-n", type=int, default=10)
ap.add_argument("--lang", default="en")
a = ap.parse_args()

norm = EnglishTextNormalizer() if a.lang == "en" else BasicTextNormalizer()
rows = [json.loads(line) for line in open(a.results, encoding="utf-8")]
for r in rows:
    r["nref"], r["nhyp"] = norm(r["ref"]), norm(r["hyp"])
    o = jiwer.process_words(r["nref"], r["nhyp"]) if r["nref"] else None
    r["wer"] = 100 * o.wer if o else 0.0
    r["errs"] = o.substitutions + o.deletions + o.insertions if o else 0

for i, r in enumerate(sorted(rows, key=lambda r: (r["wer"], r["errs"]), reverse=True)[: a.n], 1):
    print(f"#{i} {r['file']}  WER {r['wer']:.1f}% ({r['errs']} errors, {r['dur']:.1f}s)")
    print(f"  REF : {r['ref']}\n  HYP : {r['hyp']}\n  nREF: {r['nref']}\n  nHYP: {r['nhyp']}\n")
