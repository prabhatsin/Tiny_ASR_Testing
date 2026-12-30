"""Transcribe a FLEURS test split with tinyasr and report corpus-level WER / CER.

  python eval_fleurs.py --config en_us --lang en --model tinyasr/models/en-ru-uk.tzf [--limit 20]
"""
import argparse
import csv
import json
import os
import platform
import re
import resource
import subprocess
import tarfile
import time
import unicodedata

import jiwer
from huggingface_hub import hf_hub_download
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

from tinyasr_py import SR, TinyASR, load_audio


def fetch_test_split(config, root="data/fleurs"):
    """Download only the test transcript + test audio of one FLEURS config."""
    base = f"data/{config}"
    tsv = hf_hub_download("google/fleurs", f"{base}/test.tsv", repo_type="dataset", local_dir=root)
    audio_dir = os.path.join(root, base, "audio", "test")
    if not os.path.isdir(audio_dir):
        tgz = hf_hub_download("google/fleurs", f"{base}/audio/test.tar.gz", repo_type="dataset", local_dir=root)
        with tarfile.open(tgz) as t:
            t.extractall(os.path.dirname(audio_dir), filter="data")
    with open(tsv, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE))
    # columns: id, file_name, raw_transcription, transcription, characters, num_samples, gender
    return [(os.path.join(audio_dir, r[1]), r[2]) for r in rows]


def basic_norm(s):
    """Lowercase + drop punctuation only."""
    s = "".join(c for c in s.lower() if not unicodedata.category(c).startswith("P"))
    return re.sub(r"\s+", " ", s).strip()


def scores(refs, hyps, norm):
    r, h = [norm(x) for x in refs], [norm(x) for x in hyps]
    keep = [i for i, x in enumerate(r) if x]  # jiwer rejects empty references
    r, h = [r[i] for i in keep], [h[i] for i in keep]
    return 100 * jiwer.wer(r, h), 100 * jiwer.cer(r, h)


def cpu_name():
    for line in open("/proc/cpuinfo"):
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="en_us", help="FLEURS config, e.g. en_us, hi_in")
    ap.add_argument("--lang", default="en", help="tinyasr language code")
    ap.add_argument("--model", default="tinyasr/models/en-ru-uk.tzf", help="model pack (.tzf)")
    ap.add_argument("--vad", default="tinyasr/models/silero_vad.onnx")
    ap.add_argument("--lib", default="tinyasr/target/release/libtinyasr.so")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0, help="first N clips only (0: all)")
    ap.add_argument("--show", type=int, default=0, help="print reference vs output for N clips")
    a = ap.parse_args()

    data = fetch_test_split(a.config)[: a.limit or None]
    asr = TinyASR(a.lib, a.model, a.vad, a.lang, threads=a.threads)
    os.makedirs("results", exist_ok=True)
    out_path = f"results/{a.config}_{a.lang}{'_n%d' % a.limit if a.limit else ''}.jsonl"

    refs, hyps, audio_s, asr_s = [], [], 0.0, 0.0
    with open(out_path, "w", encoding="utf-8") as out:
        for i, (wav, ref) in enumerate(data):
            pcm = load_audio(wav)
            t = time.perf_counter()
            hyp = asr.transcribe(pcm)
            asr_s += time.perf_counter() - t
            audio_s += len(pcm) / SR
            refs.append(ref), hyps.append(hyp)
            out.write(json.dumps({"file": os.path.basename(wav), "dur": len(pcm) / SR, "ref": ref, "hyp": hyp},
                                 ensure_ascii=False) + "\n")
            if i < a.show:
                print(f"[{i}] REF: {ref}\n    HYP: {hyp}\n")
            elif (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(data)}  {audio_s / asr_s:.1f}x realtime", flush=True)

    norm = EnglishTextNormalizer() if a.lang == "en" else BasicTextNormalizer()
    wer, cer = scores(refs, hyps, norm)
    bwer, bcer = scores(refs, hyps, basic_norm)
    summary = {
        "config": a.config, "lang": a.lang, "model": os.path.basename(a.model), "threads": a.threads,
        "clips": len(refs), "audio_hours": round(audio_s / 3600, 3),
        "wer": round(wer, 2), "cer": round(cer, 2), "wer_basic": round(bwer, 2), "cer_basic": round(bcer, 2),
        "normalizer": type(norm).__name__, "x_realtime": round(audio_s / asr_s, 2),
        "peak_ram_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "cpu": cpu_name(), "tinyasr_commit": subprocess.run(["git", "-C", "tinyasr", "rev-parse", "--short", "HEAD"],
                                                            capture_output=True, text=True).stdout.strip(),
    }
    with open(out_path.replace(".jsonl", "_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
