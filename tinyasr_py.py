"""Minimal ctypes wrapper around libtinyasr's tinyasr_file_* API."""
import ctypes as C
import json
import subprocess
import sys

import numpy as np

SR = 16000


def load_audio(path):
    """Any audio file -> 16 kHz mono float32 in [-1, 1] (via ffmpeg)."""
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                         check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32)


class TinyASR:
    def __init__(self, lib, model, vad, lang="en", beam=0, threads=1):
        L = self.L = C.CDLL(lib)
        vp, sz, err = C.c_void_p, C.c_size_t, C.create_string_buffer(512)
        L.tinyasr_load_file.restype = vp
        L.tinyasr_load_file.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, sz]
        L.tinyasr_set_threads.argtypes = [vp, C.c_uint32]
        L.tinyasr_free.argtypes = [vp]
        L.tinyasr_file_new.restype = vp
        L.tinyasr_file_new.argtypes = [vp, C.c_char_p, C.c_uint32, C.c_char_p, sz]
        L.tinyasr_file_push.argtypes = [vp, C.POINTER(C.c_float), sz]
        L.tinyasr_file_finish.argtypes = [vp]
        L.tinyasr_file_next.restype = C.c_char_p
        L.tinyasr_file_next.argtypes = [vp]
        L.tinyasr_file_free.argtypes = [vp]
        self.m = L.tinyasr_load_file(model.encode(), vad.encode(), err, 512)
        if not self.m:
            raise RuntimeError(err.value.decode())
        L.tinyasr_set_threads(self.m, threads)
        self.lang, self.beam = lang.encode(), beam

    def transcribe(self, pcm):
        L, err = self.L, C.create_string_buffer(512)
        f = L.tinyasr_file_new(self.m, self.lang, self.beam, err, 512)
        if not f:
            raise RuntimeError(err.value.decode())
        words = []

        def drain():
            while (js := L.tinyasr_file_next(f)) is not None:
                words.extend(json.loads(js))

        pcm = np.ascontiguousarray(pcm, dtype=np.float32)
        for i in range(0, len(pcm), SR):  # push 1 s chunks
            chunk = pcm[i:i + SR]
            L.tinyasr_file_push(f, chunk.ctypes.data_as(C.POINTER(C.c_float)), len(chunk))
            drain()
        L.tinyasr_file_finish(f)
        drain()
        L.tinyasr_file_free(f)
        text = ""
        for w in words:
            text += w["text"] if (w.get("join") or not text) else " " + w["text"]
        return text

    def __del__(self):
        if getattr(self, "m", None):
            self.L.tinyasr_free(self.m)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--model", default="tinyasr/models/en-ru-uk.tzf")
    ap.add_argument("--vad", default="tinyasr/models/silero_vad.onnx")
    ap.add_argument("--lib", default="tinyasr/target/release/libtinyasr.so")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    print(TinyASR(a.lib, a.model, a.vad, a.lang, threads=a.threads).transcribe(load_audio(a.audio)))
    sys.exit(0)
