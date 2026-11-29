"""Soak a running server: many requests in a row, sampling its memory, to show growth with use.

Sends `--requests` requests one at a time, with texts of mixed lengths (single words up to a few
sentences, some with paralinguistic tags) and a weighted mix of voices, mostly to
/v1/audio/speech and a share to /tts. Every `--sample-every` requests it reads /api/model-info's
`runtime` and `worker` sections (the process's RSS, CUDA memory, voice cache, worker deaths) and
writes a row to a TSV. After the run it fits a line to RSS against request count, from
`--warmup` on, and fails if RSS grew by more than `--max-growth-mib`.

Uses only the standard library.

  python benchmarks/soak.py [--url URL] [--requests 2000] [--sample-every 50] [--warmup 100]
                            [--voices Abigail.wav,Connor.wav,Jade.wav] [--tts-share 0.1]
                            [--seed 1] [--out soak.tsv] [--max-growth-mib 64]

TTS_BASE_URL sets the default URL (http://127.0.0.1:8004). TTS_API_KEY, if set, is sent as
`Authorization: Bearer <key>`. Needs a server with the `runtime` section in /api/model-info.
Exit status: 0 pass, 1 growth over the limit, 2 a request failed or the worker died.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request

SHORT = ["Hi.", "Okay.", "Yes.", "No.", "Sure.", "Done.", "Got it.", "Thanks!", "One sec.", "Hmm."]
PHRASES = [
    "Your build finished.", "The kettle is ready.", "Two new messages.", "Lights are off now.",
    "It's raining outside.", "Timer's done.", "I'll remind you later.", "The door is locked.",
    "That's a good question.", "Let me check on that.",
]
SENTENCES = [
    "Morning! It's going to rain around noon, so grab a jacket.",
    "The garage door has been open for twenty minutes. Want me to close it?",
    "Okay, I added oat milk and eggs to the grocery list.",
    "Honestly? I think that's a great idea. [chuckle] Let's try it tonight.",
    "Someone is at the front door. It looks like a delivery, and they left a box on the porch.",
    "[sigh] The train is running late again, about fifteen minutes behind schedule.",
    "Two tests failed in the scheduler package, and the rest passed. Want the details?",
    "Ha! [laugh] That's the third time today the cat has knocked something off the shelf.",
]


def make_text(rng):
    r = rng.random()
    if r < 0.3:
        return rng.choice(SHORT)
    if r < 0.8:
        return rng.choice(PHRASES)
    if r < 0.95:
        return rng.choice(SENTENCES)
    return " ".join(rng.sample(SENTENCES, 3))  # a long, chunked input


def parse_voices(spec):
    voices, weights = [], []
    for part in spec.split(","):
        name, _, w = part.strip().partition(":")
        voices.append(name)
        weights.append(float(w or 1))
    return voices, weights


def fit_slope(xs, ys):
    """Least-squares slope of ys against xs."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=os.environ.get("TTS_BASE_URL", "http://127.0.0.1:8004"))
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=100, help="requests before the growth fit")
    ap.add_argument("--voices", default="Abigail.wav,Connor.wav,Jade.wav",
                    help="comma-separated voice[:weight]")
    ap.add_argument("--tts-share", type=float, default=0.1, help="share of requests to /tts")
    ap.add_argument("--seed", type=int, default=1, help="seeds the request mix, not synthesis")
    ap.add_argument("--out", default="soak.tsv")
    ap.add_argument("--max-growth-mib", type=float, default=64.0)
    a = ap.parse_args()

    base = a.url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("TTS_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    rng = random.Random(a.seed)
    voices, weights = parse_voices(a.voices)

    def model_info():
        with urllib.request.urlopen(base + "/api/model-info", timeout=10) as r:
            return json.loads(r.read())

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers,
                                     method="POST")
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    info = model_info()
    if not info.get("loaded") or "runtime" not in info:
        sys.exit("the server's model isn't loaded, or its model-info has no runtime section")

    columns = ["n", "t_s", "rss_mib", "server_rss_mib", "cuda_alloc_mib", "cuda_reserved_mib",
               "voice_cache", "worker_alive", "worker_deaths", "mean_wall_s", "mean_rtf"]
    samples = []
    out = open(a.out, "w")
    out.write("\t".join(columns) + "\n")

    def mib(v):
        return round(v / 2**20, 1) if v is not None else ""

    def sample(n, t0, walls, rtfs):
        i = model_info()
        rt, wk = i.get("runtime") or {}, i.get("worker") or {}
        row = {
            "n": n, "t_s": round(time.perf_counter() - t0, 1),
            "rss_mib": mib(rt.get("rss_bytes")), "server_rss_mib": mib(wk.get("server_rss_bytes")),
            "cuda_alloc_mib": mib(rt.get("cuda_allocated_bytes")),
            "cuda_reserved_mib": mib(rt.get("cuda_reserved_bytes")),
            "voice_cache": rt.get("voice_cache_entries", ""), "worker_alive": wk.get("alive", ""),
            "worker_deaths": wk.get("deaths", ""),
            "mean_wall_s": round(sum(walls) / len(walls), 3) if walls else "",
            "mean_rtf": round(sum(rtfs) / len(rtfs), 3) if rtfs else "",
        }
        out.write("\t".join(str(row[c]) for c in columns) + "\n")
        out.flush()
        samples.append(row)
        print("  ".join(f"{c}={row[c]}" for c in columns), flush=True)
        return row

    t0 = time.perf_counter()
    sample(0, t0, [], [])
    walls, rtfs = [], []
    failed = None
    for n in range(1, a.requests + 1):
        text, voice = make_text(rng), rng.choices(voices, weights)[0]
        start = time.perf_counter()
        try:
            if rng.random() < a.tts_share:
                data = post("/tts", {"text": text, "voice_mode": "predefined",
                                     "predefined_voice_id": voice, "output_format": "wav",
                                     "split_text": True})
            else:
                data = post("/v1/audio/speech", {"model": "chatterbox", "input": text,
                                                 "voice": voice, "response_format": "wav"})
        except (urllib.error.URLError, OSError) as e:
            failed = f"request {n} ({voice}, {len(text)} chars) failed: {e}"
            break
        wall = time.perf_counter() - start
        audio_s = max(len(data) - 44, 0) / (2 * 24000)  # 16-bit mono WAV at 24 kHz
        walls.append(wall)
        if audio_s:
            rtfs.append(wall / audio_s)
        if n % a.sample_every == 0 or n == a.requests:
            row = sample(n, t0, walls, rtfs)
            walls, rtfs = [], []
            if row["worker_alive"] is False:
                failed = f"the worker is not alive after request {n}"
                break
    if failed:
        print(failed, file=sys.stderr)
        sample(n, t0, walls, rtfs)
    out.close()

    fit = [s for s in samples if s["n"] >= a.warmup and s["rss_mib"] != ""]
    if len(fit) >= 2:
        slope = fit_slope([s["n"] for s in fit], [s["rss_mib"] for s in fit])
        growth = fit[-1]["rss_mib"] - fit[0]["rss_mib"]
        print(f"RSS from request {fit[0]['n']} to {fit[-1]['n']}: {fit[0]['rss_mib']} -> "
              f"{fit[-1]['rss_mib']} MiB ({growth:+.1f}), slope {slope * 1000:+.1f} MiB per 1000 "
              f"requests; peak {max(s['rss_mib'] for s in samples if s['rss_mib'] != '')} MiB")
    else:
        growth = 0.0
        print("too few samples after the warm-up to fit growth", file=sys.stderr)
    if failed:
        sys.exit(2)
    if growth > a.max_growth_mib:
        print(f"FAIL: RSS grew {growth:.1f} MiB, over the {a.max_growth_mib} MiB limit")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
