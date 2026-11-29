"""Soak a running server with many requests and watch its memory, to show growth with use.

Run it inside the server's container: it reads the RSS of the TTS process from /proc (the worker
with TTS_WORKER_PROCESS=1, else the server). It sends `--requests` requests one at a time, with
texts of mixed lengths (single words to a few sentences, some with paralinguistic tags) and the
given voices, mostly to /v1/audio/speech and a share to /tts. Every `--sample-every` requests it
writes a row to a TSV and checks /api/health. After the run it fits a line to RSS against the
request count from `--warmup` on, and fails if the fitted growth exceeds `--max-growth-mib`.

Uses only the standard library.

  python benchmarks/soak.py [--url URL] [--requests 2000] [--sample-every 50] [--warmup 200]
                            [--voices Abigail.wav,Connor.wav,Jade.wav] [--tts-share 0.1]
                            [--seed 1] [--out soak.tsv] [--max-growth-mib 64]

TTS_BASE_URL sets the default URL (http://127.0.0.1:8004). TTS_API_KEY, if set, is sent as
`Authorization: Bearer <key>`. Exit status: 0 pass, 1 growth over the limit, 2 a request or health
check failed, or no RSS could be read.
"""
import argparse
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
import wave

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


def tts_rss_mib():
    worker = server = None
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read()
            with open(f"/proc/{pid}/status") as f:
                rss = next(int(l.split()[1]) / 1024 for l in f if l.startswith("VmRSS:"))
        except (OSError, StopIteration):
            continue
        if b"multiprocessing.spawn" in cmd:
            worker = rss
        elif b"server.py" in cmd:
            server = rss
    return worker if worker is not None else server


def fit_slope(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default=os.environ.get("TTS_BASE_URL", "http://127.0.0.1:8004"))
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--sample-every", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=200, help="requests before the growth fit")
    ap.add_argument("--voices", default="Abigail.wav,Connor.wav,Jade.wav")
    ap.add_argument("--tts-share", type=float, default=0.1, help="share of requests to /tts")
    ap.add_argument("--seed", type=int, default=1, help="seeds the request mix, not synthesis")
    ap.add_argument("--out", default="soak.tsv")
    ap.add_argument("--max-growth-mib", type=float, default=64.0)
    a = ap.parse_args()
    if a.sample_every < 1:
        ap.error("--sample-every must be at least 1")

    base = a.url.rstrip("/")
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("TTS_API_KEY", "").strip()
    if key:
        headers["Authorization"] = f"Bearer {key}"
    rng = random.Random(a.seed)
    voices = [v.strip() for v in a.voices.split(",")]

    def post(path, body):
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers,
                                     method="POST")
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.read()

    def healthy():
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=10) as r:
                return r.status == 200, json.loads(r.read()).get("detail", "")
        except urllib.error.HTTPError as e:
            return False, e.read().decode(errors="replace")
        except (urllib.error.URLError, OSError) as e:
            return False, str(e)

    if tts_rss_mib() is None:
        sys.exit("no TTS process found in /proc: run this inside the server's container")

    samples, walls, rtfs, failed = [], [], [], None
    t0 = time.perf_counter()
    with open(a.out, "w") as out:
        out.write("n\tt_s\trss_mib\tmean_wall_s\tmean_rtf\n")
        for n in range(1, a.requests + 1):
            text, voice = make_text(rng), rng.choice(voices)
            start = time.perf_counter()
            try:
                if rng.random() < a.tts_share:
                    data = post("/tts", {"text": text, "voice_mode": "predefined",
                                         "predefined_voice_id": voice, "output_format": "wav",
                                         "split_text": True})
                else:
                    data = post("/v1/audio/speech", {"model": "chatterbox", "input": text,
                                                     "voice": voice, "response_format": "wav"})
                with wave.open(io.BytesIO(data)) as w:
                    audio_s = w.getnframes() / w.getframerate()
            except (urllib.error.URLError, OSError, wave.Error) as e:
                failed = f"request {n} ({voice}, {len(text)} chars) failed: {e}"
                break
            wall = time.perf_counter() - start
            walls.append(wall)
            if audio_s:
                rtfs.append(wall / audio_s)
            if n % a.sample_every == 0 or n == a.requests:
                rss = tts_rss_mib()
                row = (n, round(time.perf_counter() - t0, 1), round(rss, 1) if rss else "",
                       round(sum(walls) / len(walls), 3), round(sum(rtfs) / len(rtfs), 3) if rtfs else "")
                out.write("\t".join(map(str, row)) + "\n")
                out.flush()
                print("  ".join(f"{k}={v}" for k, v in zip(("n", "t_s", "rss_mib", "mean_wall_s", "mean_rtf"), row)),
                      flush=True)
                if rss:
                    samples.append((n, rss))
                walls, rtfs = [], []
                ok, detail = healthy()
                if not ok:
                    failed = f"health check failed after request {n}: {detail}"
                    break

    if failed:
        print(failed, file=sys.stderr)
        sys.exit(2)
    fit = [(n, r) for n, r in samples if n >= a.warmup]
    if len(fit) < 2:
        print("too few RSS samples after the warm-up to fit growth", file=sys.stderr)
        sys.exit(2)
    slope = fit_slope([n for n, _ in fit], [r for _, r in fit])
    growth = slope * (fit[-1][0] - fit[0][0])
    print(f"RSS from request {fit[0][0]} to {fit[-1][0]}: {fit[0][1]:.0f} -> {fit[-1][1]:.0f} MiB, "
          f"fitted growth {growth:+.1f} MiB ({slope * 1000:+.1f} per 1000 requests)")
    if growth > a.max_growth_mib:
        print(f"FAIL: fitted growth {growth:.1f} MiB is over the {a.max_growth_mib} MiB limit")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
