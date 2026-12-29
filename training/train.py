"""Trains the small RNNoise v0.2 model, learning from both the true answers and the
full v0.2 model. Provided as is. Needs an NVIDIA GPU, Linux, git, gcc, curl, PyTorch
and NumPy.

usage: train.py --work folder/for/data --out folder/for/models

It downloads RNNoise's public data (76 GB, needs 95 GB free), and mixes fresh training
data while it trains. The published model took about 15 hours on a T4. Files already in
the --work folder are not downloaded again.

From 60% of the way, it trains with the weights rounded as the ESP32-S3 will store them:
4 bits, or 8 in the first and last layers. Scores always use the rounded weights.
final-*.pt is the finished model, for tools/gen_weights.py. best-*.pt has the best score,
and unrounded-*.pt is the state just before rounding.

To stop early, use --hours. To carry on, run it again with --resume and the folder
holding last-*.pt.
"""
import argparse
import contextlib
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

p = argparse.ArgumentParser()
p.add_argument("--sizes", default="96x128", help="conv and GRU sizes to train, such as 64x96,96x128")
p.add_argument("--updates", type=int, default=150000)
p.add_argument("--hours", type=float, default=float("inf"))
p.add_argument("--batch", type=int, default=128)
p.add_argument("--bits", type=int, default=4, help="for the second conv layer and the GRUs")
p.add_argument("--pool", type=int, default=16000, help="sequences held in memory, 0.5 MB each")
p.add_argument("--shard", type=int, default=800, help="sequences mixed at a time")
p.add_argument("--val", type=int, default=512)
p.add_argument("--eval-every", type=int, default=1000)
p.add_argument("--work", default="/tmp/rnnoise-train")
p.add_argument("--out", default=".")
p.add_argument("--resume", help="folder")
args = p.parse_args()

URL = "https://media.xiph.org/rnnoise/"
COMMIT = "70f1d256acd4b34a572f999a05c87bf00b67730d"
FRAMES, DIM = 2000, 65 + 32 + 1  # features, true gains, voice
HELD_OUT = 700 << 20  # the end of the speech is only for validation
start = time.time()
gpus = [f"cuda:{i}" for i in range(torch.cuda.device_count())] or ["cpu"]
os.makedirs(args.work, exist_ok=True)
os.makedirs(args.out, exist_ok=True)


def at(name):
    return os.path.join(args.work, name)


def log(*words):
    print(f"[{(time.time() - start) / 60:6.1f} min]", *words, flush=True)


def run(*command, **more):
    subprocess.run(command, check=True, **more)


CHUNK = 64 << 20


def fetch(name, size, at_once=1):
    """Downloads in pieces, so that a slow or broken connection only costs one piece."""
    to = at(os.path.basename(name))
    if os.path.exists(to):
        return to

    def fetch_piece(first):
        length, piece = min(CHUNK, size - first), f"{to}.{first}"
        run("curl", "-sSfL", "--retry", "10", "--retry-all-errors", "--speed-limit", "300000", "--speed-time", "30",
            "-r", f"{first}-{first + length - 1}", "-o", piece, URL + name)
        with open(piece, "rb") as file:
            data = file.read()
        os.remove(piece)
        assert len(data) == length, "a download came back the wrong size"
        os.pwrite(out.fileno(), data, first)
        return length

    began, done = time.time(), 0
    with open(to + ".part", "wb") as out, ThreadPoolExecutor(at_once) as threads:
        jobs = [threads.submit(fetch_piece, first) for first in range(0, size, CHUNK)]
        try:
            for i, job in enumerate(jobs):
                done += job.result()
                spent = time.time() - began
                if i % 100 == 99 or done == size:
                    log(f"{os.path.basename(to)}: {done / 1e9:.1f} of {size / 1e9:.1f} GB, {done / spent / 1e6:.0f} MB/s")
        except BaseException:
            threads.shutdown(wait=False, cancel_futures=True)
            raise
    os.rename(to + ".part", to)
    return to


def unpack(name, size, ending):
    with tarfile.open(fetch(name, size), "r|*") as archive:
        for file in archive:
            if file.name.endswith(ending):
                yield os.path.basename(file.name), archive.extractfile(file).read()


def split_file(source, train, val, share=10):
    data = np.memmap(source, dtype="int16", mode="r")
    cut = len(data) - len(data) // share
    data[:cut].tofile(train)
    data[cut:].tofile(val)


def prepare():
    free = shutil.disk_usage(args.work).free
    assert os.path.exists(at("tts_speech_48k.sw")) or free > 95e9, f"needs 95 GB of disk space, but only {free / 1e9:.0f} GB is free"
    foreground = fetch("data/foreground_noise.sw", 377448000)
    background = fetch("data/background_noise_v2.sw", 1326371262)
    speech = fetch("data/tts_speech_48k.sw", 67363681190, at_once=4)
    repo = at("rnnoise")
    if not os.path.exists(repo):
        run("git", "clone", "-q", "https://github.com/xiph/rnnoise", repo)
    run("git", "-C", repo, "checkout", "-q", "-f", COMMIT)
    if not os.path.exists(f"{repo}/models/rnnoise10Ga_12.pth"):
        run("sh", "download_model.sh", cwd=repo, stdout=subprocess.DEVNULL)
    source = f"{repo}/src/dump_features.c"
    text = open(source).read()
    assert text.count("seed = getpid();") == 1
    # Process numbers repeat between runs, which would repeat the data.
    text = text.replace("seed = getpid();", 'seed = atoi(getenv("SEED"));')
    assert text.count("speech_length = ftell(f1);") == 1
    # The end of the speech is held out for validation.
    text = text.replace("speech_length = ftell(f1);", 'speech_length = atol(getenv("SPEECH_END"));')
    open(source, "w").write(text)
    files = "dump_features denoise pitch celt_lpc kiss_fft parse_lpcnet_weights rnnoise_tables"
    run("gcc", "-w", "-O3", "-march=native", "-DTRAINING", "-I../include", "-I..", "-I.",
        *(f + ".c" for f in files.split()), "-o", at("mix"), "-lm", cwd=f"{repo}/src")

    with open(at("rirs.txt"), "w") as out:
        for name, data in unpack("data/measured_rirs-v2.tar.gz", 3232953, ".f32"):
            with open(at(name), "wb") as rir:
                rir.write(data)
            out.write(at(name) + "\n")
    if not os.path.exists(at("noise_val.sw")):
        log("unpacking the noise")
        split_file(foreground, at("fg_train.sw"), at("fg_val.sw"))
        with open(at("noise_train.sw"), "wb") as most, open(at("noise_val.part"), "wb") as some:
            split_file(background, most, some)
            count = 0
            for _, data in unpack("rnnoise_contributions.tar.gz", 6756960430, ".raw"):
                (most if count % 20 else some).write(data[: len(data) & ~1])
                count += 1
                if count % 500 == 0:
                    log(count, "noise clips")
            assert count, "no noise clips found"
            log(f"{count} noise clips, {most.tell() / 1e9:.1f} GB to train on and {some.tell() / 1e9:.1f} GB held out")
        os.rename(at("noise_val.part"), at("noise_val.sw"))
    if not os.path.exists(at("speech_val.sw")):
        with open(speech, "rb") as source, open(at("speech_val.part"), "wb") as out:
            source.seek(-HELD_OUT, os.SEEK_END)
            shutil.copyfileobj(source, out)
        os.rename(at("speech_val.part"), at("speech_val.sw"))
    sys.path.insert(0, f"{repo}/torch/rnnoise")
    return speech


def mix(count, kind, seed):
    """Makes noisy speech and its answers with upstream's own code, on every CPU core."""
    path = speech if kind == "train" else at("speech_val.sw")
    end = os.path.getsize(path) - (HELD_OUT if kind == "train" else 0)
    cores = min(os.cpu_count(), count)
    jobs = []
    for i in range(cores):
        share = count // cores + (i < count % cores)
        out = at(f"{kind}{i}.f32")
        jobs.append((out, subprocess.Popen(
            [at("mix"), "-rir_list", at("rirs.txt"), path, at(f"noise_{kind}.sw"),
             at(f"fg_{kind}.sw"), out, str(share)],
            env={**os.environ, "SEED": str(seed + i), "SPEECH_END": str(end)}, stderr=subprocess.DEVNULL)))
    parts = []
    assert not any([job.wait() for _, job in jobs]), "mixing failed"
    for out, _ in jobs:
        parts.append(np.fromfile(out, dtype="float32").reshape(-1, FRAMES, DIM).astype("float16"))
        os.remove(out)
    data = np.concatenate(parts)
    assert len(data) == count and np.isfinite(data).all()
    return data


def load_model(cond, gru, device, state=None):
    from rnnoise import RNNoise
    model = RNNoise(cond_size=cond, gru_size=gru)
    if state:
        model.load_state_dict(state)
    return model.to(device)


def round_weights(w, bits):
    """Rounds to 2^bits - 1 levels. Each output gets the scale that loses least."""
    top, dims = 2 ** (bits - 1) - 1, tuple(range(1, w.dim()))
    peak = w.abs().amax(dim=dims, keepdim=True).clamp(min=1e-9)
    best, least = None, None
    for share in (1,) if bits == 8 else (1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4):
        scale = peak * share / top
        q = torch.round(w / scale).clamp(-top, top) * scale
        lost = ((q - w) ** 2).sum(dim=dims, keepdim=True)
        best, least = (q, lost) if best is None else (torch.where(lost < least, q, best), torch.minimum(lost, least))
    return best


@contextlib.contextmanager
def rounded(model, wanted=True):
    """Rounds the weights as the ESP32-S3 stores them, and puts them back after."""
    weights = [(n, w) for n, w in model.named_parameters() if w.dim() > 1] if wanted else []
    kept = [w.detach().clone() for _, w in weights]
    with torch.no_grad():
        for name, w in weights:
            w.copy_(round_weights(w, args.bits if name.startswith(("conv2", "gru")) else 8))
    yield
    with torch.no_grad():
        for (_, w), k in zip(weights, kept):
            w.copy_(k)


@torch.no_grad()
def teach(teacher, data):
    """Adds the full model's gains and voice probability to each sequence."""
    out = np.zeros((len(data), FRAMES, DIM + 33), "float16")
    out[:, :, :DIM] = data
    for i in range(0, len(data), 64):
        gain, vad, _ = teacher(torch.from_numpy(data[i : i + 64, :, :65]).to(gpus[-1]).float())
        out[i : i + 64, 3:-1, DIM:] = torch.cat([gain, vad], -1).half().cpu().numpy()
    return out


def losses(gain, vad, batch):
    """Upstream's loss, against the true answers and against the full model."""
    batch = batch[:, 3:-1]
    true_gain, true_vad = batch[..., 65:97], batch[..., 97:98]
    known = torch.clamp(true_gain + 1, max=1)  # -1 marks bands with no right answer
    target = torch.clamp(true_gain, min=0)
    target = target * torch.tanh(8 * target) ** 2
    result = []
    for g, v in ((target, true_vad), (batch[..., 98:130], batch[..., 130:131])):
        gain_loss = torch.mean((1 + 5 * true_vad) * known * (gain**0.25 - g**0.25) ** 2)
        vad_loss = torch.mean(torch.abs(2 * v - 1) * (-v * torch.log(0.01 + vad) - (1 - v) * torch.log(1.01 - vad)))
        result.append(gain_loss + 0.001 * vad_loss)
    return result


@torch.no_grad()
def evaluate(model, data, device):
    total = np.zeros(2)
    for i in range(0, len(data), 64):
        batch = torch.from_numpy(data[i : i + 64]).to(device).float()
        gain, vad, _ = model(batch[..., :65])
        total += len(batch) * np.array([x.item() for x in losses(gain, vad, batch)])
    return total / len(data)


class Pool:
    """The newest training sequences, topped up in the background."""

    def __init__(self, teacher, session):
        self.data = np.empty((args.pool, FRAMES, DIM + 33), "float16")
        self.lock, self.made, self.error, self.stop = threading.Lock(), 0, None, False
        threading.Thread(target=self.refill, args=(teacher, session), daemon=True).start()
        while self.made < min(args.pool // 4, 4 * args.batch):
            self.check()
            time.sleep(1)

    def check(self):
        if self.error:
            raise self.error

    def refill(self, teacher, session):
        failed = 0
        try:
            while not self.stop:
                # Every batch in every session gets its own seed. 1 is the validation set's.
                try:
                    data = teach(teacher, mix(args.shard, "train", 1000 + session * 100_000_000 + self.made + 100 * failed))
                except Exception:
                    failed += 1
                    if failed > 5:
                        raise
                    log("mixing failed, trying other data")
                    traceback.print_exc()
                    continue
                failed = 0
                for i in range(0, len(data), 50):
                    with self.lock:
                        for sequence in data[i : i + 50]:
                            self.data[self.made % args.pool] = sequence
                            self.made += 1
        except BaseException as error:
            self.error = error

    def batch(self, rng):
        self.check()
        with self.lock:
            return self.data[rng.integers(min(self.made, args.pool), size=args.batch)]


def write(name, content):
    path = os.path.join(args.out, name)
    torch.save(content, path + ".tmp")
    os.replace(path + ".tmp", path)


def train(size, device, saved, session, pool, val):
    cond, gru = map(int, size.split("x"))
    model = load_model(cond, gru, device, saved and saved["model"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.8, 0.98), eps=1e-8)
    # Upstream's schedule, but shrinking to nothing over the last quarter so that the model settles.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda n: min(1, max(0, args.updates - n) / (0.25 * args.updates)) / (1 + 5e-5 * n))
    step, best, round_from = 0, float("inf"), int(0.6 * args.updates)
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        step, best = saved["step"], saved["best"]
        log(size, "resumed at update", step)
    rng, hidden, running, began, first = np.random.default_rng([session, gru]), None, [], time.time(), step

    def everything():
        return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "step": step, "best": best, "session": session}

    def check():
        nonlocal best, running
        with rounded(model):
            truth, copy = map(float, evaluate(model, val, device))
            assert np.isfinite(truth), "training broke down, keeping the last good state"
            result = {"model": model.state_dict(), "cond": cond, "gru": gru, "step": step, "score": truth}
            if truth < best:
                best = truth
                write(f"best-{size}.pt", result)
            if step == args.updates:
                write(f"final-{size}.pt", result)
        write(f"last-{size}.pt", everything())
        log(f"{size} update {step}: loss {torch.stack(running).mean():.5f}, score {truth:.5f} (best {best:.5f}), against v0.2 {copy:.5f}, "
            f"{(time.time() - began) / (step - first):.3f} s each, {pool.made} sequences mixed")
        running = []

    while step < args.updates and time.time() - start < args.hours * 3600:
        batch = torch.from_numpy(pool.batch(rng)).to(device).float()
        if step == round_from:
            write(f"unrounded-{size}.pt", everything())
            log(f"{size} now training with {args.bits}-bit weights")
        with rounded(model, step >= round_from):
            gain, vad, hidden = model(batch[..., :65], hidden)
            hidden = [h.detach() for h in hidden]
            loss = sum(losses(gain, vad, batch)) / 2
            optimizer.zero_grad()
            loss.backward()
        optimizer.step()
        scheduler.step()
        step += 1
        running.append(loss.detach())
        if step % args.eval_every == 0 or step == first + 20:
            check()
    if running:
        check()
    log(size, "stopped at update", step, "of", args.updates)


def main():
    global speech
    log("running on", [torch.cuda.get_device_name(g) for g in gpus] if torch.cuda.is_available() else "no GPU")
    sizes = args.sizes.split(",")
    saved = {z: torch.load(f"{args.resume}/last-{z}.pt", map_location="cpu", weights_only=True) if args.resume else None for z in sizes}
    session = 0
    if args.resume:
        session = saved[sizes[0]]["session"] + 1
        if os.path.realpath(args.resume) != os.path.realpath(args.out):
            for kept in glob.glob(f"{args.resume}/best-*.pt") + glob.glob(f"{args.resume}/unrounded-*.pt"):
                shutil.copy(kept, args.out)
    torch.manual_seed(session)
    speech = prepare()
    log(f"data ready, session {session}, {gpus}, {os.cpu_count()} cores, {shutil.disk_usage(args.work).free >> 30} GB free")

    teacher = torch.load(at("rnnoise/models/rnnoise10Ga_12.pth"), map_location="cpu", weights_only=True)["state_dict"]
    teacher = load_model(128, 384, gpus[-1], teacher).eval()  # on the spare GPU, if there is one
    val = teach(teacher, mix(args.val, "val", 1))
    log("full v0.2 scores %.5f" % evaluate(teacher, val, gpus[-1])[0])
    pool = Pool(teacher, session)
    log("training")
    with ThreadPoolExecutor() as threads:
        jobs = [threads.submit(train, z, gpus[i % len(gpus)], saved[z], session, pool, val) for i, z in enumerate(sizes)]
        for job in jobs:
            job.result()
    pool.stop = True


main()
