"""Plain fp32 PyTorch forward pass over the exported weights: the spec the Metal engine is checked against.

    reference.py check <wav>...          same tokens as Cohere's own code? (dither off on both sides)
    reference.py dump <wav> <out.npz>    intermediate tensors, to compare with the Metal engine stage by stage
    reference.py stats <manifest>        largest activation per stage over a manifest (fp16 headroom)

Reads COHERE_METAL_DIR or --model-folder. Publisher uses the bundle’s immutable revision.
CPU fp32 arithmetic over exported fp16/fp32 weights, not unrounded source weights.
Prints token ids and numbers only, never text.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REVISIONS = {
    "CohereLabs/cohere-transcribe-2.0-nano": "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
    "CohereLabs/cohere-transcribe-2.0": "48365bd792a8542f8a833ee468c261106a9dc80d",
}

DIR = Path(os.environ.get("COHERE_METAL_DIR", Path.home() / ".cache/cohere-metal/nano"))


class Weights:
    def __init__(self, folder: Path = DIR) -> None:
        meta = json.loads((folder / "index.json").read_text())
        self.config = meta["config"]
        raw = np.memmap(folder / "weights.bin", dtype=np.uint8, mode="r")
        self.t: dict[str, torch.Tensor] = {}
        for name, e in meta["tensors"].items():
            dt = {"f16": np.float16, "f32": np.float32}[e["dtype"]]
            n = int(np.prod(e["shape"]))
            arr = np.frombuffer(raw, dtype=dt, count=n, offset=e["offset"]).reshape(e["shape"])
            self.t[name] = torch.from_numpy(arr.astype(np.float32))

    def __getitem__(self, k: str) -> torch.Tensor:
        return self.t[k]


def read_wav(path: str) -> np.ndarray:
    with wave.open(path, "rb") as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getcomptype()) != (1, 2, 16000, "NONE"):
            raise ValueError("expected uncompressed mono PCM16 16000 Hz WAV")
        frames = w.getnframes()
        raw = w.readframes(frames)
        if frames < 320 or len(raw) != frames * 2:
            raise ValueError("WAV must contain at least 320 samples and all declared frames")
        pcm = np.frombuffer(raw, dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def mel(W: Weights, audio: np.ndarray) -> torch.Tensor:
    c = W.config["mel"]
    x = torch.from_numpy(audio.astype(np.float32))
    x = torch.cat([x[:1], x[1:] - c["preemphasis"] * x[:-1]])
    stft = torch.stft(x, c["n_fft"], hop_length=c["hop"], win_length=c["win"], window=W["mel.window"],
                      return_complex=True, pad_mode="constant")
    power = stft.real**2 + stft.imag**2  # [257, frames]
    m = torch.log(W["mel.filters"] @ power + c["log_guard"])  # [128, frames]
    n = (len(audio) + c["n_fft"] // 2 * 2 - c["n_fft"]) // c["hop"]
    m = m[:, :n].T  # [n, 128]  (the extractor's mask keeps the first n frames)
    mean = m.mean(0, keepdim=True)
    std = torch.sqrt(((m - mean) ** 2).sum(0, keepdim=True) / (n - 1))
    return (m - mean) / (std + c["norm_eps"])


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    d = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
    f = pos[:, None].float() * inv[None]
    cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def encoder(W: Weights, feats: torch.Tensor, record: dict | None = None) -> torch.Tensor:
    c = W.config["encoder"]
    D, H, eps = c["dim"], c["heads"], c["eps"]
    hd = D // H
    x = feats[None, None]  # [1,1,T,128]
    x = F.silu(F.conv2d(x, W["sub.conv0.w"].reshape(256, 1, 3, 3), W["sub.conv0.b"], stride=2, padding=1))
    for k in ("1", "2"):
        x = F.conv2d(x, W[f"sub.dw{k}.w"].reshape(256, 1, 3, 3), W[f"sub.dw{k}.b"], stride=2, padding=1, groups=256)
        x = F.silu(F.conv2d(x, W[f"sub.pw{k}.w"].reshape(256, 256, 1, 1), W[f"sub.pw{k}.b"]))
    T = x.shape[2]
    x = x[0].permute(1, 2, 0).reshape(T, -1)  # [T, 16*256], channel-last like the engine (export reorders sub.out.w)
    x = x @ W["sub.out.w"].T + W["sub.out.b"]
    if record is not None:
        record["sub"] = x.clone()
    pos = torch.arange(T)
    for i in range(c["layers"]):
        o = f"enc.{i}."
        for ff in ("ff1",):
            h = rms(x, W[o + "norm_feed_forward1"], eps) @ W[o + "ff1.gu.w"].T + W[o + "ff1.gu.b"]
            g, u = h.chunk(2, -1)
            x = x + 0.5 * ((F.silu(g) * u) @ W[o + "ff1.down.w"].T + W[o + "ff1.down.b"])
        h = rms(x, W[o + "norm_self_att"], eps) @ W[o + "attn.qkv.w"].T
        q, k, v = (t.reshape(T, H, hd).transpose(0, 1) for t in h.chunk(3, -1))
        q = rope(rms(q, W[o + "attn.qn"], eps), pos, c["rope_theta"])
        k = rope(rms(k, W[o + "attn.kn"], eps), pos, c["rope_theta"])
        a = torch.softmax(q @ k.transpose(1, 2) / hd**0.5, -1) @ v
        x = x + a.transpose(0, 1).reshape(T, D) @ W[o + "attn.o.w"].T + W[o + "attn.o.b"]
        h = rms(x, W[o + "norm_conv"], eps) @ W[o + "conv.pw1.w"].T + W[o + "conv.pw1.b"]
        g = h[:, :D] * torch.sigmoid(h[:, D:])  # GLU over channels
        g = F.conv1d(g.T[None], W[o + "conv.dw.w"][:, None, :], W[o + "conv.dw.b"], padding=4, groups=D)[0].T
        x = x + F.silu(g) @ W[o + "conv.pw2.w"].T + W[o + "conv.pw2.b"]
        h = rms(x, W[o + "norm_feed_forward2"], eps) @ W[o + "ff2.gu.w"].T + W[o + "ff2.gu.b"]
        g, u = h.chunk(2, -1)
        x = x + 0.5 * ((F.silu(g) * u) @ W[o + "ff2.down.w"].T + W[o + "ff2.down.b"])
        if record is not None:
            record[f"enc{i}"] = x.clone()
    return rms(x, W["enc.out_norm"], eps)


def decode(W: Weights, enc: torch.Tensor, prompt: list[int], record: dict | None = None) -> list[int]:
    validate_total_budget(W.config["max_length"], prompt)
    c = W.config["decoder"]
    D, H, KV, hd, eps = c["dim"], c["heads"], c["kv_heads"], c["head_dim"], c["eps"]
    L, S = c["layers"], enc.shape[0]
    cross = []
    for i in range(L):
        kv = enc @ W[f"dec.{i}.cross.kv.w"].T
        k, v = (t.reshape(S, H, hd).transpose(0, 1) for t in kv.chunk(2, -1))
        cross.append((rms(k, W[f"dec.{i}.cross.kn"], eps), v))
        if record is not None:
            record[f"cross{i}.kv"] = kv.clone()
            record[f"cross{i}.k"] = cross[-1][0].clone()
            record[f"cross{i}.v"] = v.clone()
    cache_k = [torch.zeros(KV, 0, hd) for _ in range(L)]
    cache_v = [torch.zeros(KV, 0, hd) for _ in range(L)]
    tokens = list(prompt)
    step_in = torch.tensor(prompt)
    pos0 = 0
    while True:
        n = len(step_in)
        x = W["dec.embed"][step_in]
        pos = torch.arange(pos0, pos0 + n)
        for i in range(L):
            o = f"dec.{i}."
            h = rms(x, W[o + "input_layernorm"], eps) @ W[o + "self.qkv.w"].T
            q, k, v = h.split([H * hd, KV * hd, KV * hd], -1)
            q = rope(rms(q.reshape(n, H, hd).transpose(0, 1), W[o + "self.qn"], eps), pos, c["rope_theta"])
            k = rope(rms(k.reshape(n, KV, hd).transpose(0, 1), W[o + "self.kn"], eps), pos, c["rope_theta"])
            v = v.reshape(n, KV, hd).transpose(0, 1)
            cache_k[i] = torch.cat([cache_k[i], k], 1)
            cache_v[i] = torch.cat([cache_v[i], v], 1)
            kk = cache_k[i].repeat_interleave(H // KV, 0)
            vv = cache_v[i].repeat_interleave(H // KV, 0)
            s = q @ kk.transpose(1, 2) / hd**0.5
            total = kk.shape[1]
            mask = torch.arange(total)[None, :] > (torch.arange(n)[:, None] + pos0)
            s = s.masked_fill(mask[None], float("-inf"))
            a = torch.softmax(s, -1) @ vv
            x = x + a.transpose(0, 1).reshape(n, H * hd) @ W[o + "self.o.w"].T
            q = rms((rms(x, W[o + "post_attention_layernorm"], eps) @ W[o + "cross.q.w"].T).reshape(n, H, hd).transpose(0, 1),
                    W[o + "cross.qn"], eps)
            ck, cv = cross[i]
            a = torch.softmax(q @ ck.transpose(1, 2) / hd**0.5, -1) @ cv
            x = x + a.transpose(0, 1).reshape(n, H * hd) @ W[o + "cross.o.w"].T
            h = rms(x, W[o + "final_layernorm"], eps) @ W[o + "mlp.gu.w"].T
            g, u = h.chunk(2, -1)
            x = x + (F.silu(g) * u) @ W[o + "mlp.down.w"].T
        if record is not None:
            record[f"decoder_last.step{len(tokens) - len(prompt)}"] = x.clone()
        logits = rms(x[-1:], W["dec.norm"], eps) @ W["dec.embed"].T
        if record is not None and "logits0" not in record:
            record["logits0"] = logits[0].clone()
        if record is not None:
            record[f"logits.step{len(tokens) - len(prompt)}"] = logits[0].clone()
        nxt = int(logits[0].argmax())
        tokens.append(nxt)
        if nxt == W.config["eos"] or len(tokens) >= W.config["max_length"]:
            return tokens
        pos0 += n
        step_in = torch.tensor([nxt])


def prompt_ids(config: dict, mode: str, language: str = "en") -> list[int]:
    prompts = config["prompts"]
    if mode in prompts:  # Legacy English-only exports.
        if language != "en":
            raise ValueError("legacy flat prompts support English only")
        return prompts[mode]
    return prompts[language][mode]


def transcribe_ids(W: Weights, audio: np.ndarray, mode: str = "clean", record: dict | None = None,
                   language: str = "en") -> list[int]:
    feats = mel(W, audio)
    if record is not None:
        record["mel"] = feats.clone()
    enc = encoder(W, feats, record)
    if record is not None:
        record["enc"] = enc.clone()
    return decode(W, enc, prompt_ids(W.config, mode, language), record)


def split_ranges(audio: np.ndarray, config: dict) -> list[tuple[int, int]]:
    """Publisher/engine quiet-boundary splitter; no skipping, retries or overlap."""
    c = config["mel"]
    chunk, context = round(c["max_clip_s"] * 16000), round(c["overlap_s"] * 16000)
    win = c["min_energy_window"]
    ranges = []
    start = 0
    while start < len(audio):
        end = min(start + chunk, len(audio))
        if end < len(audio):
            search = max(start, end - context)
            if end - search <= win:
                end = (search + end) // 2
            else:
                offsets = range(search, end - win, win)
                end = min(offsets, key=lambda i: float(np.mean(audio[i:i + win] ** 2)))
            end = max(start + 1, end)
        ranges.append((start, end))
        start = end
    return ranges


def validate_total_budget(max_length: int, prompt: list[int]) -> None:
    if not prompt or len(prompt) >= max_length:
        raise ValueError("total sequence budget must exceed the nonempty prompt length")


def publisher_identity(config: dict, snapshot: Path | None) -> tuple[str, str]:
    model = config["model"]
    if model not in REVISIONS:
        raise ValueError("unsupported publisher model")
    expected = REVISIONS[model]
    revision = config["revision"]
    if snapshot is not None:
        path = snapshot.expanduser().resolve()
        repo = "models--" + model.replace("/", "--")
        if path.parent.name != "snapshots" or path.parent.parent.name != repo or path.name != expected:
            raise ValueError("snapshot must be the known model's pinned Hub cache snapshot")
    if revision != expected:
        legacy = (model == "CohereLabs/cohere-transcribe-2.0-nano"
                  and revision == "cohere-transcribe-2.0-nano"
                  and "clean" in config["prompts"] and "verbatim" in config["prompts"])
        if snapshot is None or not legacy:
            raise ValueError("bundle revision must be pinned; historical Nano requires an explicit pinned snapshot")
    return model, expected


class Publisher:
    def __init__(self, config: dict, snapshot: Path | None = None) -> None:
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        self.model_id, self.revision = publisher_identity(config, snapshot)
        source = str(snapshot.expanduser()) if snapshot else self.model_id
        kwargs = {"local_files_only": True} if snapshot else {"revision": self.revision}
        self.processor = AutoProcessor.from_pretrained(source, **kwargs)
        self.processor.feature_extractor.dither = 0.0
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(source, dtype=torch.float32, **kwargs).eval().cpu()
        if self.model.config.encoder_config.hidden_size != config["encoder"]["dim"]:
            raise ValueError("publisher encoder width differs from bundle")
        if self.model.config.decoder_config.num_hidden_layers != config["decoder"]["layers"]:
            raise ValueError("publisher decoder depth differs from bundle")

    def ids(self, audio: np.ndarray, config: dict, mode: str, language: str) -> list[int]:
        inputs = self.processor.apply_transcription_request(
            audio, language=None if language == "auto" else language, transcript_mode=mode)
        if inputs["decoder_input_ids"][0].tolist() != prompt_ids(config, mode, language):
            raise ValueError("publisher prompt differs from bundle")
        validate_total_budget(config["max_length"], inputs["decoder_input_ids"][0].tolist())
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_length=config["max_length"], max_new_tokens=None, do_sample=False)
        return out[0].tolist()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-folder", type=Path, default=DIR)
    parser.add_argument("--snapshot", type=Path, help="known pinned Hub cache snapshot; required for historical unpinned Nano metadata")
    parser.add_argument("--mode", choices=("clean", "verbatim"), default="clean")
    parser.add_argument("--language", default="en")
    parser.add_argument("--threads", type=int, default=8)
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check")
    check.add_argument("wav", nargs="+")
    check.add_argument("--json", type=Path)
    dump = sub.add_parser("dump")
    dump.add_argument("wav")
    dump.add_argument("out", type=Path)
    stats = sub.add_parser("stats")
    stats.add_argument("manifest", type=Path)
    stats.add_argument("limit", nargs="?", type=int)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_grad_enabled(False)
    W = Weights(args.model_folder)
    if args.command == "check":
        publisher = Publisher(W.config, args.snapshot)
        identity = {"model": W.config["model"], "revision": W.config["revision"],
                    "publisher": {"model": publisher.model_id, "revision": publisher.revision},
                    "max_length": W.config["max_length"], "mode": args.mode, "dither": 0}
        print(json.dumps(identity), flush=True)
        results = []
        for path in args.wav:
            audio = read_wav(path)
            ranges = split_ranges(audio, W.config)
            publisher_chunks = publisher.processor.feature_extractor._split_audio_chunks_energy(torch.from_numpy(audio))
            if [b - a for a, b in ranges] != [len(c) for c in publisher_chunks]:
                raise ValueError("window boundaries differ from publisher")
            for window, (start, end) in enumerate(ranges):
                ours = transcribe_ids(W, audio[start:end], args.mode, language=args.language)
                theirs = publisher.ids(audio[start:end], W.config, args.mode, args.language)
                result = {"wav": str(path), "window": window, "start": start, "end": end,
                          "match": ours == theirs, "export_ids": ours, "publisher_ids": theirs}
                results.append(result)
                print(json.dumps(result), flush=True)
        if args.json:
            args.json.write_text(json.dumps({**identity, "windows": results}, indent=2))
        return 0 if all(r["match"] for r in results) else 1
    if args.command == "dump":
        audio = read_wav(args.wav)
        arrays = {}
        ranges = split_ranges(audio, W.config)
        for window, (start, end) in enumerate(ranges):
            rec = {}
            ids = transcribe_ids(W, audio[start:end], args.mode, rec, args.language)
            prefix = "" if len(ranges) == 1 else f"window{window}."
            arrays[prefix + "range"] = np.array([start, end])
            arrays[prefix + "ids"] = np.array(ids)
            arrays.update({prefix + k: v.numpy() for k, v in rec.items()})
        np.savez(args.out, **arrays)
        print(f"dumped {len(arrays)} named arrays to {args.out}")
    else:
        peaks: dict[str, float] = {}
        for line in args.manifest.read_text().splitlines()[:args.limit]:
            audio = read_wav(json.loads(line)["wav"])
            for start, end in split_ranges(audio, W.config):
                rec = {}
                transcribe_ids(W, audio[start:end], args.mode, rec, args.language)
                for k, v in rec.items():
                    peaks[k] = max(peaks.get(k, 0.0), float(v.abs().max()))
        print(json.dumps(peaks, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
