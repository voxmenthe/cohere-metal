"""Exports pinned Cohere Transcribe 2.0 Nano or full checkpoints for the Metal engine.

    export.py [--out DIR]        (default ~/.cache/cohere-metal/{nano,full})
    export.py --model-dir CohereLabs/cohere-transcribe-2.0 --out /new/full-bundle

Downloads the pinned snapshot on first use (about 0.9 GB Nano / 4.3 GB full, cached by Hugging Face).
Local snapshot directories are verified offline against the pinned loader-asset hashes.
The destination must not exist; files are staged and the loadable index is published last. Writes:
  weights.bin   every tensor the engine reads, fp16 (norm weights and the mel tables fp32), each at a 16 KiB boundary
                so the engine can map the file straight into GPU buffers
  index.json    name -> {offset, shape, dtype}, plus the config values the engine needs
  vocab.json    id -> piece, and the ids of special tokens, for the detokenizer
  alignment.json  the word timestamp head's vocabulary (its own BPE tokenizer, alignment_tokenizer/ on the Hub)
  manifest.json   source snapshot identity and SHA256 hashes of source assets and bundle files

What changes on the way (all exact up to rounding, checked by reference.py):
  - the conv module's BatchNorm folds into the depthwise convolution before it;
  - Q, K and V concatenate into one matrix per attention; gate and up into one per feed-forward;
  - the decoder's cross-attention K and V absorb the encoder->decoder projection (no bias, so the product is exact);
  - the timestamp heads' convolutions are laid out as [out, tap * in], so each runs as one matrix multiply.

Folded cross-attention K/V tensors are contiguous in layer order so Metal can bind one span of the mapped file.
Their individual index entries remain available to older readers. Timestamp heads are appended last.

Needs the packages in tools/requirements.txt.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

MODEL_ID = "CohereLabs/cohere-transcribe-2.0-nano"
REVISIONS = {
    MODEL_ID: "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8",
    "CohereLabs/cohere-transcribe-2.0": "48365bd792a8542f8a833ee468c261106a9dc80d",
}
ALIGN = 16384

# Loader asset hashes verified against the two immutable Hub revisions.
SHARED_SOURCE_SHA256 = {
    "alignment_tokenizer/tokenizer.json": "f8cc0473d6eddf38289a2084c3a12bbf211911ff95819fe5f3ee43c113bb1587",
    "alignment_tokenizer/tokenizer_config.json": "0c661b8af99274bf302673793b8e85ae90050d330a8be42cf121f61c64c75f68",
    "chat_template.jinja": "54a355aeca36937a3152140f93316847497717c68bdcbd534ec0db154812746c",
    "generation_config.json": "66f1c7bee7c16a0ec29b660a9c178693aa3aebc527b5b49491eae5485f947bf4",
    "processor_config.json": "c6b8badb39b4621af0348edf9c2fca088ff178d8b6e664933c5023ced493b773",
    "special_tokens_map.json": "d385b32b139031cd70ae6d5010b6ad47803e4e5e672418a8e2a10353eddb09bf",
    "tokenizer.json": "e1d0e811976d86979b8d4320d26b52c626b45588b1d9bb39846613bdb054fee5",
    "tokenizer_config.json": "9acb489676f6933e83f121cb0974d1f055b283dca5b7bf7c99cc647c7942abc3"
}
MODEL_SOURCE_SHA256 = {
    "CohereLabs/cohere-transcribe-2.0-nano": {
        "config.json": "257e3681520efc671c34dc065cb04efdb93cb0688ace7654ea2662e5ee506d95",
        "model.safetensors": "4b59b6cec716eb988ac7e2e519293d42c5ddd6c615f58914849508f6d2bedc14"
    },
    "CohereLabs/cohere-transcribe-2.0": {
        "config.json": "ef82fbeab78cb16d616784ca68a0b718c1fefde75bb22de1703fb7a9fa006a68",
        "model.safetensors": "fa297096a0ca09110b7d21c89a8987ed5e8bfbd377809221dd45f0da11319e30"
    }
}


def resolve_snapshot(model_dir: str, revision: str | None, cache_dir: str | None) -> tuple[Path, str, str]:
    """Resolve every asset to one supported immutable Hub snapshot, never a moving branch."""
    from huggingface_hub import snapshot_download

    local = Path(model_dir).expanduser()
    if local.is_dir():
        snapshot = local.resolve()
        config_hash = sha256(snapshot / "config.json")
        matches = [name for name, hashes in MODEL_SOURCE_SHA256.items() if hashes["config.json"] == config_hash]
        if not matches:
            raise ValueError("local config.json does not match either supported pinned snapshot")
        model_id = matches[0]
    else:
        model_id = model_dir
        if model_id not in REVISIONS:
            raise ValueError(f"unsupported model: {model_id}")
    revision = revision or REVISIONS[model_id]
    if revision != REVISIONS[model_id]:
        raise ValueError(f"unsupported revision for {model_id}: expected {REVISIONS[model_id]}")
    if not local.is_dir():
        snapshot = Path(snapshot_download(model_id, revision=revision, cache_dir=cache_dir))
    expected_assets = SHARED_SOURCE_SHA256 | MODEL_SOURCE_SHA256[model_id]
    for path in (*snapshot.iterdir(), *(snapshot / "alignment_tokenizer").iterdir()):
        name = str(path.relative_to(snapshot))
        if (path.suffix in (".json", ".safetensors", ".bin", ".jinja")
                and name not in expected_assets and name != "fp8_scales.safetensors") or name == "chat_templates":
            raise ValueError(f"unexpected loader asset in pinned snapshot: {name}")
    for name, expected in expected_assets.items():
        if sha256(snapshot / name) != expected:
            raise ValueError(f"{name} does not match {model_id}@{revision}")
    return snapshot, model_id, revision


@contextmanager
def staged_output(destination: Path) -> Iterator[Path]:
    """Publish only complete files, with the loadable index last; never replace an existing output."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temp:
        staging = Path(temp)
        yield staging
        # Reserve the destination exclusively, including against concurrent publishers.
        destination.mkdir(exist_ok=False)
        published = False
        moved: list[Path] = []
        try:
            for source in sorted(staging.iterdir(), key=lambda path: path.name == "index.json"):
                target = destination / source.name
                source.rename(target)
                moved.append(target)
            published = True
        finally:
            if not published:
                for path in moved:
                    path.unlink()
                destination.rmdir()


def permute_subsampler_projection(weight: torch.Tensor) -> torch.Tensor:
    """Preserve the projection while changing channel-first flattening to channel-last."""
    if weight.ndim != 2 or weight.shape[1] != 4096:
        raise ValueError(f"expected subsampler projection [D, 4096], got {tuple(weight.shape)}")
    rows = weight.shape[0]
    return weight.reshape(rows, 256, 16).permute(0, 2, 1).reshape(rows, 4096)


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=MODEL_ID, help="HF repo id or local snapshot directory")
    parser.add_argument("--revision", help="immutable supported revision (defaults to the pinned revision for the model)")
    parser.add_argument("--cache-dir", help="Hugging Face cache directory for a repo ID")
    parser.add_argument("--out", type=Path, help="new bundle directory (default: ~/.cache/cohere-metal/{nano,full})")
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error(f"output already exists; choose a new directory: {args.out}")
    snapshot, model_id, revision = resolve_snapshot(args.model_dir, args.revision, args.cache_dir)
    if args.out is None:
        args.out = Path.home() / ".cache/cohere-metal" / ("nano" if model_id == MODEL_ID else "full")
    if args.out.exists():
        parser.error(f"output already exists; choose a new directory: {args.out}")

    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    model, loading = AutoModelForSpeechSeq2Seq.from_pretrained(
        snapshot, dtype=torch.float32, local_files_only=True, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"checkpoint did not load exactly: {loading}")
    model.eval()
    processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
    sd = {k: v.detach().float() for k, v in model.state_dict().items()}
    enc_cfg, dec_cfg = model.config.encoder_config, model.config.decoder_config

    tensors: dict[str, tuple[np.ndarray, str]] = {}

    def put(name: str, value: torch.Tensor | np.ndarray, dtype: str = "f16") -> None:
        arr = value.numpy() if isinstance(value, torch.Tensor) else value
        arr = np.ascontiguousarray(arr.astype(np.float16 if dtype == "f16" else np.float32))
        if dtype == "f16" and not np.isfinite(arr).all():
            raise ValueError(f"{name} overflows fp16")
        tensors[name] = (arr, dtype)

    # --- mel front end (fp32 tables, taken from the feature extractor itself)
    fe = processor.feature_extractor
    put("mel.filters", fe.mel_filters.contiguous(), "f32")  # [128, 257]
    put("mel.window", torch.hann_window(fe.win_length, periodic=False), "f32")  # [400]

    # --- subsampler
    p = "model.encoder.subsampler."
    put("sub.conv0.w", sd[p + "layers.0.weight"].reshape(256, 9), "f32")
    put("sub.conv0.b", sd[p + "layers.0.bias"], "f32")
    put("sub.dw1.w", sd[p + "layers.2.weight"].reshape(256, 9), "f32")
    put("sub.dw1.b", sd[p + "layers.2.bias"], "f32")
    put("sub.pw1.w", sd[p + "layers.3.weight"].reshape(256, 256))
    put("sub.pw1.b", sd[p + "layers.3.bias"], "f32")
    put("sub.dw2.w", sd[p + "layers.5.weight"].reshape(256, 9), "f32")
    put("sub.dw2.b", sd[p + "layers.5.bias"], "f32")
    put("sub.pw2.w", sd[p + "layers.6.weight"].reshape(256, 256))
    put("sub.pw2.b", sd[p + "layers.6.bias"], "f32")
    # [D, 4096]. PyTorch flattens (channel, mel_bin) as channel * 16 + bin; the engine keeps activations channel-last,
    # so the columns are reordered to bin * 256 + channel.
    put("sub.out.w", permute_subsampler_projection(sd[p + "linear.weight"]))
    put("sub.out.b", sd[p + "linear.bias"], "f32")

    # --- encoder blocks
    for i in range(enc_cfg.num_hidden_layers):
        p = f"model.encoder.layers.{i}."
        o = f"enc.{i}."
        for ff in ("feed_forward1", "feed_forward2"):
            short = "ff1" if ff.endswith("1") else "ff2"
            put(o + short + ".gu.w", torch.cat([sd[p + ff + ".gate_proj.weight"], sd[p + ff + ".up_proj.weight"]]))
            put(o + short + ".gu.b", torch.cat([sd[p + ff + ".gate_proj.bias"], sd[p + ff + ".up_proj.bias"]]), "f32")
            put(o + short + ".down.w", sd[p + ff + ".down_proj.weight"])
            put(o + short + ".down.b", sd[p + ff + ".down_proj.bias"], "f32")
        a = p + "self_attn."
        put(o + "attn.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]))
        put(o + "attn.o.w", sd[a + "o_proj.weight"])
        put(o + "attn.o.b", sd[a + "o_proj.bias"], "f32")
        put(o + "attn.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "attn.kn", sd[a + "k_norm.weight"], "f32")
        c = p + "conv."
        put(o + "conv.pw1.w", sd[c + "pointwise_conv1.weight"][:, :, 0])
        put(o + "conv.pw1.b", sd[c + "pointwise_conv1.bias"], "f32")
        # BatchNorm (eval) folded into the depthwise conv: y = (conv(x) - mean) * g / sqrt(var + eps) + beta
        bn = model.model.encoder.layers[i].conv.norm
        scale = sd[c + "norm.weight"] / torch.sqrt(sd[c + "norm.running_var"] + bn.eps)
        put(o + "conv.dw.w", (sd[c + "depthwise_conv.weight"][:, 0, :] * scale[:, None]), "f32")  # [768, 9]
        put(o + "conv.dw.b", (sd[c + "depthwise_conv.bias"] - sd[c + "norm.running_mean"]) * scale + sd[c + "norm.bias"], "f32")
        put(o + "conv.pw2.w", sd[c + "pointwise_conv2.weight"][:, :, 0])
        put(o + "conv.pw2.b", sd[c + "pointwise_conv2.bias"], "f32")
        for n in ("norm_feed_forward1", "norm_self_att", "norm_conv", "norm_feed_forward2"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("enc.out_norm", sd["model.encoder.out_norm.weight"], "f32")

    # --- decoder
    bridge = sd["model.multi_modal_projector.linear.weight"]  # [1024, 768]
    put("dec.embed", sd["model.decoder.embed_tokens.weight"])  # [16384, 1024], also the output head (tied)
    if not torch.equal(sd["proj_out.weight"], sd["model.decoder.embed_tokens.weight"]):
        raise ValueError("output head is not tied to the embedding")
    for i in range(dec_cfg.num_hidden_layers):
        p = f"model.decoder.layers.{i}."
        o = f"dec.{i}."
        a = p + "self_attn."
        put(o + "self.qkv.w", torch.cat([sd[a + "q_proj.weight"], sd[a + "k_proj.weight"], sd[a + "v_proj.weight"]]))
        put(o + "self.o.w", sd[a + "o_proj.weight"])
        put(o + "self.qn", sd[a + "q_norm.weight"], "f32")
        put(o + "self.kn", sd[a + "k_norm.weight"], "f32")
        x = p + "encoder_attn."
        put(o + "cross.q.w", sd[x + "q_proj.weight"])
        put(o + "cross.kv.w", torch.cat([sd[x + "k_proj.weight"] @ bridge, sd[x + "v_proj.weight"] @ bridge]))  # [2048, 768]
        put(o + "cross.o.w", sd[x + "o_proj.weight"])
        put(o + "cross.qn", sd[x + "q_norm.weight"], "f32")
        put(o + "cross.kn", sd[x + "k_norm.weight"], "f32")
        put(o + "mlp.gu.w", torch.cat([sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]]))
        put(o + "mlp.down.w", sd[p + "mlp.down_proj.weight"])
        for n in ("input_layernorm", "post_attention_layernorm", "final_layernorm"):
            put(o + n, sd[p + n + ".weight"], "f32")
    put("dec.norm", sd["model.decoder.norm.weight"], "f32")

    # One contiguous matrix for all decoder layers; the individual tensors remain addressable by name.
    for layer in range(dec_cfg.num_hidden_layers):
        name = f"dec.{layer}.cross.kv.w"
        tensors[name] = tensors.pop(name)

    # --- word timestamp heads (README, Word timestamps): appended last
    head_cfg = model.config.alignment_head_config
    a = "alignment_head."
    ctc = sd[a + f"word_timestamp_head.{head_cfg.word_timestamp_layer}.weight"]  # [classes, 768, 1]
    # the word timestamp head's classes are the alignment tokenizer's ids; its word-start marker alone is the blank
    align_tok = processor.alignment_tokenizer
    blank_id = align_tok.convert_tokens_to_ids(processor.word_start_token)
    if head_cfg.hidden_act != "gelu" or ctc.shape[0] != head_cfg.vocab_size or blank_id != head_cfg.vocab_size - 1:
        raise ValueError("unexpected word timestamp head: the engine expects GELU and the blank as the last class")
    bpe = json.loads(align_tok.backend_tokenizer.to_str())["model"]
    if bpe["type"] != "BPE" or not bpe["byte_fallback"] or bpe.get("continuing_subword_prefix") or bpe.get("end_of_word_suffix"):
        raise ValueError("the alignment tokenizer is not the plain byte-fallback BPE the engine implements")
    put("align.ctc.w", ctc[:, :, 0])
    put("align.ctc.b", sd[a + f"word_timestamp_head.{head_cfg.word_timestamp_layer}.bias"], "f32")
    p = a + "projector."
    put("align.proj.enc.w", sd[p + "encoder_projection.weight"])  # [256, 768]
    put("align.proj.enc.b", sd[p + "encoder_projection.bias"], "f32")
    put("align.proj.sub", sd[p + "subframe_embeddings"], "f32")  # [8, 256]
    mel = sd[p + "mel_projection.weight"]  # [256, 128 mel bins, 5 taps] -> [256, tap * 128 + bin]
    put("align.proj.mel.w", mel.permute(0, 2, 1).reshape(mel.shape[0], -1))
    put("align.proj.mel.b", sd[p + "mel_projection.bias"], "f32")
    for i in range(len(head_cfg.word_boundary_dilations)):
        p = a + f"word_boundary_head.blocks.{i}."
        o = f"align.wb.{i}."
        put(o + "norm.w", sd[p + "norm.weight"], "f32")
        put(o + "norm.b", sd[p + "norm.bias"], "f32")
        conv = sd[p + "conv.weight"]  # [256, 256 in, 5 taps] -> [256, tap * 256 + in]
        put(o + "conv.w", conv.permute(0, 2, 1).reshape(conv.shape[0], -1))
        put(o + "conv.b", sd[p + "conv.bias"], "f32")
        put(o + "pw.w", sd[p + "pointwise_conv.weight"][:, :, 0])
        put(o + "pw.b", sd[p + "pointwise_conv.bias"], "f32")
    put("align.cls.w", sd[a + "word_boundary_head.classifier.weight"][:, :, 0], "f32")  # [2, 256]
    put("align.cls.b", sd[a + "word_boundary_head.classifier.bias"], "f32")

    with staged_output(args.out) as output:
        index: dict[str, dict] = {}
        offset = 0
        with (output / "weights.bin").open("wb") as fh:
            for name, (arr, dtype) in tensors.items():
                pad = (-offset) % ALIGN
                fh.write(b"\0" * pad)
                offset += pad
                index[name] = {"offset": offset, "shape": list(arr.shape), "dtype": dtype}
                fh.write(arr.tobytes())
                offset += arr.nbytes
            fh.write(b"\0" * ((-offset) % ALIGN))

        tok = processor.tokenizer
        languages = ("ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh")
        prompts: dict[str, dict[str, list[int]]] = {}
        for lang in (*languages, "auto"):
            req_lang = None if lang == "auto" else lang
            prompts[lang] = {}
            for mode in ("verbatim", "clean"):
                ids = processor.apply_transcription_request(
                    np.zeros(16000, np.float32), language=req_lang, transcript_mode=mode
                )
                prompts[lang][mode] = ids["decoder_input_ids"][0].tolist()
        config = {
            "model": model_id,
            "revision": revision,
            "mel": {"n_fft": fe.n_fft, "hop": fe.hop_length, "win": fe.win_length, "bins": fe.feature_size,
                    "preemphasis": fe.preemphasis, "log_guard": 2.0**-24, "norm_eps": 1e-5,
                    "max_clip_s": fe.max_audio_clip_s, "overlap_s": fe.overlap_chunk_second,
                    "min_energy_window": fe.min_energy_window_samples},
            "encoder": {"layers": enc_cfg.num_hidden_layers, "dim": enc_cfg.hidden_size, "heads": enc_cfg.num_attention_heads,
                        "ffn": enc_cfg.intermediate_size, "conv_kernel": enc_cfg.conv_kernel_size,
                        "eps": enc_cfg.rms_norm_eps, "rope_theta": enc_cfg.rope_parameters["rope_theta"]},
            "decoder": {"layers": dec_cfg.num_hidden_layers, "dim": dec_cfg.hidden_size, "heads": dec_cfg.num_attention_heads,
                        "kv_heads": dec_cfg.num_key_value_heads, "head_dim": dec_cfg.head_dim, "ffn": dec_cfg.intermediate_size,
                        "vocab": dec_cfg.vocab_size, "eps": dec_cfg.rms_norm_eps,
                        "rope_theta": dec_cfg.rope_parameters["rope_theta"], "max_positions": dec_cfg.max_position_embeddings},
            "eos": model.config.eos_token_id,
            "max_length": model.generation_config.max_length,
            "prompts": prompts,
            "align": {"ctc_layer": head_cfg.word_timestamp_layer, "boundary_layer": head_cfg.word_boundary_layer,
                      "classes": head_cfg.vocab_size, "blank": blank_id, "hidden": head_cfg.hidden_size,
                      "kernel": head_cfg.kernel_size, "dilations": list(head_cfg.word_boundary_dilations),
                      "act": head_cfg.hidden_act, "norm_eps": model.alignment_head.word_boundary_head.blocks[0].norm.eps,
                      "subsampling": processor.subsampling_factor, "window": processor.word_boundary_window_frames,
                      "penalty": processor.word_boundary_penalty, "min_duration": processor.word_boundary_min_duration_frames},
        }
        (output / "index.json").write_text(json.dumps({"config": config, "tensors": index}, indent=1))

        vocab = tok.convert_ids_to_tokens(list(range(dec_cfg.vocab_size)))
        special = sorted(set(tok.all_special_ids) | {t.id for t in []} | set(tok.added_tokens_decoder.keys()))
        (output / "vocab.json").write_text(json.dumps({"pieces": vocab, "special": special}, ensure_ascii=False))
        merges = [m if isinstance(m, list) else m.split(" ") for m in bpe["merges"]]
        (output / "alignment.json").write_text(json.dumps({"vocab": bpe["vocab"], "merges": merges, "unk": bpe["unk_token"],
                                                             "blank": blank_id}, ensure_ascii=False))
        source_files = sorted(
            path for path in snapshot.rglob("*")
            if path.is_file() and path.suffix in (".json", ".safetensors", ".jinja")
        )
        manifest = {
            "model": model_id, "revision": revision,
            "source_sha256": {str(path.relative_to(snapshot)): sha256(path) for path in source_files},
            "bundle_sha256": {name: sha256(output / name) for name in
                              ("weights.bin", "index.json", "vocab.json", "alignment.json")},
        }
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {len(tensors)} tensors, {offset / 2**20:.1f} MiB, to {args.out}")


if __name__ == "__main__":
    main()
