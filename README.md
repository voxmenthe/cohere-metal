# cohere-metal

Run [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (2.15B) or [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) on Apple Silicon with Swift and Metal. The GPU path needs neither PyTorch, Core ML, MLX nor AV at runtime. Pick a model by selecting its exported folder; both use the same CLI and Swift API.

This is an unofficial port and isn't affiliated with Cohere. Cohere Labs made the model and released it under Apache 2.0.

## Upstream Nano results

These are the upstream Nano measurements, not full-model or M2 Ultra results. LibriSpeech test-clean: 2,620 clips, 5.4 hours of read English speech. Measured on a MacBook Pro (M5 Pro, 24 GB, macOS 27.2) that was also running other apps. Each clip is timed from samples in memory to finished text, one clip at a time, with no batching.

| Engine | WER | Speed (RTFx) | Per clip (median) | Per clip (p95) |
|---|---|---|---|---|
| **cohere-metal** (this repo, 4-bit decoder) | **1.77%** | **397x** | **16.1 ms** | **34.0 ms** |
| cohere-metal, 8-bit decoder | 1.77% | 351x | 18.1 ms | 40.2 ms |
| Cohere's PyTorch code (transformers on the GPU via MPS, bf16) | 1.78% | 67x | 92.3 ms | 232 ms |
| Parakeet TDT 0.6B v2 (FluidAudio's Core ML port, CPU + Neural Engine) | 2.00% | 165x | 41.7 ms | 69.0 ms |

Clean mode, which drops fillers and false starts, scores 1.82% on Metal and 1.83% on PyTorch, at 399x and 62x real time.

The Metal engine and Cohere's code wrote word-for-word the same text on 2,465 of the 2,620 clips (94%). The other 155 differ. The two use different number formats (fp16 and 4-bit here, bf16 there), and on a close call between two words that can tip the choice either way.

Parakeet's model card reports 1.69% on this set, using NVIDIA's own code and normalizer. The 2.00% here comes from FluidAudio's Core ML port, scored with the same normalizer as every other row. A repeat run of Metal and Parakeet landed within 3% of these speeds.

- **WER**: word error rate, where lower is better. References and transcripts both go through Whisper's English normalizer, the one the Open ASR Leaderboard uses, here without its British-to-American spelling map.
- **RTFx**: seconds of audio transcribed per second of compute, where higher is better.
- **Per clip**: the median and 95th-percentile time for one clip. The median clip is 5.8 s long, and the longest is 35 s (59 ms with `cohere-metal bench`).
- **Versions**: transformers 5.27.0.dev0, torch 2.15.0, FluidAudio 0.17.7.

On this LibriSpeech run the 4-bit Nano decoder scored the same as the 8-bit one and ran 13% faster; this does not imply identical tokens or accuracy on other recordings.

Run `bench/librispeech.sh --pytorch` to reproduce all of this on your own Mac.

## Quick start

Use macOS 26 or later on Apple Silicon with a Metal 4 SDK. The GPU release also builds with the Apple command line tools (Swift 6.4.2 on the M2 Ultra). Python and PyTorch are only needed for export and the reference checker.

```bash
git clone --branch transcribe-2-framework https://github.com/voxmenthe/cohere-metal && cd cohere-metal

# 1. Export to a new folder once; keep existing bundles intact.
python3 -m venv .venv && .venv/bin/pip install -r tools/requirements.txt
.venv/bin/python tools/export.py                   # Nano: ~/.cache/cohere-metal/nano
FULL_EXPORT="$HOME/.cache/cohere-metal/full"
.venv/bin/python tools/export.py --model-dir CohereLabs/cohere-transcribe-2.0 --out "$FULL_EXPORT"

# 2. Build once. The stock CLI can transcribe with either model.
swift build -c release
.build/release/cohere-metal transcribe recording.m4a
COHERE_METAL_DIR="$FULL_EXPORT" COHERE_METAL_INT4=none .build/release/cohere-metal transcribe --verbatim recording.m4a
```

The CLI reads anything macOS can decode, including wav, m4a, mp3, flac and aiff. Recordings longer than 35 s are split at their quietest points, the same way Cohere's own code does it. Use `--verbatim` to keep fillers and false starts, and `--timing` to see where the time goes.

Export pins: Nano `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`; full `48365bd792a8542f8a833ee468c261106a9dc80d`. The new bundles include a SHA-256 manifest and map approximately 871 MiB or 4,113 MiB, respectively. First-use pipeline compilation, disk cache state, and decoder repacking affect load time separately from transcription. `COHERE_METAL_INT4=none` selects int8 for all decoder roles; `all` selects int4.

## Use it from Swift

```swift
// Package.swift
.package(url: "https://github.com/voxmenthe/cohere-metal", branch: "transcribe-2-framework")
// target dependency: .product(name: "CohereMetal", package: "cohere-metal")

import CohereMetal

let engine = try Engine()                                   // loads ~/.cache/cohere-metal/nano
let (text, timing) = try engine.transcribe(samples)         // 16 kHz mono Float samples in [-1, 1)
let full = try Engine(folder: fullExportURL, int4: [])      // all-int8 decoder
let raw = try full.transcribeDetailed(samples, mode: .verbatim, policy: .rawSingleAttempt)
for window in raw.windows {
    print(window.sampleRange, window.tokenCount, window.stopReason.rawValue, window.text)
}
```

An `Engine` handles one transcription at a time. Make one when your app starts and keep it. For repeatable builds, pin the commit you tested with SwiftPM's `revision:` requirement.

The text API uses the guarded policy: it skips silence and may replace a looping or capped window with smaller attempts. The detailed API retains those attempts, including their timings and rejection status. Its raw policy makes one attempt per sufficiently long window without silence suppression or retry. Ranges are contiguous, in input-sample coordinates; an input shorter than two mel frames reports `insufficient_audio`. Token counts exclude the prompt and include EOS when emitted. An EOS on the last permitted token is not a length-limit hit. The 512-position capacity includes the prompt (506 new tokens for English verbatim).

## Word timestamps

Nano only: the full model rejects timestamp requests rather than using Nano-specific heads. Nano times every word itself, at 10 ms resolution, with two small heads on the encoder: a CTC head that finds each word, and a boundary head that places its start and end. They read the same encoder pass that transcribes, so there's no second model and no second pass.

```bash
.build/release/cohere-metal transcribe --timestamps meeting.m4a   # JSON: {"text", "words": [{"text", "start", "end"}, ...]}
.build/release/cohere-metal transcribe --srt meeting.m4a          # or --vtt: subtitles from the word times
```

```swift
let result = try engine.transcribe(samples, timestamps: true)
for word in result.words { print(word.text, word.start, word.end) }  // seconds from the start of the audio
```

The times match Cohere's own code (transformers' `align_word_timestamps`), in fp32. On 52 LibriSpeech clips (2,198 words, from 2 s to 107 s, three of them long enough to be split into chunks), the engine's starts and ends differ from transformers' by **0.02 ms on average**: 4,366 of 4,372 land on the very same 10 ms frame, and the other six are one or two frames away. (The comparison pairs the words both transcripts share; 45 of the 52 transcripts are word for word the same, and the rest differ by a word or so, as fp16 and fp32 can.) The engine ports transformers' alignment step by step, and each step gives the Python's answers exactly: the heads' tokenizer on 157,368 words, torchaudio's forced alignment and the boundary placement on 2,000 random cases each, ties included. Words made only of punctuation get no time, as in transformers.

Timing every word costs **about 5% more time** (4 to 6% across five paired runs, each clip timed with and without in turn): 341x real time becomes 322x on LibriSpeech test-clean. The heads add about 2 ms of GPU time to a 35 s chunk (3%), and aligning the words takes about 0.4 ms of CPU per clip. With timestamps off the engine does no extra work, and the transcripts are identical either way (all 2,620 clips).

To reproduce: `bench/timestamps_ref.py` writes transformers' times for the test clips, `cohere-metal eval --manifest bench/data/ts-manifest.jsonl --out t.jsonl --timestamps` writes the engine's, `bench/timestamps_score.py` compares them, and `cohere-metal tsbench --manifest bench/data/manifest.jsonl` measures the cost.

With the [Neural Engine encoder](#the-neural-engine-encoder) on, a call that asks for timestamps encodes on the GPU, because the heads read two of the GPU encoder's layers.

The timestamps need a bundle exported by this version of `tools/export.py`, which adds the heads at the end of `weights.bin`. Older bundles still transcribe; asking them for timestamps says to export again.

## How it gets its speed

The model has two halves: an encoder that reads the whole clip at once, and a decoder that writes the text one token at a time.

- **Features on the GPU.** The mel spectrogram is computed by a kernel, so audio goes to the GPU once and stays there.
- **Encoder on the matrix units.** Multiplies across the whole sequence use Metal 4 tensor ops, which run on the GPU's matrix hardware. The bias, activation and residual add are done on the result while it is still in registers, so nothing makes an extra trip through memory. The encoder stays in fp16.
- **Decoder at 4 bits.** Generating each token means reading every decoder weight, so the decoder is limited by memory bandwidth. Its matrices are re-packed to 4-bit groups when the model loads, which reads 37% fewer bytes per token than int8 at the same accuracy. The matrix-vector kernels keep many loads in flight.
- **Two independent windows share int8 weight reads on M2 Ultra.** With the GPU backend, all-int8 decoder and default row choices, adjacent windows share decoder matrix reads. Each keeps its own attention caches, tokens and end condition; an odd last window runs alone. The extra buffers are allocated only when a pair is needed (21.7 MiB Nano; 43.4 MiB full). Quantized int4 and mixed-role decoders remain serial.
- **The CPU never holds up the GPU.** Decoder steps are queued well ahead. The next token is chosen on the GPU, and the position and end-of-text flag live there too. The CPU only checks between batches of steps whether the text has ended.
- **Mapped weights.** A new export stores the decoder’s folded cross-attention matrices next to one another. The merged multiply reads that span directly; older noncontiguous bundles take a one-time copy. This avoids allocating 12 MiB (Nano) or 40 MiB (full) at startup. Decoder quantization and the small converted tables still allocate memory.
- **Exact folds at export.** BatchNorm folds into the convolution before it. Q, K and V become one matrix. The cross-attention keys and values absorb the encoder-to-decoder projection. Each of these is exact up to rounding.

`cohere-metal profile <audio>` shows GPU time per kernel.

### Latency after idle

Apple GPUs lower their clocks after a few seconds of idle. The first clip after a pause can take 47 to 180 ms instead of 15 ms (`cohere-metal idlebench`). For dictation, call `engine.keepWarm()` every 200 ms while the person is speaking. It runs the model on a second of silence (`transcribe` itself skips silent audio), which keeps the clocks up, so the real transcription is fast when they stop talking (19 to 24 ms in the same test).

## The Neural Engine encoder

Nano’s encoder can run on the Neural Engine instead of the GPU, through Core ML. The full model supports the GPU encoder only. The decoder stays on the GPU. This is opt-in, and the GPU stays the default, because on an M5 Pro the Neural Engine is a little slower:

- **Same accuracy.** On LibriSpeech test-clean it scores 1.83% against the GPU's 1.82%, and writes the same text on 2,561 of the 2,620 clips. The rest are close calls between two words that tip the other way.
- **About 20% slower overall.** LibriSpeech runs at about 80% of the GPU's speed, and a 10-second clip takes about 32 ms instead of 25 ms.
- **The same or a little faster on long recordings.** Audio over 35 s is cut into chunks, and the Neural Engine encodes the next chunk while the GPU decodes this one. An 87-second recording takes about 160 ms instead of 170 ms.
- **Less power.** The GPU and Neural Engine together used about 25% less energy per hour of audio. That's small in absolute terms: about 0.05 Wh per hour of audio either way.
- **A slow first start.** The first time a Mac loads the model, macOS compiles it for the Neural Engine, which takes a few minutes (3 to 6 in our tests). The GPU encoder transcribes in the meantime, so nothing waits. macOS keeps the compiled model, and later starts take a few seconds, but it may drop it when memory runs short.

Export the Core ML model once, after the main export. It takes about 17 minutes on an M5 Pro and writes 730 MB to `~/.cache/cohere-metal/nano` (a 366 MB package and the 367 MB compiled copy the engine reads). It needs coremltools 9.0, on top of the main export's requirements.

```bash
.venv/bin/pip install -r tools/requirements-coreml.txt
.venv/bin/python tools/export_coreml.py
```

Then turn it on with `COHERE_METAL_ENCODER=ane` in the CLI, or from Swift:

```swift
let engine = try Engine(encoder: .neuralEngine)   // loads encoder.mlmodelc in the background
try engine.waitForNeuralEngine()                  // optional: block until it's ready (clips use the GPU until then)
```

## Checking it's the same model

`tools/reference.py check <wav>` runs a plain fp32 PyTorch forward pass over the exported weights and compares its tokens with Cohere's own implementation. Use `--model-folder DIR --mode verbatim check CLIP.wav` to choose a bundle and prompt. Use 16 kHz mono PCM16, with no filtering. The checker turns dither off, compares token IDs per window, and exits nonzero on disagreement. `dump CLIP.wav OUT.npz` writes intermediate arrays, including the merged cross-attention and last decoder layer. For an old Nano bundle that did not record a SHA, pass the pinned publisher directory with `--snapshot`. The LibriSpeech table above compares the **upstream Nano** engine with Cohere's code on 2,620 clips.

## Limits

- **Languages.** The export builds prompts for all 14 of the model's languages and `auto` (`--language de`, or `language: "de"` in Swift). Accuracy is measured on English only; German, French and Japanese were spot-checked. Word timestamps split words at spaces, so they work for every language but Chinese and Japanese, which transformers times token by token.
- **Timestamps for its own transcripts only.** The model can also time a transcript you already have (forced alignment); the engine doesn't offer that yet.
- **No streaming.** It transcribes whole clips. At these speeds you can re-run on the growing clip if you want live text.
- **Device tuning.** The M2 Ultra uses measured encoder tiles for the two supported models. Other devices retain upstream tile choices. Upstream Nano benchmark results on an M5 Pro should not be extrapolated to the full model.

## Layout

```
Sources/CohereMetal/    the engine: Engine.swift (the passes), Kernels.metal (every GPU kernel), Model.swift (weights);
                        word timestamps in AlignmentHeads.swift + Alignment.metal (GPU) and WordTimes.swift (CPU)
Sources/cohere-metal/   the CLI
tools/export.py         Hugging Face model -> weights.bin + index.json + vocab.json + alignment.json
tools/reference.py      fp32 PyTorch reference over the exported weights
tools/export_coreml.py  the optional Neural Engine encoder -> encoder.mlmodelc (see "The Neural Engine encoder")
bench/                  LibriSpeech download, runners and scoring
```

## License

The code is under the MIT License. The model weights are Cohere's, under Apache 2.0. See the [model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).
