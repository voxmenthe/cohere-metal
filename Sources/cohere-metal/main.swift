import AVFoundation
import CohereMetal
import Foundation

let usage = """
cohere-metal: Cohere Transcribe 2.0 and Nano on the Mac's GPU.

  cohere-metal transcribe [--language <code>|auto] [--verbatim] [--timing] [--timestamps | --srt | --vtt] <audio>...
      Prints the transcript of each file (any format macOS can read: wav, m4a, mp3, flac, ...).
      --language selects any of the 14 Cohere languages (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh) or auto (default: en).
      --verbatim keeps fillers and false starts; the default is clean text.
      --timestamps prints JSON instead: {"text", "words": [{"text", "start", "end"}, ...]}, times in seconds.
      --srt and --vtt print subtitles made from the word times.
  cohere-metal eval --manifest m.jsonl --out r.jsonl [--language <code>|auto] [--verbatim] [--timestamps]
      Transcribes every clip in a manifest ({"id", "wav"} per line) and writes {"id", "hyp", "proc_s"} per line,
      plus r.jsonl.meta.json. Used by bench/librispeech.sh. --timestamps adds "words": [[text, start, end], ...].
  cohere-metal bench <audio> [n]       times n runs of one file (default 20); --timestamps times them with word times
  cohere-metal profile <audio>         GPU time per kernel (one compute pass each, so slower than a real run)
  cohere-metal tsbench --manifest m.jsonl   time with and without --timestamps, clip by clip, alternating

Developer probe: gemmbench [--model nano|full] [--window short|typical|near35|partial]
    [--role subsample|ff-up|ff-down|qkv|conv-gate|attn-out|cross-kv|sub-conv]
    [--epi 0...5] [--iterations 48] [--validate-only] [--bias yes|no] [--json <path>]
    One shape per invocation; defaults nano/typical/ff-up. M=38/138/438/33 encoder rows.
    Epilogues: 0 half store, 1 SwiGLU, 2 GLU, 3 SiLU, 4 scaled residual, 5 float store.
Other developer probes: gemvbench, stepbench [cfg...], idlebench <audio> [gap s] [n] (see main.swift).
The model is read from ~/.cache/cohere-metal/nano, or $COHERE_METAL_DIR (make it with tools/export.py).
COHERE_METAL_ENCODER=ane runs the encoder on the Neural Engine (make encoder.mlmodelc with tools/export_coreml.py).
It loads in the background; transcribe uses the GPU encoder until then, and the other commands wait for it.
"""

/// Reads any audio file macOS can decode as 16 kHz mono float samples.
func readAudio(_ path: String) throws -> [Float] {
    let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let target = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
    guard let converter = AVAudioConverter(from: file.processingFormat, to: target) else {
        throw NSError(domain: "audio", code: 1, userInfo: [NSLocalizedDescriptionKey: "cannot convert \(path) to 16 kHz mono"])
    }
    converter.downmix = true  // mix every channel into the mono output; the default keeps only the first
    let inCapacity: AVAudioFrameCount = 1 << 16
    let input = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: inCapacity)!
    var samples: [Float] = []
    samples.reserveCapacity(Int(Double(file.length) * 16000 / file.processingFormat.sampleRate) + 16)
    var finished = false
    var readError: Error?
    while true {
        let out = AVAudioPCMBuffer(pcmFormat: target, frameCapacity: inCapacity)!
        var error: NSError?
        let status = converter.convert(to: out, error: &error) { _, outStatus in
            if finished { outStatus.pointee = .endOfStream; return nil }
            do {
                try file.read(into: input, frameCount: inCapacity)
            } catch {
                // AVAudioFile reports the end of the file by throwing, and which error it throws varies by macOS version
                // (kAudioFileEndOfFileError, or a bare nil-error on macOS 27). So an error before the last frame is a
                // real read or decode failure; one at the end is just the end.
                if file.framePosition < file.length { readError = error }
                finished = true; outStatus.pointee = .endOfStream; return nil
            }
            if input.frameLength == 0 { finished = true; outStatus.pointee = .endOfStream; return nil }
            outStatus.pointee = .haveData
            return input
        }
        if let readError { throw readError }
        if let error { throw error }
        if out.frameLength > 0 { samples.append(contentsOf: UnsafeBufferPointer(start: out.floatChannelData![0], count: Int(out.frameLength))) }
        if status == .endOfStream || status == .error { break }
    }
    return samples
}

func option(_ name: String, in args: [String]) -> String? {
    guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
    return args[i + 1]
}

func chipName() -> String {
    var size = 0
    sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
    var buf = [CChar](repeating: 0, count: max(size, 1))
    sysctlbyname("machdep.cpu.brand_string", &buf, &size, nil, 0)
    return String(cString: buf)
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
    exit(2)
}

let args = Array(CommandLine.arguments.dropFirst())
let mode: Engine.Mode = args.contains("--verbatim") ? .verbatim : .clean
let language: String = (option("--language", in: args) ?? option("-l", in: args) ?? "en").lowercased()
let subtitles = args.contains("--srt") ? "srt" : args.contains("--vtt") ? "vtt" : nil
let timestamps = args.contains("--timestamps") || subtitles != nil
// COHERE_METAL_INT4: decoder roles kept at 4 bits ("all", the default; "none" for an all-int8 decoder; or a comma list
// of Engine.Role names). The encoder always runs in fp16.
let int4: Set<Engine.Role> = {
    let v = ProcessInfo.processInfo.environment["COHERE_METAL_INT4"] ?? "all"
    if v == "all" { return Set(Engine.Role.allCases) }
    return Set(v.split(separator: ",").compactMap { Engine.Role(rawValue: String($0)) })
}()

// COHERE_METAL_ENCODER: "gpu" (the default) or "ane", the encoder through Core ML on the Neural Engine.
let encoderBackend: Engine.EncoderBackend = {
    let v = ProcessInfo.processInfo.environment["COHERE_METAL_ENCODER"] ?? "gpu"
    guard let b = Engine.EncoderBackend(rawValue: v) else { fail("COHERE_METAL_ENCODER must be gpu or ane, not \(v)") }
    return b
}()

/// The engine with its Neural Engine encoder (if any) loaded, so timings measure that path. Prints the load times;
/// `load` is the engine's, `ready` until the Neural Engine encoder has loaded too.
func loadedEngine() throws -> (engine: Engine, load: Double, ready: Double) {
    let t0 = Date()
    let engine = try Engine(int4: int4, encoder: encoderBackend)
    let load = Date().timeIntervalSince(t0)
    print(String(format: "model loaded in %.2f s", load))
    try engine.waitForNeuralEngine()
    let ready = Date().timeIntervalSince(t0)
    if encoderBackend == .neuralEngine { print(String(format: "Neural Engine encoder ready after %.2f s", ready)) }
    return (engine, load, ready)
}

do {
    switch args.first {
    case "transcribe":
        var files: [String] = []
        var idx = 1
        while idx < args.count {
            let a = args[idx]
            if a == "--language" || a == "-l" {
                idx += 2
                continue
            }
            if !a.hasPrefix("-") { files.append(a) }
            idx += 1
        }
        if files.isEmpty { fail(usage) }
        let engine = try Engine(int4: int4, encoder: encoderBackend)
        for path in files {
            let audio = try readAudio(path)
            let result = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
            let t = result.timing
            if let subtitles {
                print(Subtitles.render(result.words, format: subtitles), terminator: "")
            } else if timestamps {
                var json: [String: Any] = ["text": result.text,
                                           "words": result.words.map { ["text": $0.text, "start": $0.start, "end": $0.end] }]
                if files.count > 1 { json["file"] = path }
                if let error = result.alignmentError { json["alignment_error"] = error }
                let data = try JSONSerialization.data(withJSONObject: json, options: files.count > 1 ? [.sortedKeys] : [.prettyPrinted, .sortedKeys])
                print(String(decoding: data, as: UTF8.self))
            } else {
                print(files.count > 1 ? "\(path): \(result.text)" : result.text)
            }
            if args.contains("--timing") {
                fail0(String(format: "  %.1f s of audio in %.1f ms (encoder GPU %.1f, decoder %.1f; %d tokens)",
                             Double(audio.count) / 16000, (t.total + result.alignSeconds) * 1000, t.encoder * 1000,
                             t.decoder * 1000, t.tokens) + (timestamps ? String(format: "; aligning words %.2f ms", result.alignSeconds * 1000) : ""))
            }
        }

    case "bench":
        guard args.count > 1 else { fail(usage) }
        let engine = try loadedEngine().engine
        let audio = try readAudio(args[1])
        let n = args.count > 2 ? Int(args[2]) ?? 20 : 20
        _ = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
        var totals: [Double] = []
        var last = Engine.Timing()
        for _ in 0..<n {
            let result = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
            totals.append(result.timing.total + result.alignSeconds)
            last = result.timing
        }
        totals.sort()
        print(String(format: "%.1f s of audio: p50 %.2f ms, min %.2f ms (encoder %.2f, decoder %.2f; %d tokens, %d steps)",
                     Double(audio.count) / 16000, totals[n / 2] * 1000, totals[0] * 1000, last.encoder * 1000,
                     last.decoder * 1000, last.tokens, last.steps))

    case "eval":
        guard let manifest = option("--manifest", in: args), let outPath = option("--out", in: args) else { fail(usage) }
        let (engine, loadS, readyS) = try loadedEngine()
        let clips = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").compactMap {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]
        }
        if let first = clips.first, let wav = first["wav"] as? String {  // warm-up
            _ = try? engine.transcribe(try readAudio(wav), mode: mode, language: language, timestamps: timestamps)
        }
        FileManager.default.createFile(atPath: outPath, contents: nil)
        let out = try FileHandle(forWritingTo: URL(fileURLWithPath: outPath))
        var failed = 0
        var audioS = 0.0, procS = 0.0
        for (n, clip) in clips.enumerated() {
            let id = clip["id"] as? String ?? ""
            let clipLang = (option("--language", in: args) != nil || option("-l", in: args) != nil)
                ? language : ((clip["lang"] as? String)?.lowercased() ?? language)
            var row: [String: Any] = ["id": id, "lang": clipLang]
            do {
                let audio = try readAudio(clip["wav"] as? String ?? "")
                let start = DispatchTime.now().uptimeNanoseconds
                let result = try engine.transcribe(audio, mode: mode, language: clipLang, timestamps: timestamps)
                let s = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
                row["hyp"] = result.text
                if timestamps {
                    row["words"] = result.words.map { [$0.text, $0.start, $0.end] as [Any] }
                    if let error = result.alignmentError { row["alignment_error"] = error }
                }
                row["proc_s"] = s
                row["dur"] = Double(audio.count) / 16000
                audioS += Double(audio.count) / 16000
                procS += s
            } catch {
                failed += 1
                row["error"] = String(describing: error)
            }
            out.write(try JSONSerialization.data(withJSONObject: row))
            out.write("\n".data(using: .utf8)!)
            if (n + 1) % 100 == 0 || n + 1 == clips.count { print("\(n + 1)/\(clips.count) done") }
        }
        try out.close()
        let meta: [String: Any] = [
            "engine": "cohere-metal", "model": engine.model.config.model, "mode": mode.rawValue, "language": language, "timestamps": timestamps,
            "encoder": encoderBackend.rawValue,
            "int4": int4.count == Engine.Role.allCases.count ? "all" : int4.map(\.rawValue).sorted().joined(separator: ","),
            "load_s": loadS, "ready_s": readyS, "clips": clips.count, "failed": failed, "audio_s": audioS, "proc_s": procS,
            "chip": chipName(), "macos": ProcessInfo.processInfo.operatingSystemVersionString,
            "timing": "wall clock around Engine.transcribe on 16 kHz samples in memory (features + GPU + detokenize)",
        ]
        try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: outPath + ".meta.json"))
        print(String(format: "%.0f s of audio in %.1f s: %.0fx real time", audioS, procS, audioS / max(procS, 1e-9)))

    case "profile":
        guard args.count > 1 else { fail(usage) }
        let engine = try loadedEngine().engine
        let audio = try readAudio(args[1])
        _ = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
        _ = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps)
        guard let profiler = Profiler(device: engine.device) else { fail("no GPU timestamps on this device") }
        engine.profiler = profiler
        let t = try engine.transcribe(audio, mode: mode, language: language, timestamps: timestamps).timing
        let rows = profiler.report()
        let total = rows.reduce(0) { $0 + $1.1 }
        print(String(format: "%.1f s audio, %d tokens: GPU busy %.2f ms (profiled run, wall %.2f ms)", Double(audio.count) / 16000, t.tokens,
                     total / 1000, t.total * 1000))
        for (name, us, n) in rows.prefix(30) {
            print(String(format: "  %-34@ %8.1f µs  %5.1f%%  x%d", name as NSString, us, us / total * 100, n))
        }

    case "tsbench":
        // tsbench --manifest m.jsonl: what word timestamps cost. Each clip runs without and with them back to back, the
        // order alternating, so drift in the GPU's clocks or in other load falls on both alike.
        guard let manifest = option("--manifest", in: args) else { fail(usage) }
        let engine = try Engine(int4: int4)
        let clips = try String(contentsOfFile: manifest, encoding: .utf8).split(separator: "\n").compactMap {
            (try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any])?["wav"] as? String
        }
        _ = try engine.transcribe(try readAudio(clips[0]), mode: mode, timestamps: true)  // warm-up, and the heads made
        var off = 0.0, on = 0.0, align = 0.0, audioS = 0.0
        func timed(_ audio: [Float], _ ts: Bool) throws -> Double {
            let start = DispatchTime.now().uptimeNanoseconds
            let result = try engine.transcribe(audio, mode: mode, timestamps: ts)
            if ts { align += result.alignSeconds }
            return Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
        }
        for (n, wav) in clips.enumerated() {
            let audio = try readAudio(wav)
            audioS += Double(audio.count) / 16000
            if n % 2 == 0 { off += try timed(audio, false); on += try timed(audio, true) }
            else { on += try timed(audio, true); off += try timed(audio, false) }
        }
        print(String(format: "%d clips, %.0f s of audio: without timestamps %.0fx real time (%.2f s), with %.0fx (%.2f s, of which "
                     + "%.2f s aligning on the CPU): %+.1f%% time", clips.count, audioS, audioS / off, off, audioS / on, on, align,
                     (on / off - 1) * 100))

    case "gemmbench":
        let model = option("--model", in: args) ?? "nano"
        let window = option("--window", in: args) ?? "typical"
        let role = option("--role", in: args) ?? "ff-up"
        guard ["nano", "full"].contains(model), ["short", "typical", "near35", "partial"].contains(window),
              let iterations = Int(option("--iterations", in: args) ?? "48"), iterations > 0 else { fail("invalid gemmbench model, window or iterations; see help") }
        let D = model == "nano" ? 768 : 1280
        let F = 3 * D, M = ["short": 38, "typical": 138, "near35": 438, "partial": 33][window]!
        let shapes: [String: (Int, Int, Int32)] = ["subsample": (D, 4096, 5), "ff-up": (F, D, 1),
            "ff-down": (D, F, 4), "qkv": (3 * D, D, 0), "conv-gate": (D, D, 2),
            "attn-out": (D, D, 4), "cross-kv": (model == "nano" ? 8192 : 16384, D, 0), "sub-conv": (256, 256, 3)]
        guard let shape = shapes[role] else { fail("invalid gemmbench role; see help") }
        let epi = option("--epi", in: args).flatMap(Int32.init) ?? shape.2
        if option("--epi", in: args) != nil && option("--epi", in: args).flatMap(Int32.init) == nil { fail("--epi must be 0...5") }
        let bias = option("--bias", in: args) ?? (["qkv", "cross-kv"].contains(role) ? "no" : "yes")
        guard ["yes", "no"].contains(bias) else { fail("--bias must be yes or no") }
        let gpu = try GPU()
        print("GPU=\(gpu.device.name) model=\(model) window=\(window) role=\(role)")
        try GemmProbe.run(gpu: gpu, M: role == "sub-conv" ? M * 16 : M, N: shape.0, K: shape.1,
                          epi: epi, iterations: iterations, validateOnly: args.contains("--validate-only"), hasBias: bias == "yes", jsonPath: option("--json", in: args))

    case "gemvbench":
        // Times the int8 matrix-vector kernel (decoder) for each rows-per-simdgroup.
        let gpu = try GPU()
        for (N, K, paired) in [(1024, 1024, false), (2048, 1024, false), (3072, 1024, true), (1024, 3072, false), (16384, 1024, false), (32768, 1024, false), (98304, 1024, false)] {
            try GemvProbe.run(gpu: gpu, N: N, K: K, paired: paired)
        }

    case "stepbench":
        // stepbench [config...]: GPU time per decoder step. Each config is "<int4 roles, all or none>/<role=rows,...>";
        // rounds are interleaved and the best kept.
        let configs = args.count > 1 ? Array(args.dropFirst()) : ["none/", "all/"]
        let engines = try configs.map { c -> Engine in
            let parts = c.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
            let four: Set<Engine.Role> = parts[0] == "all" ? Set(Engine.Role.allCases)
                : Set(parts[0].split(separator: ",").compactMap { Engine.Role(rawValue: String($0)) })
            var rows: [Engine.Role: Int] = [:]
            for kv in (parts.count > 1 ? parts[1] : "").split(separator: ",") {
                let p = kv.split(separator: "=")
                if p.count == 2, let r = Engine.Role(rawValue: String(p[0])), let n = Int(p[1]) { rows[r] = n }
            }
            return try Engine(int4: four, rows: rows)
        }
        var best = [Double](repeating: .infinity, count: engines.count), idle = best
        for _ in 0..<8 {
            for (i, e) in engines.enumerated() {
                best[i] = min(best[i], try e.stepCost(steps: 60, S: 138, idle: false))
                idle[i] = min(idle[i], try e.stepCost(steps: 60, S: 138, idle: true))
            }
        }
        for (i, c) in configs.enumerated() {
            print(String(format: "%-40@ step %.1f µs (idle %.1f µs)", c as NSString, best[i] * 1000, idle[i] * 1000))
        }

    case "idlebench":
        // idlebench <audio> [gap s] [n]: one run after each idle gap. The GPU lowers its clocks after a few idle seconds,
        // so the first run after a pause is slower. COHERE_HEARTBEAT=<ms> calls keepWarm() (the model on 1 s of silence)
        // that often during the gap, which keeps the clocks up (see README, "Latency after idle").
        guard args.count > 1 else { fail(usage) }
        let engine = try loadedEngine().engine
        let audio = try readAudio(args[1])
        let gap = args.count > 2 ? Double(args[2]) ?? 5 : 5
        let n = args.count > 3 ? Int(args[3]) ?? 6 : 6
        _ = try engine.transcribe(audio)
        let beat = Double(ProcessInfo.processInfo.environment["COHERE_HEARTBEAT"] ?? "0")! / 1000
        for _ in 0..<n {
            if beat > 0 {
                let until = Date().addingTimeInterval(gap)
                while Date() < until {
                    try engine.keepWarm()
                    Thread.sleep(forTimeInterval: beat)
                }
            } else {
                Thread.sleep(forTimeInterval: gap)
            }
            let start = DispatchTime.now().uptimeNanoseconds
            let (_, t) = try engine.transcribe(audio)
            let wall = Double(DispatchTime.now().uptimeNanoseconds - start) / 1e9
            print(String(format: "after %.1f s idle: wall %.1f ms (encoder %.1f, decoder %.1f)", gap, wall * 1000,
                         t.encoder * 1000, t.decoder * 1000))
        }

    default:
        print(usage)
    }
} catch {
    fail("error: \(error.localizedDescription)")
}

func fail0(_ message: String) {
    FileHandle.standardError.write((message + "\n").data(using: .utf8)!)
}

/// Subtitles from word times: a cue ends at the end of a sentence, before a line passes 42 characters or 6 seconds,
/// or at a pause of over a second.
enum Subtitles {
    static func render(_ words: [Engine.Word], format: String) -> String {
        var cues: [[Engine.Word]] = []
        for word in words {
            if let cue = cues.last, let last = cue.last {
                let length = cue.reduce(0) { $0 + $1.text.count + 1 } + word.text.count
                let ended = last.text.last.map { ".?!".contains($0) } ?? false
                if !ended && length <= 42 && word.end - cue[0].start <= 6 && word.start - last.end <= 1 {
                    cues[cues.count - 1].append(word)
                    continue
                }
            }
            cues.append([word])
        }
        func stamp(_ t: Double) -> String {
            let ms = Int((t * 1000).rounded())
            return String(format: "%02d:%02d:%02d%@%03d", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60,
                          format == "srt" ? "," : ".", ms % 1000)
        }
        var out = format == "vtt" ? "WEBVTT\n\n" : ""
        for (i, cue) in cues.enumerated() {
            if format == "srt" { out += "\(i + 1)\n" }
            out += "\(stamp(cue[0].start)) --> \(stamp(cue.last!.end))\n"
            out += cue.map(\.text).joined(separator: " ") + "\n\n"
        }
        return out
    }
}
