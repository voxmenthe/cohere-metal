import Foundation

/// Checks a bundle before anything reads it. The engine sizes its GPU buffers from the config and reads every tensor at
/// the offset index.json gives, and the kernels specialize two exact architectures. So a bundle that is damaged, or made
/// for another model, could otherwise make the engine read past weights.bin or write past a buffer. Each check here
/// throws a plain error instead.
extension Model {

    /// Shapes are constructed only after validating the named checkpoint and all kernel dimensions.
    private static func tensorShapes(_ c: Config) -> [String: (shape: [Int], dtype: String)] {
        let encoder = c.encoder, decoder = c.decoder, mel = c.mel
        let D = encoder.dim, F = encoder.ffn, K = encoder.conv_kernel, S = 256
        let DD = decoder.dim, H = decoder.head_dim, FD = decoder.ffn
        let qkvDec = (decoder.heads + 2 * decoder.kv_heads) * H
        return [
            "mel.filters": ([mel.bins, mel.n_fft / 2 + 1], "f32"), "mel.window": ([mel.win], "f32"),
            "sub.conv0.w": ([S, 9], "f32"), "sub.conv0.b": ([S], "f32"),
            "sub.dw1.w": ([S, 9], "f32"), "sub.dw1.b": ([S], "f32"),
            "sub.dw2.w": ([S, 9], "f32"), "sub.dw2.b": ([S], "f32"),
            "sub.pw1.w": ([S, S], "f16"), "sub.pw1.b": ([S], "f32"),
            "sub.pw2.w": ([S, S], "f16"), "sub.pw2.b": ([S], "f32"),
            "sub.out.w": ([D, S * mel.bins / 8], "f16"), "sub.out.b": ([D], "f32"),
            "enc.N.norm_feed_forward1": ([D], "f32"), "enc.N.norm_self_att": ([D], "f32"),
            "enc.N.norm_conv": ([D], "f32"), "enc.N.norm_feed_forward2": ([D], "f32"),
            "enc.N.ff1.gu.w": ([2 * F, D], "f16"), "enc.N.ff1.gu.b": ([2 * F], "f32"),
            "enc.N.ff1.down.w": ([D, F], "f16"), "enc.N.ff1.down.b": ([D], "f32"),
            "enc.N.ff2.gu.w": ([2 * F, D], "f16"), "enc.N.ff2.gu.b": ([2 * F], "f32"),
            "enc.N.ff2.down.w": ([D, F], "f16"), "enc.N.ff2.down.b": ([D], "f32"),
            "enc.N.attn.qkv.w": ([3 * D, D], "f16"), "enc.N.attn.o.w": ([D, D], "f16"), "enc.N.attn.o.b": ([D], "f32"),
            "enc.N.attn.qn": ([D / encoder.heads], "f32"), "enc.N.attn.kn": ([D / encoder.heads], "f32"),
            "enc.N.conv.pw1.w": ([2 * D, D], "f16"), "enc.N.conv.pw1.b": ([2 * D], "f32"),
            "enc.N.conv.dw.w": ([D, K], "f32"), "enc.N.conv.dw.b": ([D], "f32"),
            "enc.N.conv.pw2.w": ([D, D], "f16"), "enc.N.conv.pw2.b": ([D], "f32"),
            "enc.out_norm": ([D], "f32"),
            "dec.embed": ([decoder.vocab, DD], "f16"), "dec.norm": ([DD], "f32"),
            "dec.N.input_layernorm": ([DD], "f32"), "dec.N.post_attention_layernorm": ([DD], "f32"),
            "dec.N.final_layernorm": ([DD], "f32"),
            "dec.N.self.qkv.w": ([qkvDec, DD], "f16"), "dec.N.self.o.w": ([DD, DD], "f16"),
            "dec.N.self.qn": ([H], "f32"), "dec.N.self.kn": ([H], "f32"),
            "dec.N.cross.q.w": ([DD, DD], "f16"), "dec.N.cross.o.w": ([DD, DD], "f16"),
            "dec.N.cross.kv.w": ([2 * decoder.heads * H, D], "f16"),
            "dec.N.cross.qn": ([H], "f32"), "dec.N.cross.kn": ([H], "f32"),
            "dec.N.mlp.gu.w": ([2 * FD, DD], "f16"), "dec.N.mlp.down.w": ([DD, FD], "f16"),
        ]
    }

    static func check(config c: Config, entries: [String: Entry], fileLength: Int) throws {
        func fail(_ why: String) -> EngineError { .badModel("index.json: \(why). Expected a Cohere Transcribe 2.0 or Nano bundle from tools/export.py.") }

        // The config must describe the architecture the kernels and buffer sizes assume.
        let m = c.mel, e = c.encoder, d = c.decoder
        guard (m.n_fft, m.hop, m.win, m.bins) == (512, 160, 400, 128) else { throw fail("unsupported mel settings") }
        guard m.max_clip_s > 0, m.max_clip_s <= Engine.maxClipSeconds, m.overlap_s >= 0, m.overlap_s < m.max_clip_s,
              m.min_energy_window > 0, Double(m.min_energy_window) < m.max_clip_s * 16000
        else { throw fail("clip length \(m.max_clip_s) s / overlap \(m.overlap_s) s out of range (at most \(Engine.maxClipSeconds) s)") }
        let expected: (layers: Int, dim: Int, ffn: Int, decoderLayers: Int)
        switch c.model {
        case "CohereLabs/cohere-transcribe-2.0-nano": expected = (24, 768, 2304, 4)
        case "CohereLabs/cohere-transcribe-2.0": expected = (48, 1280, 3840, 8)
        default: throw fail("unsupported model \(c.model)")
        }
        guard (e.layers, e.dim, e.ffn, d.layers) == expected,
              (e.heads, e.conv_kernel) == (8, 9),
              (d.dim, d.heads, d.kv_heads, d.head_dim, d.ffn, d.vocab) == (1024, 8, 4, 128, 3072, 16384)
        else { throw fail("encoder/decoder architecture differs from \(c.model)") }
        guard d.max_positions == 4096, c.max_length > 0, c.max_length <= d.max_positions
        else { throw fail("max_length \(c.max_length) or position limit out of range") }
        guard (0..<d.vocab).contains(c.eos) else { throw fail("end token \(c.eos) outside the vocabulary") }
        guard !c.prompts.isEmpty else { throw fail("no prompts") }
        for (language, modes) in c.prompts {
            guard !modes.isEmpty else { throw fail("no modes for \(language)") }
            for (mode, ids) in modes {
                guard !ids.isEmpty, ids.count <= Engine.maxRows, ids.count < c.max_length, ids.allSatisfy({ (0..<d.vocab).contains($0) })
                else { throw fail("prompt \(language)/\(mode) is empty, too long or has a token outside the vocabulary") }
            }
        }

        // Every tensor must lie inside weights.bin, aligned, with a type the engine knows. Extra tensors are allowed.
        var ranges: [(name: String, start: Int, end: Int)] = []
        for (name, entry) in entries {
            let size: Int
            switch entry.dtype {
            case "f32": size = 4
            case "f16": size = 2
            default: throw fail("\(name) has unknown type \(entry.dtype)")
            }
            var bytes = size
            for dim in entry.shape {
                guard dim > 0 else { throw fail("\(name) has a dimension of \(dim)") }
                let (product, overflow) = bytes.multipliedReportingOverflow(by: dim)
                guard !overflow else { throw fail("\(name) is too large") }
                bytes = product
            }
            let (end, overflow) = entry.offset.addingReportingOverflow(bytes)
            guard entry.offset >= 0, entry.offset % 16384 == 0, !overflow, end <= fileLength
            else { throw fail("\(name) lies outside weights.bin or is unaligned (offset \(entry.offset), \(bytes) bytes, file \(fileLength) bytes)") }
            ranges.append((name, entry.offset, end))
        }
        ranges.sort { $0.start < $1.start }
        for (left, right) in zip(ranges, ranges.dropFirst()) where left.end > right.start {
            throw fail("overlapping tensors \(left.name) and \(right.name)")
        }

        // Every tensor the engine reads must be there, with the shape and type it reads it as.
        for (pattern, want) in tensorShapes(c) {
            let layers = pattern.hasPrefix("enc.N.") ? e.layers : pattern.hasPrefix("dec.N.") ? d.layers : 1
            for layer in 0..<layers {
                let name = layers == 1 && !pattern.contains(".N.") ? pattern : pattern.replacingOccurrences(of: ".N.", with: ".\(layer).")
                guard let entry = entries[name] else { throw fail("missing tensor \(name)") }
                guard entry.shape == want.shape, entry.dtype == want.dtype
                else { throw fail("\(name) is \(entry.dtype) \(entry.shape), expected \(want.dtype) \(want.shape)") }
            }
        }
    }
}
