import Foundation
import Metal
import XCTest
@testable import CohereMetal

final class EncoderKernelTests: XCTestCase {
    private func values(_ n: Int, salt: Int = 0) -> [Float] {
        (0..<n).map { Float(($0 * 37 + salt) % 251 - 125) / 128 }
    }

    private func buffer<T>(_ gpu: GPU, _ values: [T]) -> MTLBuffer {
        values.withUnsafeBytes { gpu.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count)! }
    }

    private func submit(_ gpu: GPU, _ body: (MTLComputeCommandEncoder) throws -> Void) throws {
        let cb = gpu.queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        try body(e)
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        XCTAssertEqual(cb.status, .completed)
    }

    private func check(_ output: MTLBuffer, _ expected: [Float], tolerance: Float, label: String) {
        let got = output.contents().assumingMemoryBound(to: Float16.self)
        var error: Float = 0
        for i in expected.indices {
            guard Float(got[i]).isFinite else { XCTFail("\(label): nonfinite output at \(i)"); return }
            error = max(error, abs(Float(got[i]) - expected[i]))
        }
        XCTAssertLessThanOrEqual(error, tolerance, label)
        for i in expected.count..<(expected.count + 128) { XCTAssertEqual(got[i], Float16(19), "\(label): output guard") }
    }

    func testEncoderAttentionAgainstCPU() throws {
        let gpu = try GPU()
        for hd in [96, 160] {
            let d = 8 * hd
            let pipe = try gpu.pipeline(hd == 96 ? "attn_enc" : "attn_enc160")
            for t in [1, 7, 31, 32, 33] {
                // Exact-length input catches padded-query assumptions under Metal validation.
                let qkv = values(t * 3 * d, salt: 51).map(Float16.init)
                let input = buffer(gpu, qkv), output = buffer(gpu, [Float16](repeating: 19, count: t * d + 128))
                var rows = Int32(t)
                try submit(gpu) { e in
                    e.setComputePipelineState(pipe)
                    e.setBuffer(input, offset: 0, index: 0); e.setBuffer(output, offset: 0, index: 1)
                    e.setBytes(&rows, length: 4, index: 2)
                    e.dispatchThreadgroups(MTLSize(width: (t + 31) / 32, height: 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                var expected = [Float](repeating: 0, count: t * d)
                for row in 0..<t { for h in 0..<8 {
                    var scores = [Float](repeating: 0, count: t)
                    for key in 0..<t {
                        var dot: Float = 0
                        for c in 0..<hd { dot += Float(qkv[row * 3 * d + h * hd + c]) * Float(qkv[key * 3 * d + d + h * hd + c]) }
                        scores[key] = dot / sqrt(Float(hd))
                    }
                    let maximum = scores.max()!
                    scores = scores.map { exp($0 - maximum) }
                    let sum = scores.reduce(0, +)
                    for c in 0..<hd {
                        var value: Float = 0
                        for key in 0..<t { value += scores[key] / sum * Float(qkv[key * 3 * d + 2 * d + h * hd + c]) }
                        expected[row * d + h * hd + c] = value
                    }
                } }
                check(output, expected, tolerance: 0.003, label: "attention HD=\(hd) T=\(t)")
            }
        }
    }

    func testPackedNormRopeAgainstCPU() throws {
        let gpu = try GPU()
        for hd in [96, 160] {
            let d = 8 * hd, half = hd / 2, pos0 = 3
            let qw = values(hd, salt: 17).map { $0 + 1.2 }, kw = values(hd, salt: 99).map { $0 + 1.1 }
            let bqw = buffer(gpu, qw), bkw = buffer(gpu, kw)
            let pipe = try gpu.pipeline("qk_norm_rope\(hd)")
            for t in [1, 7, 31, 32, 33] { for rope in [false, true] {
                let source = values(t * 3 * d, salt: 77).map(Float16.init)
                let input = buffer(gpu, source + [Float16](repeating: 19, count: 128))
                var cs: [SIMD2<Float>] = []
                for pos in 0..<(t + pos0) { for f in 0..<half {
                    let theta = Float(pos) * pow(10000, -Float(2 * f) / Float(hd))
                    cs.append(SIMD2(cos(theta), sin(theta)))
                } }
                let bcs = buffer(gpu, cs)
                var params = (Int32(3 * d), Int32(8), Int32(8), Int32(0), Int32(d), Int32(pos0), Int32(rope ? 1 : 0), Float(1e-5))
                try submit(gpu) { e in
                    e.setComputePipelineState(pipe)
                    e.setBuffer(input, offset: 0, index: 0); e.setBuffer(bqw, offset: 0, index: 1)
                    e.setBuffer(bkw, offset: 0, index: 2); e.setBuffer(bcs, offset: 0, index: 3)
                    e.setBytes(&params, length: 32, index: 4)
                    e.dispatchThreadgroups(MTLSize(width: t, height: 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
                var expected = source.map(Float.init)
                for row in 0..<t { for h in 0..<16 {
                    let offset = row * 3 * d + h * hd, weight = h < 8 ? qw : kw
                    let x = (0..<hd).map { Float(source[offset + $0]) }
                    let inv = 1 / sqrt(x.reduce(Float(0)) { $0 + $1 * $1 } / Float(hd) + 1e-5)
                    let norm = (0..<hd).map { x[$0] * inv * weight[$0] }
                    for c in 0..<hd {
                        let pair = cs[(row + pos0) * half + c % half]
                        expected[offset + c] = rope ? norm[c] * pair.x + (c < half ? -norm[c + half] : norm[c - half]) * pair.y : norm[c]
                    }
                } }
                check(input, expected, tolerance: 0.004, label: "norm-rope HD=\(hd) T=\(t) rope=\(rope)")
            } }
        }
    }

    func testDepthwiseConvolutionAgainstCPU() throws {
        let gpu = try GPU()
        for c in [768, 1280] {
            let weights = values(9 * c, salt: 13).map { $0 * 0.1 }, bias = values(c, salt: 19).map { $0 * 0.2 }
            let bw = buffer(gpu, weights), bb = buffer(gpu, bias)
            let pipe = try gpu.pipeline(c == 768 ? "dwconv_silu" : "dwconv_silu1280")
            for t in [1, 7, 31, 32, 33] {
                let x = values(t * c, salt: 23).map(Float16.init)
                let bx = buffer(gpu, x), by = buffer(gpu, [Float16](repeating: 19, count: t * c + 128))
                var rows = Int32(t)
                try submit(gpu) { e in
                    e.setComputePipelineState(pipe)
                    e.setBuffer(bx, offset: 0, index: 0); e.setBuffer(bw, offset: 0, index: 1)
                    e.setBuffer(bb, offset: 0, index: 2); e.setBuffer(by, offset: 0, index: 3)
                    e.setBytes(&rows, length: 4, index: 4)
                    e.dispatchThreadgroups(MTLSize(width: c / 256, height: (t + 3) / 4, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                }
                var expected = [Float](repeating: 0, count: t * c)
                for row in 0..<t { for ch in 0..<c {
                    var a = bias[ch]
                    for k in 0..<9 {
                        let source = row + k - 4
                        if source >= 0 && source < t { a += Float(x[source * c + ch]) * weights[k * c + ch] }
                    }
                    expected[row * c + ch] = a / (1 + exp(-a))
                } }
                check(by, expected, tolerance: 0.001, label: "dwconv C=\(c) T=\(t)")
            }
        }
    }

    func testGemmPartialTilesAllEpilogues() throws {
        let gpu = try GPU()
        for (m, n, k) in [(7, 36, 768), (33, 132, 1280)] {
            for epi in Int32(0)...Int32(5) {
                try GemmProbe.run(gpu: gpu, M: m, N: n, K: k, epi: epi, iterations: 1, validateOnly: true)
            }
        }
    }

    func testGemmRejectsInvalidShapeAndEpilogue() throws {
        let gpu = try GPU()
        for (m, n, k, epi, iterations) in [(0, 32, 768, 0, 1), (1, 31, 768, 0, 1), (1, 32, 767, 0, 1), (1, 32, 768, 6, 1), (1, 32, 768, 0, 0)] {
            XCTAssertThrowsError(try GemmProbe.run(gpu: gpu, M: m, N: n, K: k, epi: Int32(epi), iterations: iterations, validateOnly: true))
        }
    }
}
