import Accelerate
import Foundation
import Metal

/// Checks the sequence matrix multiply against the CPU for each tile, and times it with weights streamed from memory
/// (a pool of copies larger than the GPU's caches, as in a real encoder pass). Development only.
public enum GemmProbe {
    public static let tiles = [(8, 32, 1), (8, 32, 2), (8, 64, 2), (8, 64, 4), (8, 128, 4),
                               (16, 32, 1), (16, 64, 2), (32, 32, 1), (32, 64, 2), (16, 128, 4),
                               (64, 32, 4), (32, 32, 4), (32, 64, 4), (64, 64, 4), (128, 64, 4), (16, 32, 4), (32, 16, 4), (16, 64, 4),
                               (32, 32, 2), (64, 32, 2), (16, 32, 2), (32, 128, 4), (64, 128, 4), (128, 32, 4), (64, 64, 8),
                               (128, 64, 8), (128, 128, 8)]

    public static let splitKTiles = [(8, 32, 2), (8, 64, 2), (16, 32, 1), (16, 32, 2), (16, 64, 2), (16, 64, 4), (32, 32, 2)]

    public static func run(gpu: GPU, M: Int, N: Int, K: Int, epi: Int32 = 5,
                           iterations: Int = 48, validateOnly: Bool = false, hasBias: Bool = true, jsonPath: String? = nil) throws {
        guard M > 0, N > 0, K > 0, N % 4 == 0, K % 4 == 0, (0...5).contains(epi), iterations > 0 else {
            throw EngineError.badModel("gemmbench requires positive dimensions, N/K multiples of four, epi 0...5 and positive iterations")
        }
        let paired = epi == 1 || epi == 2
        let rows = paired ? 2 * N : N
        func values(_ count: Int, _ salt: Int, _ scale: Float) -> [Float] {
            var state = UInt64(salt)
            return (0..<count).map { _ in
                state = state &* 6364136223846793005 &+ 1442695040888963407
                return (Float(state >> 40) / 8388608 - 1) * scale
            }
        }
        let xh = values(M * K, 17, 0.7).map(Float16.init)
        let wh = values(rows * K, 93, 0.04).map(Float16.init)
        let bias = values(rows, 53, hasBias ? 0.2 : 0), residual = values(M * N, 127, 0.3)
        let bx = gpu.device.makeBuffer(bytes: xh, length: xh.count * 2)!
        let bb = gpu.device.makeBuffer(bytes: bias, length: bias.count * 4)!
        let copies = validateOnly ? 1 : max(2, 160_000_000 / (wh.count * 2))
        let pool = (0..<copies).map { _ in gpu.device.makeBuffer(bytes: wh, length: wh.count * 2)! }
        let outputBytes = M * N * (epi >= 4 ? 4 : 2)
        let by = gpu.buffer(bytes: outputBytes + 256)
        var params = (Int32(M), Int32(N), Int32(K), Float(0.5))
        let xr = xh.map(Float.init), wr = wh.map(Float.init)
        var wt = [Float](repeating: 0, count: K * N), ref = [Float](repeating: 0, count: M * N)
        vDSP_mtrans(wr, 1, &wt, 1, vDSP_Length(K), vDSP_Length(N))
        vDSP_mmul(xr, 1, wt, 1, &ref, 1, vDSP_Length(M), vDSP_Length(N), vDSP_Length(K))
        var gate = ref
        if paired {
            wr.withUnsafeBufferPointer { vDSP_mtrans($0.baseAddress! + N * K, 1, &wt, 1, vDSP_Length(K), vDSP_Length(N)) }
            vDSP_mmul(xr, 1, wt, 1, &gate, 1, vDSP_Length(M), vDSP_Length(N), vDSP_Length(K))
        }
        for i in ref.indices {
            let a = ref[i] + bias[i % N], b = gate[i] + (paired ? bias[i % N + N] : 0)
            switch epi {
            case 1: ref[i] = a / (1 + exp(-a)) * b
            case 2: ref[i] = a / (1 + exp(-b))
            case 3: ref[i] = a / (1 + exp(-a))
            case 4: ref[i] = residual[i] + 0.5 * a
            default: ref[i] = a
            }
        }
        func reset() {
            memset(by.contents(), 0, outputBytes)
            memset(by.contents() + outputBytes, 0xA5, 256)
            if epi == 4 { residual.withUnsafeBytes { by.contents().copyMemory(from: $0.baseAddress!, byteCount: outputBytes) } }
        }
        func submit(_ body: (MTLComputeCommandEncoder) -> Void) throws -> Double {
            let cb = gpu.queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
            body(e); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let error = cb.error { throw error }
            return cb.gpuEndTime - cb.gpuStartTime
        }
        var results: [(String, Double, Double, Double)] = [], rejected: [String] = []
        var records: [[String: Any]] = []
        func checkAndTime(_ name: String, _ encode: (MTLComputeCommandEncoder, MTLBuffer) -> Void) throws {
            reset()
            _ = try submit { encode($0, pool[0]) }
            var maxError: Float = 0
            for i in ref.indices {
                let got = epi >= 4 ? by.contents().assumingMemoryBound(to: Float.self)[i]
                    : Float(by.contents().assumingMemoryBound(to: Float16.self)[i])
                if !got.isFinite { maxError = .infinity; break }
                maxError = max(maxError, abs(got - ref[i]))
            }
            let guardBytes = (by.contents() + outputBytes).assumingMemoryBound(to: UInt8.self)
            let guardOK = (0..<256).allSatisfy { guardBytes[$0] == 0xA5 }
            guard maxError <= 0.02 && guardOK else {
                rejected.append("\(name):error=\(maxError),guard=\(guardOK)")
                records.append(["kernel": name, "valid": false, "max_abs_error": maxError.isFinite ? Double(maxError) : -1, "guard_ok": guardOK])
                return
            }
            if validateOnly {
                results.append((name, 0, 0, 0))
                records.append(["kernel": name, "valid": true, "max_abs_error": maxError, "guard_ok": guardOK])
                return
            }
            _ = try submit { encode($0, pool[0]) }
            var samples: [Double] = []
            for round in 0..<3 {
                reset()
                samples.append(try submit { e in for i in 0..<iterations { encode(e, pool[(round * iterations + i) % copies]) } } / Double(iterations) * 1e6)
            }
            records.append(["kernel": name, "valid": true, "max_abs_error": maxError, "guard_ok": guardOK, "samples_us": samples])
            samples.sort(); results.append((name, samples[1], samples[0], samples[2]))
        }
        for (tm, tn, g) in tiles {
            let name = "gemm_\(tm)x\(tn)_\(g)"
            let pipe = try gpu.pipeline(name, ints: [0: epi], bools: [1: hasBias])
            try checkAndTime(name) { e, wb in
                e.setComputePipelineState(pipe)
                e.setBuffer(bx, offset: 0, index: 0); e.setBuffer(wb, offset: 0, index: 1)
                e.setBuffer(bb, offset: 0, index: 2); e.setBuffer(by, offset: 0, index: 3)
                e.setBytes(&params, length: 16, index: 4)
                e.dispatchThreadgroups(MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 32 * g, height: 1, depth: 1))
            }
        }
        if K >= 768 && epi != 3 {
            let part = gpu.buffer(bytes: 4 * M * rows * 4)
            for sk in [2, 4] {
                let reduce = try gpu.pipeline("gemm_splitk\(sk)_reduce", ints: [0: epi], bools: [1: hasBias])
                for (tm, tn, g) in splitKTiles {
                    if sk == 4 && tm == 32 { continue }
                    let name = "gemm_splitk\(sk)_\(tm)x\(tn)_\(g)"
                    let split = try gpu.pipeline(name, ints: [0: epi], bools: [1: hasBias])
                    try checkAndTime(name) { e, wb in
                        e.setComputePipelineState(split)
                        e.setBuffer(bx, offset: 0, index: 0); e.setBuffer(wb, offset: 0, index: 1)
                        e.setBuffer(part, offset: 0, index: 2); e.setBytes(&params, length: 16, index: 3)
                        e.dispatchThreadgroups(MTLSize(width: (N + tn - 1) / tn, height: (M + tm - 1) / tm, depth: sk),
                                               threadsPerThreadgroup: MTLSize(width: 32 * g, height: 1, depth: 1))
                        e.setComputePipelineState(reduce)
                        e.setBuffer(part, offset: 0, index: 0); e.setBuffer(bb, offset: 0, index: 1)
                        e.setBuffer(by, offset: 0, index: 2); e.setBytes(&params, length: 16, index: 3)
                        e.dispatchThreads(MTLSize(width: N / 4, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 16, height: 16, depth: 1))
                    }
                }
            }
        }
        if let jsonPath {
            let report: [String: Any] = ["device": gpu.device.name, "M": M, "N": N, "K": K, "epilogue": epi,
                "bias": hasBias, "residual_scale": 0.5, "iterations": iterations, "rounds": 3,
                "weight_pool_bytes": copies * wh.count * 2, "unique_sampled_weight_bytes": min(copies, iterations * 3) * wh.count * 2, "validation_only": validateOnly, "candidates": records]
            try JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys]).write(to: URL(fileURLWithPath: jsonPath))
        }
        guard !results.isEmpty else { throw EngineError.badModel("all GEMM candidates failed M=\(M) N=\(N) K=\(K) epi=\(epi): \(rejected)") }
        results.sort { $0.1 < $1.1 }
        print("M=\(M) N=\(N) K=\(K) epi=\(epi) bias=\(hasBias) valid=\(results.count) rejected=\(rejected.count)" +
              (validateOnly ? " validation-only" : " rounds=3 iterations=\(iterations) streamedMiB=\(copies * wh.count * 2 / 1048576) median[min,max]us " + results.prefix(5).map { String(format: "%@ %.2f[%.2f,%.2f]", $0.0, $0.1, $0.2, $0.3) }.joined(separator: " ")))
        if !rejected.isEmpty { print("  excluded: " + rejected.joined(separator: "; ")) }
    }
}

/// Times the int8 matrix-vector kernel on one shape for each rows-per-simdgroup and threadgroup size. Development only.
public enum GemvProbe {
    public static func run(gpu: GPU, N: Int, K: Int, paired: Bool, iterations: Int = 200) throws {
        let rows = paired ? 2 * N : N
        let bw = gpu.buffer(bytes: rows * K)
        let p8 = bw.contents().assumingMemoryBound(to: Int8.self)
        for i in 0..<rows * K { p8[i] = Int8.random(in: -100...100) }
        let bs = gpu.buffer(bytes: rows * 4), bx = gpu.buffer(bytes: K * 2), by = gpu.buffer(bytes: N * 4), st = gpu.buffer(bytes: 32)
        var line = "  \(N)x\(K)\(paired ? " paired" : "")  (\(rows * K / 1024) KiB):"
        for r in [1, 2, 4, 8] {
            for threads in [64, 128, 256] {
                let pipe = try gpu.pipeline("gemv_q8_r\(r)", ints: [0: paired ? 1 : 0], bools: [2: false, 4: false])
                var params = (Int32(N), Int32(K), Int32(1), Float(1), Float(0))
                let perGroup = threads / 32 * r
                func encode(_ e: MTLComputeCommandEncoder) {
                    e.setComputePipelineState(pipe)
                    e.setBuffer(bw, offset: 0, index: 0); e.setBuffer(bx, offset: 0, index: 1); e.setBuffer(bs, offset: 0, index: 2)
                    e.setBuffer(by, offset: 0, index: 3); e.setBytes(&params, length: 20, index: 4); e.setBuffer(st, offset: 0, index: 5)
                    e.setBuffer(bs, offset: 0, index: 6)
                    e.dispatchThreadgroups(MTLSize(width: (N + perGroup - 1) / perGroup, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
                }
                var best = Double.infinity
                for _ in 0..<3 {
                    let cb = gpu.queue.makeCommandBuffer()!
                    let e = cb.makeComputeCommandEncoder()!
                    for _ in 0..<iterations { encode(e) }
                    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                    best = min(best, (cb.gpuEndTime - cb.gpuStartTime) / Double(iterations))
                }
                line += String(format: " r%d/%d %.1fµs", r, threads, best * 1e6)
            }
        }
        print(line)
    }
}
