import AVFoundation
import Foundation
import XCTest
@testable import CohereMetal

final class PairDecodeTests: XCTestCase {
    func testPairMatchesSerial() throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["COHERE_METAL_DIR"], let path = env["COHERE_PAIR_WAV"] else {
            throw XCTSkip("Set COHERE_METAL_DIR and COHERE_PAIR_WAV for real model/audio parity")
        }
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        XCTAssertEqual(file.processingFormat.sampleRate, 16000)
        XCTAssertEqual(file.processingFormat.channelCount, 1)
        let pcm = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length))!
        try file.read(into: pcm)
        let audio = Array(UnsafeBufferPointer(start: pcm.floatChannelData![0], count: Int(pcm.frameLength)))
        let int4: Set<Engine.Role> = env["COHERE_METAL_INT4"] == "all" ? Set(Engine.Role.allCases) : []
        let engine = try Engine(folder: URL(fileURLWithPath: folder), int4: int4)
        let cases = [audio[0..<16000 * 7], audio[16000 * 12..<16000 * 42]]
        var serial: [Engine.TranscriptionResult] = []
        for chunk in cases {
            serial.append(try engine.transcribeDetailed(Array(chunk), mode: .verbatim, policy: .rawSingleAttempt))
        }
        for order in (int4.isEmpty && engine.device.name == "Apple M2 Ultra" ? [[0, 1], [1, 0]] : []) {
            let pair = try engine.transcribePair(order.map { cases[$0] }, mode: .verbatim, language: "en")
            for lane in 0..<2 {
                let reference = serial[order[lane]]
                let timing = pair[lane].timing
                XCTAssertEqual(timing.encoderWork, timing.encoder + timing.mel, accuracy: 1e-12)
                XCTAssertEqual(pair[lane].tokenIDs, reference.windows[0].tokenIDs, "order \(order), lane \(lane)")
                XCTAssertEqual(pair[lane].stopReason, reference.windows[0].stopReason)
                XCTAssertEqual(pair[lane].sampleRange, cases[order[lane]].startIndex..<cases[order[lane]].endIndex)
                print("PAIR lane=\(lane) source=\(order[lane]) tokens=\(pair[lane].tokenCount) stop=\(pair[lane].stopReason.rawValue)")
            }
        }
        if let scratch = env["COHERE_PAIR_SCRATCH"] {
            // Only the index is changed; mapped source weights and tokenizer remain read-only.
            let fixture = URL(fileURLWithPath: scratch).appendingPathComponent(UUID().uuidString)
            try FileManager.default.createDirectory(at: fixture, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: fixture) }
            let source = URL(fileURLWithPath: folder)
            for entry in try FileManager.default.contentsOfDirectory(at: source, includingPropertiesForKeys: nil) where entry.lastPathComponent != "index.json" {
                try FileManager.default.createSymbolicLink(at: fixture.appendingPathComponent(entry.lastPathComponent), withDestinationURL: entry)
            }
            var index = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: source.appendingPathComponent("index.json"))) as? [String: Any])
            var config = try XCTUnwrap(index["config"] as? [String: Any])
            let promptCount = engine.maxSequenceLength - (try engine.maxWindowTokens(mode: .verbatim))
            config["max_length"] = promptCount + serial[0].windows[0].tokenCount
            index["config"] = config
            try JSONSerialization.data(withJSONObject: index).write(to: fixture.appendingPathComponent("index.json"))
            let capped = try Engine(folder: fixture, int4: int4)
            let references = try cases.map { try capped.transcribeDetailed(Array($0), mode: .verbatim, policy: .rawSingleAttempt) }
            XCTAssertEqual(references[0].windows[0].stopReason, .eos)
            XCTAssertEqual(references[1].windows[0].stopReason, .lengthLimit)
            for order in (int4.isEmpty && engine.device.name == "Apple M2 Ultra" ? [[0, 1], [1, 0]] : []) {
                let pair = try capped.transcribePair(order.map { cases[$0] }, mode: .verbatim, language: "en")
                for lane in 0..<2 {
                    XCTAssertEqual(pair[lane].tokenIDs, references[order[lane]].windows[0].tokenIDs)
                    XCTAssertEqual(pair[lane].stopReason, references[order[lane]].windows[0].stopReason)
                }
            }
        }
        // The public path must preserve splitter order and an odd single-window tail under both policies.
        let odd = Array(audio.prefix(16000 * 78))
        let chunks = Engine.split(odd, config: engine.model.config.mel)
        XCTAssertEqual(chunks.count, 3)
        for policy in [Engine.TranscriptionPolicy.rawSingleAttempt, .guarded] {
            let reference = try chunks.map { try engine.transcribeDetailed(Array($0), mode: .verbatim, policy: policy) }
            let result = try engine.transcribeDetailed(odd, mode: .verbatim, policy: policy)
            XCTAssertEqual(result.windows.count, 3)
            for i in chunks.indices {
                XCTAssertEqual(result.windows[i].tokenIDs, reference[i].windows[0].tokenIDs)
                XCTAssertEqual(result.windows[i].stopReason, reference[i].windows[0].stopReason)
                XCTAssertEqual(result.windows[i].sampleRange, chunks[i].startIndex..<chunks[i].endIndex)
            }
        }
    }
}
