import AVFoundation
import Foundation
import XCTest
@testable import CohereMetal

final class WindowTests: XCTestCase {
    func testNativeTerminalState() throws {
        // Both EOS and budget exhaustion set done = 1; final-step EOS wins over the budget.
        XCTAssertEqual(try Engine.decodeStopReason(position: 7, done: 1, promptCount: 6,
                                                   maxLength: 9, tokenIDs: [12, 13, 2], eos: 2), .eos)
        XCTAssertEqual(try Engine.decodeStopReason(position: 7, done: 1, promptCount: 6,
                                                   maxLength: 9, tokenIDs: [12, 13, 14], eos: 2), .lengthLimit)
        XCTAssertEqual(try Engine.decodeStopReason(position: 5, done: 1, promptCount: 6,
                                                   maxLength: 9, tokenIDs: [2], eos: 2), .eos)
        for (pos, done, ids) in [(6, 1, [12, 13]), (7, 0, [12, 13, 14]), (7, 1, [2, 13, 14]), (8, 1, [12, 13, 14])] {
            XCTAssertThrowsError(try Engine.decodeStopReason(position: pos, done: done, promptCount: 6,
                                                             maxLength: 9, tokenIDs: ids, eos: 2))
        }
    }

    func testRetriedWorkIsNotAcceptedText() {
        var parent = Engine.Timing(); parent.tokens = 3; parent.steps = 8; parent.encoderWork = 2
        var child = Engine.Timing(); child.tokens = 2; child.steps = 8; child.encoderWork = 1
        let attempts = [
            Engine.TranscriptionAttempt(sampleRange: 0..<100, text: "discarded", tokenIDs: [3, 4, 5],
                                        stopReason: .lengthLimit, accepted: false, timing: parent),
            Engine.TranscriptionAttempt(sampleRange: 0..<50, text: "accepted", tokenIDs: [6, 2],
                                        stopReason: .eos, accepted: true, timing: child),
            Engine.TranscriptionAttempt(sampleRange: 50..<100, text: "", tokenIDs: [],
                                        stopReason: .skippedSilence, accepted: true, timing: Engine.Timing())
        ]
        let result = Engine.WindowResult(sampleRange: 0..<100, attempts: attempts, separator: " ")
        XCTAssertEqual(result.text, "accepted")
        XCTAssertEqual(result.tokenIDs, [6, 2])
        XCTAssertEqual(result.tokenCount, 2)
        XCTAssertEqual(result.timing.tokens, 5)
        XCTAssertEqual(result.timing.steps, 16)
        XCTAssertEqual(result.timing.encoderWork, 3)
        XCTAssertTrue(result.retried)
        XCTAssertTrue(result.attempted)
        XCTAssertEqual(result.stopReason, .skippedSilence)
    }

    /// Opt-in real GPU test: set COHERE_METAL_DIR and COHERE_METAL_WINDOW_WAV to a short 16 kHz mono clip.
    /// Scratch export indexes reference the immutable original weights; no source export is edited.
    func testDetailedPublicAPI() throws {
        let env = ProcessInfo.processInfo.environment
        guard let folder = env["COHERE_METAL_DIR"], let wav = env["COHERE_METAL_WINDOW_WAV"],
              let scratchPath = env["COHERE_METAL_WINDOW_SCRATCH"] else {
            throw XCTSkip("Set COHERE_METAL_DIR, COHERE_METAL_WINDOW_WAV and COHERE_METAL_WINDOW_SCRATCH for GPU integration")
        }
        let source = URL(fileURLWithPath: folder)
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: wav))
        XCTAssertEqual(file.processingFormat.sampleRate, 16000)
        XCTAssertEqual(file.processingFormat.channelCount, 1)
        let buffer = try XCTUnwrap(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(file.length)))
        try file.read(into: buffer)
        let audio = Array(UnsafeBufferPointer(start: try XCTUnwrap(buffer.floatChannelData)[0], count: Int(buffer.frameLength)))
        let engine = try Engine(folder: source, int4: [])
        let original = try engine.transcribeDetailed(audio, mode: .verbatim, policy: .rawSingleAttempt)
        if let oldFolder = env["COHERE_METAL_COPY_LAYOUT_DIR"] {
            let copy = try Engine(folder: URL(fileURLWithPath: oldFolder), int4: [])
            let prior = try copy.transcribeDetailed(audio, mode: .verbatim, policy: .rawSingleAttempt)
            XCTAssertEqual(prior.windows.map(\.tokenIDs), original.windows.map(\.tokenIDs))
            XCTAssertEqual(prior.text, original.text)
        }
        let window = try XCTUnwrap(original.windows.first)
        XCTAssertEqual(original.windows.count, 1)
        XCTAssertEqual(window.sampleRange, 0..<audio.count)
        XCTAssertEqual(window.stopReason, .eos)
        XCTAssertTrue(window.attempted)
        XCTAssertFalse(window.retried)
        XCTAssertEqual(window.attempts.count, 1)
        XCTAssertEqual(original.timing.tokens, window.tokenCount)
        XCTAssertEqual(original.maxWindowTokens, try engine.maxWindowTokens(mode: .verbatim))
        XCTAssertEqual(try engine.transcribeDetailed([], policy: .rawSingleAttempt).windows.count, 0)
        let tiny = try engine.transcribeDetailed([Float](repeating: 0.25, count: 319), policy: .rawSingleAttempt)
        XCTAssertEqual(tiny.windows[0].stopReason, .insufficientAudio)
        XCTAssertEqual(tiny.windows[0].sampleRange, 0..<319)
        XCTAssertFalse(tiny.windows[0].attempted)
        let silence = [Float](repeating: 0, count: 16000)
        let rawSilence = try engine.transcribeDetailed(silence, policy: .rawSingleAttempt)
        XCTAssertTrue(rawSilence.windows[0].attempted)
        XCTAssertGreaterThan(rawSilence.timing.tokens, 0)
        let guardedSilence = try engine.transcribeDetailed(silence)
        XCTAssertEqual(guardedSilence.windows[0].stopReason, .skippedSilence)
        XCTAssertEqual(guardedSilence.timing.tokens, 0)
        XCTAssertFalse(guardedSilence.windows[0].attempted)
        let longSilence = [Float](repeating: 0, count: 71 * 16000 + 159)
        let partition = try engine.transcribeDetailed(longSilence)
        XCTAssertGreaterThan(partition.windows.count, 1)
        var covered = 0
        for item in partition.windows {
            XCTAssertEqual(item.sampleRange.lowerBound, covered)
            XCTAssertLessThanOrEqual(item.sampleRange.count, 35 * 16000)
            XCTAssertFalse(item.attempted)
            covered = item.sampleRange.upperBound
        }
        XCTAssertEqual(covered, longSilence.count)
        let textAPI = try engine.transcribe(audio, mode: .verbatim)
        XCTAssertEqual(textAPI.text, original.text)

        let scratch = URL(fileURLWithPath: scratchPath).appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: scratch) }
        let data = try Data(contentsOf: source.appendingPathComponent("index.json"))
        let raw = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        let promptCount = original.maxSequenceLength - original.maxWindowTokens
        XCTAssertGreaterThan(window.tokenCount, 1)
        for (label, budget, reason) in [("eos", window.tokenCount, Engine.StopReason.eos),
                                         ("cap", window.tokenCount - 1, Engine.StopReason.lengthLimit)] {
            let bundle = scratch.appendingPathComponent(label)
            try FileManager.default.createDirectory(at: bundle, withIntermediateDirectories: true)
            for item in try FileManager.default.contentsOfDirectory(at: source, includingPropertiesForKeys: nil) where item.lastPathComponent != "index.json" {
                try FileManager.default.createSymbolicLink(at: bundle.appendingPathComponent(item.lastPathComponent), withDestinationURL: item)
            }
            var changed = raw
            var config = try XCTUnwrap(changed["config"] as? [String: Any])
            config["max_length"] = promptCount + budget
            changed["config"] = config
            try JSONSerialization.data(withJSONObject: changed).write(to: bundle.appendingPathComponent("index.json"))
            let bounded = try Engine(folder: bundle, int4: [])
            let result = try bounded.transcribeDetailed(audio, mode: .verbatim, policy: .rawSingleAttempt)
            XCTAssertEqual(result.windows[0].stopReason, reason)
            XCTAssertEqual(result.windows[0].tokenCount, budget)
            XCTAssertEqual(result.windows[0].tokenIDs, Array(window.tokenIDs.prefix(budget)))
            XCTAssertEqual(result.maxWindowTokens, budget)
            if reason == .lengthLimit {
                let repeated = (0..<(10 * 16000)).map { audio[$0 % audio.count] }
                let guarded = try bounded.transcribeDetailed(repeated, mode: .verbatim)
                let recovered = try XCTUnwrap(guarded.windows.first)
                XCTAssertTrue(recovered.retried)
                XCTAssertFalse(recovered.attempts[0].accepted)
                XCTAssertEqual(recovered.timing.tokens, recovered.attempts.reduce(0) { $0 + $1.tokenCount })
                XCTAssertGreaterThan(recovered.timing.tokens, recovered.tokenCount)
                XCTAssertEqual(recovered.tokenIDs, recovered.attempts.filter(\.accepted).flatMap(\.tokenIDs))
                var acceptedEnd = 0
                for attempt in recovered.attempts.filter(\.accepted) {
                    XCTAssertEqual(attempt.sampleRange.lowerBound, acceptedEnd)
                    acceptedEnd = attempt.sampleRange.upperBound
                }
                XCTAssertEqual(acceptedEnd, repeated.count)
            }
        }
    }
}
