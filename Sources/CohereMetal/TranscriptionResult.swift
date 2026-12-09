import Foundation

extension Engine {
    public enum TranscriptionPolicy: String {
        /// Skip silence and retry looping/capped windows as smaller pieces.
        case guarded
        /// Exactly one decode per sufficiently long window, including silence; canonical tokenizer decoding only.
        case rawSingleAttempt
    }

    public enum StopReason: String, Codable {
        case eos
        case lengthLimit = "length_limit"
        case insufficientAudio = "insufficient_audio"
        case skippedSilence = "skipped_silence"
    }

    public struct TranscriptionAttempt {
        public let sampleRange: Range<Int>
        public let text: String
        /// Newly emitted tokens, including EOS, excluding the prompt.
        public let tokenIDs: [Int]
        public var tokenCount: Int { tokenIDs.count }
        public let stopReason: StopReason
        /// False for skipped silence and insufficient audio (no encoder or decoder work).
        public var attempted: Bool { stopReason == .eos || stopReason == .lengthLimit }
        /// False when this attempt was replaced by retry children.
        public var accepted: Bool
        public let timing: Timing
    }

    public struct WindowResult {
        /// The original splitter's partition, including skipped or insufficient audio.
        public let sampleRange: Range<Int>
        public let text: String
        /// Accepted attempts in sample order; each decoded retry child retains its EOS.
        public let tokenIDs: [Int]
        public var tokenCount: Int { tokenIDs.count }
        /// Across accepted leaves: length limit, then insufficient audio, then skipped silence, then EOS.
        /// A skipped leaf must never be presented as a fully decoded EOS window.
        public let stopReason: StopReason
        public var attempted: Bool { attempts.contains { $0.attempted } }
        public var retried: Bool { attempts.contains { !$0.accepted } }
        /// Includes rejected attempts, not just the accepted transcript.
        public let timing: Timing
        /// Parent first, followed by retry children in sample order, recursively.
        public let attempts: [TranscriptionAttempt]

        init(sampleRange: Range<Int>, attempts: [TranscriptionAttempt], separator: String) {
            self.sampleRange = sampleRange
            self.attempts = attempts
            let accepted = attempts.filter(\.accepted)
            text = accepted.map(\.text).filter { !$0.isEmpty }.joined(separator: separator)
            tokenIDs = accepted.flatMap(\.tokenIDs)
            stopReason = [.lengthLimit, .insufficientAudio, .skippedSilence, .eos].first { reason in
                accepted.contains { $0.stopReason == reason }
            }!
            var total = Timing()
            for attempt in attempts { total.add(attempt.timing) }
            timing = total
        }
    }

    public struct TranscriptionResult {
        public let text: String
        /// All attempted work, including tokens and steps from rejected retries.
        public let timing: Timing
        public let windows: [WindowResult]
        public let maxSequenceLength: Int
        /// Per single decode, excluding prompt tokens, including a possible EOS.
        public let maxWindowTokens: Int
    }

    /// Interpret native state only after all submitted GPU work has completed successfully.
    /// On the terminal step `pos` still names the input token; the emitted token is at pos + 1.
    static func decodeStopReason(position: Int, done: Int, promptCount: Int, maxLength: Int,
                                 tokenIDs: [Int], eos: Int) throws -> StopReason {
        guard done == 1, position >= promptCount - 1, position < maxLength - 1,
              tokenIDs.count == position + 2 - promptCount, !tokenIDs.isEmpty,
              !tokenIDs.dropLast().contains(eos) else {
            throw EngineError.badModel("invalid completed decoder state (position \(position), done \(done), emitted \(tokenIDs.count))")
        }
        if tokenIDs.last == eos { return .eos }
        guard position + 2 == maxLength else {
            throw EngineError.badModel("decoder stopped without EOS before its token budget")
        }
        return .lengthLimit
    }
}
