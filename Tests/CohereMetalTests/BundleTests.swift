import Foundation
import XCTest
@testable import CohereMetal

final class BundleTests: XCTestCase {
    /// Exercise real exported indexes, including offsets above 2 GiB in the full model.
    /// The fixture is shared by the malformed-index tests without copying gigabytes of weights.
    func testExportLayout() throws {
        guard let dir = ProcessInfo.processInfo.environment["COHERE_METAL_DIR"] else {
            throw XCTSkip("Set COHERE_METAL_DIR to an exported Nano or full model")
        }
        struct Index: Decodable {
            let config: Model.Config
            let tensors: [String: Model.Entry]
        }
        let folder = URL(fileURLWithPath: dir)
        let data = try Data(contentsOf: folder.appendingPathComponent("index.json"))
        let index = try JSONDecoder().decode(Index.self, from: data)
        let file = try FileManager.default.attributesOfItem(atPath: folder.appendingPathComponent("weights.bin").path)
        let length = try XCTUnwrap(file[.size] as? NSNumber).intValue
        try Model.check(config: index.config, entries: index.tensors, fileLength: length)
        XCTAssertThrowsError(try Model.check(config: index.config, entries: index.tensors, fileLength: length / 2))

        var raw = try XCTUnwrap(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var config = try XCTUnwrap(raw["config"] as? [String: Any])
        config["model"] = index.config.model.hasSuffix("-nano") ? "CohereLabs/cohere-transcribe-2.0" : "CohereLabs/cohere-transcribe-2.0-nano"
        raw["config"] = config
        let mislabeled = try JSONDecoder().decode(Index.self, from: JSONSerialization.data(withJSONObject: raw))
        XCTAssertThrowsError(try Model.check(config: mislabeled.config, entries: index.tensors, fileLength: length))

        let name = "dec.\(index.config.decoder.layers - 1).cross.kv.w"
        let kv = try XCTUnwrap(index.tensors[name])
        for invalid in [
            Model.Entry(offset: 0, shape: kv.shape, dtype: kv.dtype),
            Model.Entry(offset: kv.offset + 4, shape: kv.shape, dtype: kv.dtype),
            Model.Entry(offset: Int.max - 16383, shape: kv.shape, dtype: kv.dtype),
            Model.Entry(offset: kv.offset, shape: [Int.max, 2], dtype: kv.dtype),
            Model.Entry(offset: kv.offset, shape: kv.shape, dtype: "f32"),
            Model.Entry(offset: kv.offset, shape: [1], dtype: kv.dtype),
        ] {
            var entries = index.tensors
            entries[name] = invalid
            XCTAssertThrowsError(try Model.check(config: index.config, entries: entries, fileLength: length))
        }
    }
}
