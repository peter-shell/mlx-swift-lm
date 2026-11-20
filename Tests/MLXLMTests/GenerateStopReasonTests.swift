// Copyright © 2026 Apple Inc.

import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import XCTest

/// The streaming loop must report why it stopped. It used to walk a copy of
/// its `TokenIterator` (`for token in iterator`), so the max-token check after
/// the loop read a `tokenCount` of 0 and every cap-hit came back `.cancelled`.
public class GenerateStopReasonTests: XCTestCase {

    private func makeContext() -> ModelContext {
        let config = LlamaConfiguration(
            hiddenSize: 64, hiddenLayers: 2, intermediateSize: 128, attentionHeads: 8,
            rmsNormEps: 0.00001, vocabularySize: 100, kvHeads: 4)
        let model = LlamaModel(config)
        eval(model)
        // TestTokenizer's EOS (101) and unknown (102) ids are outside the
        // 100-token vocabulary, so this model can never stop on its own.
        let processor = TestInputProcessor()
        return ModelContext(
            configuration: processor.configuration, model: model, processor: processor,
            tokenizer: processor.tokenizer)
    }

    private func finalInfo(_ stream: AsyncStream<Generation>) async -> GenerateCompletionInfo? {
        var info: GenerateCompletionInfo?
        for await event in stream {
            if case .info(let i) = event { info = i }
        }
        return info
    }

    func testStreamCappedAtMaxTokensReportsLength() async throws {
        let context = makeContext()
        let input = LMInput(tokens: MLXArray([1, 2, 3, 4, 5]))
        let stream = try generate(
            input: input, parameters: GenerateParameters(maxTokens: 7), context: context)
        let info = await finalInfo(stream)
        XCTAssertEqual(info?.generationTokenCount, 7)
        XCTAssertEqual(info?.stopReason, .length)
    }

    func testSynchronousCappedAtMaxTokensReportsLength() throws {
        let context = makeContext()
        let input = LMInput(tokens: MLXArray([1, 2, 3, 4, 5]))
        let info: GenerateCompletionInfo = try generate(
            input: input, parameters: GenerateParameters(maxTokens: 7), context: context
        ) { (_: Int) in .more }
        XCTAssertEqual(info.stopReason, .length)
    }
}
