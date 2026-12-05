import Foundation
import MLXLMCommon
import Testing

/// Gemma and Gemma 4 parser tests, from upstream mlx-swift-lm ToolTests.swift.
struct GemmaFunctionParserTests {
    // MARK: - Gemma Format Tests

    @Test("Test Gemma Function Parser")
    func testGemmaParser() throws {
        let parser = GemmaFunctionParser(
            startTag: "<start_function_call>", endTag: "<end_function_call>",
            escapeMarker: "<escape>")
        let content =
            "<start_function_call>call:get_weather{location:Paris,unit:celsius}<end_function_call>"

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.name == "get_weather")
        #expect(toolCall.function.arguments["location"] == .string("Paris"))
        #expect(toolCall.function.arguments["unit"] == .string("celsius"))
    }

    @Test("Test Gemma Function Parser - Escaped Strings")
    func testGemmaParserEscapedStrings() throws {
        let parser = GemmaFunctionParser(
            startTag: "<start_function_call>", endTag: "<end_function_call>",
            escapeMarker: "<escape>")
        // Note: Gemma uses <escape> for both start and end markers (not </escape>)
        let content =
            "<start_function_call>call:search{query:<escape>hello, world!<escape>}<end_function_call>"

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.name == "search")
        #expect(toolCall.function.arguments["query"] == .string("hello, world!"))
    }

    @Test("Test Gemma 4 Function Parser - Type Conversion")
    func testGemma4ParserTypeConversion() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let tools: [[String: any Sendable]] = [
            [
                "function": [
                    "name": "mail_read",
                    "parameters": [
                        "properties": [
                            "account": ["type": "string"],
                            "mailbox": ["type": "string"],
                            "id": ["type": "integer"],
                        ]
                    ],
                ] as [String: any Sendable]
            ]
        ]
        let content =
            #"<|tool_call>call:mail_read{account:<|"|>me@example.com<|"|>,mailbox:<|"|>INBOX<|"|>,id:<|"|>158348<|"|>}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: tools))

        #expect(toolCall.function.name == "mail_read")
        #expect(toolCall.function.arguments["account"] == .string("me@example.com"))
        #expect(toolCall.function.arguments["mailbox"] == .string("INBOX"))
        #expect(toolCall.function.arguments["id"] == .int(158_348))
        #expect(toolCall.function.arguments["id"] != .string("158348"))
    }

    @Test("Gemma keeps a nested object value whole")
    func testGemmaNestedObjectValue() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content = #"<|tool_call>call:search{filters:{"city":"Paris","limit":1}}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.name == "search")
        // The comma inside the object must not split the value, and the tail of
        // a split value must not become an argument of its own.
        #expect(toolCall.function.arguments.count == 1)
        #expect(
            toolCall.function.arguments["filters"]
                == .object(["city": .string("Paris"), "limit": .int(1)]))
    }

    @Test("Gemma keeps an array value whole")
    func testGemmaArrayValue() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content = #"<|tool_call>call:notify{ids:[1,2,3],urgent:true}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.arguments.count == 2)
        // The array survives its inner commas, and `1` stays an integer rather
        // than being rewritten as a boolean on the way into `JSONValue`.
        #expect(toolCall.function.arguments["ids"] == .array([.int(1), .int(2), .int(3)]))
        // Bare scalars are typed from the tool schema; without one they stay literal.
        #expect(toolCall.function.arguments["urgent"] == .string("true"))
    }

    @Test("Gemma reads a nested object whose keys are unquoted")
    func testGemmaBareKeyObjectValue() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content = #"<|tool_call>call:search{filters:{city: "Paris", limit: 1}}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        // The dialect writes nested objects without quoting their keys, which strict JSON refuses.
        #expect(
            toolCall.function.arguments["filters"]
                == .object(["city": .string("Paris"), "limit": .int(1)]))
    }

    @Test("Gemma reads a bare-key object into a parameter the schema declares an object")
    func testGemmaBareKeyObjectValueWithSchema() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let tools: [[String: any Sendable]] = [
            [
                "function": [
                    "name": "search",
                    "parameters": [
                        "type": "object",
                        "properties": [
                            "filters": ["type": "object"] as [String: any Sendable]
                        ] as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable]
            ]
        ]
        let content = #"<|tool_call>call:search{filters:{city: "Paris"}}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: tools))

        // Without the brace-form read the schema-typed conversion hands back the raw text, and the
        // tool receives a string where it declared an object.
        #expect(toolCall.function.arguments["filters"] == .object(["city": .string("Paris")]))
    }

    @Test("Gemma refuses to quote bare object values")
    func testGemmaBareValueStaysLiteral() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content = #"<|tool_call>call:search{filters:{city: Paris}}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        // Quoting a bare value would invent meaning, so the literal text is kept instead.
        #expect(toolCall.function.arguments["filters"] == .string("{city: Paris}"))
    }

    @Test("Gemma keeps an escaped value that resembles an object as a string")
    func testGemmaEscapedObjectShapedValueStaysString() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content = #"<|tool_call>call:notify{note:<|"|>{city: "Paris"}<|"|>}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.arguments["note"] == .string(#"{city: "Paris"}"#))
    }

    @Test("Gemma escaped values may contain protocol punctuation")
    func testGemmaEscapedValuePunctuation() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content =
            #"<|tool_call>call:notify{note:<|"|>a, b} and {c<|"|>,seen:false}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.arguments.count == 2)
        #expect(toolCall.function.arguments["note"] == .string("a, b} and {c"))
        #expect(toolCall.function.arguments["seen"] == .string("false"))
    }

    @Test("Gemma reads marker-quoted strings inside a nested object")
    func testGemmaMarkerStringsInNestedObject() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content =
            #"<|tool_call>call:fhir_search{resourceType:<|"|>Observation<|"|>,"#
            + #"searchParams:{_count:<|"|>1<|"|>,_sort:<|"|>effective_datetime-1<|"|>}}"#
            + #"<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: Self.gemmaSearchTools))

        #expect(toolCall.function.name == "fhir_search")
        #expect(toolCall.function.arguments.count == 2)
        #expect(toolCall.function.arguments["resourceType"] == .string("Observation"))
        #expect(
            toolCall.function.arguments["searchParams"]
                == .object(["_count": .string("1"), "_sort": .string("effective_datetime-1")]))
    }

    @Test("Gemma reads a single-key nested object with a marker-quoted string")
    func testGemmaSingleKeyNestedObject() throws {
        let value = try gemmaSearchParams(#"{name:<|"|>Maria Schneider<|"|>}"#)

        #expect(value == .object(["name": .string("Maria Schneider")]))
    }

    @Test("Gemma reads marker-quoted keys inside nested objects")
    func testGemmaMarkerQuotedNestedKeys() throws {
        // The chat template writes keys bare, but the model sometimes marker-quotes them.
        let value = try gemmaSearchParams(
            #"{<|"|>given name<|"|>:<|"|>Maria<|"|>,"#
                + #"filter:{<|"|>a b<|"|>:1,<|"|>code<|"|>:<|"|>8867-4<|"|>}}"#)

        #expect(
            value
                == .object([
                    "given name": .string("Maria"),
                    "filter": .object(["a b": .int(1), "code": .string("8867-4")]),
                ]))
    }

    @Test(
        "Gemma reads nested keys written with a marker or a leading space",
        arguments: [
            #"{_count:<|"|>1<|"|>,<|"|>_sort<|"|>:<|"|>-effectiveDateTime<|"|>}"#,
            #"{_count:<|"|>1<|"|>, _sort:<|"|>-effectiveDateTime<|"|>}"#,
        ])
    func testGemmaNestedKeyVariantsFromModelOutput(_ body: String) throws {
        // gemma-4-e2b-it wrote both shapes with thinking off; the template writes neither.
        let value = try gemmaSearchParams(body)

        #expect(value == .object(["_count": .string("1"), "_sort": .string("-effectiveDateTime")]))
    }

    @Test("Gemma trims a space before a top-level argument key")
    func testGemmaTopLevelKeyAfterSpace() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let tools = Self.gemmaTools("get_weather", ["city": "string", "days": "integer"])
        let content = #"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>, days:3}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: tools))

        #expect(toolCall.function.arguments.count == 2)
        #expect(toolCall.function.arguments["city"] == .string("Paris"))
        #expect(toolCall.function.arguments["days"] == .int(3))
    }

    @Test(
        "Gemma reads a marker-quoted top-level argument key",
        arguments: [
            #"{<|"|>city<|"|>:<|"|>Paris<|"|>,days:3}"#,
            #"{city:<|"|>Paris<|"|>, <|"|>days<|"|>:3}"#,
        ])
    func testGemmaMarkerQuotedTopLevelKey(_ body: String) throws {
        // The template writes keys bare. gemma-4-e2b-it marker-quoted a nested key in live
        // output; the top level is read the same way, as transformers and mlx-lm do.
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let tools = Self.gemmaTools("get_weather", ["city": "string", "days": "integer"])
        let content = "<|tool_call>call:get_weather\(body)<tool_call|>"

        let toolCall = try #require(parser.parse(content: content, tools: tools))

        #expect(toolCall.function.arguments.count == 2)
        #expect(toolCall.function.arguments["city"] == .string("Paris"))
        #expect(toolCall.function.arguments["days"] == .int(3))
    }

    @Test("Gemma reads marker-quoted strings in an array nested several objects deep")
    func testGemmaMarkerStringsInDeeplyNestedArray() throws {
        let marker = #"<|"|>"#
        let value = try gemmaSearchParams(
            "{filter:{code:{any:[\(marker)8867-4\(marker),\(marker)line one\nline two\(marker)]},"
                + "status:\(marker)final\(marker)}}")

        #expect(
            value
                == .object([
                    "filter": .object([
                        "code": .object([
                            "any": .array([.string("8867-4"), .string("line one\nline two")])
                        ]),
                        "status": .string("final"),
                    ])
                ]))
    }

    @Test("Gemma reads marker-quoted strings inside an array of objects")
    func testGemmaMarkerStringsInArrayOfObjects() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let tools = Self.gemmaTools("record_vitals", ["entries": "array", "codes": "array"])
        let content =
            #"<|tool_call>call:record_vitals{entries:["#
            + #"{code:<|"|>8867-4<|"|>,unit:<|"|>/min<|"|>},"#
            + #"{code:<|"|>8480-6<|"|>,unit:<|"|>mm[Hg]<|"|>}],"#
            + #"codes:[<|"|>a,b<|"|>,<|"|>c<|"|>]}<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: tools))

        #expect(toolCall.function.arguments.count == 2)
        #expect(
            toolCall.function.arguments["entries"]
                == .array([
                    .object(["code": .string("8867-4"), "unit": .string("/min")]),
                    .object(["code": .string("8480-6"), "unit": .string("mm[Hg]")]),
                ]))
        #expect(toolCall.function.arguments["codes"] == .array([.string("a,b"), .string("c")]))
    }

    @Test("Gemma reads bare scalars and marker-quoted strings mixed in one nested object")
    func testGemmaMixedScalarsAndMarkerStrings() throws {
        let value = try gemmaSearchParams(#"{active:true,_count:5,name:<|"|>Maria<|"|>}"#)

        #expect(
            value == .object(["active": .bool(true), "_count": .int(5), "name": .string("Maria")]))
    }

    @Test("Gemma keeps a raw newline inside a nested marker-quoted string")
    func testGemmaRawNewlineInNestedString() throws {
        let marker = #"<|"|>"#
        let value = try gemmaSearchParams("{note:\(marker)line one\nline two\(marker)}")

        #expect(value == .object(["note": .string("line one\nline two")]))
    }

    @Test("Gemma keeps a raw tab inside a nested marker-quoted string")
    func testGemmaRawTabInNestedString() throws {
        let marker = #"<|"|>"#
        let value = try gemmaSearchParams("{note:\(marker)dose\t5 mg\(marker)}")

        #expect(value == .object(["note": .string("dose\t5 mg")]))
    }

    @Test(
        "Gemma keeps other control characters inside a nested marker-quoted string",
        arguments: [
            "\r", "\r\n", "\u{0}", "\u{1}", "\u{8}", "\u{B}", "\u{C}", "\u{1B}", "\u{1F}", "\u{7F}",
        ])
    func testGemmaControlCharacterInNestedString(_ control: String) throws {
        let marker = #"<|"|>"#
        let value = try gemmaSearchParams("{note:\(marker)a\(control)b\(marker)}")

        #expect(value == .object(["note": .string("a\(control)b")]))
    }

    @Test("Gemma keeps quotes, backslashes and protocol punctuation inside a nested string")
    func testGemmaPunctuationInNestedString() throws {
        let value = try gemmaSearchParams(
            #"{q:<|"|>say "hi", C:\new\\dir {x:1}, [a]: \u0041<|"|>}"#)

        #expect(value == .object(["q": .string(#"say "hi", C:\new\\dir {x:1}, [a]: \u0041"#)]))
    }

    @Test("Gemma keeps empty and backslash-ended strings inside a nested object")
    func testGemmaEmptyAndTrailingBackslashInNestedString() throws {
        let value = try gemmaSearchParams(#"{a:<|"|><|"|>,b:<|"|>C:\<|"|>,c:<|"|>\\<|"|>}"#)

        #expect(
            value == .object(["a": .string(""), "b": .string(#"C:\"#), "c": .string(#"\\"#)]))
    }

    @Test("Gemma keeps non-ASCII text inside a nested marker-quoted string")
    func testGemmaNonASCIIInNestedString() throws {
        let value = try gemmaSearchParams(#"{name:<|"|>Jürgen Groß, Straße 5 🩺<|"|>}"#)

        #expect(value == .object(["name": .string("Jürgen Groß, Straße 5 🩺")]))
    }

    @Test("FunctionGemma reads escape-marker strings inside a nested object")
    func testFunctionGemmaNestedEscapeStrings() throws {
        let parser = GemmaFunctionParser(
            startTag: "<start_function_call>", endTag: "<end_function_call>",
            escapeMarker: "<escape>")
        let content =
            "<start_function_call>call:f{p:{a:<escape>x, y\nz<escape>,n:2}}<end_function_call>"

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(
            toolCall.function.arguments["p"] == .object(["a": .string("x, y\nz"), "n": .int(2)]))
    }

    @Test(
        "FunctionGemma keeps escape markers inside JSON-quoted nested strings",
        arguments: [
            (#"{"a":"x<escape>y<escape>z"}"#, "x<escape>y<escape>z"),
            (#"{a:"<escape>hi<escape>"}"#, "<escape>hi<escape>"),
        ])
    func testFunctionGemmaMarkersInsideQuotedString(_ literal: String, _ expected: String) throws {
        // Not in the dialect. Pins that text which already parses is read before any rewrite.
        let parser = GemmaFunctionParser(
            startTag: "<start_function_call>", endTag: "<end_function_call>",
            escapeMarker: "<escape>")
        let content = "<start_function_call>call:f{p:\(literal)}<end_function_call>"

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.arguments["p"] == .object(["a": .string(expected)]))
    }

    @Test(
        "FunctionGemma keeps the text of a brace value with an unpaired escape marker",
        arguments: [
            #"{a:"<escape>",b:yes}"#,
            #"{a:"<escape>x<escape>y<escape>",b:yes}"#,
        ])
    func testFunctionGemmaUnpairedEscapeMarker(_ literal: String) throws {
        let parser = GemmaFunctionParser(
            startTag: "<start_function_call>", endTag: "<end_function_call>",
            escapeMarker: "<escape>")
        let content = "<start_function_call>call:f{p:\(literal)}<end_function_call>"

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        // Malformed input. The last marker has no partner and `yes` is not JSON,
        // so the raw text is kept.
        #expect(toolCall.function.arguments.count == 1)
        #expect(toolCall.function.arguments["p"] == .string(literal))
    }

    @Test("FunctionGemma quotes a paired marker and keeps an unpaired one that follows")
    func testFunctionGemmaUnpairedMarkerAfterPairedString() throws {
        let parser = GemmaFunctionParser(
            startTag: "<start_function_call>", endTag: "<end_function_call>",
            escapeMarker: "<escape>")
        let literal = #"{a:<escape>x<escape>,b:"<escape>"}"#
        let content = "<start_function_call>call:f{p:\(literal)}<end_function_call>"

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        // Malformed input. The text after the unpaired marker is kept as is,
        // so `b` stays a JSON string.
        #expect(
            toolCall.function.arguments["p"]
                == .object(["a": .string("x"), "b": .string("<escape>")]))
    }

    @Test("Gemma reads a nested marker-quoted object without a tool schema")
    func testGemmaNestedMarkerObjectWithoutSchema() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content =
            #"<|tool_call>call:fhir_search{searchParams:{_count:<|"|>1<|"|>,_sort:<|"|>x<|"|>}}"#
            + #"<tool_call|>"#

        let toolCall = try #require(parser.parse(content: content, tools: nil))

        #expect(toolCall.function.arguments.count == 1)
        #expect(
            toolCall.function.arguments["searchParams"]
                == .object(["_count": .string("1"), "_sort": .string("x")]))
    }

    @Test("Gemma keeps the raw text of a brace value the schema declares a string")
    func testGemmaStringParameterKeepsRawBraceText() throws {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        // The template would marker-quote a string value. This pins that a string
        // parameter keeps raw brace text and skips the rewrite.
        let tools = Self.gemmaTools("annotate", ["payload": "string"])
        let raw = #"{note:<|"|>a<|"|>}"#
        let content = "<|tool_call>call:annotate{payload:\(raw)}<tool_call|>"

        let toolCall = try #require(parser.parse(content: content, tools: tools))

        #expect(toolCall.function.arguments["payload"] == .string(raw))
    }

    @Test("Gemma 4 processor reads a streamed nested marker-quoted object")
    func testGemma4ProcessorStreamedNestedMarkerObject() throws {
        let processor = ToolCallProcessor(format: .gemma4, tools: Self.gemmaSearchTools)
        let marker = #"<|"|>"#
        let content =
            "<|tool_call>call:fhir_search{resourceType:\(marker)Observation\(marker),"
            + "searchParams:{_count:\(marker)1\(marker),"
            + "note:\(marker)line one\nline two\(marker)}}<tool_call|>"

        var visible = ""
        for character in content {
            if let text = processor.processChunk(String(character)) { visible += text }
        }
        processor.processEOS()

        #expect(visible.isEmpty)
        #expect(processor.toolCalls.count == 1)
        let toolCall = try #require(processor.toolCalls.first)
        #expect(toolCall.function.arguments["resourceType"] == .string("Observation"))
        #expect(
            toolCall.function.arguments["searchParams"]
                == .object(["_count": .string("1"), "note": .string("line one\nline two")]))
    }

    @Test("Test Gemma 4 Format via ToolCallProcessor")
    func testGemma4FormatProcessor() throws {
        let processor = ToolCallProcessor(format: .gemma4)
        let content = #"<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>"#

        // Delivered one character at a time: the streaming path has to reassemble
        // the asymmetric Gemma 4 tags before the parser ever sees them.
        var visible = ""
        for character in content {
            if let text = processor.processChunk(String(character)) { visible += text }
        }
        processor.processEOS()

        #expect(visible.isEmpty)
        #expect(processor.toolCalls.count == 1)
        let toolCall = try #require(processor.toolCalls.first)
        #expect(toolCall.function.name == "get_weather")
        #expect(toolCall.function.arguments["city"] == .string("Tokyo"))
    }

    @Test("Test Gemma Format via ToolCallProcessor")
    func testGemmaFormatProcessor() throws {
        let processor = ToolCallProcessor(format: .gemma)
        let content = "<start_function_call>call:calculator{expression:2+2}<end_function_call>"

        _ = processor.processChunk(content)

        #expect(processor.toolCalls.count == 1)
        let toolCall = try #require(processor.toolCalls.first)
        #expect(toolCall.function.name == "calculator")
        #expect(toolCall.function.arguments["expression"] == .string("2+2"))
    }

    private static func gemmaTools(
        _ name: String, _ properties: [String: String]
    ) -> [[String: any Sendable]] {
        [
            [
                "function": [
                    "name": name,
                    "parameters": [
                        "type": "object",
                        "properties": properties.mapValues {
                            ["type": $0] as [String: any Sendable]
                        } as [String: any Sendable],
                    ] as [String: any Sendable],
                ] as [String: any Sendable]
            ]
        ]
    }

    private static let gemmaSearchTools = gemmaTools(
        "fhir_search", ["resourceType": "string", "searchParams": "object"])

    /// Parses a Gemma 4 `fhir_search` call and returns its `searchParams` argument.
    private func gemmaSearchParams(_ body: String) throws -> JSONValue? {
        let parser = GemmaFunctionParser(
            startTag: "<|tool_call>", endTag: "<tool_call|>", escapeMarker: #"<|"|>"#)
        let content = "<|tool_call>call:fhir_search{searchParams:\(body)}<tool_call|>"
        let toolCall = try #require(parser.parse(content: content, tools: Self.gemmaSearchTools))
        return toolCall.function.arguments["searchParams"]
    }

}
