// Copyright © 2025 Apple Inc.

import Foundation

/// Parser for MiniCPM5's format, with no wrapper around the call:
/// `<function name="f"><param name="k">v</param></function>`.
///
/// The chat template wraps a value containing `<`, `&` or a newline in
/// `<![CDATA[…]]>`; any other value is written raw, with no entity escaping.
/// Several calls in one turn are written back to back.
///
/// The start tag is the call's own opening, so the processor may hand over the
/// content with or without it (a streamed call keeps it; `parseEOS` splits on
/// it), and with or without the closing tag. Both are tolerated.
public struct MiniCPM5ToolCallParser: ToolCallParser, Sendable {
    public let startTag: String? = "<function name="
    public let endTag: String? = "</function>"

    public init() {}

    public func parse(content: String, tools: [[String: any Sendable]]?) -> ToolCall? {
        var text = content.trimmingCharacters(in: .whitespacesAndNewlines)
        if let start = startTag, let range = text.range(of: start) {
            text = String(text[range.upperBound...])
        }
        if let end = endTag, let range = text.range(of: end, options: .backwards) {
            text = String(text[..<range.lowerBound])
        }

        // Function name: the attribute value before the first `>`.
        guard let nameEnd = text.firstIndex(of: ">") else { return nil }
        let funcName = extractName(String(text[..<nameEnd]))
        guard !funcName.isEmpty else { return nil }

        let paramConfig = getParameterConfig(funcName: funcName, tools: tools)
        var arguments: [String: any Sendable] = [:]
        let body = String(text[text.index(after: nameEnd)...])

        var searchRange = body.startIndex ..< body.endIndex
        while let paramStart = body.range(of: "<param name=", range: searchRange) {
            guard
                let paramNameEnd = body.range(
                    of: ">", range: paramStart.upperBound ..< body.endIndex)
            else { break }
            let paramName = extractName(
                String(body[paramStart.upperBound ..< paramNameEnd.lowerBound]))

            // A CDATA value may itself contain `</param>`, so look for the
            // CDATA's end first when the value opens one.
            let valueStart = paramNameEnd.upperBound
            var closeSearchStart = valueStart
            let rest = body[valueStart...]
            if rest.hasPrefix("<![CDATA["),
                let cdataEnd = body.range(of: "]]>", range: valueStart ..< body.endIndex)
            {
                closeSearchStart = cdataEnd.upperBound
            }
            guard
                let paramEnd = body.range(
                    of: "</param>", range: closeSearchStart ..< body.endIndex)
            else { break }

            var value = String(body[valueStart ..< paramEnd.lowerBound])
            let isCData = value.hasPrefix("<![CDATA[") && value.hasSuffix("]]>")
            if isCData {
                value = String(value.dropFirst("<![CDATA[".count).dropLast("]]>".count))
            } else {
                value = value.trimmingCharacters(in: .whitespacesAndNewlines)
            }

            let paramSchema = paramConfig[paramName] as? [String: any Sendable]
            let paramTypes = extractTypesFromSchema(paramSchema)
            var converted = convertValueWithTypes(value, types: paramTypes)
            // The template writes a value with a bare `{{ param_value }}`, which
            // Python's Jinja renders as a Python literal: the model learned
            // `[['Region', '=', 'West']]`, not JSON. Read that form too where
            // the schema wants a list or an object and JSON could not.
            if converted is String, !isCData,
                !Set(paramTypes.map { $0.lowercased() }).isDisjoint(with: ["array", "object"]),
                let literal = tryParsePythonLiteral(value)
            {
                converted = literal
            }
            arguments[paramName] = converted

            searchRange = paramEnd.upperBound ..< body.endIndex
        }

        return ToolCall(function: .init(name: funcName, arguments: arguments))
    }
}
