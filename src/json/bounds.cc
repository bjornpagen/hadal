// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:bounds;

import std;
import engine.model;

namespace engine::json {

/**
 * The bounds a read enforces, each refused with its own fault when exceeded. Different inputs have different
 * sizes (a chat request, a safetensors header, a model config), so each reader declares its own `Bounds` as a
 * constant and reads with it as a template argument: the bounds are compile-time facts, never runtime options.
 */
export struct Bounds {
	/** The longest text, in bytes; the reader's parser and copy buffer are sized to it once. */
	std::size_t document_bytes;
	/** The deepest nesting of arrays and objects; the outermost container is depth 1. */
	std::size_t depth;
	/** The longest string after unescaping, in bytes; member names included. */
	std::size_t string_bytes;
	/** The most elements in one array, or members in one object. */
	std::size_t members;
	/** The longest number literal, in characters. */
	std::size_t number_chars;
};

/** Bounds a reader can enforce: each admits at least one of what it bounds. */
export template<Bounds B>
concept Enforceable = B.document_bytes > 0 && B.depth > 0 && B.string_bytes > 0 && B.members > 0 && B.number_chars > 0;

/**
 * Worst-case serialized JSON bytes budgeted per context token (room for `\uXXXX`-escaped non-ASCII tokens plus
 * message framing and tool schemas).
 * @limitKind provisional
 * @owner src/json/bounds.cc
 * @unit bytes per token
 * @scope OpenAI request document budget multiplier over `model::max_positions`
 * @guards Parser and copy buffer memory (`64 MiB`) while ensuring real 1M-token prompts are never refused with 413.
 * @measure Peak serialized request size per prompt token across 1M-context multilingual and tool-heavy workloads.
 * @origin pre-existing per-token document allowance re-derived from `model::max_positions`
 * @recorded 2026-12-09
 */
inline constexpr std::size_t request_bytes_per_token = 64;

/**
 * Unescaped UTF-8 bytes budgeted per context token for any single JSON string (four times the typical 4 B/token
 * UTF-8 density, keeping one string at most one quarter of the whole document).
 * @limitKind provisional
 * @owner src/json/bounds.cc
 * @unit bytes per token
 * @scope OpenAI request single-string budget multiplier over `model::max_positions`
 * @guards Preventing one unescaped string from exhausting the entire document budget while admitting 1M-token prompts.
 * @measure Peak single-message byte length across 1M-context requests.
 * @origin pre-existing per-token string allowance re-derived from `model::max_positions`
 * @recorded 2026-12-09
 */
inline constexpr std::size_t request_string_bytes_per_token = 16;

/**
 * Published default nesting depth ceiling of simdjson's On-Demand parser (`SIMDJSON_DEFAULT_MAX_DEPTH`).
 * @limitKind published
 * @owner src/json/bounds.cc
 * @unit container nesting levels
 * @scope upper ceiling on JSON nesting enforced by the underlying simdjson parser
 * @constraint `SIMDJSON_DEFAULT_MAX_DEPTH = 1024`
 * @source simdjson v5.4.1 `include/simdjson/generic/ondemand/parser.h` (`DEFAULT_MAX_DEPTH = 1024`)
 * @quote "static constexpr size_t DEFAULT_MAX_DEPTH = 1024;"
 * @verified 2026-12-09
 */
inline constexpr std::size_t simdjson_default_max_depth = 1024;

/**
 * Maximum container nesting depth in an OpenAI API request (strictly within `simdjson_default_max_depth`).
 * @limitKind provisional
 * @owner src/json/bounds.cc
 * @unit container nesting levels
 * @scope OpenAI request JSON nesting depth
 * @guards Recursive descent stack frames in `json::check` and per-depth duplicate-key table allocation in `Reader`.
 * @measure Maximum JSON nesting depth across production OpenAI requests and embedded JSON Schemas.
 * @origin pre-existing request parser depth cap
 * @recorded 2026-12-09
 */
inline constexpr std::size_t request_max_depth = 64;

/**
 * Maximum elements in one JSON array or members in one JSON object in an OpenAI API request.
 * @limitKind provisional
 * @owner src/json/bounds.cc
 * @unit elements or members
 * @scope single JSON container in an OpenAI request
 * @guards Per-object duplicate-key hash-set memory and hash-collision CPU time on hostile flat containers.
 * @measure Peak array element and object member counts across multi-turn agent transcripts and tool catalogs.
 * @origin pre-existing request container cardinality cap
 * @recorded 2026-12-09
 */
inline constexpr std::size_t request_max_members = std::size_t{1} << 16U;

/**
 * Maximum character width of one JSON number literal in an OpenAI API request (exceeding the published 24-character
 * IEEE 754 binary64 shortest decimal round-trip representation).
 * @limitKind provisional
 * @owner src/json/bounds.cc
 * @unit ASCII characters
 * @scope single JSON number literal token
 * @guards CPU time spent scanning adversarially zero-padded numeric literals while admitting exact decimal expansions.
 * @measure Longest number literal produced by OpenAI SDK serializers.
 * @origin pre-existing request number-literal cap
 * @recorded 2026-12-09
 */
inline constexpr std::size_t request_max_number_chars = 128;

/**
 * Maximum serialized OpenAI request document size derived from the model's native 1M context (`64 MiB`).
 * @limitKind derived
 * @owner src/json/bounds.cc
 * @unit bytes
 * @scope OpenAI request JSON document length (`POST /v1/responses`, `POST /v1/chat/completions`)
 * @derivation `model::max_positions * request_bytes_per_token` (`1,048,576 * 64 = 67,108,864`)
 * @from device/model.h engine::model::max_positions
 */
inline constexpr std::size_t request_document_bytes = model::max_positions * request_bytes_per_token;

/**
 * Maximum unescaped string length in an OpenAI request derived from the model's native 1M context (`16 MiB`).
 * @limitKind derived
 * @owner src/json/bounds.cc
 * @unit bytes
 * @scope single unescaped JSON string in an OpenAI request
 * @derivation `model::max_positions * request_string_bytes_per_token` (`1,048,576 * 16 = 16,777,216`)
 * @from device/model.h engine::model::max_positions
 */
inline constexpr std::size_t request_string_bytes = model::max_positions * request_string_bytes_per_token;

/** The bounds of an OpenAI request (`POST /v1/responses` and `POST /v1/chat/completions`). */
export inline constexpr Bounds request_bounds{
    .document_bytes = request_document_bytes,
    .depth = request_max_depth,
    .string_bytes = request_string_bytes,
    .members = request_max_members,
    .number_chars = request_max_number_chars,
};

static_assert(Enforceable<request_bounds>);
static_assert(request_bounds.document_bytes == std::size_t{64} << 20U, "64 MiB document bound for 1M context");
static_assert(request_bounds.string_bytes == std::size_t{16} << 20U, "16 MiB string bound for 1M context");
static_assert(request_bounds.document_bytes >= (3 * request_bounds.string_bytes) + 4,
              "worst-case \\uXXXX-escaped string at string_bytes fits inside document_bytes");
static_assert(request_bounds.depth <= simdjson_default_max_depth, "request depth stays within simdjson's published ceiling");

}
