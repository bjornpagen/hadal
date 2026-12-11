// SPDX-License-Identifier: AGPL-3.0-only
export module engine.json:read;

import std;
import engine.core;
import engine.simdjson;
import :core;

namespace engine::json {

template<class T>
[[nodiscard]] auto lift_parse(core::Result<T, ParseError> read) -> core::Result<T, ReadError> {
	return std::move(read).transform_error([](ParseError error) { return ReadError{.cause = error}; });
}

/** One value of a document being read under bounds `B`: borrowed, forward-only, read at most once in document order. */
export template<Bounds B>
    requires Enforceable<B>
class Value {
public:
	static constexpr Bounds bounds = B;

	[[nodiscard]] auto kind() -> core::Result<Kind, ReadError> { return lift_parse(value_.kind()); }
	[[nodiscard]] auto as_null() -> core::Result<void, ReadError> { return typed(Kind::Null, [](auto& raw) { return raw.null(); }); }
	[[nodiscard]] auto as_boolean() -> core::Result<bool, ReadError> { return typed(Kind::Boolean, [](auto& raw) { return raw.boolean(); }); }

	[[nodiscard]] auto as_integer() -> core::Result<std::int64_t, ReadError> {
		return expect(Kind::Integer).and_then([this] { return bounded_number(); }).and_then([this] { return lift_parse(value_.integer()); });
	}

	/** Reads a real, or an integer IEEE-754 binary64 represents exactly; integers that would round are a mismatch. */
	[[nodiscard]] auto as_real() -> core::Result<double, ReadError> {
		return kind().and_then([this](Kind found) -> core::Result<double, ReadError> {
			if (found != Kind::Real && found != Kind::Integer) {
				return mismatch(Kind::Real, found);
			}
			if (auto const ok = bounded_number(); !ok) {
				return std::unexpected(ok.error());
			}
			if (found == Kind::Real) {
				return lift_parse(value_.real());
			}
			return lift_parse(value_.integer()).and_then([](std::int64_t integer) -> core::Result<double, ReadError> {
				auto const rounded = static_cast<double>(integer);
				// 2^63 is the first double past the int64 range; below it the conversion back is defined.
				return (rounded >= 0x1p63 || static_cast<std::int64_t>(rounded) != integer) ? mismatch(Kind::Real, Kind::Integer)
				                                                                           : core::Result<double, ReadError>{rounded};
			});
		});
	}

	/** Unescaped string borrowed until the reader starts its next document. */
	[[nodiscard]] auto as_string() -> core::Result<std::string_view, ReadError> {
		return typed(Kind::String, [](auto& raw) { return raw.string(); }).and_then([](std::string_view text) -> core::Result<std::string_view, ReadError> {
			return text.size() > B.string_bytes ? refuse(ParseFault::StringTooLong) : core::Result<std::string_view, ReadError>{text};
		});
	}

	[[nodiscard]] auto as_object() -> core::Result<Object<B>, ReadError> {
		return enter_container<Object<B>>(Kind::Object, [](auto& raw) { return raw.object(); });
	}

	[[nodiscard]] auto as_array() -> core::Result<Array<B>, ReadError> {
		return enter_container<Array<B>>(Kind::Array, [](auto& raw) { return raw.array(); });
	}

	/** Exact text of the value as written, without trailing whitespace; only structure is validated. */
	[[nodiscard]] auto raw() -> core::Result<std::string_view, ReadError> { return lift_parse(value_.raw()); }

	/** Validates the entire value recursively under `B` and captures its exact text. */
	[[nodiscard]] auto capture() -> core::Result<JsonText, ReadError> {
		auto const text = reader_.text();
		return lift_parse(value_.offset(text)).and_then([this, text](std::size_t begin) -> core::Result<JsonText, ReadError> {
			return check(*this).transform([this, text, begin] {
				auto const end = reader_.offset();
				core::invariant(begin <= end && end <= text.size());
				auto const written = text.substr(begin, end - begin);
				return JsonText{written.substr(0, written.find_last_not_of(" \t\n\r") + 1)};
			});
		});
	}

private:
	friend class Reader<B>;
	friend class Object<B>;
	friend class Array<B>;

	Value(simdjson::Value value, Reader<B>& reader, std::size_t depth) : value_{std::move(value)}, reader_{reader}, depth_{depth} {}

	template<class Read>
	[[nodiscard]] auto typed(Kind expected, Read const& read) {
		return expect(expected).and_then([this, &read] { return lift_parse(read(value_)); });
	}

	template<class Container, class Open>
	[[nodiscard]] auto enter_container(Kind expected, Open const& open) -> core::Result<Container, ReadError> {
		return expect(expected).and_then([this, &open] -> core::Result<Container, ReadError> {
			if (depth_ + 1 > B.depth) {
				return refuse(ParseFault::TooDeep);
			}
			return lift_parse(open(value_)).transform([this](auto cursor) { return Container{std::move(cursor), reader_, depth_ + 1}; });
		});
	}

	[[nodiscard]] auto expect(Kind expected) -> core::Result<void, ReadError> {
		return kind().and_then([expected](Kind found) -> core::Result<void, ReadError> {
			return found == expected ? core::Result<void, ReadError>{} : mismatch(expected, found);
		});
	}

	[[nodiscard]] auto bounded_number() -> core::Result<void, ReadError> {
		return value_.token().size() > B.number_chars ? refuse(ParseFault::NumberTooLong) : core::Result<void, ReadError>{};
	}

	simdjson::Value value_;
	Reader<B>& reader_;
	std::size_t depth_;
};

export template<Bounds B>
    requires Enforceable<B>
struct Member {
	std::string_view name;
	Value<B> value;
};

/** Members of one JSON object under bounds `B`: iteration checks key length, count and uniqueness; `find` rewinds. */
export template<Bounds B>
    requires Enforceable<B>
class Object {
public:
	static constexpr Bounds bounds = B;

	[[nodiscard]] auto next() -> core::Result<std::optional<Member<B>>, ReadError> {
		return lift_parse(cursor_.next()).and_then([this](std::optional<simdjson::Field> field) -> core::Result<std::optional<Member<B>>, ReadError> {
			if (!field) {
				return std::nullopt;
			}
			if (++count_ > B.members) {
				return refuse(ParseFault::TooManyMembers);
			}
			if (field->name.size() > B.string_bytes) {
				return refuse(ParseFault::StringTooLong);
			}
			if (!names().insert(field->name).second) {
				return refuse(ParseFault::DuplicateKey);
			}
			return Member<B>{.name = field->name, .value = Value<B>{std::move(field->value), reader_, depth_}};
		});
	}

	[[nodiscard]] auto find(std::string_view name) -> core::Result<std::optional<Value<B>>, ReadError> {
		names().clear();
		count_ = 0;
		return lift_parse(cursor_.find(name)).transform([this](std::optional<simdjson::Value> found) -> std::optional<Value<B>> {
			return found ? std::optional{Value<B>{std::move(*found), reader_, depth_}} : std::nullopt;
		});
	}

	[[nodiscard]] auto member(std::string_view name) -> core::Result<Value<B>, ReadError> {
		return find(name).and_then([name](std::optional<Value<B>> found) -> core::Result<Value<B>, ReadError> {
			return found ? core::Result<Value<B>, ReadError>{std::move(*found)}
			             : std::unexpected(ReadError{.cause = MissingMember{.name = std::string{name}}});
		});
	}

private:
	friend class Value<B>;

	Object(simdjson::ObjectCursor cursor, Reader<B>& reader, std::size_t depth) : cursor_{std::move(cursor)}, reader_{reader}, depth_{depth} {
		names().clear();
	}

	[[nodiscard]] auto names() -> std::unordered_set<std::string_view>& { return reader_.names_[depth_]; }

	simdjson::ObjectCursor cursor_;
	Reader<B>& reader_;
	std::size_t depth_;
	std::size_t count_ = 0;
};

/** Elements of one JSON array under bounds `B`, read in document order. */
export template<Bounds B>
    requires Enforceable<B>
class Array {
public:
	static constexpr Bounds bounds = B;

	[[nodiscard]] auto size() -> core::Result<std::size_t, ReadError> {
		return lift_parse(cursor_.count()).and_then([](std::size_t count) -> core::Result<std::size_t, ReadError> {
			return count > B.members ? refuse(ParseFault::TooManyMembers) : core::Result<std::size_t, ReadError>{count};
		});
	}

	[[nodiscard]] auto next() -> core::Result<std::optional<Value<B>>, ReadError> {
		return lift_parse(cursor_.next()).and_then([this](std::optional<simdjson::Value> elem) -> core::Result<std::optional<Value<B>>, ReadError> {
			if (!elem) {
				return std::nullopt;
			}
			return ++count_ > B.members ? refuse(ParseFault::TooManyMembers)
			                            : core::Result<std::optional<Value<B>>, ReadError>{Value<B>{std::move(*elem), reader_, depth_}};
		});
	}

private:
	friend class Value<B>;
	Array(simdjson::ArrayCursor cursor, Reader<B>& reader, std::size_t depth) : cursor_{std::move(cursor)}, reader_{reader}, depth_{depth} {}

	simdjson::ArrayCursor cursor_;
	Reader<B>& reader_;
	std::size_t depth_;
	std::size_t count_ = 0;
};

/** Lazy forward-only JSON document reader under compile-time bounds `B`; stays address-stable while values borrow it. */
export template<Bounds B>
    requires Enforceable<B>
class Reader {
public:
	static constexpr Bounds bounds = B;

	[[nodiscard]] static auto make() -> core::Result<Reader, ReadError> {
		return lift_parse(simdjson::Parser::make(B.document_bytes)).transform([](auto parser) { return Reader{std::move(parser)}; });
	}

	[[nodiscard]] auto read(PaddedView text) -> core::Result<Value<B>, ReadError> {
		if (text.text().size() > B.document_bytes) {
			return refuse(ParseFault::TooLarge);
		}
		text_ = text.text();
		return lift_parse(parser_->iterate(text)).transform([this](simdjson::Value root) { return Value<B>{std::move(root), *this, 0}; });
	}

	[[nodiscard]] auto read_copy(std::string_view text) -> core::Result<Value<B>, ReadError> {
		if (text.size() > B.document_bytes) {
			return refuse(ParseFault::TooLarge);
		}
		copy_.assign(text);
		copy_.resize(text.size() + padding);
		return read(PaddedView::over(copy_, text.size()));
	}

	[[nodiscard]] auto finish() -> core::Result<void, ReadError> { return lift_parse(parser_->finish()); }

private:
	friend class Object<B>;
	friend class Value<B>;

	[[nodiscard]] auto text() const -> std::string_view { return text_; }
	[[nodiscard]] auto offset() const -> std::size_t { return parser_->offset(); }
	explicit Reader(std::unique_ptr<simdjson::Parser> parser) : parser_{std::move(parser)}, names_(B.depth + 1) {}

	std::unique_ptr<simdjson::Parser> parser_;
	std::string_view text_;
	std::string copy_;
	std::vector<std::unordered_set<std::string_view>> names_;
};

template<Bounds B, class Visit>
    requires Enforceable<B>
[[nodiscard]] auto walk_array(Value<B>& value, Visit const& visit) -> core::Result<void, ReadError> {
	return value.as_array().and_then([&visit](Array<B> array) -> core::Result<void, ReadError> {
		while (true) {
			auto elem = array.next();
			if (!elem || !*elem) {
				return elem ? core::Result<void, ReadError>{} : std::unexpected(elem.error());
			}
			if (auto const ok = visit(**elem); !ok) {
				return ok;
			}
		}
	});
}

template<Bounds B, class Visit>
    requires Enforceable<B>
[[nodiscard]] auto walk_object(Value<B>& value, Visit const& visit) -> core::Result<void, ReadError> {
	return value.as_object().and_then([&visit](Object<B> object) -> core::Result<void, ReadError> {
		while (true) {
			auto member = object.next();
			if (!member || !*member) {
				return member ? core::Result<void, ReadError>{} : std::unexpected(member.error());
			}
			auto& entry = **member;
			if (auto const ok = visit(entry.name, entry.value); !ok) {
				return ok;
			}
		}
	});
}

/** Recursively validates every element, member, string, number and bound of `value`. */
template<Bounds B>
    requires Enforceable<B>
auto check(Value<B> value) -> core::Result<void, ReadError> {
	auto const drop = [](auto const& read) { return read.transform([](auto const&) {}); };
	return value.kind().and_then([&](Kind kind) -> core::Result<void, ReadError> {
		switch (kind) {
		case Kind::Null:
			return value.as_null();
		case Kind::Boolean:
			return drop(value.as_boolean());
		case Kind::Integer:
			return drop(value.as_integer());
		case Kind::Real:
			return drop(value.as_real());
		case Kind::String:
			return drop(value.as_string());
		case Kind::Array:
			return walk_array(value, [](Value<B>& elem) { return check(std::move(elem)); });
		case Kind::Object:
			return walk_object(value, [](std::string_view, Value<B>& member) { return check(std::move(member)); });
		}
		std::unreachable();
	});
}

/** Validates an entire JSON text strictly under `B`, refusing trailing content. */
export template<Bounds B>
    requires Enforceable<B>
[[nodiscard]] auto check_text(Reader<B>& reader, std::string_view text) -> core::Result<void, ReadError> {
	return reader.read_copy(text).and_then([](Value<B> root) { return check(std::move(root)); }).and_then([&reader] { return reader.finish(); });
}

/** Borrowed path navigation step: object member name or zero-based array index. */
export using Step = std::variant<std::string_view, std::size_t>;

/**
 * Navigates `path` from `value`. Missing members, out-of-range indices and `null` intermediates yield `nullopt`;
 * structural or non-null kind mismatches return `ReadError`.
 */
export template<Bounds B>
    requires Enforceable<B>
[[nodiscard]] auto find_at(Value<B>& value, std::span<Step const> path) -> core::Result<std::optional<Value<B>>, ReadError> {
	if (path.empty()) {
		return value;
	}
	return value.kind().and_then([&](Kind kind) -> core::Result<std::optional<Value<B>>, ReadError> {
		if (kind == Kind::Null) {
			return value.as_null().transform([] { return std::optional<Value<B>>{}; });
		}
		auto const descend = [&](std::optional<Value<B>> next) -> core::Result<std::optional<Value<B>>, ReadError> {
			return next ? find_at(*next, path.subspan(1)) : core::Result<std::optional<Value<B>>, ReadError>{std::nullopt};
		};
		if (auto const name = core::alternative<std::string_view>(path.front())) {
			return value.as_object().and_then([name](Object<B> obj) { return obj.find(*name); }).and_then(descend);
		}
		return value.as_array().and_then([&, target = std::get<std::size_t>(path.front())](Array<B> arr) -> core::Result<std::optional<Value<B>>, ReadError> {
			for (auto index = std::size_t{0};; ++index) {
				auto elem = arr.next();
				if (!elem || !*elem) {
					return elem;
				}
				if (index == target) {
					return find_at(**elem, path.subspan(1));
				}
			}
		});
	});
}

export template<Bounds B>
    requires Enforceable<B>
[[nodiscard]] auto find_at(Object<B>& object, std::span<Step const> path) -> core::Result<std::optional<Value<B>>, ReadError> {
	core::invariant(!path.empty() && std::holds_alternative<std::string_view>(path.front()));
	return object.find(std::get<std::string_view>(path.front())).and_then([path](std::optional<Value<B>> next) {
		return next ? find_at(*next, path.subspan(1)) : core::Result<std::optional<Value<B>>, ReadError>{std::nullopt};
	});
}

export template<Bounds B>
    requires Enforceable<B>
[[nodiscard]] auto find_at(Reader<B>& reader, std::string_view document, std::span<Step const> path)
    -> core::Result<std::optional<Value<B>>, ReadError> {
	return reader.read_copy(document).and_then([path](Value<B> root) { return find_at(root, path); });
}

/** Anything `find_at` navigates from (`Value<B>` or `Object<B>`). */
export template<class Target>
concept PathSource = requires(Target& target, std::span<Step const> path) {
	{ Target::bounds } -> std::convertible_to<Bounds>;
	{ find_at(target, path) } -> std::same_as<core::Result<std::optional<Value<Target::bounds>>, ReadError>>;
};

export template<PathSource Target>
[[nodiscard]] auto find_at(Target& target, std::initializer_list<Step> path)
    -> core::Result<std::optional<Value<Target::bounds>>, ReadError> {
	return find_at(target, std::span<Step const>{path.begin(), path.size()});
}

export template<Bounds B>
    requires Enforceable<B>
[[nodiscard]] auto find_at(Reader<B>& reader, std::string_view document, std::initializer_list<Step> path)
    -> core::Result<std::optional<Value<B>>, ReadError> {
	return find_at(reader, document, std::span<Step const>{path.begin(), path.size()});
}

/** Applies `read` to the value at `path`, returning `nullopt` if absent or `null`. */
export template<class T, PathSource Target, class Read>
[[nodiscard]] auto read_at(Target& target, std::span<Step const> path, Read const& read) -> core::Result<std::optional<T>, ReadError> {
	return find_at(target, path).and_then([&read](std::optional<Value<Target::bounds>> found) -> core::Result<std::optional<T>, ReadError> {
		if (!found) {
			return std::nullopt;
		}
		auto leaf = std::move(*found);
		return leaf.kind().and_then([&](Kind kind) -> core::Result<std::optional<T>, ReadError> {
			if (kind == Kind::Null) {
				return leaf.as_null().transform([] { return std::optional<T>{}; });
			}
			return read(leaf).transform([](T decoded) { return std::optional<T>{std::move(decoded)}; });
		});
	});
}

export template<class T, PathSource Target, class Read>
[[nodiscard]] auto read_at(Target& target, std::initializer_list<Step> path, Read const& read) -> core::Result<std::optional<T>, ReadError> {
	return read_at<T>(target, std::span<Step const>{path.begin(), path.size()}, read);
}

export template<class T, Bounds B, class Read>
    requires Enforceable<B>
[[nodiscard]] auto read_at(Reader<B>& reader, std::string_view document, std::initializer_list<Step> path, Read const& read)
    -> core::Result<std::optional<T>, ReadError> {
	return reader.read_copy(document).and_then([&](Value<B> root) { return read_at<T>(root, path, read); });
}

export template<PathSource Target>
[[nodiscard]] auto string_at(Target& target, std::initializer_list<Step> path) -> core::Result<std::optional<std::string>, ReadError> {
	return read_at<std::string>(target, path, [](auto& v) { return v.as_string().transform([](std::string_view s) { return std::string{s}; }); });
}
export template<PathSource Target>
[[nodiscard]] auto integer_at(Target& target, std::initializer_list<Step> path) -> core::Result<std::optional<std::int64_t>, ReadError> {
	return read_at<std::int64_t>(target, path, [](auto& v) { return v.as_integer(); });
}
export template<PathSource Target>
[[nodiscard]] auto real_at(Target& target, std::initializer_list<Step> path) -> core::Result<std::optional<double>, ReadError> {
	return read_at<double>(target, path, [](auto& v) { return v.as_real(); });
}
export template<PathSource Target>
[[nodiscard]] auto boolean_at(Target& target, std::initializer_list<Step> path) -> core::Result<std::optional<bool>, ReadError> {
	return read_at<bool>(target, path, [](auto& v) { return v.as_boolean(); });
}
export template<PathSource Target>
[[nodiscard]] auto object_at(Target& target, std::initializer_list<Step> path) -> core::Result<std::optional<Object<Target::bounds>>, ReadError> {
	return read_at<Object<Target::bounds>>(target, path, [](auto& v) { return v.as_object(); });
}
export template<PathSource Target>
[[nodiscard]] auto array_at(Target& target, std::initializer_list<Step> path) -> core::Result<std::optional<Array<Target::bounds>>, ReadError> {
	return read_at<Array<Target::bounds>>(target, path, [](auto& v) { return v.as_array(); });
}
export template<PathSource Target>
[[nodiscard]] auto kind_at(Target& target, std::initializer_list<Step> path) -> core::Result<std::optional<Kind>, ReadError> {
	return find_at(target, path).and_then([](std::optional<Value<Target::bounds>> found) -> core::Result<std::optional<Kind>, ReadError> {
		return found ? found->kind().transform([](Kind k) { return std::optional<Kind>{k}; }) : core::Result<std::optional<Kind>, ReadError>{std::nullopt};
	});
}

}
