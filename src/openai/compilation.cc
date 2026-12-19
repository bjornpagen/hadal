// SPDX-License-Identifier: AGPL-3.0-only
export module engine.openai:compilation;

import std;
import engine.core;
import engine.grammar;
import engine.http;
import engine.net;
import engine.sha256;
import engine.thread_pool;
import :boundary;
import :compile;
import :error;
import :validate;

namespace engine::openai {

[[nodiscard]] auto bind_output(Binding request, std::optional<grammar::Grammar> plan) -> Submission {
	return Submission{.tag = std::move(request.tag), .prompt = std::move(request.prompt), .grammar = std::move(plan),
	                  .tools = std::move(request.tools), .sampling = request.sampling, .limit = request.limit,
	                  .logprobs = request.logprobs, .top_logprobs = request.top_logprobs};
}

struct Compile {
	http::Exchange exchange;
	net::Clock::time_point deadline;
	std::variant<std::string, Binding> input;
};

/** The catalog never crosses threads. Submissions own the compiled language through cancellation or completion. */
class Compiler {
public:
	explicit Compiler(http::Poster<Update> poster) : poster_{poster} {}

	auto operator()(std::span<Compile> commands, std::stop_token const& stop) -> thread_pool::WorkerState {
		for (auto& job : commands) {
			if (stop.stop_requested()) { return thread_pool::WorkerState::Finished; }
			poster_.post_until_stopped(Compiled{.exchange = job.exchange, .result = compile(job)}, stop);
		}
		return thread_pool::WorkerState::Idle;
	}

private:
	[[nodiscard]] auto compile(Compile& job) -> core::Result<std::variant<std::string, Submission>, ApiError> {
		if (net::Clock::now() >= job.deadline) {
			return std::unexpected(ApiError{.code = Code::EngineBusy, .message = "grammar admission deadline expired", .param = std::nullopt});
		}
		if (auto const bytes = core::alternative<std::string>(job.input)) {
			auto id = catalog_.install(*bytes);
			if (!id) { return std::unexpected(grammar_refusal(id.error())); }
			return std::format("{}", *id);
		}
		auto& request = std::get<Binding>(job.input);
		auto plan = compile_output(request.tools, request.choice, request.format, request.effort, catalog_);
		if (!plan) { return std::unexpected(plan.error()); }
		return bind_output(std::move(request), *std::move(plan));
	}

	GrammarCatalog catalog_;
	http::Poster<Update> poster_;
};

using CompilationWorker = thread_pool::DedicatedWorker<Compile, http::max_connections>;

}
