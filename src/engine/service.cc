// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:service;

import std;
import engine.core;
import engine.http;
import engine.kv;
import engine.model;
import engine.net;
import engine.openai;
import engine.sched;
import engine.thread_pool;
import :error;
import :image;
import :backend;
import :runtime;

namespace engine::engine {

/** Explicit server configuration supplied by the caller; zero hidden library defaults. */
export struct ServerConfig {
	net::Endpoint endpoint;
	BakedBundle bundle;
	RuntimeConfig runtime;
	std::chrono::milliseconds read_timeout;
	std::chrono::milliseconds write_timeout;
};

/** Wall-clock and SplitMix64 entropy source satisfying `openai::Sources`. */
export class SystemSources {
public:
	[[nodiscard]] static auto system() -> SystemSources {
		auto dev = std::random_device{};
		auto const hi = std::uint64_t{dev()};
		auto const lo = std::uint64_t{dev()};
		return SystemSources{(hi << 32U) | lo};
	}

	[[nodiscard]] static constexpr auto seeded(std::uint64_t seed) -> SystemSources {
		return SystemSources{seed};
	}

	[[nodiscard]] auto unix_seconds() const -> std::int64_t {
		return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count();
	}

	[[nodiscard]] auto draw() -> std::uint64_t {
		state_ += 0x9e37'79b9'7f4a'7c15ULL;
		return core::splitmix64(state_);
	}

private:
	explicit constexpr SystemSources(std::uint64_t seed) : state_{seed} {}

	std::uint64_t state_;
};

static_assert(openai::Sources<SystemSources>, "SystemSources satisfies openai::Sources");

struct ExchangeBinding {
	http::Exchange exchange;
	sched::RequestHandle request;
};

struct SubmitCommand {
	http::Exchange exchange;
	openai::Submission submission;
};

struct CancelCommand {
	http::Exchange exchange;
};

using WorkerCommand = std::variant<SubmitCommand, CancelCommand>;

using thread_pool::WorkerState;

template<DeviceBackend Backend, kv::Geometry G>
struct Inference {
	BasicRuntime<Backend, G> runtime;
	http::Poster<openai::Update> poster;
	openai::Front front;
	std::vector<ExchangeBinding> bindings;

	[[nodiscard]] auto submit(http::Exchange exchange, openai::Submission submission) -> core::Result<openai::Output, EngineError> {
		auto const logprobs = submission.logprobs;
		auto const top_logprobs = submission.top_logprobs;
		auto prepared = front.prepare(runtime.tokenizer(), std::move(submission));
		auto submitted = runtime.submit_request(RuntimeRequest{
		    .tag = std::move(prepared.tag),
		    .submission = std::move(prepared.request),
		    .grammar = std::move(prepared.grammar),
		    .reply = std::move(prepared.reply),
		    .logprobs = logprobs,
		    .top_logprobs = top_logprobs,
		});
		if (!submitted) {
			if (auto const too_long = core::alternative<sched::PromptTooLong>(submitted.error().cause)) {
				return front.refused(*too_long);
			}
			// The HTTP admission bound covers all scheduler slots unless a generation has retired.
			static_assert(openai::server_limits.requests <= sched::max_requests);
			return refuse(EngineFault::RuntimeFailed, "scheduler exhausted its request handles");
		}
		bindings.push_back(ExchangeBinding{.exchange = exchange, .request = submitted->request});
		return front.accepted();
	}

	auto cancel(http::Exchange exchange) -> void {
		auto const found = std::ranges::find(bindings, exchange, &ExchangeBinding::exchange);
		if (found != bindings.end()) {
			runtime.cancel_request(found->request);
		}
	}

	[[nodiscard]] auto operator()(std::span<WorkerCommand> commands, std::stop_token const& stop) -> WorkerState {
		auto const post = [&](openai::Update update) { poster.post_until_stopped(std::move(update), stop); };
		auto const fail = [&](EngineError error) {
			post(front.failed(openai::EngineError<EngineError>{.cause = std::move(error)}));
			return WorkerState::Finished;
		};
		auto receipts = std::vector<openai::Addressed>{};
		receipts.reserve(commands.size());
		for (auto& command : commands) {
			if (stop.stop_requested()) { return WorkerState::Finished; }
			if (auto const request = core::alternative<SubmitCommand>(command)) {
				auto output = submit(request->exchange, std::move(request->submission));
				if (!output) { return fail(std::move(output.error())); }
				receipts.push_back({.exchange = request->exchange, .output = *std::move(output)});
			} else {
				cancel(std::get<CancelCommand>(command).exchange);
			}
		}
		if (!receipts.empty()) {
			post(front.batch(std::move(receipts)));
			post(front.status(runtime.openai_snapshot()));
		}
		if (stop.stop_requested()) { return WorkerState::Finished; }
		if (!runtime.has_work()) { return WorkerState::Idle; }
		auto stepped = runtime.step();
		if (!stepped) { return fail(std::move(stepped.error())); }
		auto addressed = std::vector<openai::Addressed>{};
		addressed.reserve(stepped->outputs.size());
		for (auto& item : stepped->outputs) {
			auto const found = std::ranges::find(bindings, item.request, &ExchangeBinding::request);
			core::invariant(found != bindings.end());
			auto const exchange = found->exchange;
			auto const terminal = openai::terminal(item.output);
			addressed.push_back(openai::Addressed{.exchange = exchange, .output = std::move(item.output)});
			if (terminal) {
				bindings.erase(found);
			}
		}
		if (!addressed.empty()) {
			post(front.batch(std::move(addressed)));
		}
		post(front.status(runtime.openai_snapshot()));
		return runtime.has_work() ? WorkerState::Running : WorkerState::Idle;
	}
};

class EngineAdapter {
	// A cancellation may cross a posted terminal update. Budget one stale cancellation per previous exchange
	// in addition to every new exchange's submit and cancel before the worker next takes the queue.
	using Worker = thread_pool::DedicatedWorker<WorkerCommand, openai::intake_capacity + openai::server_limits.requests>;

public:
	template<DeviceBackend Backend, kv::Geometry G>
	explicit EngineAdapter(Inference<Backend, G> inference) : worker_{std::make_unique<Worker>(std::move(inference))} {}

	auto submit(http::Exchange exchange, openai::Submission submission) -> void {
		worker_->post(SubmitCommand{.exchange = exchange, .submission = std::move(submission)});
	}

	auto cancel(http::Exchange exchange) -> void { worker_->post(CancelCommand{.exchange = exchange}); }

private:
	std::unique_ptr<Worker> worker_;
};

export template<DeviceBackend Backend, kv::Geometry G>
class BasicEngineServer {
public:
	using ServiceType = openai::Service<EngineAdapter, SystemSources>;

	[[nodiscard]] static auto open(Backend backend, ServerConfig config, SystemSources sources)
	    -> core::Result<BasicEngineServer, EngineError> {
		if (config.read_timeout <= std::chrono::milliseconds::zero() || config.write_timeout <= std::chrono::milliseconds::zero()) {
			return refuse(EngineFault::CliInvalid, "HTTP read and write timeouts must be positive");
		}
		auto runtime = BasicRuntime<Backend, G>::open(std::move(backend), std::move(config.bundle), config.runtime);
		if (!runtime) {
			return std::unexpected(runtime.error());
		}
		auto front = openai::Front::make();
		if (!front) {
			return refuse(EngineFault::RuntimeFailed, "failed initializing OpenAI chat renderer");
		}
		auto server = openai::Server::open(http::ServerConfig{
		    .endpoint = config.endpoint,
		    .read_timeout = config.read_timeout,
		    .write_timeout = config.write_timeout,
		    .id_seed = sources.draw(),
		});
		if (!server) {
			return std::unexpected(from_net_error(EngineFault::BindFailed, server.error()));
		}
		auto const poster = server->poster();
		// No producer exists yet, so both initial updates fit before the reactor starts draining.
		static_assert(http::max_posted_messages >= 2);
		core::invariant(poster.post(openai::Ready{}) == net::Posted::Accepted);
		core::invariant(poster.post(front->status(runtime->openai_snapshot())) == net::Posted::Accepted);
		auto inference = Inference<Backend, G>{.runtime = *std::move(runtime), .poster = poster, .front = *std::move(front), .bindings = {}};
		inference.bindings.reserve(openai::server_limits.requests);
		auto adapter = EngineAdapter{std::move(inference)};
		auto service = ServiceType::open(std::move(adapter), sources);
		if (!service) {
			return refuse(EngineFault::RuntimeFailed, "failed initializing OpenAI HTTP service gate");
		}
		auto instance = BasicEngineServer{std::move(*server), std::move(*service)};
		// Deliver the initial Ready + Snapshot updates immediately so clients never observe a stale Loading state.
		if (auto const primed = instance.server_.turn(instance.service_, net::Clock::now()); !primed) {
			return std::unexpected(from_net_error(EngineFault::RuntimeFailed, primed.error()));
		}
		return instance;
	}

	BasicEngineServer(BasicEngineServer const&) = delete;
	auto operator=(BasicEngineServer const&) -> BasicEngineServer& = delete;
	BasicEngineServer(BasicEngineServer&&) noexcept = default;
	auto operator=(BasicEngineServer&&) -> BasicEngineServer& = delete;
	~BasicEngineServer() = default;

	[[nodiscard]] auto port() const -> std::uint16_t { return server_.port(); }

	[[nodiscard]] auto stop_on_signals() -> core::Result<void, EngineError> {
		auto const armed = server_.stop_on_signals();
		return armed ? core::Result<void, EngineError>{} : std::unexpected(from_net_error(EngineFault::RuntimeFailed, armed.error()));
	}

	/** Initiates graceful stop: stops accepting new connections and drains in-flight requests. */
	auto stop() -> void { server_.stop(); }

	[[nodiscard]] auto turn(std::optional<net::Deadline> until) -> core::Result<http::Turn, EngineError> {
		return server_.turn(service_, until).transform_error([](net::NetError error) {
			return from_net_error(EngineFault::RuntimeFailed, error);
		});
	}

	[[nodiscard]] auto run() -> core::Result<void, EngineError> {
		return server_.run(service_).transform_error([](net::NetError error) {
			return from_net_error(EngineFault::RuntimeFailed, error);
		});
	}

private:
	BasicEngineServer(openai::Server server, ServiceType service)
	    : server_{std::move(server)}, service_{std::move(service)} {}

	// `server_` (mailbox owner) outlives `service_` (worker + poster owner), so reverse-order teardown joins the worker first.
	openai::Server server_;
	ServiceType service_;
};

/** Dispatch once at startup. Smaller KV blocks need more blocks to store the same recurrent state. */
export template<std::size_t I = 0, std::invocable<std::uint16_t> Listening>
[[nodiscard]] auto serve(ServerConfig&& config, SystemSources sources, Listening listening) -> core::Result<void, EngineError> {
	if constexpr (I == budget_table.size()) {
		return refuse(EngineFault::TierMismatch, "no compiled server for the requested precision profile");
	} else {
		if constexpr (budget_table[I].has_value()) {
			constexpr auto geometry = kv::geometry_for(*budget_table[I]);
			static_assert(geometry.snapshot_blocks * budget_table[I]->kv_block_bytes >=
			              model::snapshot_state_bytes_per_slot(model::GdnStateFormat::Fp32));
			auto const p = config.bundle.profile();
			if (budget_index(p.weight_tier, p.dense_format, p.kv_format, p.mtp) == I) {
				auto server = BasicEngineServer<CudaBackend, geometry>::open(CudaBackend{}, std::move(config), sources);
				if (!server) { return std::unexpected(server.error()); }
				if (auto const armed = server->stop_on_signals(); !armed) { return armed; }
				listening(server->port());
				return server->run();
			}
		}
		return serve<I + 1>(std::move(config), sources, std::move(listening));
	}
}

}
