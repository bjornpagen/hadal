// SPDX-License-Identifier: AGPL-3.0-only
export module engine.engine:service;

import std;
import engine.chat;
import engine.core;
import engine.http;
import engine.hugepage;
import engine.kv;
import engine.model;
import engine.net;
import engine.openai;
import engine.sampling;
import engine.sched;
import engine.spec;
import engine.thread_pool;
import :error;
import :image;
import :backend;
import :runtime;

namespace engine::engine {

/** Selects whether `BasicRuntime::step()` runs inline on the HTTP reactor thread or on a dedicated worker thread. */
export enum class ExecutionMode : std::uint8_t {
	Inline,
	DedicatedWorker,
};

/** Explicit server configuration supplied by the caller; zero hidden library defaults. */
export struct ServerConfig {
	net::Address bind_address;
	std::uint16_t port;
	std::string image_path;
	ExpectedProfile profile;
	sampling::ReplyMode default_reply_mode;
	hugepage::AllocationPolicy ple_policy;
	hugepage::AllocationPolicy host_slab_policy;
	spec::SamConfig sam_config;
	std::chrono::milliseconds step_deadline;
	std::chrono::milliseconds read_timeout;
	std::chrono::milliseconds write_timeout;
	ExecutionMode execution_mode;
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

[[nodiscard]] auto is_terminal_output(openai::Output const& output) -> bool {
	return std::holds_alternative<openai::PromptTooLong>(output) || std::holds_alternative<openai::Finished>(output) ||
	       std::holds_alternative<openai::Overran>(output) || std::holds_alternative<openai::Cancelled>(output);
}

enum class AdapterHealth : std::uint8_t { Running, Failed };

/** Owned state driven either inline on the reactor thread or exclusively by `DedicatedWorker<WorkerCommand>`. */
template<DeviceBackend Backend, kv::Geometry G>
struct AdapterCore {
	std::unique_ptr<BasicRuntime<Backend, G>> runtime;
	http::Poster<openai::Update> poster;
	openai::Front front;
	std::vector<ExchangeBinding> bindings;
	AdapterHealth health = AdapterHealth::Running;

	auto post(openai::Update update) const -> void {
		std::ignore = poster.post(std::move(update));
	}

	[[nodiscard]] auto post_ready() const -> bool {
		auto const ok_ready = poster.post(openai::Update{openai::Ready{}}) == net::Posted::Accepted;
		auto const ok_snap = poster.post(front.status(runtime->openai_snapshot())) == net::Posted::Accepted;
		return ok_ready && ok_snap;
	}

	auto handle_submit(http::Exchange exchange, openai::Submission submission) -> void {
		if (health == AdapterHealth::Failed) {
			post(front.batch({openai::Addressed{.exchange = exchange, .output = front.cancelled()}}));
			return;
		}
		auto const reply_mode =
		    openai::thinking_of(submission.prompt) == chat::Thinking::Enabled ? sampling::ReplyMode::Thinking : sampling::ReplyMode::NonThinking;
		auto const logprobs = submission.logprobs;
		auto const top_logprobs = submission.top_logprobs;
		auto prepared = front.prepare(runtime->tokenizer(), std::move(submission));
		auto submitted = runtime->submit_request(RuntimeRequest{
		    .tag = std::move(prepared.tag),
		    .submission = std::move(prepared.request),
		    .grammar = std::move(prepared.grammar),
		    .reply = std::move(prepared.reply),
		    .reply_mode = reply_mode,
		    .regime = spec::RegimeHint::Adaptive,
		    .logprobs = logprobs,
		    .top_logprobs = top_logprobs,
		});
		if (!submitted) {
			if (auto const too_long = core::alternative<sched::PromptTooLong>(submitted.error().cause)) {
				post(front.batch({openai::Addressed{.exchange = exchange, .output = front.refused(*too_long)}}));
				return;
			}
			post(front.batch({openai::Addressed{.exchange = exchange, .output = front.cancelled()}}));
			return;
		}
		bindings.push_back(ExchangeBinding{.exchange = exchange, .request = submitted->request});
		post(front.batch({openai::Addressed{.exchange = exchange, .output = front.accepted()}}));
		post(front.status(runtime->openai_snapshot()));
	}

	auto handle_cancel(http::Exchange exchange) -> void {
		auto const found = std::ranges::find(bindings, exchange, &ExchangeBinding::exchange);
		if (found != bindings.end()) {
			runtime->cancel_request(found->request);
		}
	}

	[[nodiscard]] auto step_once() -> core::Result<StepProgress, EngineError> {
		if (health == AdapterHealth::Failed) {
			return StepProgress::Idle;
		}
		auto stepped = runtime->step();
		if (!stepped) {
			health = AdapterHealth::Failed;
			auto const err = openai::EngineError<EngineError>{.cause = stepped.error()};
			post(front.failed(err));
			bindings.clear();
			return std::unexpected(stepped.error());
		}
		auto addressed = std::vector<openai::Addressed>{};
		addressed.reserve(stepped->outputs.size());
		for (auto& item : stepped->outputs) {
			auto const found = std::ranges::find(bindings, item.request, &ExchangeBinding::request);
			if (found == bindings.end()) {
				continue;
			}
			auto const exchange = found->exchange;
			auto const terminal = is_terminal_output(item.output);
			addressed.push_back(openai::Addressed{.exchange = exchange, .output = std::move(item.output)});
			if (terminal) {
				bindings.erase(found);
			}
		}
		if (!addressed.empty()) {
			post(front.batch(std::move(addressed)));
		}
		if (stepped->progress == StepProgress::RanCycle || !stepped->events.empty()) {
			post(front.status(runtime->openai_snapshot()));
		}
		return stepped->progress;
	}
};

/**
 * Adapts `BasicRuntime<Backend, G>` to `openai::Engine`. In `ExecutionMode::DedicatedWorker`, submission and
 * cancellation enqueue onto a dedicated OS worker thread so the HTTP reactor never blocks on GPU waits.
 */
export template<DeviceBackend Backend, kv::Geometry G>
class EngineAdapter {
public:
	EngineAdapter(std::unique_ptr<BasicRuntime<Backend, G>> runtime, http::Poster<openai::Update> poster, openai::Front front,
	              ExecutionMode mode)
	    : mode_{mode},
	      reactor_poster_{poster},
	      core_{std::make_unique<AdapterCore<Backend, G>>(AdapterCore<Backend, G>{
	          .runtime = std::move(runtime),
	          .poster = poster,
	          .front = std::move(front),
	          .bindings = {},
	      })} {
		core_->bindings.reserve(http::max_connections);
	}

	/** Posts initial Ready + Snapshot updates, then starts the dedicated worker thread if configured. */
	[[nodiscard]] auto start() -> bool {
		if (!core_->post_ready()) {
			return false;
		}
		if (mode_ == ExecutionMode::DedicatedWorker) {
			auto& core_ref = *core_;
			// `worker_` is declared after `core_`, so the worker joins before `core_` is destroyed.
			worker_ = std::make_unique<thread_pool::DedicatedWorker<WorkerCommand>>(
			    openai::intake_capacity * 2,
			    [&core_ref](WorkerCommand cmd) {
				    core::match(
				        cmd,
				        [&core_ref](SubmitCommand& s) { core_ref.handle_submit(s.exchange, std::move(s.submission)); },
				        [&core_ref](CancelCommand const& c) { core_ref.handle_cancel(c.exchange); });
			    },
			    [&core_ref] -> bool {
				    if (core_ref.health == AdapterHealth::Failed || !core_ref.runtime->has_work()) {
					    return false;
				    }
				    auto const stepped = core_ref.step_once();
				    return stepped.has_value() && core_ref.runtime->has_work();
			    });
		}
		return true;
	}

	auto submit(http::Exchange exchange, openai::Submission submission) -> void {
		if (mode_ == ExecutionMode::DedicatedWorker) {
			core::invariant(worker_ != nullptr);
			if (!worker_->post(WorkerCommand{SubmitCommand{.exchange = exchange, .submission = std::move(submission)}})) {
				auto items = std::vector<openai::Addressed>{openai::Addressed{.exchange = exchange, .output = openai::Cancelled{}}};
				std::ignore = reactor_poster_.post(openai::Update{openai::Outputs{.items = std::move(items)}});
			}
			return;
		}
		core_->handle_submit(exchange, std::move(submission));
	}

	auto cancel(http::Exchange exchange) -> void {
		if (mode_ == ExecutionMode::DedicatedWorker) {
			core::invariant(worker_ != nullptr);
			std::ignore = worker_->post(WorkerCommand{CancelCommand{.exchange = exchange}});
			return;
		}
		core_->handle_cancel(exchange);
	}

	[[nodiscard]] auto execution_mode() const -> ExecutionMode { return mode_; }

	[[nodiscard]] auto has_inline_work() const -> bool {
		return mode_ == ExecutionMode::Inline && core_->runtime->has_work();
	}

	/** Advances one inline runtime cycle (only valid in `ExecutionMode::Inline`). */
	[[nodiscard]] auto tick() -> core::Result<StepProgress, EngineError> {
		core::invariant(mode_ == ExecutionMode::Inline);
		return core_->step_once();
	}

	[[nodiscard]] auto runtime() const -> BasicRuntime<Backend, G> const& {
		core::invariant(mode_ == ExecutionMode::Inline);
		return *core_->runtime;
	}

	[[nodiscard]] auto runtime() -> BasicRuntime<Backend, G>& {
		core::invariant(mode_ == ExecutionMode::Inline);
		return *core_->runtime;
	}

private:
	ExecutionMode mode_;
	http::Poster<openai::Update> reactor_poster_;
	std::unique_ptr<AdapterCore<Backend, G>> core_;
	// Declared last so the worker thread stops and joins before `core_` and `reactor_poster_` are destroyed.
	std::unique_ptr<thread_pool::DedicatedWorker<WorkerCommand>> worker_;
};

static_assert(openai::Engine<EngineAdapter<CudaBackend, kv::model_geometry>>, "EngineAdapter satisfies openai::Engine");

/**
 * Full HTTP + OpenAI (`/v1/chat/completions`, `/v1/responses`, `/status`, `/health`, `/v1/models`) server wired to
 * `BasicRuntime<Backend, G>`, supporting both inline deterministic stepping and decoupled worker execution.
 */
export template<DeviceBackend Backend, kv::Geometry G>
class BasicEngineServer {
public:
	using Adapter = EngineAdapter<Backend, G>;
	using ServiceType = openai::Service<Adapter, SystemSources>;

	[[nodiscard]] static auto open(Backend backend, ServerConfig const& config, SystemSources sources)
	    -> core::Result<BasicEngineServer, EngineError> {
		if (config.read_timeout <= std::chrono::milliseconds::zero() || config.write_timeout <= std::chrono::milliseconds::zero()) {
			return refuse(EngineFault::CliInvalid, "HTTP read and write timeouts must be positive");
		}
		auto bundle = BakedBundle::open(config.image_path, config.profile);
		if (!bundle) {
			return std::unexpected(bundle.error());
		}
		auto runtime = BasicRuntime<Backend, G>::open(std::move(backend), std::move(*bundle),
		                                              RuntimeConfig{
		                                                  .profile = config.profile,
		                                                  .default_reply_mode = config.default_reply_mode,
		                                                  .ple_policy = config.ple_policy,
		                                                  .host_slab_policy = config.host_slab_policy,
		                                                  .sam_config = config.sam_config,
		                                                  .step_deadline = config.step_deadline,
		                                              });
		if (!runtime) {
			return std::unexpected(runtime.error());
		}
		auto front = openai::Front::make();
		if (!front) {
			return refuse(EngineFault::RuntimeFailed, "failed initializing OpenAI chat renderer");
		}
		auto server = openai::Server::open(http::ServerConfig{
		    .endpoint = net::Endpoint{.address = config.bind_address, .port = config.port},
		    .read_timeout = config.read_timeout,
		    .write_timeout = config.write_timeout,
		    .id_seed = sources.draw(),
		});
		if (!server) {
			return std::unexpected(from_net_error(EngineFault::BindFailed, server.error()));
		}
		auto adapter = Adapter{std::make_unique<BasicRuntime<Backend, G>>(std::move(*runtime)), server->poster(),
		                       std::move(*front), config.execution_mode};
		auto service = ServiceType::open(std::move(adapter), sources);
		if (!service) {
			return refuse(EngineFault::RuntimeFailed, "failed initializing OpenAI HTTP service gate");
		}
		if (!service->engine().start()) {
			return refuse(EngineFault::RuntimeFailed, "failed posting initial readiness update");
		}
		auto instance = BasicEngineServer{std::move(*server), std::move(*service), config.execution_mode};
		// Deliver the initial Ready + Snapshot updates immediately so clients never observe a stale Loading state.
		if (auto const primed = instance.server_.turn(instance.service_, net::Clock::now()); !primed) {
			return std::unexpected(from_net_error(EngineFault::RuntimeFailed, primed.error()));
		}
		return instance;
	}

	BasicEngineServer(BasicEngineServer const&) = delete;
	auto operator=(BasicEngineServer const&) -> BasicEngineServer& = delete;
	BasicEngineServer(BasicEngineServer&&) noexcept = default;
	auto operator=(BasicEngineServer&&) noexcept -> BasicEngineServer& = default;
	~BasicEngineServer() = default;

	[[nodiscard]] auto port() const -> std::uint16_t { return server_.port(); }
	[[nodiscard]] auto execution_mode() const -> ExecutionMode { return mode_; }

	[[nodiscard]] auto stop_on_signals() -> core::Result<void, EngineError> {
		auto const armed = server_.stop_on_signals();
		return armed ? core::Result<void, EngineError>{} : std::unexpected(from_net_error(EngineFault::RuntimeFailed, armed.error()));
	}

	/** Initiates graceful stop: stops accepting new connections and drains in-flight requests. */
	auto stop() -> void { server_.stop(); }

	/** Executes one reactor turn; in `Inline` mode advances one engine cycle first, in `DedicatedWorker` mode never blocks on GPU. */
	[[nodiscard]] auto turn(std::optional<net::Deadline> until) -> core::Result<http::Turn, EngineError> {
		if (service_.engine().has_inline_work()) {
			auto const ticked = service_.engine().tick();
			if (!ticked) {
				if (auto const flushed = server_.turn(service_, net::Clock::now()); !flushed) {
					return std::unexpected(from_net_error(EngineFault::RuntimeFailed, flushed.error()));
				}
				return std::unexpected(ticked.error());
			}
			auto const turned = server_.turn(service_, net::Clock::now());
			return turned ? core::Result<http::Turn, EngineError>{*turned}
			              : std::unexpected(from_net_error(EngineFault::RuntimeFailed, turned.error()));
		}
		auto const turned = server_.turn(service_, until);
		return turned ? core::Result<http::Turn, EngineError>{*turned}
		              : std::unexpected(from_net_error(EngineFault::RuntimeFailed, turned.error()));
	}

	/** Runs the owner loop until stopped and fully drained. */
	[[nodiscard]] auto run() -> core::Result<void, EngineError> {
		for (;;) {
			auto const turned = turn(std::nullopt);
			if (!turned) { return std::unexpected(turned.error()); }
			if (*turned == http::Turn::Stopped) { return {}; }
		}
	}

	[[nodiscard]] auto runtime() -> BasicRuntime<Backend, G>& { return service_.engine().runtime(); }

private:
	BasicEngineServer(openai::Server server, ServiceType service, ExecutionMode mode)
	    : mode_{mode}, server_{std::move(server)}, service_{std::move(service)} {}

	ExecutionMode mode_;
	// `server_` (mailbox owner) outlives `service_` (worker + poster owner), so reverse-order teardown joins the worker first.
	openai::Server server_;
	ServiceType service_;
};

/** Production inference HTTP server bound to `CudaBackend` and Qwen4's full model geometry. */
export using EngineServer = BasicEngineServer<CudaBackend, kv::model_geometry>;

}
