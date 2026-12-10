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
import :error;
import :image;
import :backend;
import :runtime;

namespace engine::engine {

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
};

/** Wall-clock and splitmix64 entropy source satisfying `openai::Sources`. */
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
		auto value = state_;
		value = (value ^ (value >> 30U)) * 0xbf58'476d'1ce4'e5b9ULL;
		value = (value ^ (value >> 27U)) * 0x94d0'49bb'1331'11ebULL;
		return value ^ (value >> 31U);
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

[[nodiscard]] auto is_terminal_output(openai::Output const& output) -> bool {
	return std::holds_alternative<openai::PromptTooLong>(output) || std::holds_alternative<openai::Finished>(output) ||
	       std::holds_alternative<openai::Overran>(output) || std::holds_alternative<openai::Cancelled>(output);
}

/**
 * Adapts `BasicRuntime<Backend, G>` directly to `openai::Engine`, running non-blocking submission/cancellation on the
 * HTTP server's owner thread and posting typed `openai::Update` batches through the server's `http::Poster`.
 */
export template<DeviceBackend Backend, kv::Geometry G>
class EngineAdapter {
public:
	EngineAdapter(std::unique_ptr<BasicRuntime<Backend, G>> runtime, http::Poster<openai::Update> poster, openai::Front front)
	    : runtime_{std::move(runtime)}, poster_{poster}, front_{std::move(front)} {
		bindings_.reserve(http::max_connections);
	}

	auto submit(http::Exchange exchange, openai::Submission submission) -> void {
		auto const reply_mode =
		    openai::thinking_of(submission.prompt) == chat::Thinking::Enabled ? sampling::ReplyMode::Thinking : sampling::ReplyMode::NonThinking;
		auto prepared = front_.prepare(runtime_->tokenizer(), std::move(submission));
		auto submitted = runtime_->submit_request(RuntimeRequest{
		    .tag = std::move(prepared.tag),
		    .submission = std::move(prepared.request),
		    .grammar = std::move(prepared.grammar),
		    .reply = std::move(prepared.reply),
		    .reply_mode = reply_mode,
		    .regime = spec::RegimeHint::Adaptive,
		});
		if (!submitted) {
			if (auto const too_long = core::alternative<sched::PromptTooLong>(submitted.error().cause)) {
				post(front_.batch({openai::Addressed{.exchange = exchange, .output = front_.refused(*too_long)}}));
				return;
			}
			post(front_.batch({openai::Addressed{.exchange = exchange, .output = front_.cancelled()}}));
			return;
		}
		bindings_.push_back(ExchangeBinding{.exchange = exchange, .request = submitted->request});
		post(front_.batch({openai::Addressed{.exchange = exchange, .output = front_.accepted()}}));
		post(front_.status(runtime_->openai_snapshot()));
	}

	auto cancel(http::Exchange exchange) -> void {
		auto const found = std::ranges::find(bindings_, exchange, &ExchangeBinding::exchange);
		if (found != bindings_.end()) {
			runtime_->cancel_request(found->request);
		}
	}

	[[nodiscard]] auto has_work() const -> bool {
		return runtime_->has_work();
	}

	/** Advances one runtime cycle, posting resulting token outputs and updated `/status` snapshot to the HTTP loop. */
	[[nodiscard]] auto tick() -> core::Result<StepProgress, EngineError> {
		auto stepped = runtime_->step();
		if (!stepped) {
			auto const err = openai::EngineError<EngineError>{.cause = stepped.error()};
			post(front_.failed(err));
			bindings_.clear();
			return std::unexpected(stepped.error());
		}
		auto addressed = std::vector<openai::Addressed>{};
		addressed.reserve(stepped->outputs.size());
		for (auto& item : stepped->outputs) {
			auto const found = std::ranges::find(bindings_, item.request, &ExchangeBinding::request);
			if (found == bindings_.end()) {
				continue;
			}
			auto const exchange = found->exchange;
			auto const terminal = is_terminal_output(item.output);
			addressed.push_back(openai::Addressed{.exchange = exchange, .output = std::move(item.output)});
			if (terminal) {
				bindings_.erase(found);
			}
		}
		if (!addressed.empty()) {
			post(front_.batch(std::move(addressed)));
		}
		if (stepped->progress == StepProgress::RanCycle || !stepped->events.empty()) {
			post(front_.status(runtime_->openai_snapshot()));
		}
		return stepped->progress;
	}

	[[nodiscard]] auto runtime() const -> BasicRuntime<Backend, G> const& {
		return *runtime_;
	}

	[[nodiscard]] auto runtime() -> BasicRuntime<Backend, G>& {
		return *runtime_;
	}

	[[nodiscard]] auto post_ready() -> bool {
		auto const ok_ready = poster_.post(openai::Update{openai::Ready{}}) == net::Posted::Accepted;
		auto const ok_snap = poster_.post(front_.status(runtime_->openai_snapshot())) == net::Posted::Accepted;
		return ok_ready && ok_snap;
	}

private:
	auto post(openai::Update update) -> void {
		std::ignore = poster_.post(std::move(update));
	}

	std::unique_ptr<BasicRuntime<Backend, G>> runtime_;
	http::Poster<openai::Update> poster_;
	openai::Front front_;
	std::vector<ExchangeBinding> bindings_;
};

static_assert(openai::Engine<EngineAdapter<CudaBackend, kv::model_geometry>>, "EngineAdapter satisfies openai::Engine");

/**
 * Full HTTP + OpenAI (`/v1/chat/completions`, `/v1/responses`, `/status`, `/health`, `/v1/models`) server wired to
 * `BasicRuntime<Backend, G>`, running on one owner thread driven by `std::chrono::steady_clock` deadlines with clean
 * stop/drain semantics.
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
		auto image = BakedImage::open(config.image_path, config.profile);
		if (!image) {
			return std::unexpected(image.error());
		}
		auto runtime = BasicRuntime<Backend, G>::open(std::move(backend), std::move(*image),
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
		auto adapter =
		    Adapter{std::make_unique<BasicRuntime<Backend, G>>(std::move(*runtime)), server->poster(), std::move(*front)};
		auto service = ServiceType::open(std::move(adapter), sources);
		if (!service) {
			return refuse(EngineFault::RuntimeFailed, "failed initializing OpenAI HTTP service gate");
		}
		if (!service->engine().post_ready()) {
			return refuse(EngineFault::RuntimeFailed, "failed posting initial readiness update");
		}
		auto instance = BasicEngineServer{std::move(*server), std::move(*service)};
		// Deliver the initial Ready + Snapshot updates immediately so clients never observe a stale Loading state.
		auto const primed = instance.server_.turn(instance.service_, net::Clock::now());
		if (!primed) {
			return std::unexpected(from_net_error(EngineFault::RuntimeFailed, primed.error()));
		}
		return instance;
	}

	BasicEngineServer(BasicEngineServer const&) = delete;
	auto operator=(BasicEngineServer const&) -> BasicEngineServer& = delete;
	BasicEngineServer(BasicEngineServer&&) noexcept = default;
	auto operator=(BasicEngineServer&&) noexcept -> BasicEngineServer& = default;
	~BasicEngineServer() = default;

	[[nodiscard]] auto port() const -> std::uint16_t {
		return server_.port();
	}

	[[nodiscard]] auto stop_on_signals() -> core::Result<void, EngineError> {
		auto const armed = server_.stop_on_signals();
		if (!armed) {
			return std::unexpected(from_net_error(EngineFault::RuntimeFailed, armed.error()));
		}
		return {};
	}

	/** Initiates graceful stop: stops accepting new connections and drains in-flight requests. */
	auto stop() -> void {
		server_.stop();
	}

	/** Executes one owner-loop turn (advancing one engine cycle if active, then servicing socket/mailbox facts). */
	[[nodiscard]] auto turn(std::optional<net::Deadline> until) -> core::Result<http::Turn, EngineError> {
		if (service_.engine().has_work()) {
			auto const ticked = service_.engine().tick();
			if (!ticked) {
				// Deliver the EngineFailed update to every active client before propagating the runtime error.
				if (auto const flushed = server_.turn(service_, net::Clock::now()); !flushed) {
					return std::unexpected(from_net_error(EngineFault::RuntimeFailed, flushed.error()));
				}
				return std::unexpected(ticked.error());
			}
			auto const turned = server_.turn(service_, net::Clock::now());
			if (!turned) {
				return std::unexpected(from_net_error(EngineFault::RuntimeFailed, turned.error()));
			}
			return *turned;
		}
		auto const turned = server_.turn(service_, until);
		if (!turned) {
			return std::unexpected(from_net_error(EngineFault::RuntimeFailed, turned.error()));
		}
		return *turned;
	}

	/** Runs the owner loop until stopped and fully drained. */
	[[nodiscard]] auto run() -> core::Result<void, EngineError> {
		for (;;) {
			auto const turned = turn(std::nullopt);
			if (!turned) {
				return std::unexpected(turned.error());
			}
			if (*turned == http::Turn::Stopped) {
				return {};
			}
		}
	}

	[[nodiscard]] auto runtime() const -> BasicRuntime<Backend, G> const& {
		return service_.engine().runtime();
	}

	[[nodiscard]] auto runtime() -> BasicRuntime<Backend, G>& {
		return service_.engine().runtime();
	}

private:
	BasicEngineServer(openai::Server server, ServiceType service) : server_{std::move(server)}, service_{std::move(service)} {}

	openai::Server server_;
	ServiceType service_;
};

/** Production inference HTTP server bound to `CudaBackend` and Qwen4's full model geometry. */
export using EngineServer = BasicEngineServer<CudaBackend, kv::model_geometry>;

}
