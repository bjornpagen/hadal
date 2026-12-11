// SPDX-License-Identifier: AGPL-3.0-only
//
// Synchronous fork-join pool for CPU reference loops: workers borrow one call's callable and claim indices lock-free
// via `next_`; the call returns only after every index has run and all workers have gone idle.
export module engine.thread_pool;

import std;
import engine.core;

namespace engine::thread_pool {

struct Job {
	void (*run)(void const* work, std::size_t index);
	void const* work;
	std::size_t count;
};

export class Pool {
public:
	/** A pool of `workers` threads beside the caller's; zero workers runs serially on the caller. */
	explicit Pool(std::size_t workers) {
		threads_.reserve(workers);
		for (auto index = std::size_t{0}; index < workers; ++index) {
			threads_.emplace_back([this](std::stop_token const& stop) { serve(stop); });
		}
	}

	Pool(Pool const&) = delete;
	auto operator=(Pool const&) -> Pool& = delete;
	Pool(Pool&&) = delete;
	auto operator=(Pool&&) -> Pool& = delete;

	~Pool() {
		{
			auto const lock = std::scoped_lock{mutex_};
			for (auto& thread : threads_) {
				thread.request_stop();
			}
		}
		posted_.notify_all();
	}

	[[nodiscard]] auto threads() const -> std::size_t {
		return threads_.size() + 1;
	}

	/** Runs `work(index)` once for every index below `count` across workers and the caller, returning when all finish. */
	template<class Work>
	    requires std::invocable<Work const&, std::size_t>
	auto share(std::size_t count, Work const& work) -> void {
		if (threads_.empty() || count <= 1) {
			for (auto index = std::size_t{0}; index < count; ++index) {
				std::invoke(work, index);
			}
			return;
		}
		auto const job = Job{
		    .run =
		        [](void const* erased, std::size_t index) {
			        /* SAFETY: `erased` is the address of `work` below, alive until this call returns. */
			        std::invoke(*static_cast<Work const*>(erased), index);
		        },
		    .work = &work,
		    .count = count,
		};
		{
			auto const lock = std::scoped_lock{mutex_};
			core::invariant(!job_.has_value());
			job_ = job;
			next_.store(0, std::memory_order_relaxed);
			++generation_;
		}
		posted_.notify_all();
		work_on(job);
		auto lock = std::unique_lock{mutex_};
		// Caller already exhausted `next_ >= count`; waiting for `busy_ == 0` guarantees every claimed index finished.
		done_.wait(lock, [this] { return busy_ == 0; });
		job_.reset();
	}

private:
	auto work_on(Job const job) -> void {
		for (;;) {
			auto const index = next_.fetch_add(1, std::memory_order_relaxed);
			if (index >= job.count) {
				return;
			}
			job.run(job.work, index);
		}
	}

	auto serve(std::stop_token const& stop) -> void {
		auto seen = std::uint64_t{0};
		for (;;) {
			auto job = Job{};
			{
				auto lock = std::unique_lock{mutex_};
				posted_.wait(lock, [&] { return stop.stop_requested() || (job_.has_value() && generation_ != seen); });
				if (stop.stop_requested()) {
					return;
				}
				seen = generation_;
				job = job_.value();
				++busy_;
			}
			work_on(job);
			auto const lock = std::scoped_lock{mutex_};
			if (--busy_ == 0) {
				done_.notify_one();
			}
		}
	}

	std::mutex mutex_;
	std::condition_variable posted_;
	std::condition_variable done_;
	std::optional<Job> job_;
	std::uint64_t generation_ = 0;
	std::atomic<std::size_t> next_{0};
	std::size_t busy_ = 0;
	// Last, so workers stop and join before the synchronization state they read is destroyed.
	std::vector<std::jthread> threads_;
};

/** Single dedicated OS thread owning bounded command intake and idle step execution (zero busy-spin when idle). */
export template<std::movable Cmd>
class DedicatedWorker {
public:
	template<class ProcessFn, class StepFn>
	    requires std::move_constructible<ProcessFn> && std::move_constructible<StepFn> &&
	             std::invocable<ProcessFn&, Cmd> && std::same_as<std::invoke_result_t<StepFn&>, bool>
	DedicatedWorker(std::size_t max_queue, ProcessFn process_cmd, StepFn step_idle) : max_queue_{max_queue} {
		core::invariant(max_queue_ > 0);
		pending_.reserve(max_queue_);
		thread_ = std::jthread{[this, process = std::move(process_cmd), step = std::move(step_idle)](
		                           std::stop_token const& stop) mutable {
			auto batch = std::vector<Cmd>{};
			batch.reserve(max_queue_);
			auto has_work = false;
			for (;;) {
				{
					auto lock = std::unique_lock{mutex_};
					if (pending_.empty() && !has_work) {
						wake_.wait(lock, [&] { return stop.stop_requested() || !pending_.empty(); });
					}
					if (stop.stop_requested()) {
						return;
					}
					batch.swap(pending_);
				}
				for (auto& cmd : batch) {
					std::invoke(process, std::move(cmd));
				}
				batch.clear();
				if (stop.stop_requested()) {
					return;
				}
				has_work = std::invoke(step);
			}
		}};
	}

	DedicatedWorker(DedicatedWorker const&) = delete;
	auto operator=(DedicatedWorker const&) -> DedicatedWorker& = delete;
	DedicatedWorker(DedicatedWorker&&) = delete;
	auto operator=(DedicatedWorker&&) -> DedicatedWorker& = delete;

	~DedicatedWorker() {
		{
			auto const lock = std::scoped_lock{mutex_};
			thread_.request_stop();
		}
		wake_.notify_one();
	}

	/** Enqueues one command without blocking on worker execution; returns false if the bounded queue is full. */
	[[nodiscard]] auto post(Cmd command) -> bool {
		{
			auto const lock = std::scoped_lock{mutex_};
			if (pending_.size() >= max_queue_) {
				return false;
			}
			pending_.push_back(std::move(command));
		}
		wake_.notify_one();
		return true;
	}

private:
	std::size_t max_queue_;
	std::mutex mutex_;
	std::condition_variable wake_;
	std::vector<Cmd> pending_;
	// Last, so the worker stops and joins before the queue and synchronization primitives are destroyed.
	std::jthread thread_;
};

}
