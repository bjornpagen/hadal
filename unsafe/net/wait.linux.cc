// SPDX-License-Identifier: AGPL-3.0-only
module;

// Raw Linux io_uring wait backend (IORING_SETUP_COOP_TASKRUN, POLL_ADD/POLL_REMOVE, EXT_ARG) with eventfd/signalfd
// and Linux socket spellings (accept4, MSG_NOSIGNAL, SOCK_CLOEXEC, SO_BUSY_POLL).
#include <cerrno>
#include <csignal>
#include <linux/io_uring.h>
#include <linux/time_types.h>
#include <poll.h>
#include <pthread.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/signalfd.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifndef POLLRDHUP
#define POLLRDHUP 0x2000
#endif
#ifndef SO_BUSY_POLL
#define SO_BUSY_POLL 46
#endif

export module engine.net:wait;

import std;
import engine.core;
import engine.posix;
import :error;
import :fact;

namespace engine::net {

// Queue-internal descriptors and cancellations use tokens at or above token_limit, unreachable by owners.
constexpr std::uint64_t wake_token = token_limit;
constexpr std::uint64_t stop_token = token_limit + 1;
constexpr std::uint64_t ignore_token = token_limit + 2;

/**
 * Linux `io_uring` submission queue depth (must be a power of two per `io_uring_setup(2)`).
 * @limitKind provisional
 * @owner unsafe/net/wait.linux.cc
 * @unit SQE slots
 * @scope per-reactor `io_uring` submission ring capacity
 * @guards Kernel ring mmap footprint while holding poll add/remove bursts across all open connections plus wake/stop fds
 *         without mid-turn `flush_sq` stalls.
 * @measure Peak unsubmitted SQEs and `flush_sq` counts on the Linux x86_64 server under peak connection churn.
 * @origin pre-existing io_uring ring depth
 * @recorded 2026-12-09
 */
constexpr unsigned ring_entries = 512;

/**
 * Best-effort `SO_BUSY_POLL` spin window on connected Linux TCP sockets.
 * @limitKind provisional
 * @owner unsafe/net/wait.linux.cc
 * @unit microseconds
 * @scope per-socket `SO_BUSY_POLL` option on Linux
 * @guards Reactor CPU spin cost versus tail HTTP/SSE wakeup latency.
 * @measure p99 SSE token flush latency and reactor CPU utilization across `SO_BUSY_POLL` = 0..100 us on bare-metal Linux.
 * @origin pre-existing best-effort socket busy-poll hint
 * @recorded 2026-12-09
 */
constexpr int busy_poll_microseconds = 50;

enum class WaitOutcome : std::uint8_t { Ready, TimedOut };

template<class... Flags>
[[nodiscard]] constexpr auto flags(Flags... each) -> int {
	return static_cast<int>((static_cast<unsigned>(each) | ...));
}

template<class... Events>
[[nodiscard]] constexpr auto poll_mask(Events... each) -> std::uint32_t {
	return (static_cast<std::uint32_t>(each) | ...);
}

template<class T>
[[nodiscard]] auto ring_ptr(std::byte* base, std::uint32_t offset) noexcept -> T* {
	/* SAFETY: kernel ring offsets from io_uring_params are naturally aligned for T within the page-aligned mmap. */
	return static_cast<T*>(static_cast<void*>(base + offset));
}

[[nodiscard]] auto sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned enter_flags, void const* arg,
                                      std::size_t arg_size) -> long {
	return ::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, enter_flags, arg, arg_size);
}

[[nodiscard]] auto map_ring(int fd, std::size_t bytes, ::off_t offset) -> core::Result<posix::Mmap, NetError> {
	auto* const base = ::mmap(nullptr, bytes, flags(PROT_READ, PROT_WRITE), flags(MAP_SHARED, MAP_POPULATE), fd, offset);
	if (base == MAP_FAILED) {
		return failed(Stage::Queue, errno);
	}
	return posix::Mmap::adopt(base, bytes);
}

[[nodiscard]] auto poll_add_sqe(int target_fd, std::uint32_t events, std::uint64_t token) -> ::io_uring_sqe {
	auto sqe = ::io_uring_sqe{};
	sqe.opcode = IORING_OP_POLL_ADD;
	sqe.fd = target_fd;
	sqe.poll32_events = events;
	sqe.user_data = static_cast<decltype(sqe.user_data)>(token);
	return sqe;
}

[[nodiscard]] auto poll_remove_sqe(std::uint64_t target_token) -> ::io_uring_sqe {
	auto sqe = ::io_uring_sqe{};
	sqe.opcode = IORING_OP_POLL_REMOVE;
	// Hard-link to the following POLL_ADD so removal runs first and ENOENT on an already-fired poll does not cancel re-arm.
	sqe.flags = static_cast<decltype(sqe.flags)>(IOSQE_IO_HARDLINK);
	sqe.addr = static_cast<decltype(sqe.addr)>(target_token);
	sqe.user_data = static_cast<decltype(sqe.user_data)>(ignore_token);
	return sqe;
}

/** Borrowed ring pointers into the mmaps owned by `Queue`. */
struct RingViews {
	std::uint32_t* sq_head = nullptr;
	std::uint32_t* sq_tail = nullptr;
	std::uint32_t* sq_flags = nullptr;
	std::uint32_t* sq_array = nullptr;
	::io_uring_sqe* sqes = nullptr;
	std::uint32_t sq_mask = 0;
	std::uint32_t sq_entries = 0;
	std::uint32_t* cq_head = nullptr;
	std::uint32_t* cq_tail = nullptr;
	::io_uring_cqe* cqes = nullptr;
	std::uint32_t cq_mask = 0;
};

struct StopSubscription {
	posix::OwnedFd signals;
	::sigset_t saved_mask;
};

/** Wakes the queue whose wake target is `target`; callable from any thread while the queue lives. */
auto wake(int target) noexcept -> void {
	auto const one = std::uint64_t{1};
	std::ignore = ::write(target, &one, sizeof one);
}

class Queue {
public:
	[[nodiscard]] static auto open() -> core::Result<Queue, NetError> {
		auto params = ::io_uring_params{};
#ifdef IORING_SETUP_COOP_TASKRUN
		params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
		auto ring_fd = posix::OwnedFd{core::narrow<int>(::syscall(__NR_io_uring_setup, ring_entries, &params))};
		if (!ring_fd.valid()) {
			return failed(Stage::Queue, errno);
		}
		if (auto const code = posix::set_cloexec(ring_fd.get()); code != 0) {
			return failed(Stage::Queue, code);
		}
		auto const sq_bytes =
		    static_cast<std::size_t>(params.sq_off.array) + static_cast<std::size_t>(params.sq_entries) * sizeof(std::uint32_t);
		auto const cq_bytes =
		    static_cast<std::size_t>(params.cq_off.cqes) + static_cast<std::size_t>(params.cq_entries) * sizeof(::io_uring_cqe);
		auto const single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0U;
		auto sq_map = map_ring(ring_fd.get(), single_mmap ? std::max(sq_bytes, cq_bytes) : sq_bytes,
		                       static_cast<::off_t>(IORING_OFF_SQ_RING));
		if (!sq_map) {
			return std::unexpected(sq_map.error());
		}
		auto cq_map = posix::Mmap{};
		if (!single_mmap) {
			auto mapped = map_ring(ring_fd.get(), cq_bytes, static_cast<::off_t>(IORING_OFF_CQ_RING));
			if (!mapped) {
				return std::unexpected(mapped.error());
			}
			cq_map = std::move(*mapped);
		}
		auto sqe_map = map_ring(ring_fd.get(), static_cast<std::size_t>(params.sq_entries) * sizeof(::io_uring_sqe),
		                        static_cast<::off_t>(IORING_OFF_SQES));
		if (!sqe_map) {
			return std::unexpected(sqe_map.error());
		}
		auto waker = posix::OwnedFd{::eventfd(0, flags(EFD_NONBLOCK, EFD_CLOEXEC))};
		if (!waker.valid()) {
			return failed(Stage::Queue, errno);
		}
		auto* const sq_base = sq_map->data();
		auto* const cq_base = single_mmap ? sq_base : cq_map.data();
		auto const views = RingViews{
		    .sq_head = ring_ptr<std::uint32_t>(sq_base, params.sq_off.head),
		    .sq_tail = ring_ptr<std::uint32_t>(sq_base, params.sq_off.tail),
		    .sq_flags = ring_ptr<std::uint32_t>(sq_base, params.sq_off.flags),
		    .sq_array = ring_ptr<std::uint32_t>(sq_base, params.sq_off.array),
		    .sqes = ring_ptr<::io_uring_sqe>(sqe_map->data(), 0U),
		    .sq_mask = *ring_ptr<std::uint32_t>(sq_base, params.sq_off.ring_mask),
		    .sq_entries = *ring_ptr<std::uint32_t>(sq_base, params.sq_off.ring_entries),
		    .cq_head = ring_ptr<std::uint32_t>(cq_base, params.cq_off.head),
		    .cq_tail = ring_ptr<std::uint32_t>(cq_base, params.cq_off.tail),
		    .cqes = ring_ptr<::io_uring_cqe>(cq_base, params.cq_off.cqes),
		    .cq_mask = *ring_ptr<std::uint32_t>(cq_base, params.cq_off.ring_mask),
		};
		auto queue = Queue{std::move(ring_fd), std::move(*sq_map), std::move(cq_map), std::move(*sqe_map), views, std::move(waker)};
		// One-shot poll on the level-triggered eventfd: re-armed after each drain so wakes between waits coalesce.
		if (auto const code = queue.rearm_read(queue.waker_.get(), wake_token); code != 0) {
			return failed(Stage::Queue, code);
		}
		return queue;
	}

	Queue(Queue&& other) noexcept
	    : ring_fd_{std::move(other.ring_fd_)},
	      sq_map_{std::move(other.sq_map_)},
	      cq_map_{std::move(other.cq_map_)},
	      sqe_map_{std::move(other.sqe_map_)},
	      views_{other.views_},
	      waker_{std::move(other.waker_)},
	      stop_{std::exchange(other.stop_, std::nullopt)},
	      armed_{std::move(other.armed_)} {}

	auto operator=(Queue&&) -> Queue& = delete;
	Queue(Queue const&) = delete;
	auto operator=(Queue const&) -> Queue& = delete;

	~Queue() {
		if (stop_) {
			std::ignore = ::pthread_sigmask(SIG_SETMASK, &stop_->saved_mask, nullptr);
		}
	}

	[[nodiscard]] auto watch(int fd, std::uint64_t token, Interest interest) -> core::Result<void, NetError> {
		constexpr auto interest_events = std::array{
		    poll_mask(POLLIN, POLLRDHUP),
		    poll_mask(POLLOUT),
		    poll_mask(POLLIN, POLLRDHUP, POLLOUT),
		};
		static_assert(std::to_underlying(Interest::ReadWrite) + 1 == interest_events.size());
		auto const add = poll_add_sqe(fd, interest_events.at(std::to_underlying(interest)), token);
		// Re-watching an armed token hard-links POLL_REMOVE before POLL_ADD so removal cannot race with the new poll.
		auto const code =
		    std::ranges::contains(armed_, token) ? push_sqes(std::array{poll_remove_sqe(token), add}) : push_sqes(std::array{add});
		if (code != 0) {
			return failed(Stage::Watch, code);
		}
		armed_.push_back(token);
		return {};
	}

	/** SIGINT and SIGTERM become stop facts until the queue is destroyed, which restores the thread's signal mask. */
	[[nodiscard]] auto subscribe_stop() -> core::Result<void, NetError> {
		if (stop_) {
			return {};
		}
		auto mask = ::sigset_t{};
		auto saved = ::sigset_t{};
		if (::sigemptyset(&mask) < 0 || ::sigaddset(&mask, SIGINT) < 0 || ::sigaddset(&mask, SIGTERM) < 0) {
			return failed(Stage::Signal, errno);
		}
		if (auto const code = ::pthread_sigmask(SIG_BLOCK, &mask, &saved); code != 0) {
			return failed(Stage::Signal, code);
		}
		auto signals = posix::OwnedFd{::signalfd(-1, &mask, flags(SFD_NONBLOCK, SFD_CLOEXEC))};
		if (!signals.valid()) {
			auto const code = errno;
			std::ignore = ::pthread_sigmask(SIG_SETMASK, &saved, nullptr);
			return failed(Stage::Signal, code);
		}
		if (auto const code = rearm_read(signals.get(), stop_token); code != 0) {
			std::ignore = ::pthread_sigmask(SIG_SETMASK, &saved, nullptr);
			return failed(Stage::Signal, code);
		}
		stop_ = StopSubscription{.signals = std::move(signals), .saved_mask = saved};
		return {};
	}

	[[nodiscard]] auto wait_until(std::optional<Deadline> deadline) -> core::Result<Facts, NetError> {
		auto facts = Facts{.items = {}, .count = 0};
		for (;;) {
			auto const expired = deadline && Clock::now() >= *deadline;
			auto const cq_ready = std::atomic_ref{*views_.cq_head}.load(std::memory_order_relaxed) !=
			                      std::atomic_ref{*views_.cq_tail}.load(std::memory_order_acquire);
			auto const min_complete = (expired || cq_ready) ? 0U : 1U;
			auto timed_out = expired;
			if (min_complete > 0U || unsubmitted() > 0U || taskrun_pending()) {
				auto const outcome = enter(min_complete, deadline);
				if (!outcome) {
					return std::unexpected(outcome.error());
				}
				timed_out = timed_out || *outcome == WaitOutcome::TimedOut;
			}
			if (auto const drained = drain_cq(facts); !drained) {
				return std::unexpected(drained.error());
			}
			if (facts.count > 0 || timed_out) {
				return facts;
			}
		}
	}

	[[nodiscard]] auto wake_target() const -> int {
		return waker_.get();
	}

private:
	Queue(posix::OwnedFd ring_fd, posix::Mmap sq_map, posix::Mmap cq_map, posix::Mmap sqe_map, RingViews views, posix::OwnedFd waker)
	    : ring_fd_{std::move(ring_fd)},
	      sq_map_{std::move(sq_map)},
	      cq_map_{std::move(cq_map)},
	      sqe_map_{std::move(sqe_map)},
	      views_{views},
	      waker_{std::move(waker)} {
		armed_.reserve(ring_entries);
	}

	[[nodiscard]] auto unsubmitted() const noexcept -> unsigned {
		auto const tail = std::atomic_ref{*views_.sq_tail}.load(std::memory_order_relaxed);
		auto const head = std::atomic_ref{*views_.sq_head}.load(std::memory_order_acquire);
		return core::narrow<unsigned>(tail - head);
	}

	[[nodiscard]] auto taskrun_pending() const noexcept -> bool {
#ifdef IORING_SQ_TASKRUN
		return (std::atomic_ref{*views_.sq_flags}.load(std::memory_order_acquire) & IORING_SQ_TASKRUN) != 0U;
#else
		return false;
#endif
	}

	[[nodiscard]] auto rearm_read(int fd, std::uint64_t token) -> int {
		return push_sqes(std::array{poll_add_sqe(fd, poll_mask(POLLIN), token)});
	}

	[[nodiscard]] auto flush_sq() -> int {
		while (auto const to_submit = unsubmitted(); to_submit > 0U) {
			auto const rc = sys_io_uring_enter(ring_fd_.get(), to_submit, 0U, 0U, nullptr, 0U);
			if (rc < 0) {
				if (errno == EINTR) {
					continue;
				}
				return errno;
			}
			// Guard against an infinite spin if the kernel accepts zero SQEs (e.g. CQ overflow pressure).
			if (rc == 0) {
				return EBUSY;
			}
		}
		return 0;
	}

	/** Queues a contiguous batch of SQEs together so hard-linked pairs are never split across a flush. */
	[[nodiscard]] auto push_sqes(std::span<::io_uring_sqe const> batch) -> int {
		auto const count = core::narrow<std::uint32_t>(batch.size());
		core::invariant(count <= views_.sq_entries);
		auto tail = std::atomic_ref{*views_.sq_tail}.load(std::memory_order_relaxed);
		auto const head = std::atomic_ref{*views_.sq_head}.load(std::memory_order_acquire);
		if (views_.sq_entries - (tail - head) < count) {
			if (auto const code = flush_sq(); code != 0) {
				return code;
			}
			tail = std::atomic_ref{*views_.sq_tail}.load(std::memory_order_relaxed);
		}
		for (auto const& sqe : batch) {
			auto const slot = tail & views_.sq_mask;
			/* SAFETY: `slot` is masked into `[0, sq_entries)` of the owned SQE and SQ array mappings. */
			views_.sqes[slot] = sqe;
			views_.sq_array[slot] = slot;
			++tail;
		}
		std::atomic_ref{*views_.sq_tail}.store(tail, std::memory_order_release);
		return 0;
	}

	[[nodiscard]] auto enter(unsigned min_complete, std::optional<Deadline> deadline) -> core::Result<WaitOutcome, NetError> {
		for (;;) {
			auto ts = ::__kernel_timespec{};
			auto ext = ::io_uring_getevents_arg{};
			auto enter_flags = unsigned{IORING_ENTER_GETEVENTS};
			void const* arg_ptr = nullptr;
			auto arg_size = std::size_t{0};
			if (min_complete > 0U && deadline) {
				ts = posix::remaining_timespec<::__kernel_timespec>(*deadline);
				ext.ts = static_cast<decltype(ext.ts)>(reinterpret_cast<std::uintptr_t>(&ts));
				enter_flags |= IORING_ENTER_EXT_ARG;
				arg_ptr = &ext;
				arg_size = sizeof ext;
			}
			if (sys_io_uring_enter(ring_fd_.get(), unsubmitted(), min_complete, enter_flags, arg_ptr, arg_size) >= 0) {
				return WaitOutcome::Ready;
			}
			if (errno == EINTR) {
				if (deadline && Clock::now() >= *deadline) {
					return WaitOutcome::TimedOut;
				}
				continue;
			}
			if (errno == ETIME) {
				return WaitOutcome::TimedOut;
			}
			return failed(Stage::Wait, errno);
		}
	}

	/** Removes one in-flight POLL_ADD entry for `token`; every POLL_ADD balances one-for-one with its CQE. */
	auto unarm_one(std::uint64_t token) -> void {
		if (auto const it = std::ranges::find(armed_, token); it != armed_.end()) {
			*it = armed_.back();
			armed_.pop_back();
		}
	}

	[[nodiscard]] auto drain_cq(Facts& facts) -> core::Result<void, NetError> {
		auto head = std::atomic_ref{*views_.cq_head}.load(std::memory_order_relaxed);
		auto const tail = std::atomic_ref{*views_.cq_tail}.load(std::memory_order_acquire);
		auto error = core::Result<void, NetError>{};

		while (head != tail) {
			/* SAFETY: `head & views_.cq_mask` is always within `[0, cq_entries)` of the mapped CQ ring. */
			auto const cqe = views_.cqes[head & views_.cq_mask];
			auto const token = static_cast<std::uint64_t>(cqe.user_data);
			if (token == ignore_token || cqe.res == -ECANCELED) {
				if (cqe.res == -ECANCELED && token < token_limit) {
					unarm_one(token);
				}
				++head;
				continue;
			}
			if (token == wake_token || token == stop_token) {
				if (facts.count >= facts.items.size()) {
					break;
				}
				auto code = 0;
				if (token == wake_token) {
					auto counter = std::uint64_t{0};
					std::ignore = ::read(waker_.get(), &counter, sizeof counter);
					code = rearm_read(waker_.get(), wake_token);
					if (code == 0) {
						facts.items[facts.count++] = Woken{};
					}
				} else {
					drain_signals(facts);
					code = stop_ ? rearm_read(stop_->signals.get(), stop_token) : 0;
				}
				++head;
				if (code != 0) {
					error = failed(Stage::Wait, code);
					break;
				}
				continue;
			}
			auto const revents = cqe.res < 0 ? poll_mask(POLLERR) : static_cast<std::uint32_t>(cqe.res);
			auto const readable = (revents & poll_mask(POLLIN, POLLRDHUP, POLLHUP, POLLERR, POLLNVAL)) != 0U;
			auto const writable = (revents & poll_mask(POLLOUT, POLLHUP, POLLERR, POLLNVAL)) != 0U;
			if (facts.count + static_cast<std::size_t>(readable) + static_cast<std::size_t>(writable) > facts.items.size()) {
				break;
			}
			unarm_one(token);
			if (readable) {
				facts.items[facts.count++] = Ready{.token = token, .direction = Direction::Readable};
			}
			if (writable) {
				facts.items[facts.count++] = Ready{.token = token, .direction = Direction::Writable};
			}
			++head;
		}
		std::atomic_ref{*views_.cq_head}.store(head, std::memory_order_release);
		return error;
	}

	auto drain_signals(Facts& facts) -> void {
		auto info = ::signalfd_siginfo{};
		auto delivered = std::size_t{0};
		while (stop_ && ::read(stop_->signals.get(), &info, sizeof info) == static_cast<::ssize_t>(sizeof info)) {
			++delivered;
		}
		auto const room = facts.items.size() - facts.count;
		for (auto index = std::size_t{0}; index < std::min(std::max<std::size_t>(delivered, 1), room); ++index) {
			facts.items[facts.count++] = StopRequested{};
		}
	}

	posix::OwnedFd ring_fd_;
	posix::Mmap sq_map_;
	posix::Mmap cq_map_;
	posix::Mmap sqe_map_;
	RingViews views_;
	posix::OwnedFd waker_;
	std::optional<StopSubscription> stop_;
	std::vector<std::uint64_t> armed_;
};

[[nodiscard]] auto open_stream_socket() -> int {
	return ::socket(AF_INET, flags(SOCK_STREAM, SOCK_CLOEXEC), 0);
}

[[nodiscard]] auto accept_from(int listener) -> int {
	return ::accept4(listener, nullptr, nullptr, flags(SOCK_NONBLOCK, SOCK_CLOEXEC));
}

[[nodiscard]] auto prepare_connection(int fd) -> int {
	// Best-effort busy-poll hint for low-latency HTTP/SSE token flushes; unprivileged sandboxes may refuse it.
	std::ignore = ::setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_poll_microseconds, sizeof busy_poll_microseconds);
	return 0;
}

[[nodiscard]] auto send_some(int fd, std::span<char const> bytes) -> std::ptrdiff_t {
	return ::send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL);
}

}
