// SPDX-License-Identifier: AGPL-3.0-only
module;

// The linux wait backend: raw io_uring (IORING_SETUP_COOP_TASKRUN + IORING_OP_POLL_ADD/POLL_REMOVE +
// IORING_ENTER_GETEVENTS/EXT_ARG) with zero liburing dependency, an eventfd for cross-thread wakes and a signalfd
// for SIGINT/SIGTERM; plus the socket calls whose spelling is linux's (accept4, MSG_NOSIGNAL, SOCK_CLOEXEC,
// SO_BUSY_POLL).
#include <cerrno>
#include <csignal>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <linux/time_types.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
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
import :error;
import :fact;
import :fd;

namespace engine::net {

// The queue's own descriptors and internal cancellations carry tokens at and above token_limit, which no owner reaches.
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

enum class WaitOutcome : std::uint8_t {
	Ready,
	TimedOut,
};

/** Combines vendor flags the kernel ABI spells as signed ints, as the bit set they are. */
template<class... Flags>
[[nodiscard]] constexpr auto flags(Flags... each) -> int {
	return static_cast<int>((static_cast<unsigned>(each) | ...));
}

/** Combines poll event bits into the unsigned mask an io_uring poll SQE carries. */
template<class... Events>
[[nodiscard]] constexpr auto poll_mask(Events... each) -> std::uint32_t {
	return (static_cast<std::uint32_t>(each) | ...);
}

template<class T>
[[nodiscard]] auto ring_ptr(std::byte* base, std::uint32_t offset) noexcept -> T* {
	/* SAFETY: kernel ring offsets from io_uring_params are naturally aligned for T within the page-aligned mmap. */
	return static_cast<T*>(static_cast<void*>(base + offset));
}

[[nodiscard]] auto sys_io_uring_setup(unsigned entries, ::io_uring_params* params) -> int {
	return core::narrow<int>(::syscall(__NR_io_uring_setup, entries, params));
}

[[nodiscard]] auto sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned enter_flags, void const* arg,
                                      std::size_t arg_size) -> long {
	return ::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, enter_flags, arg, arg_size);
}

[[nodiscard]] auto remaining_timespec(Deadline deadline) -> ::__kernel_timespec {
	auto const remaining = std::max(deadline - Clock::now(), Clock::duration::zero());
	auto const seconds = std::chrono::floor<std::chrono::seconds>(remaining);
	auto const nanoseconds = std::chrono::duration_cast<std::chrono::nanoseconds>(remaining - seconds);
	return ::__kernel_timespec{
	    .tv_sec = core::narrow<decltype(::__kernel_timespec::tv_sec)>(seconds.count()),
	    .tv_nsec = core::narrow<decltype(::__kernel_timespec::tv_nsec)>(nanoseconds.count()),
	};
}

/** Owns one mmap of an io_uring ring or SQE table and unmaps it on destruction. */
class RingMap {
public:
	RingMap() noexcept = default;

	[[nodiscard]] static auto map(int fd, std::size_t bytes, ::off_t offset) -> core::Result<RingMap, NetError> {
		auto const map_flags = flags(MAP_SHARED, MAP_POPULATE);
		auto* const base = ::mmap(nullptr, bytes, flags(PROT_READ, PROT_WRITE), map_flags, fd, offset);
		if (base == MAP_FAILED) {
			return std::unexpected(failure(Stage::Queue, errno));
		}
		/* SAFETY: the kernel mapped `bytes` shared ring bytes at `base` for the lifetime of this RingMap. */
		return RingMap{std::span{static_cast<std::byte*>(base), bytes}};
	}

	RingMap(RingMap&& other) noexcept : bytes_{std::exchange(other.bytes_, {})} {}

	auto operator=(RingMap&& other) noexcept -> RingMap& {
		if (this != &other) {
			reset();
			bytes_ = std::exchange(other.bytes_, {});
		}
		return *this;
	}

	RingMap(RingMap const&) = delete;
	auto operator=(RingMap const&) -> RingMap& = delete;

	~RingMap() {
		reset();
	}

	[[nodiscard]] auto data() const noexcept -> std::byte* {
		return bytes_.data();
	}

private:
	explicit RingMap(std::span<std::byte> bytes) noexcept : bytes_{bytes} {}

	auto reset() noexcept -> void {
		if (!bytes_.empty()) {
			std::ignore = ::munmap(bytes_.data(), bytes_.size());
			bytes_ = {};
		}
	}

	std::span<std::byte> bytes_;
};

/** Owns an io_uring instance and its mapped submission/completion rings. */
class IoUring {
public:
	[[nodiscard]] static auto open() -> core::Result<IoUring, NetError> {
		auto params = ::io_uring_params{};
#ifdef IORING_SETUP_COOP_TASKRUN
		params.flags = IORING_SETUP_COOP_TASKRUN;
#endif
		auto fd = Fd{sys_io_uring_setup(ring_entries, &params)};
		if (!fd.valid()) {
			return std::unexpected(failure(Stage::Queue, errno));
		}
		if (::fcntl(fd.get(), F_SETFD, FD_CLOEXEC) < 0) {
			return std::unexpected(failure(Stage::Queue, errno));
		}

		auto const sq_ring_bytes =
		    static_cast<std::size_t>(params.sq_off.array) + static_cast<std::size_t>(params.sq_entries) * sizeof(std::uint32_t);
		auto const cq_ring_bytes =
		    static_cast<std::size_t>(params.cq_off.cqes) + static_cast<std::size_t>(params.cq_entries) * sizeof(::io_uring_cqe);
		auto const single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0U;
		auto const sq_map_bytes = single_mmap ? std::max(sq_ring_bytes, cq_ring_bytes) : sq_ring_bytes;

		auto sq_map = RingMap::map(fd.get(), sq_map_bytes, static_cast<::off_t>(IORING_OFF_SQ_RING));
		if (!sq_map) {
			return std::unexpected(sq_map.error());
		}
		auto cq_map = RingMap{};
		if (!single_mmap) {
			auto mapped = RingMap::map(fd.get(), cq_ring_bytes, static_cast<::off_t>(IORING_OFF_CQ_RING));
			if (!mapped) {
				return std::unexpected(mapped.error());
			}
			cq_map = std::move(*mapped);
		}
		auto sqe_map = RingMap::map(fd.get(), static_cast<std::size_t>(params.sq_entries) * sizeof(::io_uring_sqe),
		                            static_cast<::off_t>(IORING_OFF_SQES));
		if (!sqe_map) {
			return std::unexpected(sqe_map.error());
		}

		auto* const sq_base = sq_map->data();
		auto* const cq_base = single_mmap ? sq_base : cq_map.data();
		return IoUring{std::move(fd), std::move(*sq_map), std::move(cq_map), std::move(*sqe_map), sq_base, cq_base, params};
	}

	IoUring(IoUring&& other) noexcept
	    : fd_{std::move(other.fd_)},
	      sq_map_{std::move(other.sq_map_)},
	      cq_map_{std::move(other.cq_map_)},
	      sqe_map_{std::move(other.sqe_map_)},
	      sq_head_{std::exchange(other.sq_head_, nullptr)},
	      sq_tail_{std::exchange(other.sq_tail_, nullptr)},
	      sq_flags_{std::exchange(other.sq_flags_, nullptr)},
	      sq_array_{std::exchange(other.sq_array_, nullptr)},
	      sqes_{std::exchange(other.sqes_, nullptr)},
	      sq_mask_{other.sq_mask_},
	      sq_entries_{other.sq_entries_},
	      cq_head_{std::exchange(other.cq_head_, nullptr)},
	      cq_tail_{std::exchange(other.cq_tail_, nullptr)},
	      cqes_{std::exchange(other.cqes_, nullptr)},
	      cq_mask_{other.cq_mask_} {}

	auto operator=(IoUring&&) -> IoUring& = delete;
	IoUring(IoUring const&) = delete;
	auto operator=(IoUring const&) -> IoUring& = delete;
	~IoUring() = default;

	[[nodiscard]] auto enqueue_poll_add(int target_fd, std::uint32_t events, std::uint64_t token) -> int {
		auto sqe = ::io_uring_sqe{};
		sqe.opcode = IORING_OP_POLL_ADD;
		sqe.fd = target_fd;
		sqe.poll32_events = events;
		sqe.user_data = static_cast<decltype(sqe.user_data)>(token);
		return push_sqe(sqe);
	}

	[[nodiscard]] auto enqueue_poll_remove(std::uint64_t target_token) -> int {
		auto sqe = ::io_uring_sqe{};
		sqe.opcode = IORING_OP_POLL_REMOVE;
		sqe.addr = static_cast<decltype(sqe.addr)>(target_token);
		sqe.user_data = static_cast<decltype(sqe.user_data)>(ignore_token);
		return push_sqe(sqe);
	}

	[[nodiscard]] auto cq_ready() const noexcept -> bool {
		auto const head = std::atomic_ref{*cq_head_}.load(std::memory_order_relaxed);
		auto const tail = std::atomic_ref{*cq_tail_}.load(std::memory_order_acquire);
		return head != tail;
	}

	[[nodiscard]] auto taskrun_pending() const noexcept -> bool {
#ifdef IORING_SQ_TASKRUN
		return (std::atomic_ref{*sq_flags_}.load(std::memory_order_acquire) & IORING_SQ_TASKRUN) != 0U;
#else
		return false;
#endif
	}

	/** Submits pending SQEs and optionally blocks until at least `min_complete` CQEs arrive or `deadline` expires. */
	[[nodiscard]] auto enter(unsigned min_complete, std::optional<Deadline> deadline) -> core::Result<WaitOutcome, NetError> {
		for (;;) {
			auto ts = ::__kernel_timespec{};
			auto ext = ::io_uring_getevents_arg{};
			auto enter_flags = unsigned{IORING_ENTER_GETEVENTS};
			void const* arg_ptr = nullptr;
			auto arg_size = std::size_t{0};
			if (min_complete > 0U && deadline) {
				ts = remaining_timespec(*deadline);
				ext.ts = static_cast<decltype(ext.ts)>(reinterpret_cast<std::uintptr_t>(&ts));
				enter_flags |= IORING_ENTER_EXT_ARG;
				arg_ptr = &ext;
				arg_size = sizeof ext;
			}
			auto const to_submit = unsubmitted();
			auto const rc = sys_io_uring_enter(fd_.get(), to_submit, min_complete, enter_flags, arg_ptr, arg_size);
			if (rc >= 0) {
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
			return std::unexpected(failure(Stage::Wait, errno));
		}
	}

	[[nodiscard]] auto load_cq_head() const noexcept -> std::uint32_t {
		return std::atomic_ref{*cq_head_}.load(std::memory_order_relaxed);
	}

	[[nodiscard]] auto load_cq_tail() const noexcept -> std::uint32_t {
		return std::atomic_ref{*cq_tail_}.load(std::memory_order_acquire);
	}

	[[nodiscard]] auto cqe_at(std::uint32_t index) const noexcept -> ::io_uring_cqe const& {
		/* SAFETY: `index & cq_mask_` is always within `[0, cq_entries)` of the mapped CQ ring. */
		return cqes_[index & cq_mask_];
	}

	auto advance_cq_head(std::uint32_t head) noexcept -> void {
		std::atomic_ref{*cq_head_}.store(head, std::memory_order_release);
	}

	[[nodiscard]] auto has_pending_sqes() const noexcept -> bool {
		return unsubmitted() > 0U;
	}

private:
	IoUring(Fd fd, RingMap sq_map, RingMap cq_map, RingMap sqe_map, std::byte* sq_base, std::byte* cq_base,
	        ::io_uring_params const& params) noexcept
	    : fd_{std::move(fd)},
	      sq_map_{std::move(sq_map)},
	      cq_map_{std::move(cq_map)},
	      sqe_map_{std::move(sqe_map)},
	      sq_head_{ring_ptr<std::uint32_t>(sq_base, params.sq_off.head)},
	      sq_tail_{ring_ptr<std::uint32_t>(sq_base, params.sq_off.tail)},
	      sq_flags_{ring_ptr<std::uint32_t>(sq_base, params.sq_off.flags)},
	      sq_array_{ring_ptr<std::uint32_t>(sq_base, params.sq_off.array)},
	      sqes_{ring_ptr<::io_uring_sqe>(sqe_map_.data(), 0U)},
	      sq_mask_{*ring_ptr<std::uint32_t>(sq_base, params.sq_off.ring_mask)},
	      sq_entries_{*ring_ptr<std::uint32_t>(sq_base, params.sq_off.ring_entries)},
	      cq_head_{ring_ptr<std::uint32_t>(cq_base, params.cq_off.head)},
	      cq_tail_{ring_ptr<std::uint32_t>(cq_base, params.cq_off.tail)},
	      cqes_{ring_ptr<::io_uring_cqe>(cq_base, params.cq_off.cqes)},
	      cq_mask_{*ring_ptr<std::uint32_t>(cq_base, params.cq_off.ring_mask)} {}

	/** Exact SQEs queued in the ring and not yet consumed by the kernel, even across EINTR or ETIME. */
	[[nodiscard]] auto unsubmitted() const noexcept -> unsigned {
		auto const tail = std::atomic_ref{*sq_tail_}.load(std::memory_order_relaxed);
		auto const head = std::atomic_ref{*sq_head_}.load(std::memory_order_acquire);
		return core::narrow<unsigned>(tail - head);
	}

	[[nodiscard]] auto flush_sq() -> int {
		while (auto const to_submit = unsubmitted(); to_submit > 0U) {
			auto const rc = sys_io_uring_enter(fd_.get(), to_submit, 0U, 0U, nullptr, 0U);
			if (rc < 0) {
				if (errno == EINTR) {
					continue;
				}
				return errno;
			}
		}
		return 0;
	}

	[[nodiscard]] auto push_sqe(::io_uring_sqe const& sqe) -> int {
		auto tail = std::atomic_ref{*sq_tail_}.load(std::memory_order_relaxed);
		auto const head = std::atomic_ref{*sq_head_}.load(std::memory_order_acquire);
		if (tail - head >= sq_entries_) {
			if (auto const code = flush_sq(); code != 0) {
				return code;
			}
			tail = std::atomic_ref{*sq_tail_}.load(std::memory_order_relaxed);
		}
		auto const slot = tail & sq_mask_;
		/* SAFETY: `slot` is masked into `[0, sq_entries)` of the owned SQE and SQ array mappings. */
		sqes_[slot] = sqe;
		sq_array_[slot] = slot;
		std::atomic_ref{*sq_tail_}.store(tail + 1U, std::memory_order_release);
		return 0;
	}

	Fd fd_;
	RingMap sq_map_;
	RingMap cq_map_;
	RingMap sqe_map_;
	std::uint32_t* sq_head_;
	std::uint32_t* sq_tail_;
	std::uint32_t* sq_flags_;
	std::uint32_t* sq_array_;
	::io_uring_sqe* sqes_;
	std::uint32_t sq_mask_;
	std::uint32_t sq_entries_;
	std::uint32_t* cq_head_;
	std::uint32_t* cq_tail_;
	::io_uring_cqe* cqes_;
	std::uint32_t cq_mask_;
};

/** Wakes the queue whose wake target is `target`; callable from any thread while the queue lives. */
auto wake(int target) noexcept -> void {
	auto const one = std::uint64_t{1};
	std::ignore = ::write(target, &one, sizeof one);
}

struct StopSubscription {
	Fd signals;
	::sigset_t saved_mask;
};

class Queue {
public:
	[[nodiscard]] static auto open() -> core::Result<Queue, NetError> {
		auto ring = IoUring::open();
		if (!ring) {
			return std::unexpected(ring.error());
		}
		auto waker = Fd{::eventfd(0, flags(EFD_NONBLOCK, EFD_CLOEXEC))};
		if (!waker.valid()) {
			return std::unexpected(failure(Stage::Queue, errno));
		}
		// One-shot poll on the level-triggered eventfd: re-armed after each drain so wakes between waits coalesce.
		if (auto const code = ring->enqueue_poll_add(waker.get(), poll_mask(POLLIN), wake_token); code != 0) {
			return std::unexpected(failure(Stage::Queue, code));
		}
		return Queue{std::move(*ring), std::move(waker)};
	}

	Queue(Queue&& other) noexcept
	    : ring_{std::move(other.ring_)},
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
		auto events = std::uint32_t{0};
		switch (interest) {
		case Interest::Read:
			events = poll_mask(POLLIN, POLLRDHUP);
			break;
		case Interest::Write:
			events = poll_mask(POLLOUT);
			break;
		case Interest::ReadWrite:
			events = poll_mask(POLLIN, POLLRDHUP, POLLOUT);
			break;
		}
		auto const already_armed = std::ranges::contains(armed_, token);
		// Re-watching an already-armed token replaces its prior poll request before adding the new one-shot poll.
		if (already_armed) {
			if (auto const code = ring_.enqueue_poll_remove(token); code != 0) {
				return std::unexpected(failure(Stage::Watch, code));
			}
		}
		if (auto const code = ring_.enqueue_poll_add(fd, events, token); code != 0) {
			return std::unexpected(failure(Stage::Watch, code));
		}
		if (!already_armed) {
			armed_.push_back(token);
		}
		return {};
	}

	/**
	 * SIGINT and SIGTERM become stop facts until the queue is destroyed, which restores the signal mask. The mask is
	 * per thread and inherited by threads created later, so the owner subscribes before any other thread starts.
	 */
	[[nodiscard]] auto subscribe_stop() -> core::Result<void, NetError> {
		if (stop_) {
			return {};
		}
		auto mask = ::sigset_t{};
		auto saved = ::sigset_t{};
		if (::sigemptyset(&mask) < 0 || ::sigaddset(&mask, SIGINT) < 0 || ::sigaddset(&mask, SIGTERM) < 0) {
			return std::unexpected(failure(Stage::Signal, errno));
		}
		if (auto const code = ::pthread_sigmask(SIG_BLOCK, &mask, &saved); code != 0) {
			return std::unexpected(failure(Stage::Signal, code));
		}
		auto signals = Fd{::signalfd(-1, &mask, flags(SFD_NONBLOCK, SFD_CLOEXEC))};
		if (!signals.valid()) {
			auto const code = errno;
			std::ignore = ::pthread_sigmask(SIG_SETMASK, &saved, nullptr);
			return std::unexpected(failure(Stage::Signal, code));
		}
		if (auto const code = ring_.enqueue_poll_add(signals.get(), poll_mask(POLLIN), stop_token); code != 0) {
			std::ignore = ::pthread_sigmask(SIG_SETMASK, &saved, nullptr);
			return std::unexpected(failure(Stage::Signal, code));
		}
		stop_ = StopSubscription{.signals = std::move(signals), .saved_mask = saved};
		return {};
	}

	[[nodiscard]] auto wait_until(std::optional<Deadline> deadline) -> core::Result<Facts, NetError> {
		auto facts = Facts{.items = {}, .count = 0};
		for (;;) {
			auto const expired = deadline && Clock::now() >= *deadline;
			auto const already_ready = ring_.cq_ready();
			auto const min_complete = (expired || already_ready) ? 0U : 1U;
			auto timed_out = expired;
			if (min_complete > 0U || ring_.has_pending_sqes() || ring_.taskrun_pending()) {
				auto const outcome = ring_.enter(min_complete, deadline);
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
	Queue(IoUring ring, Fd waker) : ring_{std::move(ring)}, waker_{std::move(waker)}, stop_{std::nullopt}, armed_{} {
		armed_.reserve(ring_entries);
	}

	[[nodiscard]] auto drain_cq(Facts& facts) -> core::Result<void, NetError> {
		auto head = ring_.load_cq_head();
		auto const tail = ring_.load_cq_tail();
		auto error = core::Result<void, NetError>{};

		while (head != tail) {
			auto const cqe = ring_.cqe_at(head);
			auto const token = static_cast<std::uint64_t>(cqe.user_data);
			if (token == ignore_token || cqe.res == -ECANCELED) {
				++head;
				continue;
			}
			if (token == wake_token) {
				if (facts.count >= facts.items.size()) {
					break;
				}
				auto counter = std::uint64_t{0};
				std::ignore = ::read(waker_.get(), &counter, sizeof counter);
				if (auto const code = ring_.enqueue_poll_add(waker_.get(), poll_mask(POLLIN), wake_token); code != 0) {
					++head;
					error = std::unexpected(failure(Stage::Wait, code));
					break;
				}
				facts.items[facts.count] = Woken{};
				++facts.count;
				++head;
				continue;
			}
			if (token == stop_token) {
				if (facts.count >= facts.items.size()) {
					break;
				}
				drain_signals(facts);
				if (stop_) {
					if (auto const code = ring_.enqueue_poll_add(stop_->signals.get(), poll_mask(POLLIN), stop_token); code != 0) {
						++head;
						error = std::unexpected(failure(Stage::Wait, code));
						break;
					}
				}
				++head;
				continue;
			}
			auto const revents = cqe.res < 0 ? poll_mask(POLLERR) : static_cast<std::uint32_t>(cqe.res);
			auto const readable = (revents & poll_mask(POLLIN, POLLRDHUP, POLLHUP, POLLERR, POLLNVAL)) != 0U;
			auto const writable = (revents & poll_mask(POLLOUT, POLLHUP, POLLERR, POLLNVAL)) != 0U;
			auto const needed = static_cast<std::size_t>(readable) + static_cast<std::size_t>(writable);
			if (facts.count + needed > facts.items.size()) {
				break;
			}
			std::erase(armed_, token);
			if (readable) {
				facts.items[facts.count] = Ready{.token = token, .direction = Direction::Readable};
				++facts.count;
			}
			if (writable) {
				facts.items[facts.count] = Ready{.token = token, .direction = Direction::Writable};
				++facts.count;
			}
			++head;
		}
		ring_.advance_cq_head(head);
		return error;
	}

	/** One stop fact per queued signal, as far as the batch has room, and at least one. */
	auto drain_signals(Facts& facts) -> void {
		auto info = ::signalfd_siginfo{};
		auto delivered = std::size_t{0};
		while (stop_ && ::read(stop_->signals.get(), &info, sizeof info) == static_cast<::ssize_t>(sizeof info)) {
			++delivered;
		}
		auto const room = facts.items.size() - facts.count;
		for (auto index = std::size_t{0}; index < std::min(std::max<std::size_t>(delivered, 1), room); ++index) {
			facts.items[facts.count] = StopRequested{};
			++facts.count;
		}
	}

	IoUring ring_;
	Fd waker_;
	std::optional<StopSubscription> stop_;
	std::vector<std::uint64_t> armed_;
};

/** A new close-on-exec stream socket, or -1 with errno set. */
[[nodiscard]] auto open_stream_socket() -> int {
	return ::socket(AF_INET, flags(SOCK_STREAM, SOCK_CLOEXEC), 0);
}

/** The next pending connection, already nonblocking and close-on-exec, or -1 with errno set. */
[[nodiscard]] auto accept_from(int listener) -> int {
	return ::accept4(listener, nullptr, nullptr, flags(SOCK_NONBLOCK, SOCK_CLOEXEC));
}

/** Makes a connected socket nonblocking, free of Nagle's delay, and requests best-effort SO_BUSY_POLL; zero or an errno. */
[[nodiscard]] auto prepare_connection(int fd) -> int {
	if (auto const code = set_nonblocking(fd); code != 0) {
		return code;
	}
	// Token streams are many small writes: Nagle's algorithm would hold each one for the previous one's ack.
	auto const one = 1;
	if (::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one) < 0) {
		return errno;
	}
	// Best-effort busy-poll hint for low-latency HTTP/SSE token flushes; unprivileged sandboxes may refuse it.
	std::ignore = ::setsockopt(fd, SOL_SOCKET, SO_BUSY_POLL, &busy_poll_microseconds, sizeof busy_poll_microseconds);
	return 0;
}

/** Bytes written, or -1 with errno set; MSG_NOSIGNAL keeps a reset peer from raising SIGPIPE. */
[[nodiscard]] auto send_some(int fd, std::span<char const> bytes) -> std::ptrdiff_t {
	return ::send(fd, bytes.data(), bytes.size(), MSG_NOSIGNAL);
}

}
