// SPDX-License-Identifier: AGPL-3.0-only
//
// Where each element of an `mma.sync.m16n8k16` bf16 fragment lives, which lane supplies which `ldmatrix` row, the
// order the baker writes a lane's weight bytes in, and the xor swizzle that keeps activation tiles free of bank
// conflicts. Pure constexpr: the device indexes with it, the baker lays the image out with it, and the host tests
// prove each map a bijection and the swizzle conflict-free.
#pragma once

#include "prims/chunk.h"
#include "prims/numeric.h"

namespace engine::device::prims {

namespace detail {
template<class A, class B>
concept SameAs = __is_same(A, B);
}

/** An m16n8k16 A operand: 4 bf16x2 registers, laid out as `fragment::a`. */
struct AFragment {
	unsigned reg[4];
};

/** An m16n8k16 B operand: 2 bf16x2 registers, laid out as `fragment::b`. */
struct BFragment {
	unsigned reg[2];
};

/** An m16n8 fp32 accumulator: 4 registers, laid out as `fragment::c`. */
struct Accumulator {
	float reg[4];
};

}

namespace engine::device::prims::fragment {

inline constexpr int lanes = 32;
inline constexpr int bank_group_bytes = sizeof(Chunk);
static_assert(alignof(Chunk) == bank_group_bytes && 8UZ * sizeof(Chunk) == sizeof(Line));

struct Coordinate {
	int row;
	int column;

	[[nodiscard]] constexpr auto operator==(Coordinate const&) const -> bool = default;
};

// In every m16n8k16 fragment, lane l is in quad group g = l / 4 and thread t = l % 4 of it; a bf16x2 register's
// first element (its low half) has the lower column.

/** The A operand (16 x 16, row major, 4 bf16x2 registers): rows g and g + 8, columns 2t + {0, 1} and 2t + 8 + {0, 1}. */
[[nodiscard]] constexpr auto a(int lane, int reg, int half) -> Coordinate {
	return {.row = lane / 4 + 8 * (reg % 2), .column = 2 * (lane % 4) + half + 8 * (reg / 2)};
}

/** The B operand (16 x 8, column major, 2 bf16x2 registers): k rows 2t + {0, 1} and 2t + 8 + {0, 1}, column g. */
[[nodiscard]] constexpr auto b(int lane, int reg, int half) -> Coordinate {
	return {.row = 2 * (lane % 4) + half + 8 * reg, .column = lane / 4};
}

/** The C and D accumulators (16 x 8 fp32, 4 registers): rows g and g + 8, columns 2t and 2t + 1. */
[[nodiscard]] constexpr auto c(int lane, int reg) -> Coordinate {
	return {.row = lane / 4 + 8 * (reg / 2), .column = 2 * (lane % 4) + reg % 2};
}

/** Whether `ldmatrix` hands a lane its matrix's rows (`Plain`) or its columns (`.trans`). */
enum class Transpose : unsigned char { Plain, Transposed };

/**
 * The element of 8 x 8 matrix j that `ldmatrix` puts in half `half` of `lane`'s register j (the same for every j).
 * Lane 8m + r supplies the address of matrix m's row r, sixteen contiguous bytes.
 */
[[nodiscard]] constexpr auto ldmatrix(int lane, int half, Transpose transpose) -> Coordinate {
	Coordinate const plain = {.row = lane / 4, .column = 2 * (lane % 4) + half};
	return transpose == Transpose::Plain ? plain : Coordinate{.row = plain.column, .column = plain.row};
}

/**
 * The weight element (row of the 16-row tile, k within two k16 steps) the baker stores as `position` of `word` in a
 * lane's 16 bytes. Word w holds k step w / 2; even words feed registers 0 and 1, odd words registers 2 and 3.
 * Positions 0 and 1 are the top register's two elements (row g), 2 and 3 the bottom's (row g + 8), in the
 * argument order of `decode::encode`.
 */
[[nodiscard]] constexpr auto weight(int lane, int word, int position) -> Coordinate {
	Coordinate const element = a(lane, 2 * (word % 2) + position / 2, position % 2);
	return {.row = element.row, .column = 16 * (word / 2) + element.column};
}

template<int Rows, int Columns>
struct Coverage {
	bool seen[Rows][Columns]{};
	int count{};

	[[nodiscard]] constexpr auto visit(Coordinate at) -> bool {
		if (at.row < 0 || at.row >= Rows || at.column < 0 || at.column >= Columns || seen[at.row][at.column]) {
			return false;
		}
		seen[at.row][at.column] = true;
		++count;
		return true;
	}

	[[nodiscard]] constexpr auto full() const -> bool { return count == Rows * Columns; }
};

// The same adjacent pair must feed A and B at each K, including the upper half of every matrix.
[[nodiscard]] consteval auto verify_m16n8k16_bijection() -> bool {
	Coverage<16, 16> seen_a;
	Coverage<16, 8> seen_b, seen_c;
	Coverage<16, 32> seen_w;
	Coverage<8, 8> seen_ld;
	for (int lane = 0; lane < lanes; ++lane) {
		Coordinate const low = ldmatrix(lane, 0, Transpose::Plain);
		if (low.column % 2 != 0) { return false; }
		for (int half = 0; half < 2; ++half) {
			Coordinate const ld = ldmatrix(lane, half, Transpose::Plain);
			if (!seen_ld.visit(ld) || ld != Coordinate{.row = low.row, .column = low.column + half} ||
			    ldmatrix(lane, half, Transpose::Transposed) != Coordinate{.row = ld.column, .column = ld.row}) {
				return false;
			}
			for (int k = 0; k < 2; ++k) {
				Coordinate const cc = c(lane, 2 * k + half);
				if (!seen_c.visit(cc) || cc != Coordinate{.row = 8 * k + ld.row, .column = ld.column}) { return false; }
				Coordinate const bb = b(lane, k, half);
				if (!seen_b.visit(bb) || bb != Coordinate{.row = 8 * k + ld.column, .column = ld.row}) { return false; }
				for (int m = 0; m < 2; ++m) {
					Coordinate const aa = a(lane, 2 * k + m, half);
					if (!seen_a.visit(aa) || aa != Coordinate{.row = 8 * m + ld.row, .column = bb.row}) { return false; }
				}
			}
		}
		for (int reg = 0; reg < 4; ++reg) {
			for (int pos = 0; pos < 4; ++pos) {
				if (!seen_w.visit(weight(lane, reg, pos))) { return false; }
			}
		}
	}
	return seen_a.full() && seen_b.full() && seen_c.full() && seen_w.full() && seen_ld.full();
}

static_assert(verify_m16n8k16_bijection(), "m16n8k16 fragment, weight, and ldmatrix maps must be exact bijections");

/** Structural contract for a 16-byte-chunk shared-memory tile swizzle layout (zero marker bases). */
template<class L>
concept SwizzleLayout = requires(int row, int chunk) {
	{ +L::row_bytes } -> detail::SameAs<int>;
	{ +L::rows } -> detail::SameAs<int>;
	{ +L::chunk_bytes } -> detail::SameAs<int>;
	{ +L::chunks_per_row } -> detail::SameAs<int>;
	{ +L::bytes } -> detail::SameAs<int>;
	{ L::offset(row, chunk) } -> detail::SameAs<int>;
} && (L::chunk_bytes == bank_group_bytes) && (L::row_bytes > 0) && (L::row_bytes % L::chunk_bytes == 0) && (L::rows > 0) &&
    (L::chunks_per_row == L::row_bytes / L::chunk_bytes) && (L::bytes == L::row_bytes * L::rows);

/**
 * A shared-memory tile of 16-byte chunks: `rows` rows of `row_bytes` each, chunk k of row r stored at chunk
 * k ^ (r mod 8) within its 128-byte line. Eight consecutive rows at one logical chunk, which is what an `ldmatrix`
 * phase reads, and eight consecutive chunks of one row, which is what a row-wise writer stores, then fall in eight
 * different 16-byte bank groups; the type does not exist unless that holds.
 */
template<int row_bytes_, int rows_>
struct XorSwizzle {
	static constexpr int row_bytes = row_bytes_;
	static constexpr int rows = rows_;
	static constexpr int chunk_bytes = bank_group_bytes;
	static constexpr int chunks_per_row = row_bytes / chunk_bytes;
	static constexpr int bytes = row_bytes * rows;

	/** The byte offset of logical chunk `chunk` of row `row`. */
	[[nodiscard]] static constexpr auto offset(int row, int chunk) -> int {
		return row * row_bytes + static_cast<int>(static_cast<unsigned>(chunk) ^ (static_cast<unsigned>(row) % 8U)) * chunk_bytes;
	}

	static_assert(row_bytes > 0 && row_bytes % (8 * chunk_bytes) == 0 && rows > 0 && rows % 8 == 0,
	              "the swizzle permutes whole 128-byte lines of 8-row groups");
};

static_assert(SwizzleLayout<XorSwizzle<128, 8>> && SwizzleLayout<XorSwizzle<128, 16>>);

/** The 16-byte bank group (of eight, each four 4-byte banks) a byte offset falls in. */
[[nodiscard]] constexpr auto bank_group(int offset) -> int {
	return (offset / bank_group_bytes) % 8;
}

// Each aligned 16-byte chunk covers an entire four-bank group. An ldmatrix.x2 or .x4 phase,
// including .trans, is just eight consecutive rows at a fixed chunk.
template<SwizzleLayout Layout>
[[nodiscard]] consteval auto conflict_free() -> bool {
	Coverage<1, Layout::bytes / Layout::chunk_bytes> storage;
	for (int row = 0; row < Layout::rows; ++row) {
		for (int chunk = 0; chunk < Layout::chunks_per_row; ++chunk) {
			int const offset = Layout::offset(row, chunk);
			if (offset % Layout::chunk_bytes != 0 || !storage.visit({.row = 0, .column = offset / Layout::chunk_bytes})) {
				return false;
			}
		}
	}
	constexpr auto distinct = [](auto offset) {
		unsigned groups = 0U;
		for (int i = 0; i < 8; ++i) { groups |= 1U << static_cast<unsigned>(bank_group(offset(i))); }
		return groups == 0xffU;
	};
	for (int row = 0; row < Layout::rows; ++row) {
		for (int chunk = 0; chunk < Layout::chunks_per_row; ++chunk) {
			if (row + 8 <= Layout::rows && !distinct([=](int i) { return Layout::offset(row + i, chunk); })) {
				return false;
			}
			if (chunk % 8 == 0 && chunk + 8 <= Layout::chunks_per_row &&
			    !distinct([=](int i) { return Layout::offset(row, chunk + i); })) {
				return false;
			}
		}
	}
	return storage.full();
}

template<SwizzleLayout Layout>
struct alignas(Line) SwizzledBf16 {
	static_assert(conflict_free<Layout>() && Layout::bytes % sizeof(Line) == 0);
	Bf16 elements[Layout::bytes / sizeof(Bf16)];

	[[nodiscard]] constexpr auto operator[](int row, int col) -> Bf16& {
		constexpr int bytes = sizeof(Bf16), width = Layout::chunk_bytes / bytes;
		return elements[Layout::offset(row, col / width) / bytes + col % width];
	}
};

}
