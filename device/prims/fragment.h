// SPDX-License-Identifier: AGPL-3.0-only
//
// Where each element of an `mma.sync.m16n8k16` bf16 fragment lives, which lane supplies which `ldmatrix` row, the
// order the baker writes a lane's weight bytes in, and the xor swizzle that keeps activation tiles free of bank
// conflicts. Pure constexpr: the device indexes with it, the baker lays the image out with it, and the host tests
// prove each map a bijection and the swizzle conflict-free.
#pragma once

namespace engine::device::prims {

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

/**
 * Exhaustive compile-time proof of all five `mma.sync.m16n8k16` maps (`a`, `b`, `c`, `weight`, `ldmatrix`),
 * A<->B K-index lockstep on both `m3=0` and `m3=1` halves, `bf16x2` even/odd adjacency, and `Transposed` symmetry.
 */
[[nodiscard]] consteval auto verify_m16n8k16_bijection() -> bool {
	unsigned char seen_a[16][16]{};
	unsigned char seen_b[16][8]{};
	unsigned char seen_c[16][8]{};
	unsigned char seen_w[16][32]{};
	unsigned char seen_ld[8][8]{};
	for (int lane = 0; lane < lanes; ++lane) {
		for (int half = 0; half < 2; ++half) {
			Coordinate const at = ldmatrix(lane, half, Transpose::Plain);
			if (at.row < 0 || at.row >= 8 || at.column < 0 || at.column >= 8) {
				return false;
			}
			++seen_ld[at.row][at.column];
			if (ldmatrix(lane, half, Transpose::Transposed) != Coordinate{.row = at.column, .column = at.row}) {
				return false;
			}
		}
		for (int reg = 0; reg < 4; ++reg) {
			Coordinate const cc = c(lane, reg);
			if (cc.row < 0 || cc.row >= 16 || cc.column < 0 || cc.column >= 8) {
				return false;
			}
			++seen_c[cc.row][cc.column];
			Coordinate const a0 = a(lane, reg, 0);
			Coordinate const a1 = a(lane, reg, 1);
			if (a1.row != a0.row || a1.column != a0.column + 1 || (a0.column % 2) != 0) {
				return false;
			}
			for (int half = 0; half < 2; ++half) {
				Coordinate const aa = a(lane, reg, half);
				if (aa.row < 0 || aa.row >= 16 || aa.column < 0 || aa.column >= 16) {
					return false;
				}
				++seen_a[aa.row][aa.column];
				int const k_half = reg / 2;
				Coordinate const bb_match = b(lane, k_half, half);
				if (aa.column != bb_match.row) {
					return false;
				}
				if (reg < 2) {
					Coordinate const bb = b(lane, reg, half);
					if (bb.row < 0 || bb.row >= 16 || bb.column < 0 || bb.column >= 8) {
						return false;
					}
					++seen_b[bb.row][bb.column];
					Coordinate const ld = ldmatrix(lane, half, Transpose::Plain);
					if (Coordinate{.row = 8 * reg + ld.column, .column = ld.row} != bb) {
						return false;
					}
				}
			}
			if (reg < 2) {
				Coordinate const b0 = b(lane, reg, 0);
				Coordinate const b1 = b(lane, reg, 1);
				if (b1.column != b0.column || b1.row != b0.row + 1 || (b0.row % 2) != 0) {
					return false;
				}
			}
			for (int pos = 0; pos < 4; ++pos) {
				Coordinate const ww = weight(lane, reg, pos);
				if (ww.row < 0 || ww.row >= 16 || ww.column < 0 || ww.column >= 32) {
					return false;
				}
				++seen_w[ww.row][ww.column];
			}
		}
	}
	for (int r = 0; r < 16; ++r) {
		for (int c = 0; c < 16; ++c) {
			if (seen_a[r][c] != 1U) { return false; }
		}
		for (int c = 0; c < 8; ++c) {
			if (seen_b[r][c] != 1U || seen_c[r][c] != 1U) { return false; }
		}
		for (int c = 0; c < 32; ++c) {
			if (seen_w[r][c] != 1U) { return false; }
		}
	}
	for (int r = 0; r < 8; ++r) {
		for (int c = 0; c < 8; ++c) {
			if (seen_ld[r][c] != 1U) { return false; }
		}
	}
	return true;
}

static_assert(verify_m16n8k16_bijection(), "m16n8k16 fragment, weight, and ldmatrix maps must be exact bijections");

namespace detail {
template<class A, class B>
inline constexpr bool same_type = false;
template<class A>
inline constexpr bool same_type<A, A> = true;
template<class A, class B>
concept SameAs = same_type<A, B>;
}

/** Structural contract for a 16-byte-chunk shared-memory tile swizzle layout (zero marker bases). */
template<class L>
concept SwizzleLayout = requires(int row, int chunk) {
	{ +L::row_bytes } -> detail::SameAs<int>;
	{ +L::rows } -> detail::SameAs<int>;
	{ +L::chunk_bytes } -> detail::SameAs<int>;
	{ +L::chunks_per_row } -> detail::SameAs<int>;
	{ +L::bytes } -> detail::SameAs<int>;
	{ L::offset(row, chunk) } -> detail::SameAs<int>;
} && (L::chunk_bytes == 16) && (L::row_bytes > 0) && (L::row_bytes % 16 == 0) && (L::rows > 0) &&
    (L::chunks_per_row == L::row_bytes / 16) && (L::bytes == L::row_bytes * L::rows);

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
	static constexpr int chunk_bytes = 16;
	static constexpr int chunks_per_row = row_bytes / chunk_bytes;
	static constexpr int bytes = row_bytes * rows;

	/** The byte offset of logical chunk `chunk` of row `row`. */
	[[nodiscard]] static constexpr auto offset(int row, int chunk) -> int {
		return row * row_bytes + static_cast<int>(static_cast<unsigned>(chunk) ^ (static_cast<unsigned>(row) % 8U)) * chunk_bytes;
	}

	static_assert(row_bytes % 128 == 0 && rows % 8 == 0 && rows > 0, "the swizzle permutes whole 128-byte lines of 8-row groups");
};

static_assert(SwizzleLayout<XorSwizzle<128, 8>> && SwizzleLayout<XorSwizzle<128, 16>>);

/** The 16-byte bank group (of eight, each four 4-byte banks) a byte offset falls in. */
[[nodiscard]] constexpr auto bank_group(int offset) -> int {
	return (offset / 16) % 8;
}

/**
 * Exhaustive compile-time proof that `Layout` is (i) an exact bijection onto `[0, Layout::bytes / 16)`,
 * (ii) conflict-free across every 8-row column phase and 8-chunk row phase, and (iii) conflict-free and in-bounds
 * across all 32 lanes of `ldmatrix.x4` / `ldmatrix.x4.trans` (all 4 8-lane phases hit all 32 banks).
 */
template<SwizzleLayout Layout>
[[nodiscard]] consteval auto conflict_free() -> bool {
	constexpr int total_chunks = Layout::bytes / 16;
	unsigned char seen_slot[total_chunks]{};
	for (int row = 0; row < Layout::rows; ++row) {
		for (int chunk = 0; chunk < Layout::chunks_per_row; ++chunk) {
			int const off = Layout::offset(row, chunk);
			if (off < 0 || off >= Layout::bytes || (off % 16) != 0) {
				return false;
			}
			int const slot = off / 16;
			if (seen_slot[slot] != 0U) {
				return false;
			}
			seen_slot[slot] = 1U;
		}
	}
	for (int i = 0; i < total_chunks; ++i) {
		if (seen_slot[i] != 1U) {
			return false;
		}
	}
	for (int first = 0; first + 8 <= Layout::rows; ++first) {
		for (int chunk = 0; chunk < Layout::chunks_per_row; ++chunk) {
			unsigned banks = 0U;
			for (int row = first; row < first + 8; ++row) {
				int const off = Layout::offset(row, chunk);
				for (int w = 0; w < 4; ++w) {
					banks |= 1U << static_cast<unsigned>((off / 4 + w) % 32);
				}
			}
			if (banks != 0xffff'ffffU) {
				return false;
			}
		}
	}
	for (int row = 0; row < Layout::rows; ++row) {
		for (int first = 0; first + 8 <= Layout::chunks_per_row; first += 8) {
			unsigned banks = 0U;
			for (int chunk = first; chunk < first + 8; ++chunk) {
				int const off = Layout::offset(row, chunk);
				for (int w = 0; w < 4; ++w) {
					banks |= 1U << static_cast<unsigned>((off / 4 + w) % 32);
				}
			}
			if (banks != 0xffff'ffffU) {
				return false;
			}
		}
	}
	if constexpr (Layout::rows >= 16 && Layout::chunks_per_row >= 2) {
		for (int row_base = 0; row_base + 16 <= Layout::rows; row_base += 8) {
			for (int chunk_base = 0; chunk_base + 2 <= Layout::chunks_per_row; chunk_base += 2) {
				for (int trans = 0; trans < 2; ++trans) {
					unsigned phase_groups[4]{};
					for (int lane = 0; lane < lanes; ++lane) {
						int const matrix = lane / 8;
						int const row_off = trans == 0 ? 8 * (matrix % 2) : 8 * (matrix / 2);
						int const col_off = trans == 0 ? (matrix / 2) : (matrix % 2);
						int const off = Layout::offset(row_base + row_off + (lane % 8), chunk_base + col_off);
						if (off < 0 || off >= Layout::bytes || (off % 16) != 0) {
							return false;
						}
						phase_groups[matrix] |= 1U << static_cast<unsigned>(bank_group(off));
					}
					for (int m = 0; m < 4; ++m) {
						if (phase_groups[m] != 0xffU) {
							return false;
						}
					}
				}
			}
		}
	} else if constexpr (Layout::rows >= 8 && Layout::chunks_per_row >= 2) {
		for (int chunk_base = 0; chunk_base + 2 <= Layout::chunks_per_row; chunk_base += 2) {
			unsigned phase_groups[2]{};
			for (int lane = 0; lane < 16; ++lane) {
				int const matrix = lane / 8;
				int const off = Layout::offset(lane % 8, chunk_base + matrix);
				if (off < 0 || off >= Layout::bytes || (off % 16) != 0) {
					return false;
				}
				phase_groups[matrix] |= 1U << static_cast<unsigned>(bank_group(off));
			}
			if (phase_groups[0] != 0xffU || phase_groups[1] != 0xffU) {
				return false;
			}
		}
	}
	return true;
}

}
