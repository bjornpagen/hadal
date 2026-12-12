// SPDX-License-Identifier: AGPL-3.0-only
//
// Tensor-core fragments: the bf16 activation b-fragments by `ldmatrix` from a swizzled tile, the weight a-fragments by
// one 16-byte shared load decoded in registers from the baked e4m3, `mma.sync.m16n8k16` bf16 x bf16 -> fp32, and
// register double buffering across k steps.
#pragma once

#include "prims/fragment.h"
#include "prims/isa.h"
#include "prims/memory.h"
#include "prims/numeric.h"
#include "prims/shared.h"

namespace engine::device::prims {

static_assert(available(isa::ldmatrix) && available(isa::mma_bf16));
static_assert(available(isa::fma_bf16x2) && available(isa::integer_logic) && available(isa::byte_permute));

/** Four 8x8 bf16 matrices as `ldmatrix.x4` delivers them, register j holding matrix j. */
struct Matrices4 {
	unsigned reg[4];
};

/**
 * Loads four 8x8 bf16 matrices; lane 8m + r passes the address of matrix m's row r (16 contiguous bytes in a
 * swizzled tile).
 */
template<fragment::Transpose transpose>
[[nodiscard]] __attribute__((device)) inline auto ldmatrix_x4(SharedAddress row) -> Matrices4 {
	Matrices4 loaded{};
	// Why ptx: `ldmatrix` is gated at ptx 9.3.
	if constexpr (transpose == fragment::Transpose::Plain) {
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
		             : "=r"(loaded.reg[0]), "=r"(loaded.reg[1]), "=r"(loaded.reg[2]), "=r"(loaded.reg[3])
		             : "r"(row.value)
		             : "memory");
	} else {
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
		             : "=r"(loaded.reg[0]), "=r"(loaded.reg[1]), "=r"(loaded.reg[2]), "=r"(loaded.reg[3])
		             : "r"(row.value)
		             : "memory");
	}
	return loaded;
}

/**
 * Loads two 8x8 bf16 matrices; lanes 0..7 supply matrix 0's rows and lanes 8..15 supply matrix 1's rows
 * (lanes 16..31 pass an in-bounds address ignored by hardware).
 */
template<fragment::Transpose transpose>
[[nodiscard]] __attribute__((device)) inline auto ldmatrix_x2(SharedAddress row) -> BFragment {
	BFragment loaded{};
	// Why ptx: `ldmatrix` is gated at ptx 9.3.
	if constexpr (transpose == fragment::Transpose::Plain) {
		asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
		             : "=r"(loaded.reg[0]), "=r"(loaded.reg[1])
		             : "r"(row.value)
		             : "memory");
	} else {
		asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
		             : "=r"(loaded.reg[0]), "=r"(loaded.reg[1])
		             : "r"(row.value)
		             : "memory");
	}
	return loaded;
}

// A and B visit the same 8-row phases in opposite orders. Each phase holds its chunk fixed,
// so the eight-row conflict proof applies regardless of matrix order or register transposition.
enum class MatrixOrder : unsigned char { ColumnMajor, RowMajor };

template<fragment::Transpose transpose>
inline constexpr auto a_order = transpose == fragment::Transpose::Plain ? MatrixOrder::ColumnMajor : MatrixOrder::RowMajor;
template<fragment::Transpose transpose>
inline constexpr auto b_order = transpose == fragment::Transpose::Plain ? MatrixOrder::RowMajor : MatrixOrder::ColumnMajor;

template<class Layout, int phases, MatrixOrder order>
concept MatrixTile = fragment::SwizzleLayout<Layout> && (phases == 2 || phases == 4) &&
    (Layout::rows >= 8 * (order == MatrixOrder::ColumnMajor ? 2 : phases / 2)) &&
    (Layout::chunks_per_row >= (order == MatrixOrder::ColumnMajor ? phases / 2 : 2)) && fragment::conflict_free<Layout>();

template<class Layout, int phases, MatrixOrder order>
    requires MatrixTile<Layout, phases, order>
[[nodiscard]] __attribute__((always_inline)) constexpr auto
matrix_row(SharedAddress base, int row, int col, unsigned lane) -> SharedAddress {
	int const matrix = phases == 2 ? static_cast<int>((lane >> 3U) & 1U) : static_cast<int>(lane) / 8;
	int const row_offset = order == MatrixOrder::ColumnMajor ? 8 * (matrix % 2) : 8 * (matrix / 2);
	int const col_offset = order == MatrixOrder::ColumnMajor ? matrix / 2 : matrix % 2;
	int const index = row + row_offset + static_cast<int>(lane) % 8;
	int const chunk = col / 8 + col_offset;
	return base.plus(static_cast<unsigned>(Layout::offset(index, chunk)));
}

// Check actual addresses against the register maps at a nonzero tile origin. Ignored x2 lanes
// repeat valid addresses, and B2's second register pair belongs to the adjacent N tile.
template<fragment::Transpose transpose>
[[nodiscard]] consteval auto verify_matrix_rows() -> bool {
	using Tile = fragment::XorSwizzle<128, 32>;
	constexpr SharedAddress base{.value = 128U};
	constexpr int row = 8, col = 16;
	for (unsigned lane = 0; lane < fragment::lanes; ++lane) {
		int const reg = static_cast<int>(lane / 8U);
		auto const address = [lane](int r, int c) {
			int const i = transpose == fragment::Transpose::Plain ? r : c;
			int const j = transpose == fragment::Transpose::Plain ? c : r;
			return base.value + static_cast<unsigned>(Tile::offset(row + i + static_cast<int>(lane % 8U), (col + j) / 8));
		};
		auto const a = fragment::a(0, reg, 0);
		auto const b = fragment::b(0, reg % 2, 0);
		if (matrix_row<Tile, 4, a_order<transpose>>(base, row, col, lane).value != address(a.row, a.column) ||
		    matrix_row<Tile, 2, b_order<transpose>>(base, row, col, lane).value != address(b.column, b.row) ||
		    matrix_row<Tile, 4, b_order<transpose>>(base, row, col, lane).value != address(b.column + 8 * (reg / 2), b.row)) {
			return false;
		}
	}
	return true;
}
static_assert(verify_matrix_rows<fragment::Transpose::Plain>() && verify_matrix_rows<fragment::Transpose::Transposed>());

template<class Swizzle, fragment::Transpose transpose>
    requires MatrixTile<Swizzle, 4, a_order<transpose>>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
ldmatrix_a(SharedAddress tile_base, int row_base, int col_base, unsigned lane_id) -> AFragment {
	auto const m = ldmatrix_x4<transpose>(matrix_row<Swizzle, 4, a_order<transpose>>(tile_base, row_base, col_base, lane_id));
	return {.reg = {m.reg[0], m.reg[1], m.reg[2], m.reg[3]}};
}

template<class Swizzle, fragment::Transpose transpose>
    requires MatrixTile<Swizzle, 2, b_order<transpose>>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
ldmatrix_b1(SharedAddress tile_base, int row_base, int col_base, unsigned lane_id) -> BFragment {
	return ldmatrix_x2<transpose>(matrix_row<Swizzle, 2, b_order<transpose>>(tile_base, row_base, col_base, lane_id));
}

template<class Swizzle, fragment::Transpose transpose>
    requires MatrixTile<Swizzle, 4, b_order<transpose>>
[[nodiscard]] __attribute__((device, always_inline)) inline auto
ldmatrix_b2(SharedAddress tile_base, int row_base, int col_base, unsigned lane_id) -> Matrices4 {
	return ldmatrix_x4<transpose>(matrix_row<Swizzle, 4, b_order<transpose>>(tile_base, row_base, col_base, lane_id));
}

/** Builds a column-0 `BFragment` for `M = 1` tensor-core matvec from 16B-aligned SMEM `x_smem[k_base .. k_base + 15]`. */
[[nodiscard]] __attribute__((device, always_inline)) inline auto load_vec_b_fragment(Bf16 const* x_smem, unsigned k_base,
                                                                                     unsigned lane_id) -> BFragment {
	BFragment b = {.reg = {0U, 0U}};
	if (lane_id < 4U) {
		/* SAFETY: caller passes 16-byte-aligned BF16 SMEM vector and k_base is a multiple of 16. */
		auto const* const words = static_cast<unsigned const*>(__builtin_assume_aligned(x_smem, 16));
		unsigned const pair_base = (k_base >> 1U) + lane_id;
		b.reg[0] = words[pair_base];
		b.reg[1] = words[pair_base + 4U];
	}
	return b;
}

/** One lane's 16 bytes of a shared tile: a warp's 512 contiguous bytes are four conflict-free wavefronts. */
[[nodiscard]] __attribute__((device)) inline auto load_shared(SharedAddress chunk) -> Chunk {
	Chunk loaded{};
	asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
	             : "=r"(loaded.word[0]), "=r"(loaded.word[1]), "=r"(loaded.word[2]), "=r"(loaded.word[3])
	             : "r"(chunk.value)
	             : "memory");
	return loaded;
}

/** Stores one lane's 16 bytes into a shared tile. */
__attribute__((device)) inline void store_shared(SharedAddress chunk, Chunk value) {
	asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
	             :
	             : "r"(chunk.value), "r"(value.word[0]), "r"(value.word[1]), "r"(value.word[2]), "r"(value.word[3])
	             : "memory");
}

/** D = A B + D on the tensor cores: bf16 products, fp32 accumulation. */
__attribute__((device)) inline void mma(Accumulator& accumulator, AFragment const& a, BFragment const& b) {
	// Why ptx: `mma` is gated at ptx 9.3.
	asm volatile(
	    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
	    : "+f"(accumulator.reg[0]), "+f"(accumulator.reg[1]), "+f"(accumulator.reg[2]), "+f"(accumulator.reg[3])
	    : "r"(a.reg[0]), "r"(a.reg[1]), "r"(a.reg[2]), "r"(a.reg[3]), "r"(b.reg[0]), "r"(b.reg[1]));
}

/**
 * Decodes one baked word into its two bf16x2 registers, exactly as `decode::model` specifies: five integer
 * instructions place both pairs' payloads at their bf16 positions, and one `fma.rn.bf16x2` by 2^120 with a -0 addend
 * per pair restores the exponent. Exact for every finite code; the baker admits no other.
 */
[[nodiscard]] __attribute__((device)) inline auto decode_word(unsigned word) -> decode::Pairs {
	unsigned top = 0;
	unsigned bottom = 0;
	// Why ptx: the sequence is the specification (instruction for instruction what the host model proves exact), and
	// `fma.rn.bf16x2` is gated at ptx 9.3.
	asm("{\n\t.reg .b32 left, right;\n\t"
	    "and.b32 %0, %2, %3;\n\t"
	    "and.b32 left, %2, %4;\n\t"
	    "shl.b32 left, left, 4;\n\t"
	    "shr.u32 right, %2, 4;\n\t"
	    "lop3.b32 %1, right, left, %5, 0xE4;\n\t"
	    "fma.rn.bf16x2 %0, %0, %6, %7;\n\t"
	    "fma.rn.bf16x2 %1, %1, %6, %7;\n\t}"
	    : "=&r"(top), "=&r"(bottom)
	    : "r"(word), "r"(decode::placed_mask), "r"(decode::left_mask), "r"(decode::right_mask), "r"(decode::two_to_120.bits),
	      "r"(decode::negative_zero.bits));
	return {.top = {.bits = top}, .bottom = {.bits = bottom}};
}

static_assert(decode::select_lut == 0xE4U, "decode_word spells the select table inline");

/** A bf16x2 register's first element widened to fp32, by a byte permute on the integer pipe. */
[[nodiscard]] __attribute__((device)) inline auto widen_first(Bf16x2 pair) -> float {
	unsigned widened = 0;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(widened) : "r"(pair.bits), "n"(widening::first_selector));
	return __builtin_bit_cast(float, widened);
}

/** A bf16x2 register's second element widened to fp32. */
[[nodiscard]] __attribute__((device)) inline auto widen_second(Bf16x2 pair) -> float {
	unsigned widened = 0;
	asm("prmt.b32 %0, %1, 0, %2;" : "=r"(widened) : "r"(pair.bits), "n"(widening::second_selector));
	return __builtin_bit_cast(float, widened);
}

/** Two fp32 rounded to nearest-even bf16 and packed, `first` in the low half (`round_to_bf16` on each). */
[[nodiscard]] __attribute__((device)) inline auto pack_bf16x2(float first, float second) -> Bf16x2 {
	unsigned packed = 0;
	// Why ptx: `cvt.rn.bf16x2.f32` is gated at ptx 9.3; it puts its first source in the upper half.
	asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(second), "f"(first));
	return {.bits = packed};
}

/**
 * Runs `steps` steps with register double buffering: step s + 1's operands are loaded before step s computes, so a
 * load's latency hides under the previous step's math.
 */
template<int steps, class Load, class Compute>
__attribute__((device)) inline void double_buffered(Load load, Compute compute) {
	static_assert(steps >= 1);
	auto current = load(0);
#pragma unroll
	for (int step = 0; step < steps; ++step) {
		decltype(current) following{};
		if (step + 1 < steps) {
			following = load(step + 1);
		}
		compute(step, current);
		current = following;
	}
}

}
