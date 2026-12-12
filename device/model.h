// SPDX-License-Identifier: AGPL-3.0-only
//
// Single source of truth for Qwen4-35B-A3B compile-time geometry, tensor-parallel splits, precision tiers,
// and per-card VRAM budgets on 2x RTX 3090 (sm_86, NVLink4). Uses no standard headers so it compiles unchanged
// both as device code (-nocudainc -nocudalib) and inside the host module `engine.model`.
#pragma once

namespace engine::model {

using Count = decltype(sizeof(0));

/** Fixed-size value array usable without standard headers in both device code and host modules. */
template<class T, Count N>
struct Array {
	T elements[N];

	[[nodiscard]] constexpr auto operator[](Count index) const -> T const& {
		return elements[index];
	}

	[[nodiscard]] constexpr auto operator[](Count index) -> T& {
		return elements[index];
	}

	[[nodiscard]] constexpr auto size() const -> Count {
		return N;
	}

	[[nodiscard]] constexpr auto data() const -> T const* {
		return elements;
	}

	[[nodiscard]] constexpr auto begin() const -> T const* {
		return elements;
	}

	[[nodiscard]] constexpr auto end() const -> T const* {
		return elements + N;
	}

	[[nodiscard]] constexpr auto operator==(Array const&) const -> bool = default;
};

/** Exact ratio of two counts. */
struct Share {
	Count numerator;
	Count denominator;
};

[[nodiscard]] constexpr auto divide_up(Count value, Count by) -> Count {
	return (value + by - 1) / by;
}

/** Architectural constants of the target GPU (`sm_86`, RTX 3090 GA102) and IEEE-754 binary32. */
// @limitKind published: sm_86 `mma.sync.m16n8k16` matrix M-tile rows.
inline constexpr Count mma_tile_m = 16;
// @limitKind published: RTX 3090 (GA102) enabled streaming multiprocessor count.
inline constexpr Count sm86_sms = 82;
// @limitKind published: GA102 L2 cache line width in bytes.
inline constexpr Count l2_line_bytes = 128;
// @limitKind published: IEEE-754 binary32 explicit+implicit significand bits.
inline constexpr Count binary32_mantissa_bits = 24;

inline constexpr Count cards = 2;

/** Tensor-parallel rank of one GPU in the dual-3090 pair. */
enum class Card : unsigned char {
	Zero,
	One,
};

static_assert(cards == 2, "one Card case per tensor-parallel rank");

// @limitKind provisional
// @guards Concurrent live sequence slots and per-slot recurrent/PLE/DFlash2 VRAM footprint.
// @measure Sweep `slots` in {4, 8, 16} on Linux 2x RTX 3090 NVLink4 under c4..c16 multi-stream serving.
inline constexpr Count slots = 8;

// @limitKind published: RTX 3090 FE GDDR6X physical VRAM capacity per card (24 GiB).
inline constexpr Count card_memory_bytes = Count{24} * 1024 * 1024 * 1024;
// @limitKind published: CUDA VMM physical allocation granularity on sm_86 (2 MiB).
inline constexpr Count allocation_granularity = Count{2} * 1024 * 1024;

/** Device memory taken by an allocation of `bytes`, rounded up to whole VMM pages. */
[[nodiscard]] constexpr auto allocated(Count bytes) -> Count {
	return divide_up(bytes, allocation_granularity) * allocation_granularity;
}

/** Rounds `bytes` up to a 128-byte GA102 L2 cache line boundary. */
[[nodiscard]] constexpr auto align_l2_line(Count bytes) -> Count {
	return divide_up(bytes, l2_line_bytes) * l2_line_bytes;
}

// @limitKind provisional
// @guards CUDA driver context, JIT PTX image, and runtime metadata per card with cudaLimitStackSize set to zero.
// @measure Query `cuMemGetInfo` before/after `cuCtxCreate` and loading all Qwen4 PTX images on Linux 2x RTX 3090.
inline constexpr Count driver_reserve_bytes = allocated(Count{360} * 1024 * 1024);

/** Core Qwen4-35B-A3B trunk dimensions. */
inline constexpr Count layers = 40;
inline constexpr Count gdn_layers = 30;
inline constexpr Count qsa_layers = 10;
inline constexpr Count hidden = 2048;
inline constexpr Count vocab = 248'320;

// Rows [0, sampled_vocabulary) belong to the tokenizer (including <|MASK|> at 248,077); rows above are padding.
inline constexpr Count sampled_vocabulary = 248'078;
inline constexpr Count max_positions = 1'048'576;
inline constexpr Count bos_token = 248'044;
inline constexpr Count eos_token = 248'044;
inline constexpr float rms_eps = 1e-6F;

/** Token mixer kind of a decoder layer. */
enum class LayerKind : unsigned char {
	Gdn,
	Qsa,
};

[[nodiscard]] constexpr auto is_qsa_layer(int layer) -> bool {
	return layer >= 0 && static_cast<Count>(layer) < layers && layer % 4 == 3;
}

[[nodiscard]] constexpr auto is_gdn_layer(int layer) -> bool {
	return layer >= 0 && static_cast<Count>(layer) < layers && layer % 4 != 3;
}

[[nodiscard]] constexpr auto layer_kind(int layer) -> LayerKind {
	return is_qsa_layer(layer) ? LayerKind::Qsa : LayerKind::Gdn;
}

/** Dense 0..29 GDN sub-layer index for a GDN trunk layer (`layer % 4 != 3`). */
[[nodiscard]] constexpr auto gdn_layer_index(Count layer) -> Count {
	return layer - (layer / 4);
}

/** Dense 0..9 QSA sub-layer index for a QSA trunk layer (`layer % 4 == 3`). */
[[nodiscard]] constexpr auto qsa_layer_index(Count layer) -> Count {
	return layer / 4;
}

static_assert(gdn_layer_index(0) == 0 && gdn_layer_index(2) == 2 && gdn_layer_index(4) == 3 && gdn_layer_index(38) == 29);
static_assert(qsa_layer_index(3) == 0 && qsa_layer_index(7) == 1 && qsa_layer_index(39) == 9);

[[nodiscard]] consteval auto count_qsa_layers() -> Count {
	auto total = Count{0};
	for (int layer = 0; layer < static_cast<int>(layers); ++layer) {
		total += is_qsa_layer(layer) ? 1 : 0;
	}
	return total;
}

[[nodiscard]] consteval auto count_gdn_layers() -> Count {
	auto total = Count{0};
	for (int layer = 0; layer < static_cast<int>(layers); ++layer) {
		total += is_gdn_layer(layer) ? 1 : 0;
	}
	return total;
}

static_assert(layers == gdn_layers + qsa_layers);
static_assert(count_qsa_layers() == qsa_layers, "exactly 10 QSA layers at layer % 4 == 3");
static_assert(count_gdn_layers() == gdn_layers, "exactly 30 GDN layers at layer % 4 != 3");
static_assert(bos_token < sampled_vocabulary && eos_token < sampled_vocabulary && sampled_vocabulary < vocab);
static_assert(max_positions == (Count{1} << 20U), "native 1M context");

/** Activation nonlinearity applied to a gating projection. */
enum class Gate : unsigned char {
	Sigmoid,
	Silu,
};

/** How an RMSNorm applies its stored weight. */
enum class NormScale : unsigned char {
	OnePlusWeight,
	Weight,
};

inline constexpr NormScale rms_norm_scale = NormScale::OnePlusWeight;
inline constexpr NormScale gdn_norm_scale = NormScale::Weight;

/** Hyper-Connections: four gated parallel residual streams replicated on both cards. */
inline constexpr Count hc_count = 4;
inline constexpr Count hc_hidden = hc_count * hidden;
inline constexpr Count hc_lowrank = 256;

static_assert(hc_hidden == 8192);
static_assert(hc_hidden % hc_lowrank == 0);

/** Layer-2 PLE / N-gram Engram table parameters (zero-indexed layer 1). */
inline constexpr Count ple_layer_idx = 1;
inline constexpr Count ple_ngram_size = 3;
inline constexpr Count ple_heads_per_ngram = 8;
inline constexpr Count ple_num_heads = (ple_ngram_size - 1) * ple_heads_per_ngram;
inline constexpr Count ple_head_dim = hidden / ple_num_heads;
inline constexpr Count ple_conv_k = 4;
inline constexpr Count ple_conv_dilation = 3;
inline constexpr Count ple_conv_state_len = (ple_conv_k - 1) * ple_conv_dilation;
inline constexpr Count ple_seed = 1234;
inline constexpr Count ple_prime_1 = 10'007;
inline constexpr Count ple_base_prime = 10'000'000;
inline constexpr Count ple_divisor = 512;
inline constexpr Count ple_shard_count = 128;
inline constexpr unsigned long long ple_splitmix_gamma = 0x9E3779B97F4A7C15ULL;
inline constexpr unsigned long long ple_splitmix_m1 = 0xBF58476D1CE4E5B9ULL;
inline constexpr unsigned long long ple_splitmix_m2 = 0x94D049BB133111EBULL;

[[nodiscard]] constexpr auto ple_splitmix64(unsigned long long state) -> unsigned long long {
	unsigned long long mixed = state;
	mixed = (mixed ^ (mixed >> 30U)) * ple_splitmix_m1;
	mixed = (mixed ^ (mixed >> 27U)) * ple_splitmix_m2;
	return mixed ^ (mixed >> 31U);
}

[[nodiscard]] consteval auto compute_ple_layer_multipliers() -> Array<long long, ple_ngram_size> {
	constexpr unsigned long long half_bound = (((1ULL << 63U) - 1ULL) / static_cast<unsigned long long>(vocab)) / 2ULL;
	Array<long long, ple_ngram_size> mults{};
	for (Count pos = 0; pos < ple_ngram_size; ++pos) {
		// Qwen4 PLE draws SplitMix64 starting at step 2 (`pos + 2`) for its 3-token causal n-gram multipliers.
		unsigned long long const mixed =
		    ple_splitmix64(static_cast<unsigned long long>(ple_seed) + (ple_splitmix_gamma * static_cast<unsigned long long>(pos + 2)));
		unsigned long long const odd = (2ULL * (mixed % half_bound)) + 1ULL;
		mults[pos] = static_cast<long long>(odd);
	}
	return mults;
}

[[nodiscard]] consteval auto is_prime(Count candidate) -> bool {
	if (candidate < 2) {
		return false;
	}
	if (candidate % 2 == 0) {
		return candidate == 2;
	}
	if (candidate % 3 == 0) {
		return candidate == 3;
	}
	for (Count divisor = 5; divisor <= candidate / divisor; divisor += 6) {
		if (candidate % divisor == 0 || candidate % (divisor + 2) == 0) {
			return false;
		}
	}
	return true;
}

[[nodiscard]] consteval auto compute_ple_primes() -> Array<Count, ple_num_heads> {
	auto primes = Array<Count, ple_num_heads>{};
	auto found = Count{0};
	auto candidate = ple_base_prime;
	while (found < ple_num_heads) {
		if (is_prime(candidate)) {
			primes[found] = candidate;
			++found;
		}
		++candidate;
	}
	return primes;
}

[[nodiscard]] consteval auto compute_ple_head_offsets(Array<Count, ple_num_heads> const& primes) -> Array<Count, ple_num_heads> {
	auto offsets = Array<Count, ple_num_heads>{};
	auto running = Count{0};
	for (Count head = 0; head < ple_num_heads; ++head) {
		offsets[head] = running;
		running += primes[head];
	}
	return offsets;
}

inline constexpr Array<Count, ple_num_heads> ple_primes = compute_ple_primes();
inline constexpr Array<Count, ple_num_heads> ple_head_offsets = compute_ple_head_offsets(ple_primes);
inline constexpr Array<long long, ple_ngram_size> ple_layer_multipliers = compute_ple_layer_multipliers();
inline constexpr Count ple_unpadded_rows = ple_head_offsets[ple_num_heads - 1] + ple_primes[ple_num_heads - 1];
inline constexpr Count ple_total_rows = divide_up(ple_unpadded_rows, ple_divisor) * ple_divisor;
inline constexpr Count ple_shard_rows = ple_total_rows / ple_shard_count;

inline constexpr Count ple_host_bytes_bf16 = ple_total_rows * ple_head_dim * 2;
inline constexpr Count ple_host_bytes_fp8 = ple_total_rows * ple_head_dim;
inline constexpr Count embed_host_bytes = vocab * hidden * 2;

static_assert(ple_num_heads == 16 && ple_head_dim == 128 && ple_num_heads * ple_head_dim == hidden);
static_assert(ple_conv_state_len == 9);
static_assert(ple_primes[0] == 10'000'019 && ple_primes[ple_num_heads - 1] == 10'000'339);
static_assert(ple_head_offsets[0] == 0 && ple_unpadded_rows == 160'003'086);
static_assert(ple_total_rows == 160'003'584 && ple_total_rows % ple_divisor == 0);
static_assert(ple_shard_rows == 1'250'028 && ple_shard_rows * ple_shard_count == ple_total_rows);
static_assert(ple_layer_multipliers[0] == 23'703'573'157'769LL && ple_layer_multipliers[1] == 20'109'073'645'365LL &&
                  ple_layer_multipliers[2] == 8'052'911'324'071LL,
              "PLE layer_multipliers match Qwen4-35B-A3B safetensors metadata");
static_assert(is_gdn_layer(static_cast<int>(ple_layer_idx)), "PLE runs on Layer 2 (index 1), a GDN layer");

/** Gated DeltaNet (30 layers, TP2 head-split). */
inline constexpr Count gdn_k_heads = 16;
inline constexpr Count gdn_v_heads = 32;
inline constexpr Count gdn_head_dim = 128;
inline constexpr Count gdn_conv_k = 4;
inline constexpr Gate gdn_output_gate = Gate::Sigmoid;

inline constexpr Count gdn_k_heads_per_card = gdn_k_heads / cards;
inline constexpr Count gdn_v_heads_per_card = gdn_v_heads / cards;
inline constexpr Count gdn_k_dim = gdn_k_heads * gdn_head_dim;
inline constexpr Count gdn_v_dim = gdn_v_heads * gdn_head_dim;
inline constexpr Count gdn_conv_channels = 2 * gdn_k_dim + gdn_v_dim;
inline constexpr Count gdn_conv_channels_per_card = gdn_conv_channels / cards;

static_assert(gdn_k_heads % cards == 0 && gdn_v_heads % cards == 0);
static_assert(gdn_k_heads_per_card == 8 && gdn_v_heads_per_card == 16);
static_assert(gdn_v_heads % gdn_k_heads == 0 && gdn_v_heads_per_card % (gdn_v_heads / gdn_k_heads) == 0);
static_assert(gdn_conv_channels % cards == 0 && gdn_conv_channels_per_card == 4096);

/** Qwen Sparse Attention (10 layers, TP2 head-split; replicated Indexer). */
inline constexpr Count qsa_q_heads = 16;
inline constexpr Count qsa_kv_heads = 2;
inline constexpr Count qsa_head_dim = 256;
inline constexpr Count qsa_rope_dim = 64;
inline constexpr double rope_theta = 10'000'000.0;
inline constexpr Array<Count, 3> mrope_section = {{11, 11, 10}};
// @limitKind derived: IEEE-754 binary32 has 24 mantissa bits; at pos = 2^(24 - 6) = 262,144, freq_0 = 1.0 rad/tok
// leaves only 6 fractional bits (< 2^-6 rad ~ 0.0156 rad phase quantization), so positions >= threshold use FP64 trig.
inline constexpr Count rope_min_phase_frac_bits = 6;
inline constexpr Count rope_fp64_threshold = Count{1} << (binary32_mantissa_bits - rope_min_phase_frac_bits);
inline constexpr Gate qsa_output_gate = Gate::Sigmoid;

static_assert(rope_fp64_threshold == 262'144, "FP64 RoPE engages at 2^(24 - 6) = 262,144 tokens");

inline constexpr Count qsa_q_heads_per_card = qsa_q_heads / cards;
inline constexpr Count qsa_kv_heads_per_card = qsa_kv_heads / cards;
inline constexpr Count qsa_gqa_group = qsa_q_heads / qsa_kv_heads;

static_assert(qsa_q_heads % cards == 0 && qsa_kv_heads % cards == 0);
static_assert(qsa_q_heads_per_card == 8 && qsa_kv_heads_per_card == 1 && qsa_gqa_group == 8);
static_assert(qsa_q_heads_per_card == qsa_gqa_group * qsa_kv_heads_per_card);
static_assert(qsa_rope_dim * 4 == qsa_head_dim, "partial_rotary_factor is 0.25");
static_assert(mrope_section[0] + mrope_section[1] + mrope_section[2] == qsa_rope_dim / 2);

/** QSA Indexer (replicated on both cards to avoid cross-card indexer broadcasts). */
inline constexpr Count idx_q_heads = 4;
inline constexpr Count idx_kv_heads = 1;
inline constexpr Count idx_head_dim = 128;
inline constexpr Count idx_compress_ratio = 4;
inline constexpr Count idx_budget_tokens = 2048;
inline constexpr Count idx_budget_blocks = idx_budget_tokens / idx_compress_ratio;

static_assert(idx_budget_blocks == 512 && idx_budget_blocks * idx_compress_ratio == idx_budget_tokens);
static_assert(max_positions % idx_compress_ratio == 0);

/** Mixture of Experts (40 trunk blocks + MTP, TP2 width-split). */
inline constexpr Count num_experts = 256;
inline constexpr Count top_k_experts = 8;
inline constexpr Count moe_inter = 512;
inline constexpr Count shared_inter = 512;
inline constexpr Count moe_inter_per_card = moe_inter / cards;
inline constexpr Count shared_inter_per_card = shared_inter / cards;

static_assert(moe_inter % cards == 0 && shared_inter % cards == 0);
static_assert(moe_inter_per_card == 256 && shared_inter_per_card == 256);
static_assert(top_k_experts > 0 && top_k_experts <= num_experts);

/** Native Multi-Token Prediction layer (blk.40: one QSA + MoE layer sharing embed_tokens and lm_head). */
inline constexpr Count mtp_layers = 1;

/** RadixArk DFlash2 speculative drafter (BF16 5-layer body tapping attn_hyper_connection mix). */
inline constexpr Count df2_layers = 5;
inline constexpr Count df2_block_size = 8;
inline constexpr Count df2_mask_token = 248'077;
inline constexpr Array<Count, df2_layers> df2_tap_layers = {{19, 23, 27, 31, 35}};
inline constexpr Count df2_q_heads = 16;
inline constexpr Count df2_kv_heads = 2;
inline constexpr Count df2_head_dim = 128;
inline constexpr Count df2_inter = 6144;
inline constexpr Count df2_window = 2048;
inline constexpr Count df2_conv_k = 2;
inline constexpr Count df2_conv_group = 16;
inline constexpr Count df2_conv_groups = hidden / df2_conv_group;
inline constexpr Count df2_conv_proj_rows = 2 * df2_conv_k * df2_conv_groups;
inline constexpr Count df2_sel_rank = 256;
inline constexpr Count df2_sel_topk = 16;

inline constexpr Count df2_q_heads_per_card = df2_q_heads / cards;
inline constexpr Count df2_kv_heads_per_card = df2_kv_heads / cards;
inline constexpr Count df2_inter_per_card = df2_inter / cards;

[[nodiscard]] consteval auto df2_taps_are_valid() -> bool {
	for (Count idx = 0; idx < df2_layers; ++idx) {
		if (!is_qsa_layer(static_cast<int>(df2_tap_layers[idx]))) {
			return false;
		}
		if (idx > 0 && df2_tap_layers[idx] <= df2_tap_layers[idx - 1]) {
			return false;
		}
	}
	return true;
}

static_assert(df2_taps_are_valid(), "every DFlash2 tap layer is an ascending QSA layer");

/** Returns DFlash2 tap slot `0..4` if trunk `layer` feeds a tap, or `-1` otherwise. */
[[nodiscard]] constexpr auto df2_tap_slot(Count layer) -> int {
	for (Count slot = 0; slot < df2_layers; ++slot) {
		if (df2_tap_layers[slot] == layer) {
			return static_cast<int>(slot);
		}
	}
	return -1;
}

static_assert(df2_tap_slot(19) == 0 && df2_tap_slot(23) == 1 && df2_tap_slot(27) == 2 && df2_tap_slot(31) == 3 &&
              df2_tap_slot(35) == 4 && df2_tap_slot(0) == -1 && df2_tap_slot(3) == -1 && df2_tap_slot(39) == -1);
static_assert(df2_q_heads * df2_head_dim == hidden);
static_assert(df2_q_heads % cards == 0 && df2_kv_heads % cards == 0 && df2_inter % cards == 0);
static_assert(df2_mask_token == 248'077 && df2_mask_token < sampled_vocabulary && sampled_vocabulary < vocab);

/** Vocab-parallel lm_head sharding and grammar mask width. */
inline constexpr Count vocab_per_card = vocab / cards;
inline constexpr Count card_mask_words = divide_up(vocab_per_card, 64);

static_assert(vocab % cards == 0 && vocab_per_card == 124'160);
static_assert(vocab_per_card % 64 == 0, "each card's lm_head rows start on a 64-bit mask word");

/** QW4I and the warp loader share the same six-word row and one-word escape. */
struct alignas(4) LmHeadRowMeta {
	float scale, l2_err, max_err, row_l2;
	unsigned exception_begin;
	unsigned short exception_count;
	unsigned char max_exp, pad;
	[[nodiscard]] constexpr auto operator==(LmHeadRowMeta const&) const -> bool = default;
};

struct alignas(4) LmHeadException {
	unsigned short col, bf16_bits;
	[[nodiscard]] constexpr auto operator==(LmHeadException const&) const -> bool = default;
};

static_assert(sizeof(LmHeadRowMeta) == 24 && sizeof(LmHeadException) == 4);

/** Compile-time routed-expert weight precision tier. */
enum class WeightTier : unsigned char {
	TierA_NvFp4,
	TierB_OfficialFp8,
};

/** Compile-time dense projection format (GDN, QSA, HC, shared expert). */
enum class DenseFormat : unsigned char {
	Int8PerChan,
	Bf16,
};

/** Compile-time QSA KV cache storage format. */
enum class KvFormat : unsigned char {
	Bf16,
	Fp8E4m3,
};

/** Compile-time GDN recurrent state precision. */
enum class GdnStateFormat : unsigned char {
	Fp32,
	Fp16,
};

/** Whether the native MTP layer (blk.40) is loaded on-device alongside DFlash2. */
enum class MtpMode : unsigned char {
	Included,
	Omitted,
};

/** Compile-time parameters for per-card VRAM budgeting. */
struct VramConfig {
	WeightTier weight_tier;
	DenseFormat dense_format;
	KvFormat kv_format;
	GdnStateFormat gdn_state_format;
	MtpMode mtp;
	Count slot_count;
};

/** Per-card VRAM layout derived solely from model dimensions and compile-time precision choices. */
struct VramBudget {
	Count routed_experts;
	Count dense_body;
	Count lm_head;
	Count dflash2;
	Count slot_state;
	Count workspace;
	Count driver_reserve;
	Count fixed_total;
	Count free_for_kv;
	Count kv_bytes_per_token;
	Count indexer_bytes_per_token;
	Count kv_block_bytes;
	Count pool_blocks;
	Count max_kv_tokens;
	Count full_context_bytes;
	Count headroom_at_1m;
	Count snapshot_blocks;
	Count snapshot_cap_blocks;
	Count snapshot_capacity;
};

// @limitKind derived: 4 whole sm_86 mma.sync.m16n8k16 M-tiles (4 * 16 = 64) matching FA2 KV tile rows.
inline constexpr Count kv_block_tokens = 4 * mma_tile_m;
// @limitKind derived: exact number of `kv_block_tokens` blocks covering `max_positions` (1M context).
inline constexpr Count kv_table_blocks = divide_up(max_positions, kv_block_tokens);
// @limitKind provisional
// @guards Maximum fraction of the unified VRAM KV pool consumed by parked 4-state snapshots before spilling to HostSlab.
// @measure Sweep snapshot_share in {1/8, 1/4, 1/3} on Linux 2x RTX 3090 multi-turn coding traces for warm TTFT vs concurrency.
inline constexpr Share snapshot_share = {.numerator = 1, .denominator = 4};
// @limitKind derived: Solo Wide-64 verify ceiling (8 * df2_block_size = 4 * mma_tile_m = 64 verify rows).
inline constexpr Count max_verify_rows = 8 * df2_block_size;
// @limitKind derived: maximum drafted tokens accompanying 1 committed anchor row in Solo Wide-64 (64 - 1 = 63).
inline constexpr Count max_draft_tokens = max_verify_rows - 1;
// @limitKind provisional
// @guards Serial Native MTP (blk.40) draft depth versus target verify amortization in multi-stream and prose turns.
// @measure Measure live 2x RTX 3090 tok/s across k=1..6 on c1 prose and c2..c16 multi-stream batches.
inline constexpr Count mtp_max_draft_depth = 6;
// @limitKind provisional
// @guards Maximum tokens processed in one prefill chunk before recycling per-card scratch buffers.
// @measure Sweep M_max in {1024, 2048, 4096, 8192} on Linux 2x RTX 3090 + Zagitta/gpu-unlock for peak cold prefill tok/s.
inline constexpr Count prefill_max_chunk_tokens = 8192;
// @limitKind published: Official Qwen4 FP8 E4M3 weight block-scale granularity (128x128).
inline constexpr Count fp8_scale_block = 128;
// @limitKind published: RadixArk NVFP4 E2M1 weight micro-block scale group size (16 elements).
inline constexpr Count nvfp4_scale_group = 16;

static_assert(kv_block_tokens == 64 && kv_block_tokens % idx_compress_ratio == 0,
              "every KV block holds 4 MMA M-tiles and whole 4-token compressed indexer blocks");
static_assert(kv_table_blocks == 16'384);
static_assert(max_verify_rows == 64 && max_verify_rows >= slots && max_verify_rows % df2_block_size == 0);
static_assert(max_draft_tokens == 63 && mtp_max_draft_depth >= 1 && mtp_max_draft_depth < max_verify_rows);

[[nodiscard]] consteval auto routed_expert_bytes_per_card(WeightTier tier, MtpMode mtp) -> Count {
	Count const moe_layers = layers + (mtp == MtpMode::Included ? mtp_layers : Count{0});
	Count const matrices = moe_layers * num_experts * 3;
	Count const elems = matrices * moe_inter_per_card * hidden;
	switch (tier) {
	case WeightTier::TierA_NvFp4: {
		// E2M1 weights (4 bits/elem) + group-16 E4M3 scales (1 B/16) + per-tensor FP32 scale_2.
		Count const raw = elems / 2 + elems / nvfp4_scale_group + matrices * 4;
		return allocated(raw);
	}
	case WeightTier::TierB_OfficialFp8: {
		// Official FP8 E4M3 weights (1 B/elem) + 128x128 FP32 block scales.
		Count const blocks_per_matrix = divide_up(moe_inter_per_card, fp8_scale_block) * divide_up(hidden, fp8_scale_block);
		Count const raw = elems + matrices * blocks_per_matrix * 4;
		return allocated(raw);
	}
	}
	__builtin_unreachable();
}

[[nodiscard]] consteval auto dense_body_bytes_per_card(DenseFormat dense, MtpMode mtp) -> Count {
	Count const extra_mtp = mtp == MtpMode::Included ? mtp_layers : Count{0};
	Count const moe_layers = layers + extra_mtp;
	Count const qsa_total = qsa_layers + extra_mtp;

	// Large linear projections eligible for per-channel INT8 or BF16.
	Count const gdn_proj_elems = gdn_layers * (gdn_conv_channels_per_card + 2 * gdn_v_heads_per_card * gdn_head_dim) * hidden;
	Count const gdn_proj_rows = gdn_layers * (gdn_conv_channels_per_card + gdn_v_heads_per_card * gdn_head_dim + hidden);
	Count const qsa_proj_elems =
	    qsa_total * ((2 * qsa_q_heads_per_card + 2 * qsa_kv_heads_per_card + qsa_q_heads_per_card) * qsa_head_dim) * hidden;
	Count const qsa_proj_rows = qsa_total * ((2 * qsa_q_heads_per_card + 2 * qsa_kv_heads_per_card) * qsa_head_dim + hidden);
	Count const shared_elems = moe_layers * 3 * shared_inter_per_card * hidden;
	Count const shared_rows = moe_layers * (2 * shared_inter_per_card + hidden);
	Count const hc_mixers = 2 * layers + 1 + extra_mtp * 3;
	Count const hc_injects = 2 * layers + extra_mtp * 2;
	Count const hc_elems = hc_mixers * (2 * hc_lowrank * hc_hidden);
	Count const hc_rows = hc_mixers * (hc_lowrank + hc_hidden);
	Count const mtp_fc_elems = extra_mtp * 2 * hidden * hidden;
	Count const mtp_fc_rows = extra_mtp * 2 * hidden;

	Count const dense_elems = gdn_proj_elems + qsa_proj_elems + shared_elems + hc_elems + mtp_fc_elems;
	Count const dense_rows = gdn_proj_rows + qsa_proj_rows + shared_rows + hc_rows + mtp_fc_rows;
	Count const quant_bytes = dense == DenseFormat::Int8PerChan ? dense_elems + dense_rows * 4 : dense_elems * 2;

	// Sensitive weights kept in lossless BF16/FP32 across every tier.
	Count const router_bytes = moe_layers * num_experts * hidden * 2;
	Count const indexer_bytes =
	    qsa_total * ((idx_q_heads + idx_kv_heads) * idx_head_dim * hidden + 2 * idx_head_dim) * 2;
	Count const ple_proj_bytes = (hc_hidden * hidden + hidden * hidden + hc_hidden * ple_conv_k + 3 * hc_hidden) * 2;
	Count const gdn_sens_bytes =
	    gdn_layers *
	    ((2 * gdn_v_heads_per_card * hidden + gdn_conv_channels_per_card * gdn_conv_k + gdn_head_dim) * 2 + 2 * gdn_v_heads_per_card * 4);
	Count const norm_bytes = ((hc_mixers + hc_injects * hc_count) * hc_hidden + qsa_total * 2 * qsa_head_dim +
	                          moe_layers * hidden + extra_mtp * (hidden + hc_hidden)) * 2;

	return allocated(quant_bytes + router_bytes + indexer_bytes + ple_proj_bytes + gdn_sens_bytes + norm_bytes);
}

[[nodiscard]] consteval auto lm_head_bytes_per_card() -> Count {
	// The three planes retain all 16 bits. Variable escapes must fit the baked card's remaining VMM space.
	return allocated(vocab_per_card * (hidden * 2 + sizeof(LmHeadRowMeta)));
}

[[nodiscard]] consteval auto dflash2_bytes_per_card() -> Count {
	// Replicated BF16 5-layer body + dynamic grouped conv + tap projection + TP2-split rank-256 successor codebook;
	// shares target lm_head and reads single-row anchor predecessor_codebook from host-pinned RAM alongside embed_tokens.
	Count const attn_elems = df2_layers * (2 * df2_q_heads + 2 * df2_kv_heads) * df2_head_dim * hidden;
	Count const mlp_elems = df2_layers * 3 * df2_inter * hidden;
	Count const conv_elems = df2_layers * 2 * (2 * df2_conv_k * hidden + df2_conv_proj_rows * hidden);
	Count const tap_elems = df2_layers * hidden * hidden;
	Count const norm_elems = df2_layers * (2 * hidden + 2 * df2_head_dim) + 2 * hidden;
	Count const selector_elems = df2_sel_rank * hidden + vocab_per_card * df2_sel_rank;
	return allocated((attn_elems + mlp_elems + conv_elems + tap_elems + norm_elems + selector_elems) * 2);
}

[[nodiscard]] constexpr auto gdn_state_bytes_per_slot(GdnStateFormat format) -> Count {
	Count const elem_bytes = format == GdnStateFormat::Fp32 ? sizeof(float) : Count{2};
	return gdn_layers * gdn_v_heads_per_card * gdn_head_dim * gdn_head_dim * elem_bytes;
}

[[nodiscard]] constexpr auto gdn_conv_bytes_per_slot() -> Count {
	return gdn_layers * (gdn_conv_k - 1) * gdn_conv_channels_per_card * 2;
}

[[nodiscard]] constexpr auto ple_conv_bytes_per_slot() -> Count {
	return ple_conv_state_len * hc_hidden * 2;
}

/** Compact DFlash2 W=2,048 sliding-window BF16 KV ring + position ring per card (~10 MiB/card, ~20 MiB across TP2). */
[[nodiscard]] constexpr auto df2_ring_bytes_per_slot() -> Count {
	return df2_layers * df2_window * df2_kv_heads * 2 * df2_head_dim * 2 + df2_window * 4;
}

[[nodiscard]] constexpr auto gdn_replay_bytes_per_slot() -> Count {
	Count const per_token =
	    gdn_layers * ((gdn_k_heads_per_card * gdn_head_dim + gdn_v_heads_per_card * gdn_head_dim) * 2 + 2 * gdn_v_heads_per_card * 4);
	return max_verify_rows * per_token;
}

/**
 * Persistent per-slot non-KV session state parked atomically in 4-state snapshots:
 * 30-layer GDN recurrent + conv1d(k=4), Layer-2 PLE dilated conv1d(k=4, d=3, state_len=9),
 * and the compact DFlash2 W=2,048 sliding-window KV ring (QSA KV + 4-token Indexer K live in the paged KV blocks).
 */
[[nodiscard]] constexpr auto snapshot_state_bytes_per_slot(GdnStateFormat format) -> Count {
	return gdn_state_bytes_per_slot(format) + gdn_conv_bytes_per_slot() + ple_conv_bytes_per_slot() + df2_ring_bytes_per_slot();
}

[[nodiscard]] constexpr auto kv_bytes_per_token_per_card(KvFormat format) -> Count {
	Count const elem_bytes = format == KvFormat::Bf16 ? Count{2} : Count{1};
	return qsa_layers * qsa_kv_heads_per_card * 2 * qsa_head_dim * elem_bytes;
}

[[nodiscard]] constexpr auto indexer_k_bytes_per_token_per_card() -> Count {
	return (qsa_layers * idx_kv_heads * idx_head_dim * 2) / idx_compress_ratio;
}

static_assert(gdn_state_bytes_per_slot(GdnStateFormat::Fp32) == Count{30} * 1024 * 1024, "30 MiB/slot/card FP32 GDN state");
static_assert(gdn_state_bytes_per_slot(GdnStateFormat::Fp16) == Count{15} * 1024 * 1024, "15 MiB/slot/card FP16 GDN state");
static_assert(df2_ring_bytes_per_slot() == Count{10} * 1024 * 1024 + df2_window * 4, "10 MiB/card (~20 MiB TP2) DFlash2 W=2048 ring");
static_assert(kv_bytes_per_token_per_card(KvFormat::Bf16) == Count{10} * 1024, "10 KiB/tok/card lossless BF16 QSA KV");
static_assert(kv_bytes_per_token_per_card(KvFormat::Fp8E4m3) == Count{5} * 1024, "5 KiB/tok/card software E4M3 FP8 QSA KV");
static_assert(indexer_k_bytes_per_token_per_card() == 640, "640 B/tok/card compressed indexer K (640 MiB at 1M)");

/** Exact 128-byte-aligned scratch upper bound for the 82-CTA persistent decode/verify megakernel (`qwen4_mega`). */
[[nodiscard]] consteval auto mega_workspace_upper_bound_bytes() -> Count {
	constexpr Count M = max_verify_rows;
	constexpr Count H = hidden;
	constexpr Count bf16 = 2;
	constexpr Count f32 = 4;
	constexpr Count u32 = 4;
	constexpr Count u64 = 8;
	constexpr Count nvlink_slots = 2;
	constexpr Count nvlink_tiles = 8;
	constexpr Count qsa_kv_splits = 8;
	constexpr Count lm_head_top_k = 64;
	constexpr Count qsa_max_compressed_blocks = max_positions / idx_compress_ratio;

	constexpr Array<Count, 51> slices = {{
	    // HC stream, taps, and PLE staging.
	    M * hc_hidden * bf16,
	    M * hc_hidden * bf16,
	    M * hc_lowrank * bf16,
	    M * H * bf16,
	    M * hc_count * f32,
	    M * H * bf16,
	    df2_layers * M * H * bf16,
	    M * H * bf16,
	    M * hc_hidden * bf16,
	    M * H * bf16,
	    M * hc_hidden * bf16,
	    // Inline NVLink4 one-sided exchange mailboxes and cross-CTA epoch flags.
	    nvlink_slots * M * H * bf16,
	    nvlink_slots * M * H * bf16,
	    nvlink_slots * nvlink_tiles * l2_line_bytes,
	    sm86_sms * u64,
	    l2_line_bytes,
	    // GDN scratch and ReplaySSM commit ring.
	    gdn_layers * M * gdn_conv_channels_per_card * bf16,
	    M * gdn_conv_channels_per_card * bf16,
	    M * gdn_v_heads_per_card * gdn_head_dim * bf16,
	    M * 2 * gdn_v_heads_per_card * f32,
	    M * gdn_v_heads_per_card * gdn_head_dim * bf16,
	    gdn_replay_bytes_per_slot(),
	    // QSA projections, deterministic top-512 indexer scores/blocks, and Split-KV partials.
	    M * 2 * qsa_q_heads_per_card * qsa_head_dim * bf16,
	    M * 2 * qsa_kv_heads_per_card * qsa_head_dim * bf16,
	    M * idx_q_heads * idx_head_dim * bf16,
	    M * qsa_max_compressed_blocks * u32,
	    M * (1 + idx_budget_blocks) * u32,
	    M * qsa_q_heads_per_card * qsa_kv_splits * (4 + qsa_head_dim) * f32,
	    M * qsa_q_heads_per_card * qsa_head_dim * bf16,
	    // Deterministic route-order MoE CSR and expert/shared buffers.
	    M * top_k_experts * 8,
	    (num_experts + 1) * u32,
	    num_experts * u32,
	    l2_line_bytes,
	    M * top_k_experts * 8,
	    M * top_k_experts * moe_inter_per_card * bf16,
	    M * top_k_experts * moe_inter_per_card * bf16,
	    M * top_k_experts * moe_inter_per_card * bf16,
	    M * shared_inter_per_card * bf16,
	    M * shared_inter_per_card * bf16,
	    M * shared_inter_per_card * bf16,
	    M * H * bf16,
	    M * top_k_experts * H * bf16,
	    l2_line_bytes,
	    // 3-plane screened exact TP2 lm_head scratch and 512 B NVLink top-64 merge buffers.
	    M * vocab_per_card * f32,
	    M * vocab_per_card * f32,
	    sm86_sms * M * lm_head_top_k * 8,
	    M * lm_head_top_k * 8,
	    M * lm_head_top_k * 8,
	    M * l2_line_bytes,
	    M * lm_head_top_k * 8,
	    M * l2_line_bytes,
	}};

	Count cursor = 0;
	for (Count idx = 0; idx < slices.size(); ++idx) {
		cursor = align_l2_line(cursor) + slices[idx];
	}
	return align_l2_line(cursor);
}

/** Exact 128-byte-aligned scratch upper bound for chunked prefill up to `m_max` tokens (`qwen4_prefill`). */
[[nodiscard]] consteval auto prefill_workspace_upper_bound_bytes(Count m_max) -> Count {
	constexpr Count bf16 = 2;
	constexpr Count f32 = 4;
	constexpr Count u32 = 4;
	constexpr Count u64 = 8;
	constexpr Count wy_chunk_size = 32;
	constexpr Count gemm_tile = 128;

	Count const half_m = m_max / 2;
	Count const wy_chunks = m_max / wy_chunk_size;
	Count const max_pov_tiles = (m_max / gemm_tile) * (hidden / gemm_tile);

	Array<Count, 14> const slices = {{
	    m_max * hc_hidden * bf16,
	    m_max * hidden * bf16,
	    m_max * hidden * bf16,
	    m_max * gdn_conv_channels_per_card * bf16,
	    gdn_v_heads_per_card * wy_chunks * wy_chunk_size * wy_chunk_size * f32,
	    m_max * gdn_v_heads_per_card * gdn_head_dim * bf16,
	    m_max * gdn_v_heads_per_card * gdn_head_dim * bf16,
	    half_m * hidden * bf16,
	    half_m * hidden * bf16,
	    half_m * hidden * bf16,
	    half_m * hidden * bf16,
	    df2_layers * df2_window * hidden * bf16,
	    max_pov_tiles * u32,
	    sm86_sms * u64,
	}};

	Count cursor = 0;
	for (Count idx = 0; idx < slices.size(); ++idx) {
		cursor += align_l2_line(slices[idx]);
	}
	return cursor;
}

/** Per-card workspace budget derived from the tighter of `qwen4_mega` and `qwen4_prefill`, rounded to 2 MiB VMM pages. */
[[nodiscard]] consteval auto derive_workspace_bytes() -> Count {
	Count const mega = mega_workspace_upper_bound_bytes();
	Count const prefill = prefill_workspace_upper_bound_bytes(prefill_max_chunk_tokens);
	return allocated(mega > prefill ? mega : prefill);
}

// @limitKind derived: max(qwen4_mega scratch ~170.24 MiB, qwen4_prefill M_max=8192 scratch ~440.01 MiB) rounded to 2 MiB VMM pages.
inline constexpr Count workspace_bytes = derive_workspace_bytes();

static_assert(mega_workspace_upper_bound_bytes() <= workspace_bytes, "qwen4_mega scratch fits derived workspace_bytes");
static_assert(prefill_workspace_upper_bound_bytes(prefill_max_chunk_tokens) <= workspace_bytes,
              "qwen4_prefill M_max=8192 scratch fits derived workspace_bytes");
static_assert(workspace_bytes == allocated(Count{442} * 1024 * 1024),
              "derived per-card workspace budget rounds 440.01 MiB prefill upper bound to 442 MiB VMM pages");

[[nodiscard]] consteval auto vram_budget(VramConfig config) -> VramBudget {
	Count const routed = routed_expert_bytes_per_card(config.weight_tier, config.mtp);
	Count const dense = dense_body_bytes_per_card(config.dense_format, config.mtp);
	Count const head = lm_head_bytes_per_card();
	Count const df2 = dflash2_bytes_per_card();
	Count const per_slot_live = snapshot_state_bytes_per_slot(config.gdn_state_format) + gdn_replay_bytes_per_slot();
	Count const state = allocated(config.slot_count * per_slot_live);
	Count const fixed = routed + dense + head + df2 + state + workspace_bytes + driver_reserve_bytes;
	Count const free_kv = fixed < card_memory_bytes ? card_memory_bytes - fixed : Count{0};

	Count const kv_per_tok = kv_bytes_per_token_per_card(config.kv_format);
	Count const idx_per_tok = indexer_k_bytes_per_token_per_card();
	Count const block_bytes = kv_block_tokens * (kv_per_tok + idx_per_tok);

	Count blocks = free_kv / block_bytes;
	while (blocks > 0 && allocated(blocks * block_bytes) > free_kv) {
		--blocks;
	}

	Count const full_1m = allocated(max_positions * (kv_per_tok + idx_per_tok));
	Count const headroom = free_kv >= full_1m ? free_kv - full_1m : Count{0};
	Count const snap_blocks = divide_up(snapshot_state_bytes_per_slot(config.gdn_state_format), block_bytes);
	Count const snap_cap_blocks = blocks * snapshot_share.numerator / snapshot_share.denominator / snap_blocks * snap_blocks;
	Count const snap_cap = snap_cap_blocks / snap_blocks;

	return {
	    .routed_experts = routed,
	    .dense_body = dense,
	    .lm_head = head,
	    .dflash2 = df2,
	    .slot_state = state,
	    .workspace = workspace_bytes,
	    .driver_reserve = driver_reserve_bytes,
	    .fixed_total = fixed,
	    .free_for_kv = free_kv,
	    .kv_bytes_per_token = kv_per_tok,
	    .indexer_bytes_per_token = idx_per_tok,
	    .kv_block_bytes = block_bytes,
	    .pool_blocks = blocks,
	    .max_kv_tokens = blocks * kv_block_tokens,
	    .full_context_bytes = full_1m,
	    .headroom_at_1m = headroom,
	    .snapshot_blocks = snap_blocks,
	    .snapshot_cap_blocks = snap_cap_blocks,
	    .snapshot_capacity = snap_cap,
	};
}

/** Per-card VRAM budget using default FP32 GDN recurrent state and native MTP enabled. */
[[nodiscard]] consteval auto vram_budget(WeightTier tier, DenseFormat dense, KvFormat kv, Count slot_count) -> VramBudget {
	return vram_budget(VramConfig{
	    .weight_tier = tier,
	    .dense_format = dense,
	    .kv_format = kv,
	    .gdn_state_format = GdnStateFormat::Fp32,
	    .mtp = MtpMode::Included,
	    .slot_count = slot_count,
	});
}

inline constexpr VramBudget tier_a_budget = vram_budget(WeightTier::TierA_NvFp4, DenseFormat::Int8PerChan, KvFormat::Bf16, slots);
inline constexpr VramBudget tier_a_bf16_dense_budget = vram_budget(WeightTier::TierA_NvFp4, DenseFormat::Bf16, KvFormat::Bf16, slots);
inline constexpr VramBudget tier_b_fp8_kv_budget =
    vram_budget(WeightTier::TierB_OfficialFp8, DenseFormat::Int8PerChan, KvFormat::Fp8E4m3, slots);
inline constexpr VramBudget tier_b_bf16_kv_budget =
    vram_budget(WeightTier::TierB_OfficialFp8, DenseFormat::Int8PerChan, KvFormat::Bf16, slots);
inline constexpr VramBudget tier_b_no_mtp_budget = vram_budget(VramConfig{
    .weight_tier = WeightTier::TierB_OfficialFp8,
    .dense_format = DenseFormat::Int8PerChan,
    .kv_format = KvFormat::Fp8E4m3,
    .gdn_state_format = GdnStateFormat::Fp32,
    .mtp = MtpMode::Omitted,
    .slot_count = slots,
});

// Compile-time proofs that both precision tiers meet their 2x 24 GiB capacity contracts.
static_assert(tier_a_budget.fixed_total + tier_a_budget.full_context_bytes <= card_memory_bytes,
              "Tier A (NVFP4 + INT8 dense + lossless BF16 KV) fits full 1,048,576 tokens + indexer K inside 2x 24 GiB");
static_assert(tier_a_budget.max_kv_tokens >= max_positions && tier_a_budget.headroom_at_1m >= Count{1} * 1024 * 1024 * 1024,
              "Tier A keeps over 1 GiB/card headroom beyond full 1M lossless BF16 KV + indexer K");
static_assert(tier_a_bf16_dense_budget.max_kv_tokens >= max_positions && tier_a_bf16_dense_budget.headroom_at_1m > 0,
              "Tier A with BF16 dense projections still fits full 1M lossless BF16 KV + indexer K");
static_assert(tier_b_fp8_kv_budget.max_kv_tokens >= 960'000,
              "Tier B (Official FP8 + INT8 dense + FP8 KV + MTP) fits at least 960K tokens inside 2x 24 GiB");
static_assert(tier_b_no_mtp_budget.fixed_total + tier_b_no_mtp_budget.full_context_bytes <= card_memory_bytes &&
                  tier_b_no_mtp_budget.max_kv_tokens >= max_positions,
              "Tier B without MTP fits full 1,048,576 tokens in FP8 KV + indexer K inside 2x 24 GiB");
static_assert(tier_b_bf16_kv_budget.max_kv_tokens >= 480'000, "Tier B with lossless BF16 KV fits at least 480K tokens inside 2x 24 GiB");

/** Default Tier A block-pool geometry consumed by `engine.kv`, `engine.prefix`, and `engine.sched`. */
inline constexpr Count kv_block_bytes = tier_a_budget.kv_block_bytes;
inline constexpr Count pool_blocks = tier_a_budget.pool_blocks;
inline constexpr Count pool_tokens = tier_a_budget.max_kv_tokens;
inline constexpr Count pool_bytes = pool_blocks * kv_block_bytes;
inline constexpr Count snapshot_blocks = tier_a_budget.snapshot_blocks;
inline constexpr Count snapshot_cap_blocks = tier_a_budget.snapshot_cap_blocks;
inline constexpr Count snapshot_capacity = tier_a_budget.snapshot_capacity;

static_assert(pool_blocks >= kv_table_blocks, "default Tier A pool holds a full 1M-token sequence");
static_assert(snapshot_capacity >= slots, "every slot can park its 4-state session snapshot in the prefix cache at once");
static_assert(tier_a_budget.fixed_total + allocated(pool_bytes) <= card_memory_bytes);
static_assert(tier_a_budget.fixed_total + allocated((pool_blocks + 1) * kv_block_bytes) > card_memory_bytes);

}
