// EggerZero C++17 Native Accelerator:
// 1. Fast Residual Hand Structure Analyzer (min_steps, SF detection, low singletons, bomb power)
// 2. Exact 4-Player Double-Dummy Guandan Alpha-Beta Endgame Solver with Zobrist TT & Wind-Follow

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace py = pybind11;

namespace egger_native {

// Card index layout (matches egger/encoding.py):
// 0..12:  S2..SA  (suit 0)
// 13..25: H2..HA  (suit 1; wildcard is 13 + cur_rank)
// 26..38: C2..CA  (suit 2)
// 39..51: D2..DA  (suit 3)
// 52:     SB (small joker, nat_rank 13)
// 53:     HR (big joker,   nat_rank 14)

// Combo IDs (matches egger/encoding.py COMBO_TYPES):
// 0=PASS, 1=Single, 2=Pair, 3=Trips, 4=ThreeWithTwo,
// 5=ThreePair, 6=TwoTrips, 7=Straight, 8=StraightFlush, 9=Bomb

constexpr int CT_PASS = 0;
constexpr int CT_SINGLE = 1;
constexpr int CT_PAIR = 2;
constexpr int CT_TRIPS = 3;
constexpr int CT_THREE_WITH_TWO = 4;
constexpr int CT_THREE_PAIR = 5;
constexpr int CT_TWO_TRIPS = 6;
constexpr int CT_STRAIGHT = 7;
constexpr int CT_STRAIGHT_FLUSH = 8;
constexpr int CT_BOMB = 9;

// Level order table [cur_rank 0..12][nat_rank 0..14] -> 0..14
struct Tables {
    int level_order[13][15];
    int seq_order[15];
    uint64_t zob_card[4][54][3];
    uint64_t zob_turn[4];
    uint64_t zob_gpid[5];     // -1..3 mapped to 0..4
    uint64_t zob_gtype[10];
    uint64_t zob_gkey[16];
    uint64_t zob_glen[12];
    uint64_t zob_out[4][2];
    uint64_t zob_rout[4][2];
    uint64_t zob_res[4][5];   // result[slot] in -1..3 -> 0..4

    static uint64_t splitmix64(uint64_t& x) {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    Tables() {
        for (int lv = 0; lv < 13; ++lv) {
            int pos = 0;
            for (int r = 0; r < 13; ++r) {
                if (r == lv) {
                    level_order[lv][r] = 12;
                } else {
                    level_order[lv][r] = pos++;
                }
            }
            level_order[lv][13] = 13;
            level_order[lv][14] = 14;
        }
        // NATURAL_SEQ_VALUE - 1: A(12)->0, 2(0)->1, ..., K(11)->12
        for (int r = 0; r < 15; ++r) {
            seq_order[r] = (r == 12) ? 0 : (r + 1);
        }

        uint64_t seed = 0xE66E2026CAFEBABEULL;
        for (int p = 0; p < 4; ++p)
            for (int c = 0; c < 54; ++c)
                for (int k = 0; k < 3; ++k)
                    zob_card[p][c][k] = splitmix64(seed);
        for (int p = 0; p < 4; ++p) zob_turn[p] = splitmix64(seed);
        for (int i = 0; i < 5; ++i) zob_gpid[i] = splitmix64(seed);
        for (int i = 0; i < 10; ++i) zob_gtype[i] = splitmix64(seed);
        for (int i = 0; i < 16; ++i) zob_gkey[i] = splitmix64(seed);
        for (int i = 0; i < 12; ++i) zob_glen[i] = splitmix64(seed);
        for (int p = 0; p < 4; ++p)
            for (int b = 0; b < 2; ++b) {
                zob_out[p][b] = splitmix64(seed);
                zob_rout[p][b] = splitmix64(seed);
            }
        for (int s = 0; s < 4; ++s)
            for (int v = 0; v < 5; ++v)
                zob_res[s][v] = splitmix64(seed);
    }
};

static const Tables G_TBL;

// 10 straight windows in natural rank indices (0='2' .. 12='A')
static constexpr int STRAIGHT_WIN[10][5] = {
    {12, 0, 1, 2, 3},   // A 2 3 4 5 (seq_key=0)
    {0, 1, 2, 3, 4},    // 2 3 4 5 6 (seq_key=1)
    {1, 2, 3, 4, 5},    // 3 4 5 6 7 (seq_key=2)
    {2, 3, 4, 5, 6},    // 4 5 6 7 8 (seq_key=3)
    {3, 4, 5, 6, 7},    // 5 6 7 8 9 (seq_key=4)
    {4, 5, 6, 7, 8},    // 6 7 8 9 T (seq_key=5)
    {5, 6, 7, 8, 9},    // 7 8 9 T J (seq_key=6)
    {6, 7, 8, 9, 10},   // 8 9 T J Q (seq_key=7)
    {7, 8, 9, 10, 11},  // 9 T J Q K (seq_key=8)
    {8, 9, 10, 11, 12}, // T J Q K A (seq_key=9)
};

// ============================================================================
// Part 1: Fast Residual Hand Structure Analyzer
// ============================================================================

struct HandStructStats {
    float min_steps;
    float has_sf;
    float sf_count;
    float low_singles;
    float unpaired_trips;
    float straight_count;
    float bomb_power;
    float can_out_in_2;
};

static inline HandStructStats analyze_hand_struct(const uint8_t h_in[54], int cur_rank) {
    uint8_t h[54];
    std::memcpy(h, h_in, 54);
    int total = 0;
    for (int i = 0; i < 54; ++i) total += h[i];
    if (total == 0) {
        return {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f};
    }

    const int wc_idx = 13 + cur_rank;
    int wc = h[wc_idx];
    // Separate wildcards from natural rank counts for clean decomposition
    h[wc_idx] = 0;

    int steps = 0;
    int sf_cnt = 0;
    int straight_cnt = 0;
    float bomb_pow = 0.0f;

    // 1. Four-joker bomb
    if (h[52] >= 2 && h[53] >= 2) {
        steps += 1;
        bomb_pow += 3.5f;
        h[52] -= 2;
        h[53] -= 2;
    }

    // Helper to compute natural rank counts
    int rc[15];
    auto recompute_rc = [&]() {
        for (int r = 0; r < 13; ++r) {
            rc[r] = h[r] + h[13 + r] + h[26 + r] + h[39 + r];
        }
        rc[13] = h[52];
        rc[14] = h[53];
    };
    recompute_rc();

    // 2. Big natural bombs (6..8 cards)
    for (int r = 0; r < 13; ++r) {
        if (rc[r] >= 6) {
            steps += 1;
            bomb_pow += 2.5f + 0.3f * (rc[r] - 6);
            h[r] = h[13 + r] = h[26 + r] = h[39 + r] = 0;
            rc[r] = 0;
        }
    }

    // 3. Natural & wildcard StraightFlushes (up to 3 passes)
    // Prefer natural 5-card SF first, then 1-wc SF (only if not breaking a 5+ bomb)
    for (int allow_wc = 0; allow_wc <= 1; ++allow_wc) {
        if (allow_wc > wc) break;
        bool found_any = true;
        while (found_any && sf_cnt < 3) {
            found_any = false;
            int best_s = -1, best_w = -1, best_cost = 999;
            for (int s = 0; s < 4; ++s) {
                for (int w = 0; w < 10; ++w) {
                    int miss = 0;
                    int cost = 0;
                    for (int k = 0; k < 5; ++k) {
                        int r = STRAIGHT_WIN[w][k];
                        if (h[s * 13 + r] == 0) {
                            miss++;
                        } else if (rc[r] >= 4) {
                            cost += 4;
                        } else if (rc[r] == 3) {
                            cost += 2;
                        } else if (rc[r] == 2) {
                            cost += 1;
                        }
                    }
                    if (miss == allow_wc && cost < best_cost) {
                        best_cost = cost;
                        best_s = s;
                        best_w = w;
                    }
                }
            }
            if (best_s >= 0 && (allow_wc == 0 || best_cost <= 3)) {
                sf_cnt++;
                steps += 1;
                bomb_pow += 2.0f;
                wc -= allow_wc;
                for (int k = 0; k < 5; ++k) {
                    int r = STRAIGHT_WIN[best_w][k];
                    if (h[best_s * 13 + r] > 0) {
                        h[best_s * 13 + r]--;
                        rc[r]--;
                    }
                }
                found_any = true;
            }
        }
    }

    // 4. Natural 4-card and 5-card bombs
    for (int r = 0; r < 13; ++r) {
        if (rc[r] >= 4) {
            steps += 1;
            bomb_pow += (rc[r] >= 5) ? 1.5f : 1.0f;
            h[r] = h[13 + r] = h[26 + r] = h[39 + r] = 0;
            rc[r] = 0;
        }
    }

    // 5. Wildcard-promoted bombs (trips + wc -> 4-bomb if wc available and no big need)
    // Wait: count bomb_pow bonus for 3+wc without greedily eating wc before straights
    int trips_avail_for_bomb = 0;
    for (int r = 0; r < 13; ++r) {
        if (rc[r] == 3) trips_avail_for_bomb++;
    }
    if (wc > 0 && trips_avail_for_bomb > 0) {
        bomb_pow += 0.65f * std::min(wc, trips_avail_for_bomb);
    }

    // 6. Natural straights (prefer windows eating singletons, never breaking trips unless needed)
    for (int pass = 0; pass < 3; ++pass) {
        int best_w = -1, best_gain = 0;
        for (int w = 0; w < 10; ++w) {
            bool ok = true;
            int singles_hit = 0, pairs_hit = 0, trips_hit = 0;
            for (int k = 0; k < 5; ++k) {
                int c = rc[STRAIGHT_WIN[w][k]];
                if (c <= 0) { ok = false; break; }
                if (c == 1) singles_hit++;
                else if (c == 2) pairs_hit++;
                else trips_hit++;
            }
            if (!ok) continue;
            // Net step reduction: taking 5 cards saves (singles_hit) steps at cost 1 play
            // Breaking pairs/trips doesn't reduce their group count
            int gain = singles_hit * 3 - pairs_hit - trips_hit * 2;
            if (singles_hit >= 2 && gain > best_gain) {
                best_gain = gain;
                best_w = w;
            }
        }
        if (best_w < 0) break;
        straight_cnt++;
        steps += 1;
        for (int k = 0; k < 5; ++k) {
            rc[STRAIGHT_WIN[best_w][k]]--;
        }
    }

    // 7. TwoTrips (钢板: 2 consecutive trips)
    for (int seq = 0; seq < 12; ++seq) {
        int r0 = (seq == 0) ? 12 : (seq - 1);
        int r1 = seq;
        if (rc[r0] == 3 && rc[r1] == 3) {
            steps += 1;
            rc[r0] = 0;
            rc[r1] = 0;
        }
    }

    // 8. ThreePair (三连对: 3 consecutive pairs)
    for (int seq = 0; seq < 11; ++seq) {
        int r0 = (seq == 0) ? 12 : (seq - 1);
        int r1 = seq;
        int r2 = seq + 1;
        if (rc[r0] == 2 && rc[r1] == 2 && rc[r2] == 2) {
            steps += 1;
            rc[r0] = rc[r1] = rc[r2] = 0;
        }
    }

    // 9. Count remaining trips, pairs, singles (including jokers)
    int rem_trips = 0;
    int rem_pairs = 0;
    int rem_singles = 0;
    int low_singles = 0;
    const int* lvl_row = G_TBL.level_order[cur_rank];
    for (int r = 0; r < 15; ++r) {
        int c = rc[r];
        if (c <= 0) continue;
        if (c == 3) {
            rem_trips++;
        } else if (c == 2) {
            rem_pairs++;
        } else if (c == 1) {
            rem_singles++;
            if (lvl_row[r] < 9) { // below Jack in level order
                low_singles++;
            }
        } else {
            // leftover >= 4 shouldn't occur, treat as 1
            steps += 1;
        }
    }

    // Pair trips with pairs into ThreeWithTwo
    int full_houses = std::min(rem_trips, rem_pairs);
    steps += full_houses;
    rem_trips -= full_houses;
    rem_pairs -= full_houses;

    // Leftover groups
    int unpaired_trips = rem_trips;
    steps += rem_trips + rem_pairs + rem_singles;

    // Remaining wildcards glue groups or form 1 play if hand was only wildcards
    if (wc > 0) {
        if (steps == 0) {
            steps = 1;
        } else {
            // Each wildcard can merge a singleton into a pair/trip or complete a straight/full house
            int merge_save = std::min(wc, rem_singles + unpaired_trips);
            steps = std::max(1, steps - merge_save);
        }
    }

    return {
        static_cast<float>(steps),
        sf_cnt > 0 ? 1.0f : 0.0f,
        static_cast<float>(std::min(sf_cnt, 3)),
        static_cast<float>(low_singles),
        static_cast<float>(unpaired_trips),
        static_cast<float>(std::min(straight_cnt, 3)),
        bomb_pow,
        steps <= 2 ? 1.0f : 0.0f,
    };
}

// Batch API: analyze current hand + A post-action hands in one C++ call
py::tuple analyze_residual_batch(
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> hand_54,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> act_cards_flat,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> act_offsets,
    int cur_rank
) {
    auto h_buf = hand_54.unchecked<1>();
    auto c_buf = act_cards_flat.unchecked<1>();
    auto o_buf = act_offsets.unchecked<1>();
    const int A = static_cast<int>(act_offsets.shape(0)) - 1;

    uint8_t base_h[54];
    for (int i = 0; i < 54; ++i) {
        int v = h_buf(i);
        base_h[i] = static_cast<uint8_t>(v < 0 ? 0 : (v > 2 ? 2 : v));
    }

    HandStructStats base_st = analyze_hand_struct(base_h, cur_rank);
    py::array_t<float> base_arr(8);
    auto b_mut = base_arr.mutable_unchecked<1>();
    b_mut(0) = base_st.min_steps;
    b_mut(1) = base_st.has_sf;
    b_mut(2) = base_st.sf_count;
    b_mut(3) = base_st.low_singles;
    b_mut(4) = base_st.unpaired_trips;
    b_mut(5) = base_st.straight_count;
    b_mut(6) = base_st.bomb_power;
    b_mut(7) = base_st.can_out_in_2;

    py::array_t<float> out_arr({A, 8});
    auto out_mut = out_arr.mutable_unchecked<2>();

    uint8_t rem_h[54];
    for (int a = 0; a < A; ++a) {
        int s0 = o_buf(a);
        int s1 = o_buf(a + 1);
        HandStructStats st;
        if (s0 == s1) {
            // PASS: remaining hand == base hand
            st = base_st;
        } else {
            std::memcpy(rem_h, base_h, 54);
            for (int k = s0; k < s1; ++k) {
                int ci = c_buf(k);
                if (ci >= 0 && ci < 54 && rem_h[ci] > 0) {
                    rem_h[ci]--;
                }
            }
            st = analyze_hand_struct(rem_h, cur_rank);
        }
        out_mut(a, 0) = st.min_steps;
        out_mut(a, 1) = st.has_sf;
        out_mut(a, 2) = st.sf_count;
        out_mut(a, 3) = st.low_singles;
        out_mut(a, 4) = st.unpaired_trips;
        out_mut(a, 5) = st.straight_count;
        out_mut(a, 6) = st.bomb_power;
        out_mut(a, 7) = st.can_out_in_2;
    }

    return py::make_tuple(base_arr, out_arr);
}

// ============================================================================
// Part 2: Exact 4-Player Double-Dummy Guandan Alpha-Beta Endgame Solver
// ============================================================================

struct Move {
    uint8_t type;       // CT_PASS .. CT_BOMB
    uint8_t key;        // level_order (0..14) for non-seq, seq_order (0..12) for seq, 14 for 4-joker bomb
    uint8_t n_cards;    // 0..10
    uint8_t cards[10];  // card indices 0..53
    int16_t order_score;
};

struct EndgameState {
    uint8_t hands[4][54];
    uint8_t hand_len[4];
    int8_t cur_rank;
    int8_t wc_idx;
    int8_t current_player;
    int8_t greater_pid;   // -1 if leading
    uint8_t greater_type; // CT_PASS if leading
    uint8_t greater_key;
    uint8_t greater_len;
    uint8_t out_flag[4];
    uint8_t real_out[4];
    int8_t result[4];
    uint8_t win_count;
    bool deal_over;
    int8_t winner_team;
    uint64_t hash;

    void compute_hash() {
        uint64_t h = 0;
        for (int p = 0; p < 4; ++p) {
            for (int c = 0; c < 54; ++c) {
                if (hands[p][c] > 0) {
                    h ^= G_TBL.zob_card[p][c][hands[p][c]];
                }
            }
            h ^= G_TBL.zob_out[p][out_flag[p] ? 1 : 0];
            h ^= G_TBL.zob_rout[p][real_out[p] ? 1 : 0];
        }
        h ^= G_TBL.zob_turn[current_player & 3];
        h ^= G_TBL.zob_gpid[greater_pid + 1];
        if (greater_pid >= 0) {
            h ^= G_TBL.zob_gtype[greater_type];
            h ^= G_TBL.zob_gkey[greater_key & 15];
            h ^= G_TBL.zob_glen[greater_len < 12 ? greater_len : 11];
        }
        for (int i = 0; i < win_count && i < 4; ++i) {
            h ^= G_TBL.zob_res[i][result[i] + 1];
        }
        hash = h;
    }
};

// Check whether a specific card index participates in any potential StraightFlush in hand
static inline uint64_t compute_sf_card_mask(const uint8_t hand[54], int cur_rank) {
    const int wc_idx = 13 + cur_rank;
    const int wc = hand[wc_idx];
    uint64_t mask = 0;
    for (int s = 0; s < 4; ++s) {
        for (int w = 0; w < 10; ++w) {
            int miss = 0;
            for (int k = 0; k < 5; ++k) {
                int ci = s * 13 + STRAIGHT_WIN[w][k];
                if (ci == wc_idx || hand[ci] == 0) {
                    miss++;
                }
            }
            if (miss <= wc) {
                for (int k = 0; k < 5; ++k) {
                    int ci = s * 13 + STRAIGHT_WIN[w][k];
                    if (ci != wc_idx && hand[ci] > 0) {
                        mask |= (1ULL << ci);
                    }
                }
            }
        }
    }
    return mask;
}

// Pick `need` natural cards of rank `r` (excluding wc_idx), preferring cards NOT in sf_mask.
// Returns count picked (== need if successful).
static inline int pick_rank_cards(
    const uint8_t hand[54], int r, int need, int wc_idx, uint64_t sf_mask,
    uint8_t* dst, bool allow_sf_variant, bool pick_sf_first
) {
    int got = 0;
    // Two passes: preferred cards first, then remaining
    for (int pass = 0; pass < 2 && got < need; ++pass) {
        for (int s = 0; s < 4 && got < need; ++s) {
            int ci = s * 13 + r;
            if (ci == wc_idx || hand[ci] == 0) continue;
            bool in_sf = ((sf_mask >> ci) & 1ULL) != 0;
            bool want = pick_sf_first ? in_sf : !in_sf;
            if ((pass == 0 && !want) || (pass == 1 && want)) continue;
            int take = std::min<int>(hand[ci], need - got);
            for (int t = 0; t < take; ++t) dst[got++] = static_cast<uint8_t>(ci);
        }
    }
    (void)allow_sf_variant;
    return got;
}

static inline bool beats_greater(
    uint8_t mtype, uint8_t mkey, uint8_t mlen,
    uint8_t gtype, uint8_t gkey, uint8_t glen
) {
    // Nothing beats four-joker bomb (CT_BOMB with key=14)
    if (gtype == CT_BOMB && gkey == 14) return false;
    if (mtype == CT_BOMB && mkey == 14) return true;

    if (gtype == CT_BOMB) {
        if (mtype == CT_BOMB) {
            return (mlen > glen) || (mlen == glen && mkey > gkey);
        }
        if (mtype == CT_STRAIGHT_FLUSH) {
            return glen < 6;
        }
        return false;
    }
    if (gtype == CT_STRAIGHT_FLUSH) {
        if (mtype == CT_BOMB) return mlen >= 6;
        if (mtype == CT_STRAIGHT_FLUSH) return mkey > gkey;
        return false;
    }
    // Normal combo
    if (mtype == CT_BOMB || mtype == CT_STRAIGHT_FLUSH) return true;
    if (mtype == gtype) return mkey > gkey;
    return false;
}

// Generate legal moves for `st.current_player`, deduplicating suit-equivalent plays
// that do not alter StraightFlush availability (100% strategic-optimal equivalence pruning).
static void generate_endgame_moves(const EndgameState& st, std::vector<Move>& out) {
    out.clear();
    const int pid = st.current_player;
    const uint8_t* h = st.hands[pid];
    const int hlen = st.hand_len[pid];
    if (hlen == 0) return;

    const int cur_rank = st.cur_rank;
    const int wc_idx = st.wc_idx;
    const int wc = h[wc_idx];
    const int* lvl_row = G_TBL.level_order[cur_rank];
    const bool is_lead = (st.greater_pid < 0 || st.greater_pid == pid);
    const uint8_t gtype = is_lead ? CT_PASS : st.greater_type;
    const uint8_t gkey = is_lead ? 0 : st.greater_key;
    const uint8_t glen = is_lead ? 0 : st.greater_len;

    if (!is_lead) {
        Move pm{};
        pm.type = CT_PASS;
        pm.key = 15;
        pm.n_cards = 0;
        pm.order_score = -50;
        out.push_back(pm);
        if (gtype == CT_BOMB && gkey == 14) {
            return; // Nothing beats 4-joker bomb
        }
    }

    const uint64_t sf_mask = compute_sf_card_mask(h, cur_rank);

    // Precompute natural (non-wc) counts per rank
    int nat_rc[15];
    for (int r = 0; r < 13; ++r) {
        int sum = 0;
        for (int s = 0; s < 4; ++s) {
            int ci = s * 13 + r;
            if (ci != wc_idx) sum += h[ci];
        }
        nat_rc[r] = sum;
    }
    nat_rc[13] = h[52];
    nat_rc[14] = h[53];

    auto add_move = [&](uint8_t type, uint8_t key, uint8_t n, const uint8_t* cards) {
        if (!is_lead && !beats_greater(type, key, n, gtype, gkey, glen)) return;
        Move m{};
        m.type = type;
        m.key = key;
        m.n_cards = n;
        for (int i = 0; i < n; ++i) m.cards[i] = cards[i];
        // Move ordering heuristic
        int sc = 0;
        if (n == hlen) {
            sc = 10000; // Finishing move ALWAYS first!
        } else if (type == CT_BOMB || type == CT_STRAIGHT_FLUSH) {
            sc = is_lead ? (200 + n * 10) : (100 - n * 5 - key);
        } else {
            sc = 300 + n * 40 + (is_lead ? (15 - key) : (30 - key));
        }
        m.order_score = static_cast<int16_t>(sc);
        out.push_back(m);
    };

    const bool want_single = is_lead || gtype == CT_SINGLE;
    const bool want_pair = is_lead || gtype == CT_PAIR;
    const bool want_trips = is_lead || gtype == CT_TRIPS;
    const bool want_3w2 = is_lead || gtype == CT_THREE_WITH_TWO;
    const bool want_3p = is_lead || gtype == CT_THREE_PAIR;
    const bool want_2t = is_lead || gtype == CT_TWO_TRIPS;
    const bool want_str = is_lead || gtype == CT_STRAIGHT;
    const bool want_sf = is_lead || gtype != CT_BOMB || glen < 6;
    const bool want_bomb = true;

    // 1. Singles
    if (want_single) {
        for (int r = 0; r < 13; ++r) {
            uint8_t key = static_cast<uint8_t>(lvl_row[r]);
            if (!is_lead && key <= gkey) continue;
            // Pick one non-SF copy (if exists) and at most one SF copy (if exists and distinct)
            int non_sf_c = -1, sf_c = -1;
            for (int s = 0; s < 4; ++s) {
                int ci = s * 13 + r;
                if (ci == wc_idx || h[ci] == 0) continue;
                if ((sf_mask >> ci) & 1ULL) {
                    if (sf_c < 0) sf_c = ci;
                } else {
                    if (non_sf_c < 0) non_sf_c = ci;
                }
            }
            if (non_sf_c >= 0) {
                uint8_t c[1] = {static_cast<uint8_t>(non_sf_c)};
                add_move(CT_SINGLE, key, 1, c);
            }
            if (sf_c >= 0 && (non_sf_c < 0 || sf_mask != 0)) {
                uint8_t c[1] = {static_cast<uint8_t>(sf_c)};
                add_move(CT_SINGLE, key, 1, c);
            }
            if (r == cur_rank && wc > 0) {
                uint8_t c[1] = {static_cast<uint8_t>(wc_idx)};
                add_move(CT_SINGLE, key, 1, c);
            }
        }
        if (h[52] > 0) {
            uint8_t c[1] = {52};
            add_move(CT_SINGLE, 13, 1, c);
        }
        if (h[53] > 0) {
            uint8_t c[1] = {53};
            add_move(CT_SINGLE, 14, 1, c);
        }
    }

    // 2. Pairs
    if (want_pair && hlen >= 2) {
        for (int r = 0; r < 13; ++r) {
            uint8_t key = static_cast<uint8_t>(lvl_row[r]);
            if (!is_lead && key <= gkey) continue;
            int max_w = (r == cur_rank) ? std::min(wc, 2) : std::min(wc, 1);
            for (int w_use = 0; w_use <= max_w; ++w_use) {
                int need_nat = 2 - w_use;
                if (nat_rc[r] < need_nat) continue;
                uint8_t c[2];
                if (need_nat > 0) pick_rank_cards(h, r, need_nat, wc_idx, sf_mask, c, false, false);
                for (int k = 0; k < w_use; ++k) c[need_nat + k] = static_cast<uint8_t>(wc_idx);
                add_move(CT_PAIR, key, 2, c);
            }
        }
        if (h[52] >= 2) { uint8_t c[2] = {52, 52}; add_move(CT_PAIR, 13, 2, c); }
        if (h[53] >= 2) { uint8_t c[2] = {53, 53}; add_move(CT_PAIR, 14, 2, c); }
    }

    // 3. Trips
    if (want_trips && hlen >= 3) {
        for (int r = 0; r < 13; ++r) {
            uint8_t key = static_cast<uint8_t>(lvl_row[r]);
            if (!is_lead && key <= gkey) continue;
            int max_w = std::min(wc, 2);
            for (int w_use = 0; w_use <= max_w; ++w_use) {
                int need_nat = 3 - w_use;
                if (nat_rc[r] < need_nat) continue;
                uint8_t c[3];
                pick_rank_cards(h, r, need_nat, wc_idx, sf_mask, c, false, false);
                for (int k = 0; k < w_use; ++k) c[need_nat + k] = static_cast<uint8_t>(wc_idx);
                add_move(CT_TRIPS, key, 3, c);
            }
        }
    }

    // 4. ThreeWithTwo
    if (want_3w2 && hlen >= 5) {
        // Precollect canonical pair options per rank (including jokers)
        struct PairOpt { int r; int w; uint8_t c[2]; };
        PairOpt p_opts[32];
        int n_po = 0;
        for (int pr = 0; pr < 13; ++pr) {
            int max_w = (pr == cur_rank) ? std::min(wc, 2) : std::min(wc, 1);
            for (int pw = 0; pw <= max_w; ++pw) {
                int need = 2 - pw;
                if (nat_rc[pr] < need) continue;
                PairOpt po{};
                po.r = pr; po.w = pw;
                if (need > 0) pick_rank_cards(h, pr, need, wc_idx, sf_mask, po.c, false, false);
                for (int k = 0; k < pw; ++k) po.c[need + k] = static_cast<uint8_t>(wc_idx);
                if (n_po < 32) p_opts[n_po++] = po;
            }
        }
        if (h[52] >= 2 && n_po < 32) { p_opts[n_po++] = {13, 0, {52, 52}}; }
        if (h[53] >= 2 && n_po < 32) { p_opts[n_po++] = {14, 0, {53, 53}}; }

        for (int r = 0; r < 13; ++r) {
            uint8_t key = static_cast<uint8_t>(lvl_row[r]);
            if (!is_lead && key <= gkey) continue;
            int max_tw = std::min(wc, 2);
            for (int tw = 0; tw <= max_tw; ++tw) {
                int need_t = 3 - tw;
                if (nat_rc[r] < need_t) continue;
                uint8_t tc[3];
                pick_rank_cards(h, r, need_t, wc_idx, sf_mask, tc, false, false);
                for (int k = 0; k < tw; ++k) tc[need_t + k] = static_cast<uint8_t>(wc_idx);
                for (int pi = 0; pi < n_po; ++pi) {
                    if (p_opts[pi].r == r) continue;
                    if (tw + p_opts[pi].w > wc) continue;
                    uint8_t c[5] = {tc[0], tc[1], tc[2], p_opts[pi].c[0], p_opts[pi].c[1]};
                    add_move(CT_THREE_WITH_TWO, key, 5, c);
                }
            }
        }
    }

    // 5. ThreePair (A-2-3 .. Q-K-A -> r in {12, 0..10}, seq_key in 0..11)
    if (want_3p && hlen >= 6) {
        for (int s_idx = 0; s_idx < 12; ++s_idx) {
            uint8_t key = static_cast<uint8_t>(s_idx); // seq_order
            if (!is_lead && key <= gkey) continue;
            int r0 = (s_idx == 0) ? 12 : (s_idx - 1);
            int r1 = (r0 + 1) % 13;
            int r2 = (r0 + 2) % 13;
            int need0 = std::max(0, 2 - nat_rc[r0]);
            int need1 = std::max(0, 2 - nat_rc[r1]);
            int need2 = std::max(0, 2 - nat_rc[r2]);
            // Note: non-level rank can use at most 1 wc in a pair in rlcard? Check: in rlcard
            // r != cur_rank uses at most 1 wc for Pair, r == cur_rank can use 2 wc!
            if (r0 != cur_rank && need0 > 1) continue;
            if (r1 != cur_rank && need1 > 1) continue;
            if (r2 != cur_rank && need2 > 1) continue;
            if (need0 + need1 + need2 > wc) continue;
            uint8_t c[6];
            int p = 0;
            int rs[3] = {r0, r1, r2};
            int ns[3] = {need0, need1, need2};
            for (int j = 0; j < 3; ++j) {
                int nat_need = 2 - ns[j];
                if (nat_need > 0) pick_rank_cards(h, rs[j], nat_need, wc_idx, sf_mask, c + p, false, false);
                p += nat_need;
                for (int k = 0; k < ns[j]; ++k) c[p++] = static_cast<uint8_t>(wc_idx);
            }
            add_move(CT_THREE_PAIR, key, 6, c);
        }
    }

    // 6. TwoTrips (A-2 .. K-A -> r in {12, 0..11}, seq_key in 0..12)
    if (want_2t && hlen >= 6) {
        for (int s_idx = 0; s_idx < 13; ++s_idx) {
            uint8_t key = static_cast<uint8_t>(s_idx);
            if (!is_lead && key <= gkey) continue;
            int r0 = (s_idx == 0) ? 12 : (s_idx - 1);
            int r1 = (r0 + 1) % 13;
            int need0 = std::max(0, 3 - nat_rc[r0]);
            int need1 = std::max(0, 3 - nat_rc[r1]);
            if (need0 > 2 || need1 > 2 || need0 + need1 > wc) continue;
            uint8_t c[6];
            int p = 0;
            int rs[2] = {r0, r1};
            int ns[2] = {need0, need1};
            for (int j = 0; j < 2; ++j) {
                int nat_need = 3 - ns[j];
                if (nat_need > 0) pick_rank_cards(h, rs[j], nat_need, wc_idx, sf_mask, c + p, false, false);
                p += nat_need;
                for (int k = 0; k < ns[j]; ++k) c[p++] = static_cast<uint8_t>(wc_idx);
            }
            add_move(CT_TWO_TRIPS, key, 6, c);
        }
    }

    // 7 & 8. Straights and StraightFlushes
    if ((want_str || want_sf) && hlen >= 5) {
        for (int w = 0; w < 10; ++w) {
            uint8_t key = static_cast<uint8_t>(w);
            // 8a. StraightFlush per suit
            if (want_sf && (is_lead || gtype != CT_STRAIGHT_FLUSH || key > gkey)) {
                for (int s = 0; s < 4; ++s) {
                    int miss = 0;
                    uint8_t c[5];
                    for (int k = 0; k < 5; ++k) {
                        int ci = s * 13 + STRAIGHT_WIN[w][k];
                        if (ci != wc_idx && h[ci] > 0) {
                            c[k] = static_cast<uint8_t>(ci);
                        } else {
                            c[k] = static_cast<uint8_t>(wc_idx);
                            miss++;
                        }
                    }
                    if (miss <= wc) {
                        add_move(CT_STRAIGHT_FLUSH, key, 5, c);
                    }
                }
            }
            // 7a. Mixed-suit Straight (canonical minimum-wc non-SF variant)
            if (want_str && (is_lead || key > gkey)) {
                int miss = 0;
                uint8_t c[5];
                int suit_bits = 0;
                int first_multi_k = -1;
                int alt_card_for_multi = -1;
                for (int k = 0; k < 5; ++k) {
                    int r = STRAIGHT_WIN[w][k];
                    int chosen = -1;
                    int alt = -1;
                    for (int s = 0; s < 4; ++s) {
                        int ci = s * 13 + r;
                        if (ci == wc_idx || h[ci] == 0) continue;
                        if (chosen < 0) {
                            chosen = ci;
                        } else {
                            // Prefer non-SF card as primary
                            if (((sf_mask >> chosen) & 1ULL) && !((sf_mask >> ci) & 1ULL)) {
                                alt = chosen;
                                chosen = ci;
                            } else if (alt < 0) {
                                alt = ci;
                            }
                        }
                    }
                    if (chosen < 0) {
                        c[k] = static_cast<uint8_t>(wc_idx);
                        miss++;
                    } else {
                        c[k] = static_cast<uint8_t>(chosen);
                        suit_bits |= (1 << (chosen / 13));
                        if (alt >= 0 && first_multi_k < 0) {
                            first_multi_k = k;
                            alt_card_for_multi = alt;
                        }
                    }
                }
                if (miss <= wc) {
                    // If all natural cards happened to be same suit, try swapping one to make mixed straight
                    if ((suit_bits & (suit_bits - 1)) == 0 && first_multi_k >= 0) {
                        c[first_multi_k] = static_cast<uint8_t>(alt_card_for_multi);
                        suit_bits |= (1 << (alt_card_for_multi / 13));
                    }
                    if ((suit_bits & (suit_bits - 1)) != 0) {
                        add_move(CT_STRAIGHT, key, 5, c);
                    }
                }
            }
        }
    }

    // 9. Bombs (4..10 cards + 4-joker bomb)
    if (want_bomb && hlen >= 4) {
        if (h[52] >= 2 && h[53] >= 2) {
            uint8_t c[4] = {53, 53, 52, 52};
            add_move(CT_BOMB, 14, 4, c);
        }
        for (int r = 0; r < 13; ++r) {
            int max_sz = std::min(10, nat_rc[r] + wc);
            if (max_sz < 4) continue;
            uint8_t key = static_cast<uint8_t>(lvl_row[r]);
            for (int sz = 4; sz <= max_sz; ++sz) {
                if (!is_lead && !beats_greater(CT_BOMB, key, static_cast<uint8_t>(sz), gtype, gkey, glen)) {
                    continue;
                }
                // Minimum wildcards needed for size `sz`
                int min_w = std::max(0, sz - nat_rc[r]);
                int max_w = std::min(wc, sz);
                for (int w_use = min_w; w_use <= max_w; ++w_use) {
                    int nat_need = sz - w_use;
                    if (nat_need > nat_rc[r]) continue;
                    // For normal ranks, avoid wasting extra wildcards when natural copies exist unless sz == hlen
                    if (w_use > min_w && sz != hlen) continue;
                    uint8_t c[10];
                    if (nat_need > 0) pick_rank_cards(h, r, nat_need, wc_idx, sf_mask, c, false, false);
                    for (int k = 0; k < w_use; ++k) c[nat_need + k] = static_cast<uint8_t>(wc_idx);
                    add_move(CT_BOMB, key, static_cast<uint8_t>(sz), c);
                }
            }
        }
    }

    std::sort(out.begin(), out.end(), [](const Move& a, const Move& b) {
        return a.order_score > b.order_score;
    });
}

// Step EndgameState forward (matches FastSearchGame.step / GuandanGame.step 100%)
static void step_endgame_state(EndgameState& st, const Move& m) {
    int pid = st.current_player;
    if (st.hand_len[pid] > 0) {
        if (st.greater_pid >= 0 && st.out_flag[st.greater_pid] && !st.real_out[st.greater_pid] && m.type != CT_PASS) {
            st.real_out[st.greater_pid] = 1;
        }
        if (m.type != CT_PASS) {
            for (int i = 0; i < m.n_cards; ++i) {
                st.hands[pid][m.cards[i]]--;
            }
            st.hand_len[pid] -= m.n_cards;
            st.greater_pid = static_cast<int8_t>(pid);
            st.greater_type = m.type;
            st.greater_key = m.key;
            st.greater_len = m.n_cards;

            if (st.hand_len[pid] == 0) {
                bool already = false;
                for (int i = 0; i < st.win_count; ++i) {
                    if (st.result[i] == pid) { already = true; break; }
                }
                if (!already) {
                    st.result[st.win_count++] = static_cast<int8_t>(pid);
                    if (st.win_count == 2 && ((st.result[0] + st.result[1]) & 1) == 0) {
                        for (int p = 0; p < 4; ++p) {
                            if (p != st.result[0] && p != st.result[1]) {
                                st.result[st.win_count++] = static_cast<int8_t>(p);
                            }
                        }
                        st.deal_over = true;
                        st.winner_team = st.result[0] & 1;
                        return;
                    }
                    if (st.win_count == 3) {
                        for (int p = 0; p < 4; ++p) {
                            if (p != st.result[0] && p != st.result[1] && p != st.result[2]) {
                                st.result[3] = static_cast<int8_t>(p);
                                st.win_count = 4;
                                break;
                            }
                        }
                        st.deal_over = true;
                        st.winner_team = st.result[0] & 1;
                        return;
                    }
                }
            }
        }
    }

    // Wind-follow (接风) check
    if (st.hand_len[pid] == 0 && !st.real_out[pid]) {
        if (!st.out_flag[pid]) {
            st.out_flag[pid] = 1;
        } else {
            st.real_out[pid] = 1;
            st.greater_pid = -1;
            st.greater_type = CT_PASS;
            st.greater_key = 0;
            st.greater_len = 0;
            st.current_player = static_cast<int8_t>((pid + 2) & 3);
            st.compute_hash();
            return;
        }
    }

    int next_id = (pid + 1) & 3;
    for (int guard = 0; guard < 4; ++guard) {
        bool in_res = false;
        for (int i = 0; i < st.win_count; ++i) {
            if (st.result[i] == next_id) { in_res = true; break; }
        }
        if (in_res && st.real_out[next_id]) {
            next_id = (next_id + 1) & 3;
        } else {
            break;
        }
    }
    st.current_player = static_cast<int8_t>(next_id);
    st.compute_hash();
}

static inline float terminal_value(
    const EndgameState& st, int my_team, int declarer_team, int declarer_rank
) {
    int gain = 1;
    if (((st.result[0] + st.result[1]) & 1) == 0) {
        gain = 3;
    } else if (((st.result[0] + st.result[2]) & 1) == 0) {
        gain = 2;
    }
    bool failed_a = (declarer_rank >= 12) && (st.winner_team == declarer_team) && (gain == 1);
    float r = failed_a ? 0.15f : (static_cast<float>(gain) / 3.0f);
    return (st.winner_team == my_team) ? r : -r;
}

struct TTEntry {
    uint64_t key;
    float val;
    uint8_t flag; // 0=empty, 1=EXACT, 2=LOWER, 3=UPPER
    uint32_t gen;
};

constexpr size_t TT_SIZE = 1 << 18; // 262,144 entries (~4 MB)
constexpr size_t TT_MASK = TT_SIZE - 1;

struct AlphaBetaSolver {
    std::vector<TTEntry> tt;
    uint32_t gen = 1;
    int my_team = 0;
    int declarer_team = 0;
    int declarer_rank = 0;
    int64_t nodes = 0;
    int64_t max_nodes = 40000;
    bool aborted = false;

    AlphaBetaSolver() : tt(TT_SIZE) {}

    float search(EndgameState st, float alpha, float beta, int depth_left) {
        // Advance empty wind-follow turns automatically
        while (!st.deal_over && st.hand_len[st.current_player] == 0) {
            Move empty_m{};
            empty_m.type = CT_PASS;
            step_endgame_state(st, empty_m);
        }
        if (st.deal_over) {
            return terminal_value(st, my_team, declarer_team, declarer_rank);
        }
        if (depth_left <= 0 || ++nodes > max_nodes) {
            aborted = true;
            return 0.0f;
        }

        const size_t slot = static_cast<size_t>(st.hash) & TT_MASK;
        const TTEntry& e = tt[slot];
        if (e.gen == gen && e.key == st.hash && e.flag != 0) {
            if (e.flag == 1) return e.val;
            if (e.flag == 2 && e.val >= beta) return e.val;
            if (e.flag == 3 && e.val <= alpha) return e.val;
        }

        std::vector<Move> moves;
        moves.reserve(32);
        generate_endgame_moves(st, moves);
        if (moves.empty()) {
            aborted = true;
            return 0.0f;
        }

        const bool is_max = ((st.current_player & 1) == my_team);
        const float orig_alpha = alpha;
        const float orig_beta = beta;
        float best = is_max ? -2.0f : 2.0f;

        for (const Move& mv : moves) {
            EndgameState nxt = st;
            step_endgame_state(nxt, mv);
            float v = search(nxt, alpha, beta, depth_left - 1);
            if (aborted) return 0.0f;
            if (is_max) {
                if (v > best) best = v;
                if (best > alpha) alpha = best;
                if (alpha >= beta) break;
            } else {
                if (v < best) best = v;
                if (best < beta) beta = best;
                if (alpha >= beta) break;
            }
        }

        TTEntry& w = tt[slot];
        w.key = st.hash;
        w.val = best;
        w.gen = gen;
        if (best <= orig_alpha) w.flag = 3;
        else if (best >= orig_beta) w.flag = 2;
        else w.flag = 1;
        return best;
    }
};

// Reusable thread-local solver so TT allocation happens once
static thread_local AlphaBetaSolver TL_SOLVER;

py::tuple solve_endgame_batch(
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> hands_arr,       // [N, 4, 54]
    int cur_rank,
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> cur_players,     // [N]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> greater_pids,    // [N]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> greater_types,   // [N]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> greater_keys,    // [N]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> greater_lens,    // [N]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> out_flags,       // [N, 4]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> real_outs,       // [N, 4]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> results_arr,     // [N, 4]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> win_counts,      // [N]
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> world_ids,       // [N] (adjacent equal IDs share TT!)
    int my_team,
    int declarer_team,
    int declarer_rank,
    int max_nodes_per_state,
    int max_depth
) {
    const int N = static_cast<int>(hands_arr.shape(0));
    auto h_in = hands_arr.unchecked<3>();
    auto cp_in = cur_players.unchecked<1>();
    auto gp_in = greater_pids.unchecked<1>();
    auto gt_in = greater_types.unchecked<1>();
    auto gk_in = greater_keys.unchecked<1>();
    auto gl_in = greater_lens.unchecked<1>();
    auto of_in = out_flags.unchecked<2>();
    auto ro_in = real_outs.unchecked<2>();
    auto rs_in = results_arr.unchecked<2>();
    auto wc_in = win_counts.unchecked<1>();
    auto wid_in = world_ids.unchecked<1>();

    py::array_t<bool> solved_arr(N);
    py::array_t<float> vals_arr(N);
    auto solved_mut = solved_arr.mutable_unchecked<1>();
    auto vals_mut = vals_arr.mutable_unchecked<1>();

    std::vector<EndgameState> states(N);
    std::vector<int> wids(N);
    for (int i = 0; i < N; ++i) {
        wids[i] = wid_in(i);
        EndgameState& st = states[i];
        st.cur_rank = static_cast<int8_t>(cur_rank);
        st.wc_idx = static_cast<int8_t>(13 + cur_rank);
        st.current_player = static_cast<int8_t>(cp_in(i));
        st.greater_pid = static_cast<int8_t>(gp_in(i));
        st.greater_type = static_cast<uint8_t>(gt_in(i));
        st.greater_key = static_cast<uint8_t>(gk_in(i));
        st.greater_len = static_cast<uint8_t>(gl_in(i));
        st.win_count = static_cast<uint8_t>(wc_in(i));
        st.deal_over = false;
        st.winner_team = -1;
        for (int p = 0; p < 4; ++p) {
            int hl = 0;
            for (int c = 0; c < 54; ++c) {
                uint8_t cnt = static_cast<uint8_t>(h_in(i, p, c));
                st.hands[p][c] = cnt;
                hl += cnt;
            }
            st.hand_len[p] = static_cast<uint8_t>(hl);
            st.out_flag[p] = static_cast<uint8_t>(of_in(i, p) ? 1 : 0);
            st.real_out[p] = static_cast<uint8_t>(ro_in(i, p) ? 1 : 0);
            st.result[p] = static_cast<int8_t>(rs_in(i, p));
        }
        st.compute_hash();
    }

    std::vector<uint8_t> solved_tmp(N, 0);
    std::vector<float> vals_tmp(N, 0.0f);

    {
        py::gil_scoped_release release;
        AlphaBetaSolver& solver = TL_SOLVER;
        solver.my_team = my_team;
        solver.declarer_team = declarer_team;
        solver.declarer_rank = declarer_rank;
        solver.max_nodes = max_nodes_per_state;

        int prev_wid = -999999;
        for (int i = 0; i < N; ++i) {
            if (wids[i] != prev_wid) {
                prev_wid = wids[i];
                solver.gen++;
                if (solver.gen == 0) {
                    std::memset(solver.tt.data(), 0, solver.tt.size() * sizeof(TTEntry));
                    solver.gen = 1;
                }
            }
            solver.nodes = 0;
            solver.aborted = false;

            // Tight exact [alpha, beta] window when 1st (or 1st+2nd) already finished!
            float lo = -1.0f;
            float hi = 1.0f;
            if (states[i].win_count >= 1) {
                int wteam = states[i].result[0] & 1;
                bool failed_a_poss = (declarer_rank >= 12) && (wteam == declarer_team);
                float r1 = failed_a_poss ? 0.15f : (1.0f / 3.0f);
                float r2 = 2.0f / 3.0f;
                float r3 = 1.0f;
                if (states[i].win_count == 1) {
                    if (wteam == my_team) { lo = r1; hi = r3; }
                    else { lo = -r3; hi = -r1; }
                } else {
                    // win_count == 2 with opposite teams -> only gain 1 or 2 possible!
                    if (wteam == my_team) { lo = r1; hi = r2; }
                    else { lo = -r2; hi = -r1; }
                }
            }
            float v = solver.search(states[i], lo - 1e-4f, hi + 1e-4f, max_depth);
            if (!solver.aborted) {
                solved_tmp[i] = 1;
                vals_tmp[i] = v;
            }
        }
    }

    for (int i = 0; i < N; ++i) {
        solved_mut(i) = (solved_tmp[i] != 0);
        vals_mut(i) = vals_tmp[i];
    }
    return py::make_tuple(solved_arr, vals_arr);
}

} // namespace egger_native

PYBIND11_MODULE(_native_fast, m) {
    m.doc() = "EggerZero C++17 residual hand structure analyzer and exact endgame alpha-beta solver";
    m.def("analyze_residual_batch", &egger_native::analyze_residual_batch,
          "Compute fast residual hand structure stats for current hand + A legal actions");
    m.def("solve_endgame_batch", &egger_native::solve_endgame_batch,
          "Solve N double-dummy Guandan endgame states via exact Alpha-Beta + Zobrist TT");
}
