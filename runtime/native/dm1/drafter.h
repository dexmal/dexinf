#pragma once

#include "abi.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace dm1 {

enum class DraftPolicy { Adaptive, Selective, Aligned, Gap };
constexpr int kVerifyWidths[] = {2, 3, 4, 6, 8};

constexpr DraftPolicy draft_policy(std::string_view gpu, int tp) {
    if (gpu == "nvidia/h100" && tp == 1)
        return DraftPolicy::Aligned;
    if (gpu == "nvidia/h100" && tp == 2)
        return DraftPolicy::Selective;
    if (gpu == "nvidia/pro6000" && (tp == 2 || tp == 8))
        return DraftPolicy::Gap;
    return DraftPolicy::Adaptive;
}

constexpr int max_width(DraftPolicy policy) {
    return policy == DraftPolicy::Adaptive ? 8 : policy == DraftPolicy::Aligned ? 4 : 6;
}

struct Proposal {
    std::array<uint32_t, 7> ids{};
    int count = 0;
    int width = 0;
};

// Per-decode drafter for the Qwen3.5 ECoT tokenizer and the native trajectory ABI.
// The caller must verify every proposal and commit only the matching greedy prefix.
class Drafter {
    using Token = uint32_t;
    static constexpr int kOrder = 4;
    static constexpr int kMinDraft = 2;
    static constexpr int kMaxTrajectories = 6;
    static constexpr int kPairDistance = 48;
    static constexpr int kNormalizedDistance = 32;
    static constexpr int kAfterDigitDistance = 16;
    static constexpr int kContextDistance = 20;
    static constexpr int kUnbounded = std::numeric_limits<int>::max();

    // Token IDs for the shared DM1 checkpoint tokenizer and its trajectory grammar.
    static constexpr uint32_t kStop = 248046;
    static constexpr uint32_t kImagePad = 248056;
    static constexpr uint32_t kVideoPad = 248057;
    static constexpr uint32_t kDigitFirst = 15, kDigitLast = 24;
    static constexpr uint32_t kAnchors[] = {1,   29,   198,  271,  361,    420,    510,
                                            731, 1593, 1944, 2680, 248046, 248068, 248069};
    // Each row contains its length followed by a tokenized grammar fragment.
    static constexpr uint32_t kGrammar[][18] = {
        {10, 760, 361, 1944, 1593, 420, 16, 1, 29778, 3994, 420},
        {10, 760, 361, 1944, 1593, 420, 17, 1, 29778, 3994, 420},
        {10, 760, 361, 1944, 1593, 420, 18, 1, 29778, 3994, 420},
        {10, 1719, 361, 1944, 1593, 420, 16, 1, 29778, 3994, 420},
        {10, 1719, 361, 1944, 1593, 420, 17, 1, 29778, 3994, 420},
        {10, 1719, 361, 1944, 1593, 420, 18, 1, 29778, 3994, 420},
        {9, 361, 1944, 1593, 420, 16, 1, 29778, 3994, 420},
        {9, 361, 1944, 1593, 420, 17, 1, 29778, 3994, 420},
        {9, 361, 1944, 1593, 420, 18, 1, 29778, 3994, 420},
        {9, 27, 1944, 1593, 420, 16, 1, 29778, 3994, 420},
        {9, 27, 1944, 1593, 420, 17, 1, 29778, 3994, 420},
        {9, 27, 1944, 1593, 420, 18, 1, 29778, 3994, 420},
        {9, 760, 361, 2680, 1593, 420, 16, 1, 29778, 420},
        {9, 760, 361, 2680, 1593, 420, 17, 1, 29778, 420},
        {9, 760, 361, 2680, 1593, 420, 18, 1, 29778, 420},
        {9, 1719, 361, 2680, 1593, 420, 16, 1, 29778, 420},
        {9, 1719, 361, 2680, 1593, 420, 17, 1, 29778, 420},
        {9, 1719, 361, 2680, 1593, 420, 18, 1, 29778, 420},
        {8, 361, 2680, 1593, 420, 16, 1, 29778, 420},
        {8, 361, 2680, 1593, 420, 17, 1, 29778, 420},
        {8, 361, 2680, 1593, 420, 18, 1, 29778, 420},
        {8, 27, 2680, 1593, 420, 16, 1, 29778, 420},
        {8, 27, 2680, 1593, 420, 17, 1, 29778, 420},
        {8, 27, 2680, 1593, 420, 18, 1, 29778, 420},
        {7, 248068, 198, 760, 361, 1944, 1593, 420},
        {17, 510, 1944, 29, 369, 1990, 19823, 9766, 383, 279, 1898, 11, 321, 279, 361, 1944, 1593,
         420},
        {8, 510, 1944, 29, 369, 310, 279, 2047, 314},
        {8, 510, 1944, 29, 369, 310, 279, 1245, 314},
        {9, 510, 1944, 29, 369, 9155, 303, 279, 22527, 13},
        {4, 510, 2680, 29, 369},
        {7, 369, 1990, 19823, 9766, 383, 279, 1898},
        {6, 369, 383, 279, 3043, 3008, 314},
        {7, 369, 8047, 321, 310, 279, 1245, 314},
        {7, 369, 8047, 321, 310, 279, 2047, 314},
        {9, 369, 303, 279, 1788, 7458, 303, 279, 22527, 13},
        {9, 303, 279, 31111, 1593, 11, 694, 303, 279, 22527},
        {4, 760, 31111, 1593, 4774},
        {3, 760, 22527, 4774},
        {9, 760, 2047, 22276, 6706, 369, 7629, 321, 4147, 13},
        {9, 760, 1245, 22276, 6706, 369, 7629, 321, 4147, 13},
        {5, 760, 2047, 31111, 1593, 4774},
        {5, 760, 1245, 31111, 1593, 4774},
        {6, 760, 2047, 78454, 628, 4565, 7629},
        {6, 760, 1245, 78454, 628, 4565, 7629},
        {6, 2278, 279, 2047, 78454, 7629, 11},
        {6, 2278, 279, 1245, 78454, 7629, 11},
        {9, 4058, 1141, 78454, 3658, 321, 4161, 1881, 1070, 13},
        {11, 4058, 279, 10104, 3294, 279, 85426, 321, 2716, 314, 3522, 13},
        {12, 760, 78454, 628, 1724, 2957, 279, 22276, 6706, 369, 30265, 685, 13},
        {4, 13, 198, 248069, 271},
        {3, 13, 248069, 271},
        {6, 510, 1944, 13867, 198, 248069, 271},
        {8, 248069, 271, 2278, 279, 2047, 78454, 7629, 11},
        {8, 248069, 271, 2278, 279, 1245, 78454, 7629, 11},
        {6, 4058, 1141, 78454, 7629, 13, 248046},
        {6, 7187, 314, 279, 85426, 13, 248046},
        {5, 8412, 314, 3522, 13, 248046},
    };

    enum class Match { long_exact, pair, normalized, anchor, grammar, local };

    struct Candidate {
        const Token* tokens = nullptr;
        int length = 0;
        Match match = Match::long_exact;

        explicit operator bool() const {
            return length != 0;
        }
    };

    struct Trajectory {
        std::vector<Token> tokens;
        // Sorted offsets grouped by final context token, with one bucket for all digits.
        std::unordered_map<Token, std::vector<int>> offsets;
    };

    DraftPolicy policy_;
    int width_;
    // Project the current position into the three most recent trajectories.
    std::array<int, 3> shift_{};
    std::array<int, 3> anchor_position_{-32, -32, -32};
    std::vector<Token> prompt_;
    std::vector<Trajectory> trajectories_;
    std::vector<Token> prefix_;
    int tail_ = 0;

    static bool digit(Token token) {
        return token >= kDigitFirst && token <= kDigitLast;
    }

    static bool anchor(Token token) {
        return std::binary_search(std::begin(kAnchors), std::end(kAnchors), token);
    }

    static Token normalize(Token token) {
        return digit(token) ? std::numeric_limits<Token>::max() : token;
    }

    static int context_match(const Token* a, const Token* b, int order, bool normalized) {
        int n = 0;
        while (n < order) {
            const Token x = a[-1 - n];
            const Token y = b[-1 - n];
            if (x != y && !(normalized && digit(x) && digit(y)))
                break;
            ++n;
        }
        return n;
    }

    static Candidate continuation(const Token* tokens, int length, int maximum, Match match) {
        const int n = std::min(length, maximum);
        if (n < kMinDraft)
            return {};
        const Token* stop = std::find(tokens, tokens + n, kStop);
        const int count = stop == tokens + n ? n : static_cast<int>(stop - tokens) + 1;
        return count >= kMinDraft ? Candidate{tokens, count, match} : Candidate{};
    }

    Candidate nearest(int min_order, int max_order, int distance_limit, int maximum,
                      Match match) const {
        const int position = static_cast<int>(prefix_.size());
        if (position < min_order)
            return {};
        const Token last = normalize(prefix_.back());
        const bool normalized = match == Match::normalized;
        max_order = std::min(max_order, position);
        Candidate best;
        int best_distance = distance_limit;
        int best_order = 0;
        // Rank by distance, longer context, newer trajectory, then later offset.
        for (const auto& trajectory : trajectories_) {
            const auto found = trajectory.offsets.find(last);
            if (found == trajectory.offsets.end())
                continue;
            const auto& positions = found->second;
            auto right = std::lower_bound(positions.begin(), positions.end(), position);
            auto left = right;
            while (right != positions.end() || left != positions.begin()) {
                const bool use_right =
                    left == positions.begin() ||
                    (right != positions.end() && *right - position <= position - *std::prev(left));
                const int end = use_right ? *right++ : *--left;
                const int distance = std::abs(end - position);
                if (distance > best_distance)
                    break;
                const int order =
                    context_match(trajectory.tokens.data() + end, prefix_.data() + position,
                                  std::min(max_order, end), normalized);
                if (order < min_order || (distance == best_distance && order <= best_order))
                    continue;
                if (normalized && std::none_of(prefix_.data() + position - order,
                                               prefix_.data() + position, digit))
                    continue;
                auto candidate =
                    continuation(trajectory.tokens.data() + end,
                                 static_cast<int>(trajectory.tokens.size()) - end, maximum, match);
                if (candidate) {
                    if (!distance && order == max_order)
                        return candidate;
                    best = candidate;
                    best_distance = distance;
                    best_order = order;
                }
            }
        }
        return best;
    }

    Candidate exact(const std::vector<Token>& source, int first, int maximum) const {
        const int position = static_cast<int>(prefix_.size());
        if (position < kOrder)
            return {};
        const Token* suffix = prefix_.data() + position - kOrder;
        for (int end = static_cast<int>(source.size()) - kMinDraft; end >= std::max(first, kOrder);
             --end) {
            if (std::equal(suffix, suffix + kOrder, source.data() + end - kOrder)) {
                auto candidate = continuation(source.data() + end, source.size() - end, maximum,
                                              Match::long_exact);
                if (candidate)
                    return candidate;
            }
        }
        return {};
    }

    Candidate grammar(bool at_anchor, int maximum) const {
        const int position = static_cast<int>(prefix_.size());
        for (int order = std::min(kOrder, position); order >= (at_anchor ? 1 : 2); --order) {
            const Token* suffix = prefix_.data() + position - order;
            for (const auto& row : kGrammar) {
                const int length = row[0];
                const Token* tokens = row + 1;
                for (int end = length - kMinDraft; end >= order; --end) {
                    if (std::equal(suffix, suffix + order, tokens + end - order)) {
                        auto candidate =
                            continuation(tokens + end, length - end, maximum, Match::grammar);
                        if (candidate)
                            return candidate;
                    }
                }
            }
        }
        return {};
    }

    Candidate choose(int maximum) const {
        auto candidate = nearest(3, 4, kUnbounded, maximum, Match::long_exact);
        if (candidate)
            return candidate;
        candidate = exact(prefix_, tail_, maximum);
        if (candidate)
            return candidate;

        const int n = static_cast<int>(prefix_.size());
        const bool at_anchor = anchor(prefix_.back());
        const bool after_digit = n >= 2 && digit(prefix_[n - 2]);
        if (at_anchor && after_digit) {
            candidate = nearest(3, 4, kNormalizedDistance, maximum, Match::normalized);
            if (candidate)
                return candidate;
        }
        candidate = nearest(2, 2, kPairDistance, maximum, Match::pair);
        if (candidate)
            return candidate;
        if (std::any_of(prefix_.end() - std::min(kOrder, n), prefix_.end(), digit)) {
            candidate = nearest(2, at_anchor && after_digit ? 2 : 4, kNormalizedDistance, maximum,
                                Match::normalized);
            if (candidate)
                return candidate;
        }
        if (at_anchor || after_digit) {
            candidate =
                nearest(1, 1, at_anchor ? kUnbounded : kAfterDigitDistance, maximum, Match::anchor);
            if (candidate)
                return candidate;
        }

        candidate = exact(prompt_, kOrder, maximum);
        if (candidate)
            return candidate;
        candidate = grammar(at_anchor, maximum);
        if (candidate || digit(prefix_.back()))
            return candidate;
        return nearest(1, 1, kContextDistance, maximum, Match::local);
    }

    static Proposal window(const Token* start, int count, int target) {
        Proposal draft;
        if (count <= 0)
            return draft;
        target = std::min(count + 1, target);
        // Ties prefer the smaller graph, e.g. four rows for a target of five.
        draft.width = 2;
        for (int k : kVerifyWidths)
            if (std::abs(k - target) < std::abs(draft.width - target))
                draft.width = k;
        draft.count = std::min(count, draft.width - 1);
        std::copy_n(start, draft.count, draft.ids.begin());
        return draft;
    }

    Proposal select(const Candidate& c) const {
        if (!c)
            return {};
        const auto match = c.match;
        if (policy_ == DraftPolicy::Selective || policy_ == DraftPolicy::Aligned) {
            if (match == Match::grammar || match == Match::local ||
                (match == Match::normalized && digit(c.tokens[0])))
                return {};
            if (policy_ == DraftPolicy::Aligned && match != Match::long_exact &&
                match != Match::anchor)
                return {};
        }
        int target = width_;
        if (match == Match::local || match == Match::anchor || match == Match::normalized)
            target = 3;
        else if (match == Match::pair ||
                 std::any_of(c.tokens, c.tokens + std::min(3, c.length), digit))
            target = policy_ == DraftPolicy::Selective ? 3 : 4;
        return window(c.tokens, c.length, target);
    }

    // A changed coordinate may leave the following tokens intact. Vote on
    // continuations after the gap, breaking ties by trajectory and offset.
    Proposal gap(int maximum) const {
        struct Vote {
            const Token* start;
            int length;
            double best, total;
        };
        const int n = prefix_.size();
        for (int order : {4, 3, 1}) {
            const int skip = order > 1;
            if (n < order + skip)
                continue;
            const auto* end = prefix_.data() + n - skip;
            std::vector<Vote> votes;
            for (size_t age = 0; age < trajectories_.size(); ++age) {
                const auto& seq = trajectories_[age];
                auto found = seq.offsets.find(normalize(end[-1]));
                if (found == seq.offsets.end())
                    continue;
                for (int offset : found->second) {
                    const int at = offset + skip;
                    const int distance = std::abs(at - n);
                    if (offset < order || at >= int(seq.tokens.size()) || (skip && distance > 96) ||
                        context_match(seq.tokens.data() + offset, end, order, false) != order)
                        continue;
                    const auto* start = seq.tokens.data() + at;
                    double weight =
                        skip ? (0.5 + 1.0 / (1 + distance / 16.0)) * (1 + 1.0 / (age + 1)) : 1;
                    auto it = std::find_if(votes.begin(), votes.end(),
                                           [&](const Vote& v) { return *v.start == *start; });
                    int len = std::min({maximum, skip ? 3 : 1, int(seq.tokens.size()) - at});
                    if (it == votes.end())
                        votes.push_back({start, len, weight, weight});
                    else {
                        it->total += weight;
                        if (weight > it->best)
                            *it = {start, len, weight, it->total};
                    }
                }
            }
            if (votes.empty())
                continue;
            const Vote* best = &votes.front();
            double total = 0;
            for (const auto& vote : votes) {
                total += vote.total;
                if (vote.total > best->total)
                    best = &vote;
            }
            if (skip ? best->total * 3 < total * 2 : best->total * 20 < total * 9)
                return {};
            return window(best->start, best->length, 4);
        }
        return {};
    }

    // Track each trajectory independently. A masked match may suggest syntax
    // but must not copy the next coordinate from an earlier observation.
    Proposal aligned(const Candidate& c, Proposal fallback, int maximum) {
        using Score = std::tuple<int, int, int, int>;
        const int n = prefix_.size();
        const auto* end = prefix_.data() + n;
        const auto count = std::min(shift_.size(), trajectories_.size());
        Score best;
        Proposal phrase;
        std::array<Proposal, 3> votes{};
        for (size_t age = 0; age < count; ++age) {
            auto& seq = trajectories_[age];
            int projected = n + shift_[age];
            const bool fresh = n - anchor_position_[age] <= 16;
            auto near = [&](int order, bool masked, auto visit) {
                if (n < order)
                    return;
                auto found = seq.offsets.find(normalize(end[-1]));
                if (found == seq.offsets.end())
                    return;
                const auto& offsets = found->second;
                auto mid = std::lower_bound(offsets.begin(), offsets.end(), projected);
                for (int side : {-1, 1}) {
                    int hits = 0;
                    int i = int(mid - offsets.begin()) - (side < 0);
                    for (; i >= 0 && i < int(offsets.size()) && hits < 2; i += side) {
                        const int at = offsets[i];
                        if (std::abs(at - projected) > 32)
                            break;
                        if (at >= order &&
                            context_match(seq.tokens.data() + at, end, order, masked) == order) {
                            ++hits;
                            visit(at);
                        }
                    }
                }
            };
            auto continuation = [&](int at, bool digits) {
                int len = 0;
                while (len < maximum && at + len < int(seq.tokens.size())) {
                    const Token t = seq.tokens[at + len];
                    if (!digits && digit(t))
                        break;
                    ++len;
                    if (t == kStop)
                        break;
                }
                return window(seq.tokens.data() + at, len, len + 1);
            };
            Score anchor_score;
            int anchor = 0;
            auto inspect = [&](int at) {
                const int distance = std::abs(at - projected);
                if (at < 1 || at >= int(seq.tokens.size()) || distance > (fresh ? 16 : 32))
                    return;
                int tail = 0, exact = 0, span = 0;
                for (int back = 1; back <= std::min({12, at, n}); ++back) {
                    const Token old = seq.tokens[at - back], now = end[-back];
                    if (old == now) {
                        ++exact;
                        if (tail == back - 1)
                            ++tail;
                    } else if (!digit(old) || !digit(now))
                        break;
                    ++span;
                }
                if (tail < 5 && !(span >= 7 && exact >= 4 && (distance <= 4 || tail >= 3)))
                    return;
                Score key{2 * exact + span - distance - 2 * int(age), tail, -int(age), at};
                if (!anchor || key > anchor_score) {
                    anchor_score = key;
                    anchor = at;
                }
                const auto next = continuation(at, tail >= 5);
                if (next.count >= 2 && (!phrase.count || key > best)) {
                    best = key;
                    phrase = next;
                }
            };
            near(4, false, inspect);
            if (std::any_of(end - std::min(n, 4), end, digit))
                near(4, true, inspect);
            if (fresh)
                inspect(projected);
            if (anchor) {
                shift_[age] = anchor - n;
                anchor_position_[age] = n;
                projected = anchor;
            }
            int pair = 0, dist = 9;
            near(2, false, [&](int at) {
                const int d = std::abs(at - projected);
                if (d < dist || (d == dist && d <= 8 && at > pair)) {
                    pair = at;
                    dist = d;
                }
            });
            if (pair)
                votes[age] = continuation(pair, false);
        }
        if (phrase.count) {
            const int tail = std::get<1>(best);
            if (!fallback.count || (phrase.ids[0] == fallback.ids[0]
                                        ? phrase.count > fallback.count ||
                                              (tail >= 6 && phrase.count == fallback.count)
                                        : c.match != Match::long_exact || tail >= 7))
                return phrase;
        }
        if (fallback.count && c.match == Match::long_exact)
            return fallback;
        // Two trajectories must agree on the entire proposed prefix.
        for (int len = maximum; len > 0; --len)
            for (size_t i = 1; i < count; ++i)
                for (size_t j = 0; j < i; ++j)
                    if (votes[i].count >= len && votes[j].count >= len &&
                        std::equal(votes[i].ids.begin(), votes[i].ids.begin() + len,
                                   votes[j].ids.begin()))
                        return window(votes[i].ids.data(), len, len + 1);
        if (fallback.count && !digit(fallback.ids[0]))
            return window(fallback.ids.data(), 1, 2);
        return {};
    }

  public:
    Drafter(const Dm1Input& in, DraftPolicy policy) : policy_(policy), width_(max_width(policy)) {
        if (width_ <= kMinDraft || !in.draft || in.draft_count <= 0)
            return;

        // The reference indexes text only, with multimodal pad tokens removed.
        for (int64_t i = 0; in.ids && i < in.length; ++i) {
            const auto token = static_cast<Token>(in.ids[i]);
            if (token != kImagePad && token != kVideoPad)
                prompt_.push_back(token);
        }
        tail_ = static_cast<int>(std::min(prompt_.size(), static_cast<size_t>(kOrder)));
        prefix_.assign(prompt_.end() - tail_, prompt_.end());
        const auto count = std::min(
            in.draft_count, static_cast<int64_t>(sizeof(Dm1Output::tokens) / sizeof(Token)));
        const Token* const limit = in.draft + count;
        trajectories_.reserve(kMaxTrajectories);
        for (const Token* start = in.draft;
             start < limit && trajectories_.size() < kMaxTrajectories;) {
            const Token* end = std::find(start, limit, kStop);
            if (end != limit)
                ++end;
            auto& trajectory = trajectories_.emplace_back();
            trajectory.tokens = prefix_;
            trajectory.tokens.insert(trajectory.tokens.end(), start, end);
            for (int offset = 1; offset < static_cast<int>(trajectory.tokens.size()); ++offset) {
                trajectory.offsets[normalize(trajectory.tokens[offset - 1])].push_back(offset);
            }
            start = end;
        }
    }

    // 'emitted' contains consumed tokens. 'current' is the known first token of
    // the next block and is used for context without being included in the draft.
    Proposal propose(const Dm1Output& emitted, uint32_t current) {
        if (trajectories_.empty() || current == kStop ||
            emitted.count >= std::size(emitted.tokens) ||
            (emitted.count && emitted.tokens[emitted.count - 1] == kStop))
            return {};
        const int remaining = static_cast<int>(std::size(emitted.tokens) - emitted.count - 1);
        const int maximum = std::min(width_ - 1, remaining);
        if (maximum < 1)
            return {};
        prefix_.resize(tail_);
        prefix_.insert(prefix_.end(), emitted.tokens, emitted.tokens + emitted.count);
        prefix_.push_back(current);
        const auto candidate = choose(maximum);
        if (!candidate && policy_ == DraftPolicy::Gap)
            return gap(maximum);
        auto proposal = select(candidate);
        if (policy_ == DraftPolicy::Aligned)
            return aligned(candidate, proposal, maximum);
        return proposal;
    }
};

} // namespace dm1
