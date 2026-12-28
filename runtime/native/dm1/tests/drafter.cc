#include "drafter.h"

#include <algorithm>
#include <initializer_list>
#include <stdexcept>

using namespace dm1;

namespace {
constexpr uint32_t stop = 248046;
static_assert(max_width(draft_policy("nvidia/h100", 1)) == 4);
static_assert(max_width(draft_policy("nvidia/h100", 2)) == 6);
static_assert(max_width(draft_policy("nvidia/pro6000", 2)) == 6);
static_assert(max_width(draft_policy("nvidia/pro6000", 4)) == 8);
static_assert(max_width(draft_policy("nvidia/pro6000", 8)) == 6);
static_assert(max_width(draft_policy("nvidia/rtx4090", 2)) == 8);

void expect(Proposal result, int width, std::initializer_list<uint32_t> ids) {
    if (result.width != width || result.count != int(ids.size()) ||
        !std::equal(ids.begin(), ids.end(), result.ids.begin()))
        throw std::runtime_error("unexpected speculative window");
}

Drafter make(DraftPolicy policy, std::initializer_list<uint32_t> ids) {
    int64_t prompt[] = {101, 102, 103, 104, 248056, 248057};
    Dm1Input in{};
    in.ids = prompt;
    in.length = std::size(prompt);
    in.draft = ids.begin();
    in.draft_count = ids.size();
    return Drafter(in, policy);
}
} // namespace

int main() {
    Dm1Output out{};
    auto adaptive = make(DraftPolicy::Adaptive, {51, 52, 53, 54, 55, 56, 57, stop});
    expect(adaptive.propose(out, 51), 8, {52, 53, 54, 55, 56, 57, stop});
    // A proposed digit shrinks the window. Selective K6 is stricter than K8.
    auto numeric = make(DraftPolicy::Adaptive, {51, 52, 15, 54, 55, stop});
    expect(numeric.propose(out, 51), 4, {52, 15, 54});
    auto selective = make(DraftPolicy::Selective, {51, 52, 15, 54, 55, stop});
    expect(selective.propose(out, 51), 3, {52, 15});
    auto tie = make(DraftPolicy::Adaptive, {51, 52, 53, 54, stop});
    expect(tie.propose(out, 51), 4, {52, 53, 54});
    auto gap = make(DraftPolicy::Gap, {51, 52, 53, stop});
    expect(gap.propose(out, 99), 4, {52, 53, stop});
    // No majority after a changed coordinate. Never choose by insertion order.
    auto split = make(DraftPolicy::Gap, {51, 52, 53, stop, 61, 62, 63, stop});
    expect(split.propose(out, 99), 0, {});
    // Two recent trajectories agree on one token after an exact pair.
    auto aligned = make(DraftPolicy::Aligned, {71, 81, 82, 91, 92, stop, 72, 81, 82, 91, 93, stop});
    out.tokens[out.count++] = 81;
    expect(aligned.propose(out, 82), 2, {91});
    expect(aligned.propose(out, stop), 0, {});
    out.tokens[out.count++] = stop;
    expect(aligned.propose(out, 51), 0, {});
    out.count = std::size(out.tokens) - 1;
    expect(adaptive.propose(out, 51), 0, {});
}
