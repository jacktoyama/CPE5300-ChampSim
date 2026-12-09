#include <catch.hpp>

#include "../../../prefetcher/adaptive_stride_pattern/adaptive_stride_pattern.h"
#include "cache.h"
#include "defaults.hpp"

namespace
{
using predictor = adaptive_stride_pattern;

struct pattern_fixture {
  champsim::channel lower;
  CACHE cache{champsim::cache_builder{champsim::defaults::default_l2c}.name("pattern-test").sets(64).mshr_size(16).lower_level(&lower)};
  predictor pref{&cache};

  pattern_fixture() { pref.prefetcher_initialize(); }
};

auto block(uint64_t number) { return champsim::block_number{champsim::address{number * BLOCK_SIZE}}; }

void seed(predictor& pref, uint16_t signature, int16_t delta, uint16_t count = 10, uint16_t total = 10)
{
  auto& entry = pref.pattern_table[pref.pattern_index(signature)];
  entry = predictor::pattern_entry{};
  entry.signature = signature;
  entry.total = total;
  entry.candidates[0] = {delta, count};
}
} // namespace

TEST_CASE("Pattern signatures keep direction and ignore repeated lines", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  REQUIRE(pref.update_signature(0, 2) != pref.update_signature(0, -2));
  REQUIRE(pref.update_signature(123, 0) == 123);
  REQUIRE(pref.update_signature(123, 64) == 0);
  REQUIRE(pref.update_signature(4095, -63) <= predictor::SIGNATURE_MASK);
}

TEST_CASE("Pattern lookup needs samples, confidence, and the right tag", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  for (int i = 0; i < 3; ++i)
    pref.train_pattern(1, 2);
  REQUIRE_FALSE(pref.predict_delta(1).has_value());
  pref.train_pattern(1, 2);
  REQUIRE(pref.predict_delta(1)->delta == 2);
  for (int i = 0; i < 4; ++i)
    pref.train_pattern(1, 5);
  REQUIRE_FALSE(pref.predict_delta(1).has_value());

  uint16_t collision = 2;
  while (pref.pattern_index(collision) != pref.pattern_index(1))
    ++collision;
  REQUIRE(collision <= predictor::SIGNATURE_MASK);
  for (int i = 0; i < 4; ++i)
    pref.train_pattern(collision, -2);
  REQUIRE_FALSE(pref.predict_delta(1).has_value());
  REQUIRE(pref.predict_delta(collision)->delta == -2);
}

TEST_CASE("Pattern counters stay bounded after long training", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  for (int i = 0; i < 10000; ++i)
    pref.train_pattern(1, i % 5 + 1);
  const auto& entry = pref.pattern_table[pref.pattern_index(1)];
  unsigned sum = 0;
  for (const auto& candidate : entry.candidates)
    sum += candidate.count;
  REQUIRE(entry.total <= predictor::PATTERN_COUNTER_MAX);
  REQUIRE(sum <= entry.total);
}

TEST_CASE("Page history learns alternating deltas and shares the request cap", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  const champsim::address ip{0x100};
  for (uint64_t page = 0; page < 12; ++page) {
    for (uint64_t offset : {4, 6, 11, 13, 18, 20, 25, 27, 32}) {
      f.pref.lookaheads.clear();
      const auto queued_before = f.pref.pattern_queued + f.pref.stride_queued;
      const auto address = champsim::address{block(page * 64 + offset)};
      REQUIRE(f.pref.prefetcher_cache_operate(address, ip, true, false, access_type::LOAD, 17) == 17);
      REQUIRE(f.pref.pattern_queued + f.pref.stride_queued - queued_before <= predictor::MAX_REQUESTS_PER_ACCESS);
    }
  }
  REQUIRE(f.pref.lookaheads.size() == 2);
  REQUIRE(f.pref.lookaheads[0].target == block(11 * 64 + 41));
  REQUIRE(f.pref.lookaheads[1].target == block(11 * 64 + 46));
  REQUIRE(f.pref.lookaheads[0].from_pattern);
  REQUIRE(f.pref.lookaheads[1].from_pattern);

  f.pref.lookaheads.clear();
  const auto updates = f.pref.pattern_updates;
  f.pref.prefetcher_cache_operate(champsim::address{block(11 * 64 + 32)}, ip, true, false, access_type::LOAD, 0);
  REQUIRE(f.pref.pattern_updates == updates);
  REQUIRE(f.pref.lookaheads.empty());
}

TEST_CASE("Pattern lookahead uses path confidence without training guesses", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  seed(pref, 1, 2, 8, 10);
  const auto next_signature = pref.update_signature(1, 2);
  seed(pref, next_signature, 5, 8, 10);
  REQUIRE(pref.queue_pattern_predictions(block(4), 1, 2) == 1);
  REQUIRE(pref.lookaheads.front().target == block(6));
  REQUIRE(pref.pattern_table[pref.pattern_index(1)].total == 10);
  REQUIRE(pref.pattern_table[pref.pattern_index(next_signature)].total == 10);
}

TEST_CASE("Pattern targets stay inside their page", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  seed(pref, 1, 2);
  REQUIRE(pref.queue_pattern_predictions(block(63), 1, 2) == 0);
  seed(pref, 1, -2);
  REQUIRE(pref.queue_pattern_predictions(block(64), 1, 2) == 0);
  REQUIRE(pref.lookaheads.empty());
}

TEST_CASE("Stride fallback still works when the pattern is cold", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  for (uint64_t line : {4, 6, 8})
    f.pref.prefetcher_cache_operate(champsim::address{block(line)}, champsim::address{0x100}, true, false, access_type::LOAD, 0);
  REQUIRE(f.pref.pattern_queued == 0);
  REQUIRE(f.pref.lookaheads.size() == 2);
  REQUIRE(f.pref.lookaheads[0].target == block(10));
  REQUIRE(f.pref.lookaheads[1].target == block(12));
  REQUIRE_FALSE(f.pref.lookaheads[0].from_pattern);

  auto before = f.pref.lookaheads.size();
  f.pref.prefetcher_cache_operate(champsim::address{block(14)}, champsim::address{0x100}, false, false, access_type::PREFETCH, 0);
  REQUIRE(f.pref.lookaheads.size() == before);
}

TEST_CASE("Both predictors filter queued, pending, and recent targets", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  REQUIRE(pref.enqueue_target(block(10), true));
  REQUIRE_FALSE(pref.enqueue_target(block(10), false));
  pref.pending_prefetches.push_back({block(11), 0, false});
  REQUIRE_FALSE(pref.enqueue_target(block(11), true));
  pref.recent_requests.push_back({block(12), 0});
  REQUIRE_FALSE(pref.enqueue_target(block(12), true));
  pref.cache_tick = predictor::RECENT_WINDOW;
  REQUIRE(pref.enqueue_target(block(12), true));
}

TEST_CASE("The target queue is bounded and backoff still leaves probes", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  pref.backoff_active = true;
  int accepted = 0;
  for (uint64_t line = 0; line < 16; ++line)
    accepted += pref.enqueue_target(block(line), true);
  REQUIRE(accepted == 2);
  REQUIRE(pref.suppressed_batches == 14);
  pref.backoff_active = false;
  for (uint64_t line = 20; line < 40; ++line)
    pref.enqueue_target(block(line), false);
  REQUIRE(pref.lookaheads.size() == predictor::MAX_LOOKAHEADS);
}

TEST_CASE("The pattern queue issues at most one target per cycle", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  REQUIRE(f.pref.enqueue_target(block(4), true));
  REQUIRE(f.pref.enqueue_target(block(6), false));
  f.pref.prefetcher_cycle_operate();
  REQUIRE(f.cache.sim_stats.pf_issued == 1);
  REQUIRE(f.pref.lookaheads.size() == 1);
  REQUIRE(f.pref.pattern_issued == 1);
  REQUIRE(f.pref.recent_requests.size() == 1);
  f.pref.prefetcher_cycle_operate();
  REQUIRE(f.cache.sim_stats.pf_issued == 2);
  REQUIRE(f.pref.stride_issued == 1);
}

TEST_CASE("A full prefetch queue retries without counting a request twice", "[adaptive-stride-pattern]")
{
  champsim::channel lower;
  CACHE cache{champsim::cache_builder{champsim::defaults::default_l2c}.sets(64).mshr_size(16).lower_level(&lower).pq_size(0)};
  predictor pref{&cache};
  pref.prefetcher_initialize();
  REQUIRE(pref.enqueue_target(block(4), true));
  pref.prefetcher_cycle_operate();
  pref.prefetcher_cycle_operate();
  REQUIRE(pref.lookaheads.size() == 1);
  REQUIRE(pref.pf_issued == 0);
  REQUIRE(pref.recent_requests.empty());
}

TEST_CASE("Late predictions do not get a timely reward after filling", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  const auto address = champsim::address{block(4)};
  REQUIRE(f.pref.enqueue_target(block(4), true));
  f.pref.prefetcher_cycle_operate();
  for (int i = 0; i < 2; ++i)
    f.pref.prefetcher_cache_operate(address, champsim::address{0x100}, false, false, access_type::LOAD, 0);
  REQUIRE(f.pref.pf_late == 1);
  REQUIRE(f.pref.pf_useful == 1);
  f.pref.prefetcher_cache_fill(address, 0, 0, true, {}, 0);
  REQUIRE(f.pref.pending_prefetches.empty());
  REQUIRE_FALSE(f.pref.timely_candidates[0].has_value());
  f.pref.prefetcher_cache_operate(address, champsim::address{0x100}, true, true, access_type::LOAD, 0);
  REQUIRE(f.pref.pf_timely == 0);
  REQUIRE(f.pref.pf_useful == 1);
  f.pref.prefetcher_cache_fill(champsim::address{block(8)}, 0, 0, false, address, 0);
  REQUIRE(f.pref.pf_unused == 0);
}

TEST_CASE("Sparse timing and backoff can still recover in the pattern version", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  f.pref.cur_distance = 32;
  for (int period = 0; period < 12; ++period) {
    f.pref.pf_timely = 16;
    f.pref.pf_issued = 16;
    f.pref.pf_useful = 16;
    f.pref.pf_unused = 16;
    f.pref.end_period();
  }
  REQUIRE(f.pref.cur_distance == 30);

  f.pref.cur_level = 0;
  for (int period = 0; period < 3; ++period) {
    f.pref.pf_issued = 32;
    f.pref.pf_useful = 2;
    f.pref.pf_unused = 30;
    f.pref.end_period();
  }
  REQUIRE(f.pref.backoff_active);
  for (int period = 0; period < 4; ++period) {
    f.pref.pf_issued = 4;
    f.pref.pf_useful = 4;
    f.pref.end_period();
  }
  REQUIRE_FALSE(f.pref.backoff_active);
  REQUIRE(f.pref.cur_level == 1);
}

TEST_CASE("Distance changes target lead without increasing the request budget", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  uint16_t signature = 0;
  for (int i = 0; i < 8; ++i)
    signature = pref.update_signature(signature, 1);
  seed(pref, signature, 1);

  pref.cur_distance = 12;
  REQUIRE(pref.queue_pattern_predictions(block(4), signature, 2) == 2);
  REQUIRE(pref.lookaheads[0].target == block(15));
  REQUIRE(pref.lookaheads[1].target == block(16));
  REQUIRE(pref.search_depth_max == 12);
  REQUIRE(pref.queued_lead_max == 12);

  pref.lookaheads.clear();
  pref.cur_distance = 24;
  REQUIRE(pref.queue_pattern_predictions(block(4), signature, 2) == 2);
  REQUIRE(pref.lookaheads[0].target == block(27));
  REQUIRE(pref.lookaheads[1].target == block(28));
  REQUIRE(pref.search_depth_max == 24);
  REQUIRE(pref.queued_lead_max == 24);

  pref.lookaheads.clear();
  REQUIRE(pref.queue_pattern_predictions(block(4), signature, 1) == 1);
  REQUIRE(pref.lookaheads.front().target == block(28));
}

TEST_CASE("Long searches stop at page edges and skip duplicate far targets", "[adaptive-stride-pattern]")
{
  predictor pref{nullptr};
  uint16_t signature = 0;
  for (int i = 0; i < 8; ++i)
    signature = pref.update_signature(signature, 1);
  seed(pref, signature, 1);
  pref.cur_distance = 32;
  REQUIRE(pref.queue_pattern_predictions(block(60), signature, 2) == 2);
  REQUIRE(pref.lookaheads[0].target == block(62));
  REQUIRE(pref.lookaheads[1].target == block(63));

  pref.lookaheads.clear();
  pref.cur_distance = 12;
  pref.recent_requests.push_back({block(16), 0});
  REQUIRE(pref.queue_pattern_predictions(block(4), signature, 2) == 2);
  REQUIRE(pref.lookaheads[0].target == block(14));
  REQUIRE(pref.lookaheads[1].target == block(15));
}

TEST_CASE("A timely request gets one useful outcome and no unused penalty", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  const auto address = champsim::address{block(4)};
  REQUIRE(f.pref.enqueue_target(block(4), true));
  f.pref.prefetcher_cycle_operate();
  f.pref.prefetcher_cache_fill(address, 0, 0, true, {}, 0);
  for (int i = 0; i < 2; ++i)
    f.pref.prefetcher_cache_operate(address, champsim::address{0x100}, true, true, access_type::LOAD, 0);
  REQUIRE(f.pref.pf_timely == 1);
  REQUIRE(f.pref.pf_useful == 1);
  f.pref.prefetcher_cache_fill(champsim::address{block(8)}, 0, 0, false, address, 0);
  REQUIRE(f.pref.pf_unused == 0);
}

TEST_CASE("An unconsumed prefetch gets one unused outcome on replacement", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  const auto address = champsim::address{block(4)};
  REQUIRE(f.pref.enqueue_target(block(4), true));
  f.pref.prefetcher_cycle_operate();
  f.pref.prefetcher_cache_fill(address, 0, 0, true, {}, 0);
  f.pref.prefetcher_cache_fill(champsim::address{block(8)}, 0, 0, false, address, 0);
  REQUIRE(f.pref.pf_unused == 1);
  f.pref.prefetcher_cache_fill(champsim::address{block(12)}, 0, 0, false, champsim::address{block(8)}, 0);
  REQUIRE(f.pref.pf_unused == 1);
  REQUIRE(f.pref.pf_useful == 0);
}

TEST_CASE("A late request keeps its credit across period boundaries", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  const auto address = champsim::address{block(4)};
  REQUIRE(f.pref.enqueue_target(block(4), true));
  f.pref.prefetcher_cycle_operate();
  f.pref.prefetcher_cache_operate(address, champsim::address{0x100}, false, false, access_type::LOAD, 0);
  f.pref.end_period();
  REQUIRE(f.pref.feedback_useful == 1);
  REQUIRE(f.pref.pending_prefetches.front().late_counted);
  f.pref.prefetcher_cache_fill(address, 0, 0, true, {}, 0);
  f.pref.prefetcher_cache_operate(address, champsim::address{0x100}, true, true, access_type::LOAD, 0);
  f.pref.end_period();
  REQUIRE(f.pref.feedback_useful == 1);
  REQUIRE(f.pref.feedback_unused == 0);
}

TEST_CASE("Correct late requests increase lead instead of causing backoff", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  f.pref.cur_level = 0;
  for (int period = 0; period < 4; ++period) {
    f.pref.pf_issued = 16;
    f.pref.pf_useful = 16;
    f.pref.pf_late = 16;
    f.pref.end_period();
    REQUIRE_FALSE(f.pref.backoff_active);
  }
  REQUIRE(f.pref.cur_distance == 6);
  REQUIRE(f.pref.cur_level > 0);
}

TEST_CASE("Waiting requests do not count as failed predictions", "[adaptive-stride-pattern]")
{
  pattern_fixture f;
  f.pref.cur_level = 0;
  for (int period = 0; period < 4; ++period) {
    f.pref.pf_issued = 100;
    f.pref.end_period();
  }
  REQUIRE_FALSE(f.pref.backoff_active);
  REQUIRE(f.pref.bad_evaluations == 0);
  REQUIRE(f.pref.feedback_useful == 0);
  REQUIRE(f.pref.feedback_unused == 0);
}
