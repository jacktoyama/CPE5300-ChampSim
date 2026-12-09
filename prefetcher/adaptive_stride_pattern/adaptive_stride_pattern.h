#ifndef ADAPTIVE_STRIDE_PATTERN_H
#define ADAPTIVE_STRIDE_PATTERN_H

#include <array>
#include <cstdint>
#include <deque>
#include <optional>
#include <vector>

#include "address.h"
#include "champsim.h"
#include "modules.h"
#include "msl/lru_table.h"

struct adaptive_stride_pattern : public champsim::modules::prefetcher {
  using delta_type = champsim::block_number::difference_type;

  // Stride is the backup predictor.
  struct tracker_entry {
    champsim::address ip{};
    champsim::block_number last_cl_addr{};
    delta_type last_stride{};
    champsim::block_number last_pf{};

    auto index() const
    {
      using namespace champsim::data::data_literals;
      return ip.slice_upper<2_b>();
    }
    auto tag() const { return index(); }
  };

  // SPP-style history for each page.
  struct signature_entry {
    champsim::page_number page{};
    champsim::block_number last_line{};
    uint16_t signature = 0;
    uint8_t history_length = 0;

    auto index() const { return page; }
    auto tag() const { return page; }
  };

  struct delta_candidate {
    int16_t delta = 0;
    uint16_t count = 0;
  };

  struct pattern_entry {
    uint16_t signature = 0;
    uint16_t total = 0;
    std::array<delta_candidate, 4> candidates{};
  };

  struct pattern_prediction {
    delta_type delta = 0;
    uint32_t confidence = 0; // 0 to 100
  };

  // Save each target; the delta can change at every step.
  struct lookahead_entry {
    champsim::block_number target{};
    bool from_pattern = false;
  };

  struct pending_prefetch {
    champsim::block_number line{};
    uint64_t issued_tick = 0;
    bool late_counted = false;
  };

  struct recent_prefetch {
    champsim::block_number line{};
    uint64_t issued_tick = 0;
  };

  static constexpr std::size_t SIGNATURE_SETS = 32;
  static constexpr std::size_t SIGNATURE_WAYS = 4;
  static constexpr std::size_t PATTERN_ENTRIES = 512;
  static constexpr unsigned SIGNATURE_SHIFT = 3;
  static constexpr uint16_t SIGNATURE_MASK = 0x0fff;
  static constexpr delta_type MAX_DELTA = 63;
  static constexpr uint16_t PATTERN_COUNTER_MAX = 255;
  static constexpr uint16_t MIN_PATTERN_SAMPLES = 4;
  static constexpr uint32_t MIN_PATH_CONFIDENCE = 75;
  static constexpr uint32_t MAX_PATTERN_DEPTH = 32;

  static constexpr std::size_t TRACKER_SETS = 256;
  static constexpr std::size_t TRACKER_WAYS = 4;
  static constexpr std::size_t MAX_LOOKAHEADS = 8;
  static constexpr uint32_t MAX_REQUESTS_PER_ACCESS = 2;
  static constexpr std::size_t ISSUES_PER_CYCLE = 1;

  champsim::msl::lru_table<signature_entry> signature_table{SIGNATURE_SETS, SIGNATURE_WAYS};
  std::array<pattern_entry, PATTERN_ENTRIES> pattern_table{};
  champsim::msl::lru_table<tracker_entry> table{TRACKER_SETS, TRACKER_WAYS};
  std::deque<lookahead_entry> lookaheads;

  // V2's degree levels. Timing sets the lead.
  static constexpr std::array<uint32_t, 5> DEGREES{{1, 2, 2, 4, 4}};
  std::size_t cur_level = 1;
  uint32_t cur_distance = 4;
  static constexpr uint32_t MIN_DISTANCE = 2;
  static constexpr uint32_t MAX_DISTANCE = 32;
  static_assert(MAX_PATTERN_DEPTH >= MAX_DISTANCE);
  static constexpr uint32_t DISTANCE_STEP = 2;
  static constexpr uint64_t MIN_TIMING_SAMPLES = 64;
  static constexpr double HIGH_LATE_THRESH = 0.10;
  static constexpr double LOW_LATE_THRESH = 0.02;
  uint32_t low_late_periods = 0;
  static constexpr uint32_t LOW_LATE_PERIODS_REQUIRED = 3;

  // Keep a few probes during backoff.
  static constexpr uint32_t BAD_EVALUATIONS_REQUIRED = 3;
  static constexpr uint32_t PROBE_INTERVAL = 8;
  bool backoff_active = false;
  uint32_t bad_evaluations = 0;
  uint32_t probe_opportunities = 0;
  uint64_t feedback_useful = 0;
  uint64_t feedback_unused = 0;

  static constexpr uint64_t PERIOD = 2048;
  static constexpr uint64_t MIN_SAMPLES = 16;
  static constexpr double HIGH_THRESH = 0.65;
  static constexpr double LOW_THRESH = 0.30;
  uint64_t period_count = 0;
  uint64_t pf_issued = 0;
  uint64_t pf_useful = 0;
  uint64_t pf_unused = 0;
  uint64_t pf_late = 0;
  uint64_t pf_timely = 0;

  // Save timing samples across quiet periods.
  uint64_t timing_late = 0;
  uint64_t timing_timely = 0;
  uint64_t timing_useful = 0;
  uint64_t timing_unused = 0;

  static constexpr std::size_t MAX_PENDING = 128;
  static constexpr uint64_t PENDING_TIMEOUT = 4096;
  static constexpr std::size_t MAX_RECENT = 128;
  static constexpr uint64_t RECENT_WINDOW = 4096;
  std::deque<pending_prefetch> pending_prefetches;
  std::deque<recent_prefetch> recent_requests;
  // Track a filled line until use or eviction.
  std::vector<std::optional<champsim::block_number>> timely_candidates;
  uint64_t cache_tick = 0;

  // Debug counts.
  uint64_t tracking_expired = 0;
  uint64_t tracking_capacity_drops = 0;
  uint64_t suppressed_batches = 0;
  uint64_t duplicate_filtered = 0;
  uint64_t pattern_updates = 0;
  uint64_t pattern_queued = 0;
  uint64_t stride_queued = 0;
  uint64_t pattern_issued = 0;
  uint64_t stride_issued = 0;
  uint64_t confidence_stops = 0;
  uint32_t search_depth_max = 0;
  uint32_t queued_lead_max = 0;

  using champsim::modules::prefetcher::prefetcher;
  void prefetcher_initialize();
  uint32_t prefetcher_cache_operate(champsim::address addr, champsim::address ip, uint8_t cache_hit, bool useful_prefetch, access_type type,
                                  uint32_t metadata_in);
  void prefetcher_cycle_operate();
  uint32_t prefetcher_cache_fill(champsim::address addr, long set, long way, uint8_t prefetch, champsim::address evicted_addr, uint32_t metadata_in);

  uint16_t update_signature(uint16_t signature, delta_type delta) const;
  static std::size_t pattern_index(uint16_t signature);
  void train_pattern(uint16_t signature, delta_type delta);
  std::optional<pattern_prediction> predict_delta(uint16_t signature) const;
  uint32_t queue_pattern_predictions(champsim::block_number line, uint16_t signature, uint32_t budget);
  uint32_t queue_stride_predictions(champsim::block_number line, champsim::address ip, uint32_t budget);
  bool already_requested(champsim::block_number target) const;
  bool enqueue_target(champsim::block_number target, bool from_pattern);
  void end_period();
};

#endif
