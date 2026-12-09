#ifndef ADAPTIVE_STRIDE_TIMELINESS_CONTROL_H
#define ADAPTIVE_STRIDE_TIMELINESS_CONTROL_H

#include <array>
#include <cstdint>
#include <optional>
#include <deque>
#include <vector>

#include "address.h"
#include "champsim.h"
#include "modules.h"
#include "msl/lru_table.h"

struct adaptive_stride_timeliness_control : public champsim::modules::prefetcher {
  struct tracker_entry {
    champsim::address ip{};                                // This instruction.
    champsim::block_number last_cl_addr{};                 // Its last cache line.
    champsim::block_number::difference_type last_stride{}; // Its last stride.
    champsim::block_number last_pf{}; // Farthest line queued.

    auto index() const
    {
      using namespace champsim::data::data_literals;
      return ip.slice_upper<2_b>();
    }
    auto tag() const
    {
      using namespace champsim::data::data_literals;
      return ip.slice_upper<2_b>();
    }
  };

  struct lookahead_entry {
    champsim::address next;
    champsim::block_number::difference_type stride;
    uint32_t remaining;
  };

  struct pending_prefetch {
    champsim::block_number line{};
    uint64_t issued_tick = 0;
    bool late_counted = false;
  };

  struct aggressiveness { uint32_t distance; uint32_t degree; };
  static constexpr std::array<aggressiveness, 5> LEVELS{{{2, 1}, {4, 2}, {8, 2}, {12, 4}, {16, 4}}};
  static constexpr std::size_t MAX_LOOKAHEADS = 8;
  static constexpr std::size_t ISSUES_PER_CYCLE = 1;

  std::size_t cur_level = 1;

  // Timing controls distance, separate from degree.
  uint32_t cur_distance = 4;

  static constexpr uint32_t MIN_DISTANCE = 2;
  static constexpr uint32_t MAX_DISTANCE = 32;
  static constexpr uint32_t DISTANCE_STEP = 2;

  static constexpr uint64_t MIN_TIMING_SAMPLES = 64;
  static constexpr double HIGH_LATE_THRESH = 0.10;
  static constexpr double LOW_LATE_THRESH = 0.02;

  uint32_t low_late_periods = 0;
  static constexpr uint32_t LOW_LATE_PERIODS_REQUIRED = 3;

  // At degree 1, back off but keep a few probes.
  static constexpr uint32_t BAD_EVALUATIONS_REQUIRED = 3;
  static constexpr uint32_t PROBE_INTERVAL = 8;
  bool backoff_active = false;
  uint32_t bad_evaluations = 0;
  uint32_t probe_opportunities = 0;
  uint64_t recovery_issued = 0;
  uint64_t recovery_useful = 0;
  uint64_t suppressed_batches = 0;

  // Keep timing samples across periods.
  uint64_t timing_late = 0;
  uint64_t timing_timely = 0;
  uint64_t timing_issued = 0;
  uint64_t timing_useful = 0;
  
  std::deque<lookahead_entry> lookaheads;

  bool enqueue_lookahead(champsim::block_number start, champsim::block_number::difference_type stride, uint32_t count);

  constexpr static std::size_t TRACKER_SETS = 256;
  constexpr static std::size_t TRACKER_WAYS = 4;
  constexpr static int PREFETCH_DEGREE = 3;

  champsim::msl::lru_table<tracker_entry> table{TRACKER_SETS, TRACKER_WAYS};

  // Adaptive settings.

  static constexpr uint64_t PERIOD = 2048; // Accesses per period.
  static constexpr uint64_t MIN_SAMPLES = 16;
  static constexpr double HIGH_THRESH = 0.65;
  static constexpr double LOW_THRESH = 0.30;
  
  uint64_t pf_issued = 0; // Requests accepted.
  uint64_t pf_useful = 0; // Useful hits.
  uint64_t period_count = 0; // Accesses this period.

  static constexpr std::size_t MAX_PENDING = 128;

  // Timeout in cache cycles.
  static constexpr uint64_t PENDING_TIMEOUT = 4096;

  // Timing counts.
  std::deque<pending_prefetch> pending_prefetches;

  // Filled lines that might earn a timely hit.
  std::vector<std::optional<champsim::block_number>> timely_candidates;

  uint64_t cache_tick = 0;
  uint64_t pf_late = 0;
  uint64_t pf_timely = 0;
  uint64_t tracking_expired = 0;
  uint64_t tracking_capacity_drops = 0;

  void end_period();

public:
  using champsim::modules::prefetcher::prefetcher;

  uint32_t prefetcher_cache_operate(champsim::address addr, champsim::address ip, uint8_t cache_hit, bool useful_prefetch, access_type type,
                                    uint32_t metadata_in);
                                    
  uint32_t prefetcher_cache_fill(champsim::address addr, long set, long way, uint8_t prefetch, champsim::address evicted_addr, uint32_t metadata_in);
  void prefetcher_cycle_operate();

  void prefetcher_initialize();
};

#endif
