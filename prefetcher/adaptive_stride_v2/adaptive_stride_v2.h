#ifndef ADAPTIVE_STRIDE_V2_H
#define ADAPTIVE_STRIDE_V2_H

#include <cstdint>
#include <optional>
#include <deque>

#include "address.h"
#include "champsim.h"
#include "modules.h"
#include "msl/lru_table.h"

struct adaptive_stride_v2 : public champsim::modules::prefetcher {
  struct tracker_entry {
    champsim::address ip{};                                // the IP we're tracking
    champsim::block_number last_cl_addr{};                 // the last address accessed by this IP
    champsim::block_number::difference_type last_stride{}; // the stride between the last two addresses accessed by this IP
    champsim::block_number last_pf{}; // Last prefetched line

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

  struct aggressiveness { uint32_t distance; uint32_t degree; };
  static constexpr std::array<aggressiveness, 5> LEVELS{{{2, 1}, {4, 2}, {8, 2}, {12, 4}, {16, 4}}};
  static constexpr std::size_t MAX_LOOKAHEADS = 8;
  static constexpr std::size_t ISSUES_PER_CYCLE = 1;

  std::size_t cur_level = 1;
  std::deque<lookahead_entry> lookaheads;

  bool enqueue_lookahead(champsim::block_number start, champsim::block_number::difference_type stride, uint32_t count);

  constexpr static std::size_t TRACKER_SETS = 256;
  constexpr static std::size_t TRACKER_WAYS = 4;
  constexpr static int PREFETCH_DEGREE = 3;

  champsim::msl::lru_table<tracker_entry> table{TRACKER_SETS, TRACKER_WAYS};

  //----------ADDED state for adpative strides----------------------------------

  //
  static constexpr uint64_t PERIOD = 2048; // Observation window size
  static constexpr uint64_t MIN_SAMPLES = 16;
  static constexpr double HIGH_THRESH = 0.65;
  static constexpr double LOW_THRESH = 0.30;
  
  uint64_t pf_issued = 0; // Number of prefetches
  uint64_t pf_useful = 0; // Successful prefetches
  uint64_t period_count = 0; // Count for period of observation

  void end_period();

public:
  using champsim::modules::prefetcher::prefetcher;

  uint32_t prefetcher_cache_operate(champsim::address addr, champsim::address ip, uint8_t cache_hit, bool useful_prefetch, access_type type,
                                    uint32_t metadata_in);
  uint32_t prefetcher_cache_fill(champsim::address addr, long set, long way, uint8_t prefetch, champsim::address evicted_addr, uint32_t metadata_in);
  void prefetcher_cycle_operate();
};

#endif
