#include "adaptive_stride.h"
#include "cache.h"
#include <algorithm>
#include <iostream>


uint32_t adaptive_stride::prefetcher_cache_operate(champsim::address addr, champsim::address ip, uint8_t cache_hit, bool useful_prefetch, access_type type,
                                             uint32_t metadata_in)
{
  if (type != access_type::LOAD)
    return metadata_in;
  
  
  champsim::block_number cl_addr{addr};
  champsim::block_number::difference_type stride = 0;

  if (useful_prefetch) {
    auto found = 
      std::find(unused_lines.begin(), unused_lines.end(), cl_addr);

    if (found != unused_lines.end()) {
      ++pf_useful;
      found->reset();
    }
  }


  if (++period_count >= PERIOD)
    end_period();

  auto found = table.check_hit({ip, cl_addr, stride});

  // Found this IP.
  if (found.has_value()) {
    stride = champsim::offset(found->last_cl_addr, cl_addr);

    // Start after the same nonzero stride repeats.
    if (stride != 0 && stride == found->last_stride)
      active_lookahead = {champsim::address{cl_addr}, stride, cur_degree};
  }

  // Save the new history.
  table.fill({ip, cl_addr, stride});

  return metadata_in;
}

void adaptive_stride::prefetcher_cycle_operate()
{
  // Send the next target.
  if (active_lookahead.has_value()) {
    auto [old_pf_address, stride, degree] = active_lookahead.value();
    assert(degree > 0);

    champsim::address pf_address{champsim::block_number{old_pf_address} + stride};

    // Check the page before sending it.
    if (intern_->virtual_prefetch || champsim::page_number{pf_address} == champsim::page_number{old_pf_address}) {
      // Fill here if MSHRs have room.
      const bool mshr_under_light_load = intern_->get_mshr_occupancy_ratio() < 0.5;
      const bool success = prefetch_line(pf_address, mshr_under_light_load, 0);
      if (success) {
        ++pf_issued;
        active_lookahead = {pf_address, stride, degree - 1};
      }
      // Queue full? Try next cycle.
      if (active_lookahead->degree == 0) {
        active_lookahead.reset();
      }
    } else {
      active_lookahead.reset();
    }
  }
}

uint32_t adaptive_stride::prefetcher_cache_fill(champsim::address addr, long set, long way, uint8_t prefetch, champsim::address evicted_addr, uint32_t metadata_in)
{
  if (way < 0 || way >= intern_->NUM_WAY)
    return metadata_in;

  auto& tracked = unused_lines.at(set * intern_->NUM_WAY + way);

  // The old prefetch went unused.
  if (tracked.has_value())
    ++pf_unused;

  // Track the new line.
  tracked.reset();
  if (prefetch)
    tracked = champsim::block_number{addr};

  return metadata_in;
}

void adaptive_stride::end_period()
{

  const auto resolved = pf_useful + pf_unused;
  // Test output: save the old degree.
  const int old_degree = cur_degree;

  if (resolved >= MIN_SAMPLES) {
    // Adjust how much we prefetch once there are enough samples.
    double accuracy = static_cast<double>(pf_useful) / resolved;

    if (accuracy > HIGH_THRESH && cur_degree < MAX_DEGREE)
      ++cur_degree;
    else if (accuracy < LOW_THRESH && cur_degree > MIN_DEGREE)
      --cur_degree; 

    // Test output: lines still waiting for a use or eviction.
    const auto pending = std::count_if(
        unused_lines.begin(), unused_lines.end(),
        [](const auto& entry) { return entry.has_value(); });
  
    // Test output. Turn off for long runs.
    std::cout << "ADAPT useful=" << pf_useful << " unused=" << pf_unused
              << " accuracy=" << accuracy << " degree=" << old_degree
              << "->" << cur_degree << " pending=" << pending << '\n';

    pf_unused = 0;
    pf_useful = 0;
  } else {
    // Test output: not enough samples yet.
    std::cout << "ADAPT insufficient outcomes: " << resolved << '\n';
  }

  
  period_count = 0;
}

void adaptive_stride::prefetcher_initialize()
{
  unused_lines.resize(intern_->NUM_SET * intern_->NUM_WAY);
}
