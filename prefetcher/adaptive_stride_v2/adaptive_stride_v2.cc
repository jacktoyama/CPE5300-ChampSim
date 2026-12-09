#include "adaptive_stride_v2.h"

#include <algorithm>

#include "cache.h"

namespace
{
  using diff_t = champsim::block_number::difference_type; // Short name for line offsets.
}

// Add a batch to the queue.
bool adaptive_stride_v2::enqueue_lookahead(champsim::block_number start, champsim::block_number::difference_type stride, uint32_t count)
{
  if (lookaheads.size() >= MAX_LOOKAHEADS)
    return false;
  lookaheads.push_back({champsim::address{start}, stride, count});
  return true;
}


uint32_t adaptive_stride_v2::prefetcher_cache_operate(champsim::address addr, champsim::address ip, uint8_t cache_hit, bool useful_prefetch, access_type type,
                                             uint32_t metadata_in)
{
  champsim::block_number cl_addr{addr};
  diff_t stride = 0;

  champsim::block_number new_last_pf = cl_addr;

  if (useful_prefetch)
    ++pf_useful;
  if (++period_count >= PERIOD)
    end_period();

  // Distance is the target lead; degree is the batch size.
  const diff_t distance = LEVELS[cur_level].distance;
  const diff_t degree = LEVELS[cur_level].degree;

  auto found = table.check_hit({ip, cl_addr, stride, cl_addr});

  // Found this IP.
  if (found.has_value()) {
    stride = champsim::offset(found->last_cl_addr, cl_addr);

    // Start after the same nonzero stride repeats.
    if (stride != 0 && stride == found->last_stride) {
      // See how far ahead we already are.
      const diff_t ahead = champsim::offset(cl_addr, found->last_pf);
      // The old target must still be ahead on this stride.
      const bool frontier_valid = (ahead % stride == 0) && (ahead / stride > 0);
      // Otherwise start from this load.
      const diff_t steps_ahead = frontier_valid ? (ahead / stride) : 0;

      // Keep the old target.
      if (frontier_valid)
        new_last_pf = found->last_pf;

      // Extend the lead if needed.
      if (steps_ahead < distance) {
        const champsim::block_number start = frontier_valid ? found->last_pf : cl_addr;
        diff_t count = std::min(degree, distance - steps_ahead);

        // Stay on this page.
        if (!intern_->virtual_prefetch) {
          diff_t in_page = 0;
          while (in_page < count && champsim::page_number{champsim::address{start + stride * (in_page + 1)}} == champsim::page_number{champsim::address{start}})
            ++in_page;
          count = in_page;
        }

        // Queue the batch and save its last target.
        if (count > 0 && enqueue_lookahead(start, stride, static_cast<uint32_t>(count)))
          new_last_pf = start + stride * count;
      }
    }
  }

  // Save the new history.
  table.fill({ip, cl_addr, stride, new_last_pf});

  return metadata_in;
}

void adaptive_stride_v2::prefetcher_cycle_operate()
{
  // Nothing queued yet.
  if (lookaheads.empty())
    return;

  const bool mshr_under_light_load = intern_->get_mshr_occupancy_ratio() < 0.5;

  // Take turns between streams.
  std::size_t issued = 0;
  std::size_t visited = 0;
  const std::size_t n = lookaheads.size();

  // Try the next stream.
  while (!lookaheads.empty() && issued < ISSUES_PER_CYCLE && visited < n) {
    auto la = lookaheads.front();
    lookaheads.pop_front();
    ++visited;

    assert(la.remaining > 0);
    champsim::address pf_address{champsim::block_number{la.next} + la.stride};

    if (intern_->virtual_prefetch || champsim::page_number{pf_address} != champsim::page_number{la.next}) 
     continue;

    if (prefetch_line(pf_address, mshr_under_light_load, 0)) {
      ++pf_issued;
      ++issued;
      la.next = pf_address;
      if (--la.remaining > 0)
        lookaheads.push_back(la);
    } else {
      lookaheads.push_front(la);
      break;
    }
  }
}

uint32_t adaptive_stride_v2::prefetcher_cache_fill(champsim::address addr, long set, long way, uint8_t prefetch, champsim::address evicted_addr, uint32_t metadata_in)
{
  return metadata_in;
}

void adaptive_stride_v2::end_period()
{
  if (pf_issued >= MIN_SAMPLES) {
    // Adjust how much we prefetch once there are enough samples.
    double accuracy = double(pf_useful) / double(pf_issued);

    if (accuracy > HIGH_THRESH && cur_level + 1 < LEVELS.size())
      ++cur_level;
    else if (accuracy < LOW_THRESH && cur_level > 0)
      --cur_level; 
  }

  // Start a new period.
  pf_issued = 0;
  pf_useful = 0;
  period_count = 0;
}