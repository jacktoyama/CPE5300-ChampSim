#include "adaptive_stride_timeliness.h"

#include <algorithm>
#include <iostream>

#include "cache.h"

namespace
{
  using diff_t = champsim::block_number::difference_type; // Short name for line offsets.
}

// Add a batch to the queue.
bool adaptive_stride_timeliness::enqueue_lookahead(champsim::block_number start, champsim::block_number::difference_type stride, uint32_t count)
{
  if (lookaheads.size() >= MAX_LOOKAHEADS)
    return false;
  lookaheads.push_back({champsim::address{start}, stride, count});
  return true;
}


uint32_t adaptive_stride_timeliness::prefetcher_cache_operate(champsim::address addr, champsim::address ip, uint8_t cache_hit, bool useful_prefetch, access_type type,
                                             uint32_t metadata_in)
{
  champsim::block_number cl_addr{addr};
  diff_t stride = 0;

  champsim::block_number new_last_pf = cl_addr;

  // Check if a load beat its prefetch.
      if (type == access_type::LOAD) {
        auto pending = std::find_if(
            pending_prefetches.begin(), pending_prefetches.end(),
            [cl_addr](const pending_prefetch& entry) {
              return entry.line == cl_addr;
            });

        if (pending != pending_prefetches.end()) {
          if (!cache_hit && !pending->late_counted) {
            ++pf_late;
            pending->late_counted = true;
          } else if (cache_hit) {
            pending_prefetches.erase(pending);
          }
        }

        if (cache_hit) {
          auto candidate = std::find(
              timely_candidates.begin(), timely_candidates.end(), cl_addr);

          if (candidate != timely_candidates.end()) {
            if (useful_prefetch)
              ++pf_timely;

            // Clear this marker after the first hit.
            candidate->reset();
          }
        }
      }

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

void adaptive_stride_timeliness::prefetcher_cycle_operate()
{

  ++cache_tick;

  while ((!pending_prefetches.empty()) && 
    cache_tick - pending_prefetches.front().issued_tick
    >= PENDING_TIMEOUT) {
      pending_prefetches.pop_front();
      ++tracking_expired;
    }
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

    if (!intern_->virtual_prefetch && champsim::page_number{pf_address} != champsim::page_number{la.next}) 
     continue;

    if (prefetch_line(pf_address, mshr_under_light_load, 0)) {
      ++pf_issued;
      ++issued;
      if (mshr_under_light_load) {
        const champsim::block_number pf_line{pf_address};

        auto existing = std::find_if(
            pending_prefetches.begin(), pending_prefetches.end(),
            [pf_line](const pending_prefetch& entry) {
              return entry.line == pf_line;
            });

        if (existing == pending_prefetches.end()) {
          if (pending_prefetches.size() >= MAX_PENDING) {
            pending_prefetches.pop_front();
            ++tracking_capacity_drops;
          }

          pending_prefetches.push_back({pf_line, cache_tick, false});
        }
      }
      la.next = pf_address;
      if (--la.remaining > 0)
        lookaheads.push_back(la);
    } else {
      lookaheads.push_front(la);
      break;
    }
  }
}

uint32_t adaptive_stride_timeliness::prefetcher_cache_fill(champsim::address addr, long set, long way, uint8_t prefetch, champsim::address evicted_addr, uint32_t metadata_in)
{
  const champsim::block_number filled_line{addr};

  auto pending = std::find_if(
      pending_prefetches.begin(), pending_prefetches.end(),
      [filled_line](const pending_prefetch& entry) {
        return entry.line == filled_line;
      });

  const bool eligible =
      prefetch &&
      pending != pending_prefetches.end() &&
      !pending->late_counted;

  if (way >= 0 && way < intern_->NUM_WAY) {
    auto& candidate =
        timely_candidates.at(set * intern_->NUM_WAY + way);

    // Clear the old line's marker.
    candidate.reset();

    if (eligible)
      candidate = filled_line;
  }

  if (pending != pending_prefetches.end())
    pending_prefetches.erase(pending);

  return metadata_in;
}

void adaptive_stride_timeliness::end_period()
{
  const auto old_level = cur_level;

  if (pf_issued >= MIN_SAMPLES) {
    // Adjust how much we prefetch once there are enough samples.
    double accuracy = double(pf_useful) / double(pf_issued);

    if (accuracy > HIGH_THRESH && cur_level + 1 < LEVELS.size())
      ++cur_level;
    else if (accuracy < LOW_THRESH && cur_level > 0)
      --cur_level; 
  }

  // Test output for this period.
  const auto timing_samples = pf_late + pf_timely;
  std::cout << "TIMELINESS [" << intern_->NAME << "] tick=" << cache_tick
            << " issued=" << pf_issued << " useful=" << pf_useful
            << " late=" << pf_late << " timely=" << pf_timely
            << " late_fraction=";
  if (timing_samples > 0)
    std::cout << static_cast<double>(pf_late) / timing_samples;
  else
    std::cout << "N/A";
  std::cout << " expired=" << tracking_expired
            << " capacity_drops=" << tracking_capacity_drops
            << " pending=" << pending_prefetches.size()
            << " level=" << old_level << "->" << cur_level
            << " distance=" << LEVELS[cur_level].distance
            << " degree=" << LEVELS[cur_level].degree << '\n';

  // Reset counts; keep the tracked lines.
  pf_late = 0;
  pf_timely = 0;
  tracking_expired = 0;
  tracking_capacity_drops = 0;
  pf_issued = 0;
  pf_useful = 0;
  period_count = 0;
}

void adaptive_stride_timeliness::prefetcher_initialize()
{
  timely_candidates.resize(intern_->NUM_SET * intern_->NUM_WAY);
}
