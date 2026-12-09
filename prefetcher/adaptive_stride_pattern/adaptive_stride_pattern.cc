#include "adaptive_stride_pattern.h"

#include <algorithm>
#include <iostream>

#include "cache.h"

void adaptive_stride_pattern::prefetcher_initialize()
{
  timely_candidates.resize(intern_->NUM_SET * intern_->NUM_WAY);
}

uint32_t adaptive_stride_pattern::prefetcher_cache_operate(champsim::address addr, champsim::address ip, uint8_t cache_hit, bool useful_prefetch,
                                                         access_type type, uint32_t metadata_in)
{
  // Learn from demand loads.
  if (type != access_type::LOAD)
    return metadata_in;

  const champsim::block_number line{addr};
  auto pending = std::find_if(pending_prefetches.begin(), pending_prefetches.end(),
                              [line](const pending_prefetch& entry) { return entry.line == line; });
  if (pending != pending_prefetches.end()) {
    if (!cache_hit && !pending->late_counted) {
      ++pf_late;
      // Right address, late request.
      ++pf_useful;
      pending->late_counted = true;
    } else if (cache_hit) {
      pending_prefetches.erase(pending);
    }
  }

  if (cache_hit) {
    auto candidate = std::find(timely_candidates.begin(), timely_candidates.end(), line);
    if (candidate != timely_candidates.end()) {
      if (useful_prefetch) {
        ++pf_timely;
        ++pf_useful;
      }
      candidate->reset();
    }
  }
  if (++period_count >= PERIOD)
    end_period();

  // Stage 1: update the page history.
  signature_entry state{champsim::page_number{addr}, line, 0, 0};
  auto previous = signature_table.check_hit(state);
  uint16_t last_signature = 0;
  delta_type delta = 0;
  bool train = false;
  bool moved = false;
  if (previous.has_value()) {
    state = previous.value();
    delta = champsim::offset(state.last_line, line);
    if (delta != 0) {
      if (delta >= -MAX_DELTA && delta <= MAX_DELTA) {
        last_signature = state.signature;
        train = state.history_length > 0;
        state.signature = update_signature(last_signature, delta);
        if (state.history_length < 255)
          ++state.history_length;
        moved = true;
      } else {
        state.signature = 0;
        state.history_length = 0;
      }
      state.last_line = line;
    }
  }
  signature_table.fill(state);

  // Stage 2: train the old signature with this delta.
  if (train)
    train_pattern(last_signature, delta);

  // Stage 3: try the pattern, then stride with any budget left.
  const uint32_t budget = std::min(MAX_REQUESTS_PER_ACCESS, DEGREES[cur_level]);
  uint32_t queued = 0;
  if (moved)
    queued = queue_pattern_predictions(line, state.signature, budget);
  queue_stride_predictions(line, ip, budget - queued);

  return metadata_in;
}

void adaptive_stride_pattern::prefetcher_cycle_operate()
{
  ++cache_tick;
  while (!pending_prefetches.empty() && cache_tick - pending_prefetches.front().issued_tick >= PENDING_TIMEOUT) {
    pending_prefetches.pop_front();
    ++tracking_expired;
  }
  while (!recent_requests.empty() && cache_tick - recent_requests.front().issued_tick >= RECENT_WINDOW)
    recent_requests.pop_front();

  // Stage 4: issue at most one request per cycle.
  std::size_t issued = 0;
  while (!lookaheads.empty() && issued < ISSUES_PER_CYCLE) {
    const auto request = lookaheads.front();
    lookaheads.pop_front();

    // It might have been requested while queued.
    if (already_requested(request.target)) {
      ++duplicate_filtered;
      continue;
    }

    const bool fill_here = intern_->get_mshr_occupancy_ratio() < 0.5;
    if (!prefetch_line(champsim::address{request.target}, fill_here, 0)) {
      lookaheads.push_front(request);
      break;
    }

    ++pf_issued;
    ++issued;
    if (request.from_pattern)
      ++pattern_issued;
    else
      ++stride_issued;

    // Remember requests sent below L2 too.
    if (recent_requests.size() >= MAX_RECENT)
      recent_requests.pop_front();
    recent_requests.push_back({request.target, cache_tick});

    if (fill_here) {
      if (pending_prefetches.size() >= MAX_PENDING) {
        pending_prefetches.pop_front();
        ++tracking_capacity_drops;
      }
      pending_prefetches.push_back({request.target, cache_tick, false});
    }
  }
}

uint32_t adaptive_stride_pattern::prefetcher_cache_fill(champsim::address addr, long set, long way, uint8_t prefetch,
                                                      champsim::address /*evicted_addr*/, uint32_t metadata_in)
{
  const champsim::block_number filled_line{addr};
  auto pending = std::find_if(pending_prefetches.begin(), pending_prefetches.end(),
                              [filled_line](const pending_prefetch& entry) { return entry.line == filled_line; });
  const bool eligible = prefetch && pending != pending_prefetches.end() && !pending->late_counted;

  if (way >= 0 && way < intern_->NUM_WAY) {
    auto& candidate = timely_candidates.at(static_cast<std::size_t>(set) * intern_->NUM_WAY + static_cast<std::size_t>(way));
    // Late matches already got credit and have no marker.
    if (candidate.has_value())
      ++pf_unused;
    candidate.reset();
    if (eligible)
      candidate = filled_line;
  }
  if (pending != pending_prefetches.end())
    pending_prefetches.erase(pending);

  return metadata_in;
}

uint16_t adaptive_stride_pattern::update_signature(uint16_t signature, delta_type delta) const
{
  if (delta == 0)
    return signature;
  if (delta < -MAX_DELTA || delta > MAX_DELTA)
    return 0;

  // SPP's sign bit and shift.
  const uint32_t encoded = delta < 0 ? static_cast<uint32_t>(-delta) + 64u : static_cast<uint32_t>(delta);
  return static_cast<uint16_t>(((static_cast<uint32_t>(signature) << SIGNATURE_SHIFT) ^ encoded) & SIGNATURE_MASK);
}

std::size_t adaptive_stride_pattern::pattern_index(uint16_t signature)
{
  // Mix the older bits in so startup patterns don't clash as much.
  const uint32_t mixed = static_cast<uint32_t>(signature) ^ (static_cast<uint32_t>(signature) >> 3) ^ (static_cast<uint32_t>(signature) >> 6);
  return mixed % PATTERN_ENTRIES;
}

void adaptive_stride_pattern::train_pattern(uint16_t signature, delta_type delta)
{
  if (delta == 0 || delta < -MAX_DELTA || delta > MAX_DELTA)
    return;

  auto& entry = pattern_table[pattern_index(signature)];
  if (entry.total == 0 || entry.signature != signature) {
    entry = pattern_entry{};
    entry.signature = signature;
  }

  // Age the old counts.
  if (entry.total >= PATTERN_COUNTER_MAX) {
    entry.total /= 2;
    for (auto& candidate : entry.candidates)
      candidate.count /= 2;
  }

  auto candidate = std::find_if(entry.candidates.begin(), entry.candidates.end(),
                                [delta](const delta_candidate& item) { return item.count > 0 && item.delta == delta; });
  if (candidate == entry.candidates.end()) {
    candidate = std::min_element(entry.candidates.begin(), entry.candidates.end(),
                                  [](const delta_candidate& left, const delta_candidate& right) { return left.count < right.count; });
    *candidate = delta_candidate{static_cast<int16_t>(delta), 0};
  }
  ++candidate->count;
  ++entry.total;
  ++pattern_updates;
}

std::optional<adaptive_stride_pattern::pattern_prediction> adaptive_stride_pattern::predict_delta(uint16_t signature) const
{
  const auto& entry = pattern_table[pattern_index(signature)];
  if (entry.signature != signature || entry.total < MIN_PATTERN_SAMPLES)
    return std::nullopt;

  const auto best = std::max_element(entry.candidates.begin(), entry.candidates.end(),
                                    [](const delta_candidate& left, const delta_candidate& right) { return left.count < right.count; });
  if (best->count == 0 || best->delta == 0)
    return std::nullopt;
  const uint32_t confidence = 100u * best->count / entry.total;
  if (confidence < MIN_PATH_CONFIDENCE)
    return std::nullopt;
  return pattern_prediction{best->delta, confidence};
}

uint32_t adaptive_stride_pattern::queue_pattern_predictions(champsim::block_number line, uint16_t signature, uint32_t budget)
{
  const auto first_line = line;
  const champsim::page_number page{champsim::address{line}};
  const uint32_t depth_limit = std::min(MAX_PATTERN_DEPTH, cur_distance);
  std::array<champsim::block_number, MAX_PATTERN_DEPTH> path{};
  uint32_t path_length = 0;
  uint32_t path_confidence = 100;
  uint32_t queued = 0;
  budget = std::min(budget, MAX_REQUESTS_PER_ACCESS);
  if (budget == 0)
    return 0;

  // Search first; the request limit comes later.
  for (uint32_t depth = 0; depth < depth_limit; ++depth) {
    const auto prediction = predict_delta(signature);
    if (!prediction.has_value()) {
      ++confidence_stops;
      break;
    }
    path_confidence = path_confidence * prediction->confidence / 100;
    if (path_confidence < MIN_PATH_CONFIDENCE) {
      ++confidence_stops;
      break;
    }

    const auto target = line + prediction->delta;
    if (target == first_line || champsim::page_number{champsim::address{target}} != page)
      break;
    if (std::find(path.begin(), path.begin() + path_length, target) != path.begin() + path_length)
      break;
    path[path_length++] = target;

    // Don't train on guesses.
    line = target;
    signature = update_signature(signature, prediction->delta);
  }
  search_depth_max = std::max(search_depth_max, path_length);

  // Queue the far targets in path order.
  std::array<uint32_t, MAX_REQUESTS_PER_ACCESS> selected{};
  uint32_t selected_count = 0;
  for (uint32_t step = path_length; step > 0 && selected_count < budget; --step) {
    if (already_requested(path[step - 1])) {
      ++duplicate_filtered;
      continue;
    }
    selected[selected_count++] = step - 1;
  }
  for (uint32_t index = selected_count; index > 0; --index) {
    const auto step = selected[index - 1];
    if (enqueue_target(path[step], true)) {
      ++queued;
      queued_lead_max = std::max(queued_lead_max, step + 1);
    }
  }
  return queued;
}

uint32_t adaptive_stride_pattern::queue_stride_predictions(champsim::block_number line, champsim::address ip, uint32_t budget)
{
  tracker_entry state{ip, line, 0, line};
  auto previous = table.check_hit(state);
  uint32_t queued = 0;
  if (previous.has_value()) {
    const delta_type stride = champsim::offset(previous->last_cl_addr, line);
    if (stride == 0) {
      table.fill(previous.value());
      return 0;
    }
    state.last_stride = stride;
    if (stride == previous->last_stride) {
      const delta_type ahead = champsim::offset(line, previous->last_pf);
      const bool valid = ahead % stride == 0 && ahead / stride > 0;
      delta_type steps_ahead = valid ? ahead / stride : 0;
      auto cursor = valid ? previous->last_pf : line;
      state.last_pf = cursor;
      const champsim::page_number page{champsim::address{line}};

      while (steps_ahead < static_cast<delta_type>(cur_distance) && queued < budget) {
        const auto target = cursor + stride;
        if (champsim::page_number{champsim::address{target}} != page)
          break;
        if (already_requested(target)) {
          ++duplicate_filtered;
        } else {
          if (!enqueue_target(target, false))
            break;
          ++queued;
        }
        cursor = target;
        state.last_pf = target;
        ++steps_ahead;
      }
    }
  }
  table.fill(state);
  return queued;
}

bool adaptive_stride_pattern::already_requested(champsim::block_number target) const
{
  return std::any_of(lookaheads.begin(), lookaheads.end(), [target](const lookahead_entry& request) { return request.target == target; }) ||
         std::any_of(pending_prefetches.begin(), pending_prefetches.end(),
                     [target](const pending_prefetch& request) { return request.line == target; }) ||
         std::any_of(recent_requests.begin(), recent_requests.end(), [this, target](const recent_prefetch& request) {
           return request.line == target && cache_tick - request.issued_tick < RECENT_WINDOW;
         }) ||
         std::find(timely_candidates.begin(), timely_candidates.end(), target) != timely_candidates.end();
}

bool adaptive_stride_pattern::enqueue_target(champsim::block_number target, bool from_pattern)
{
  if (already_requested(target)) {
    ++duplicate_filtered;
    return false;
  }
  if (lookaheads.size() >= MAX_LOOKAHEADS)
    return false;
  if (backoff_active) {
    if (++probe_opportunities < PROBE_INTERVAL) {
      ++suppressed_batches;
      return false;
    }
    probe_opportunities = 0;
  }

  lookaheads.push_back({target, from_pattern});
  if (from_pattern)
    ++pattern_queued;
  else
    ++stride_queued;
  return true;
}

void adaptive_stride_pattern::end_period()
{
  const auto old_level = cur_level;
  const auto old_distance = cur_distance;
  const bool old_backoff = backoff_active;

  // Score the outcomes we know so far.
  feedback_useful += pf_useful;
  feedback_unused += pf_unused;
  const auto feedback_samples = feedback_useful + feedback_unused;
  const bool feedback_evaluated = feedback_samples >= MIN_SAMPLES;
  const double usefulness = feedback_samples > 0 ? static_cast<double>(feedback_useful) / static_cast<double>(feedback_samples) : 0.0;
  if (feedback_evaluated) {
    if (backoff_active) {
      if (usefulness > HIGH_THRESH) {
        backoff_active = false;
        cur_level = 1;
        bad_evaluations = 0;
        probe_opportunities = 0;
      }
    } else if (usefulness < LOW_THRESH) {
      if (cur_level > 0) {
        --cur_level;
        bad_evaluations = 0;
      } else if (++bad_evaluations >= BAD_EVALUATIONS_REQUIRED) {
        backoff_active = true;
        bad_evaluations = 0;
        probe_opportunities = 0;
      }
    } else {
      bad_evaluations = 0;
      if (usefulness > HIGH_THRESH && cur_level + 1 < DEGREES.size())
        ++cur_level;
    }
  }

  // Save samples until we have enough.
  const auto timing_samples = pf_late + pf_timely;
  timing_late += pf_late;
  timing_timely += pf_timely;
  timing_useful += pf_useful;
  timing_unused += pf_unused;
  const auto evidence_samples = timing_late + timing_timely;
  const bool distance_evaluated = evidence_samples >= MIN_TIMING_SAMPLES;
  if (distance_evaluated) {
    const double late_fraction = static_cast<double>(timing_late) / static_cast<double>(evidence_samples);
    if (late_fraction > HIGH_LATE_THRESH) {
      low_late_periods = 0;
      const auto known_outcomes = timing_useful + timing_unused;
      const bool useful_enough = known_outcomes >= MIN_SAMPLES &&
                                 static_cast<double>(timing_useful) / static_cast<double>(known_outcomes) >= LOW_THRESH;
      if (useful_enough)
        cur_distance = std::min(cur_distance + DISTANCE_STEP, MAX_DISTANCE);
    } else if (late_fraction < LOW_LATE_THRESH) {
      if (++low_late_periods >= LOW_LATE_PERIODS_REQUIRED) {
        cur_distance = std::max(cur_distance - DISTANCE_STEP, MIN_DISTANCE);
        low_late_periods = 0;
      }
    } else {
      low_late_periods = 0;
    }
  }

  // Test output: useful includes each late match once.
  std::cout << "PATTERN [" << intern_->NAME << "] tick=" << cache_tick
            << " issued=" << pf_issued << " useful=" << pf_useful << " unused=" << pf_unused
            << " late=" << pf_late << " timely=" << pf_timely << " late_fraction=";
  if (timing_samples > 0)
    std::cout << static_cast<double>(pf_late) / static_cast<double>(timing_samples);
  else
    std::cout << "N/A";
  std::cout << " feedback_samples=" << feedback_samples << " usefulness=";
  if (feedback_samples > 0)
    std::cout << usefulness;
  else
    std::cout << "N/A";
  std::cout << " feedback_evaluated=" << feedback_evaluated
            << " evidence_samples=" << evidence_samples << " evidence_late_fraction=";
  if (evidence_samples > 0)
    std::cout << static_cast<double>(timing_late) / static_cast<double>(evidence_samples);
  else
    std::cout << "N/A";
  std::cout << " distance_evaluated=" << distance_evaluated
            << " expired=" << tracking_expired << " capacity_drops=" << tracking_capacity_drops
            << " pending=" << pending_prefetches.size()
            << " level=" << old_level << "->" << cur_level
            << " distance=" << old_distance << "->" << cur_distance
            << " degree=" << DEGREES[cur_level]
            << " backoff=" << old_backoff << "->" << backoff_active
            << " suppressed_batches=" << suppressed_batches
            << " pattern_updates=" << pattern_updates
            << " pattern_queued=" << pattern_queued << " stride_queued=" << stride_queued
            << " pattern_issued=" << pattern_issued << " stride_issued=" << stride_issued
            << " duplicates=" << duplicate_filtered << " confidence_stops=" << confidence_stops
            << " search_depth_max=" << search_depth_max << " queued_lead_max=" << queued_lead_max << '\n';

  if (feedback_evaluated) {
    feedback_useful = 0;
    feedback_unused = 0;
  }
  if (distance_evaluated) {
    timing_late = 0;
    timing_timely = 0;
    timing_useful = 0;
    timing_unused = 0;
  }

  // Reset counts; keep the tracked requests.
  pf_late = 0;
  pf_timely = 0;
  pf_unused = 0;
  tracking_expired = 0;
  tracking_capacity_drops = 0;
  suppressed_batches = 0;
  pattern_updates = 0;
  pattern_queued = 0;
  stride_queued = 0;
  pattern_issued = 0;
  stride_issued = 0;
  duplicate_filtered = 0;
  confidence_stops = 0;
  search_depth_max = 0;
  queued_lead_max = 0;
  pf_issued = 0;
  pf_useful = 0;
  period_count = 0;
}
