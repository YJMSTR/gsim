#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <utility>
#include <vector>

// The state-update prefix is already in final order. Execution never
// interleaves two calls on a lane; an append-only batch cannot be split.
template<class Event>
class DeferredOrder {
  struct Batch {
    unsigned rank;
    std::size_t first, end;
  };
  std::vector<Event>& queue;
  std::vector<Batch> batches;
  std::size_t mark;
  bool inverted = false;

 public:
  explicit DeferredOrder(std::vector<Event>& q) : queue(q), mark(q.size()) {}
  void capture(unsigned rank) {
    if (queue.size() == mark) return;
    if (queue.size() < mark) std::abort();
    if (!batches.empty() && rank < batches.back().rank) inverted = true;
    batches.push_back({rank, mark, queue.size()});
    mark = queue.size();
  }
  void finish() {
    if (!inverted) return;
    const auto start = batches.front().first;
    std::sort(batches.begin(), batches.end(), [](auto a, auto b) { return a.rank < b.rank; });
    std::vector<Event> ordered;
    ordered.reserve(queue.size());
    for (std::size_t j = 0; j < start; ++j) ordered.push_back(std::move(queue[j]));
    for (auto batch : batches)
      for (auto j = batch.first; j < batch.end; ++j) ordered.push_back(std::move(queue[j]));
    queue.swap(ordered);
  }
};
