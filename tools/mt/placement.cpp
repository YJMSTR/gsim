// Offline task placement refinement within explicit cache domains.
// Task order and eligibility policies follow the two-profile reference schedule.

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

using Times = std::array<int64_t, 2>;

constexpr int kMinWorkerCount = 1;
constexpr int kMaxWorkerCount = 64;
constexpr int kProfileCount = 2;
constexpr int kTopWorkerLimit = 4;
constexpr int kCandidateLimit = 32;
constexpr int kStepDivisor = 24;
constexpr int kSameWorkerCost = 0;
constexpr int kSameDomainCost = 80;
constexpr int kCrossDomainCost = 175;
constexpr int64_t kMigrationPenalty = 60;
constexpr int64_t kEdgeImprovementWeight = 20;
constexpr int64_t kPeakWeight = 8;

int64_t checkedAdd(int64_t lhs, int64_t rhs) {
  int64_t result = 0;
  if (__builtin_add_overflow(lhs, rhs, &result)) {
    throw std::runtime_error("integer addition overflow");
  }
  return result;
}

int64_t checkedSub(int64_t lhs, int64_t rhs) {
  int64_t result = 0;
  if (__builtin_sub_overflow(lhs, rhs, &result)) {
    throw std::runtime_error("integer subtraction overflow");
  }
  return result;
}

int64_t checkedMul(int64_t lhs, int64_t rhs) {
  int64_t result = 0;
  if (__builtin_mul_overflow(lhs, rhs, &result)) {
    throw std::runtime_error("integer multiplication overflow");
  }
  return result;
}

std::string nextToken(const char *fieldName) {
  std::string token;
  if (!(std::cin >> token)) {
    throw std::runtime_error(std::string("truncated or unreadable input at ") + fieldName);
  }
  return token;
}

int64_t readSigned(const char *fieldName) {
  const std::string token = nextToken(fieldName);
  int64_t value = 0;
  const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value, 10);
  if (parsed.ec != std::errc() || parsed.ptr != token.data() + token.size()) {
    throw std::runtime_error(std::string("invalid integer for ") + fieldName + ": " + token);
  }
  return value;
}

uint64_t readUnsigned(const char *fieldName) {
  const std::string token = nextToken(fieldName);
  uint64_t value = 0;
  const auto parsed = std::from_chars(token.data(), token.data() + token.size(), value, 10);
  if (parsed.ec != std::errc() || parsed.ptr != token.data() + token.size()) {
    throw std::runtime_error(std::string("invalid unsigned integer for ") + fieldName + ": " + token);
  }
  return value;
}

struct TaskNode {
  int homeWorker = 0;
  bool pinned = false;
  uint64_t stateMask = 0;
  Times service{};
  Times earliest{};
  std::vector<int> parents;
};

struct Score {
  Times peak{};
  int64_t penalty = 0;
};

class PlacementOptimizer {
  int taskCount;
  int workerCount;
  int topWorkerCount;
  std::vector<int64_t> domainLabels;
  std::vector<TaskNode> nodes;
  std::vector<Times> bank;
  std::vector<int> assignment;
  std::vector<int> topologicalOrder;
  std::vector<Times> finish;
  std::vector<Times> back;
  std::vector<int> tail;
  std::vector<int> endOrder;

  int64_t transferCost(int fromWorker, int toWorker) const {
    if (fromWorker == toWorker) return kSameWorkerCost;
    return domainLabels[fromWorker] == domainLabels[toWorker] ? kSameDomainCost
                                                              : kCrossDomainCost;
  }

  int64_t remoteEdgeCount() const {
    int64_t edges = 0;
    for (int task : topologicalOrder) {
      for (int parent : nodes[task].parents) {
        if (assignment[task] != assignment[parent]) edges = checkedAdd(edges, 1);
      }
    }
    return edges;
  }

  // Filter the common topological order onto each worker so every trial is acyclic.
  template <bool Record>
  Score score(std::vector<int64_t> &pressure) {
    static_cast<void>(pressure);
    std::fill(tail.begin(), tail.end(), -1);
    for (int task : topologicalOrder) {
      const TaskNode &node = nodes[task];
      const int worker = assignment[task];
      const int previous = tail[worker];
      Times at = previous < 0 ? bank[worker] : finish[previous];
      Times pred{previous, previous};
      for (int profile = 0; profile < kProfileCount; ++profile) {
        if (node.earliest[profile] > at[profile]) {
          at[profile] = node.earliest[profile];
          if constexpr (Record) pred[profile] = -1;
        }
      }
      for (int parent : node.parents) {
        const int64_t wait = transferCost(assignment[parent], worker);
        for (int profile = 0; profile < kProfileCount; ++profile) {
          const int64_t arrival = checkedAdd(finish[parent][profile], wait);
          if (arrival > at[profile]) {
            at[profile] = arrival;
            if constexpr (Record) pred[profile] = parent;
          }
        }
      }
      for (int profile = 0; profile < kProfileCount; ++profile) {
        int64_t end = checkedAdd(at[profile], node.service[profile]);
        if (worker != node.homeWorker) end = checkedAdd(end, kMigrationPenalty);
        finish[task][profile] = end;
      }
      if constexpr (Record) back[task] = pred;
      tail[worker] = task;
    }

    Score result;
    for (int profile = 0; profile < kProfileCount; ++profile) {
      std::iota(endOrder.begin(), endOrder.end(), 0);
      const auto workerEndTime = [&](int worker) -> int64_t {
        return tail[worker] < 0 ? bank[worker][profile] : finish[tail[worker]][profile];
      };
      std::partial_sort(endOrder.begin(), endOrder.begin() + topWorkerCount, endOrder.end(),
                        [&](int lhs, int rhs) {
                          return workerEndTime(lhs) != workerEndTime(rhs)
                                     ? workerEndTime(lhs) > workerEndTime(rhs)
                                     : lhs < rhs;
                        });
      result.peak[profile] = workerEndTime(endOrder[0]);
      result.penalty =
          checkedAdd(result.penalty, checkedMul(kPeakWeight, result.peak[profile]));
      for (int rank = 0; rank < topWorkerCount; ++rank) {
        const int worker = endOrder[rank];
        result.penalty = checkedAdd(result.penalty, workerEndTime(worker));
        if constexpr (Record) {
          for (int task = tail[worker]; task >= 0;
               task = static_cast<int>(back[task][profile])) {
            const int64_t contribution =
                checkedMul(kTopWorkerLimit - rank, nodes[task].service[profile]);
            pressure[task] = checkedAdd(pressure[task], contribution);
          }
        }
      }
    }
    return result;
  }

public:
  PlacementOptimizer(int tasks, int workers, std::vector<int64_t> labels)
      : taskCount(tasks), workerCount(workers),
        topWorkerCount(std::min(kTopWorkerLimit, workers)),
        domainLabels(std::move(labels)), nodes(tasks), bank(workers), assignment(tasks),
        finish(tasks), back(tasks), tail(workers), endOrder(workers) {}

  std::vector<Times> &bankTimes() { return bank; }

  void loadTasks() {
    topologicalOrder.reserve(taskCount);
    std::vector<bool> seen(taskCount, false);
    for (int row = 0; row < taskCount; ++row) {
      const int64_t taskIdValue = readSigned("task");
      if (taskIdValue < 0 || taskIdValue >= taskCount || seen[taskIdValue]) {
        throw std::runtime_error("task index out of range or repeated: " +
                                 std::to_string(taskIdValue));
      }
      const int task = static_cast<int>(taskIdValue);
      TaskNode &node = nodes[task];

      const int64_t homeValue = readSigned("home");
      if (homeValue < 0 || homeValue >= workerCount) {
        throw std::runtime_error("task home worker out of range for task " +
                                 std::to_string(task));
      }
      node.homeWorker = static_cast<int>(homeValue);

      const int64_t pinnedValue = readSigned("pinned");
      if (pinnedValue != 0 && pinnedValue != 1) {
        throw std::runtime_error("pinned flag must be 0 or 1 for task " + std::to_string(task));
      }
      node.pinned = pinnedValue != 0;

      node.stateMask = readUnsigned("stateMask");
      if (workerCount < kMaxWorkerCount && (node.stateMask >> workerCount) != 0) {
        throw std::runtime_error("stateMask has bits outside worker range for task " +
                                 std::to_string(task));
      }

      for (int profile = 0; profile < kProfileCount; ++profile) {
        node.service[profile] = readSigned("service");
        if (node.service[profile] <= 0) {
          throw std::runtime_error("task service times must be positive for task " +
                                   std::to_string(task));
        }
      }

      const int64_t parentCount = readSigned("parentCount");
      if (parentCount < 0 || parentCount > taskCount) {
        throw std::runtime_error("invalid parent count for task " + std::to_string(task));
      }
      node.parents.reserve(static_cast<std::size_t>(parentCount));
      for (int64_t index = 0; index < parentCount; ++index) {
        const int64_t parentValue = readSigned("parent");
        if (parentValue < 0 || parentValue >= taskCount || !seen[parentValue]) {
          throw std::runtime_error("parent index invalid or not ordered before task " +
                                   std::to_string(task) + ": " + std::to_string(parentValue));
        }
        node.parents.push_back(static_cast<int>(parentValue));
      }

      for (uint64_t mask = node.stateMask; mask != 0; mask &= mask - 1) {
        const int sourceWorker = __builtin_ctzll(mask);
        for (int profile = 0; profile < kProfileCount; ++profile) {
          node.earliest[profile] =
              std::max(node.earliest[profile], bank[sourceWorker][profile]);
        }
      }

      assignment[task] = node.homeWorker;
      topologicalOrder.push_back(task);
      seen[task] = true;
    }
  }

  void optimize() {
    const int64_t initialRemote = remoteEdgeCount();
    const int64_t edgeLimit = checkedAdd(initialRemote, initialRemote / 100);
    int64_t edges = initialRemote;
    std::vector<int64_t> pressure(taskCount, 0);
    std::vector<int> candidates;
    std::vector<std::vector<int>> adjacency(taskCount);
    for (int task : topologicalOrder) {
      for (int parent : nodes[task].parents) {
        adjacency[task].push_back(parent);
        adjacency[parent].push_back(task);
      }
    }

    for (int step = 0; step <= taskCount / kStepDivisor; ++step) {
      std::fill(pressure.begin(), pressure.end(), 0);
      const Score start = score<true>(pressure);
      if (step == taskCount / kStepDivisor) break;

      candidates.clear();
      for (int task : topologicalOrder) {
        if (pressure[task] != 0 && !nodes[task].pinned &&
            assignment[task] == nodes[task].homeWorker) {
          candidates.push_back(task);
        }
      }
      const auto higherPressure = [&](int lhs, int rhs) {
        return pressure[lhs] != pressure[rhs] ? pressure[lhs] > pressure[rhs] : lhs < rhs;
      };
      const std::size_t candidateCount =
          std::min<std::size_t>(kCandidateLimit, candidates.size());
      std::partial_sort(candidates.begin(), candidates.begin() + candidateCount,
                        candidates.end(), higherPressure);

      int64_t bestImprovement = 0;
      int bestTask = -1;
      int bestTarget = -1;
      int64_t bestDelta = 0;
      for (std::size_t index = 0; index < candidateCount; ++index) {
        const int task = candidates[index];
        const int oldWorker = assignment[task];
        for (int target = 0; target < workerCount; ++target) {
          if (target == oldWorker || domainLabels[target] != domainLabels[oldWorker]) {
            continue;
          }
          int64_t extra = 0;
          for (int neighbor : adjacency[task]) {
            const int64_t change =
                static_cast<int64_t>((assignment[neighbor] != target) -
                                     (assignment[neighbor] != oldWorker));
            extra = checkedAdd(extra, change);
          }
          if (checkedAdd(edges, extra) > edgeLimit) continue;

          assignment[task] = target;
          const Score now = score<false>(pressure);
          assignment[task] = oldWorker;
          if (now.peak[0] > start.peak[0] || now.peak[1] > start.peak[1]) continue;

          const int64_t improvement =
              checkedSub(checkedSub(start.penalty, now.penalty),
                         checkedMul(kEdgeImprovementWeight, std::max<int64_t>(extra, 0)));
          if (improvement > bestImprovement) {
            bestImprovement = improvement;
            bestTask = task;
            bestTarget = target;
            bestDelta = extra;
          }
        }
      }

      if (bestTask < 0) break;
      assignment[bestTask] = bestTarget;
      edges = checkedAdd(edges, bestDelta);
    }

    if (edges != remoteEdgeCount() || edges > edgeLimit) {
      throw std::runtime_error("final placement failed edge limit verification");
    }
    for (int task = 0; task < taskCount; ++task) {
      const int owner = assignment[task];
      if (owner < 0 || owner >= workerCount ||
          domainLabels[owner] != domainLabels[nodes[task].homeWorker] ||
          (nodes[task].pinned && owner != nodes[task].homeWorker)) {
        throw std::runtime_error("final placement failed owner decision verification");
      }
    }
  }

  const std::vector<int> &owners() const { return assignment; }
};

} // namespace

int main() {
  try {
    const int64_t taskCountValue = readSigned("n");
    const int64_t workerCountValue = readSigned("width");
    if (taskCountValue <= 0 || taskCountValue > std::numeric_limits<int>::max()) {
      throw std::runtime_error("task count n must be in 1..INT_MAX");
    }
    if (workerCountValue < kMinWorkerCount || workerCountValue > kMaxWorkerCount) {
      throw std::runtime_error("width must be in 1..64");
    }
    const int taskCount = static_cast<int>(taskCountValue);
    const int workerCount = static_cast<int>(workerCountValue);

    std::vector<int64_t> domainLabels(workerCount);
    for (int worker = 0; worker < workerCount; ++worker) {
      domainLabels[worker] = readSigned("domain");
      if (domainLabels[worker] < 0) {
        throw std::runtime_error("cache domain labels must be non-negative");
      }
    }

    PlacementOptimizer optimizer(taskCount, workerCount, std::move(domainLabels));
    for (int worker = 0; worker < workerCount; ++worker) {
      for (int profile = 0; profile < kProfileCount; ++profile) {
        int64_t &value = optimizer.bankTimes()[worker][profile];
        value = readSigned("bank");
        if (value < 0) {
          throw std::runtime_error("bank times must be non-negative");
        }
      }
    }

    optimizer.loadTasks();
    optimizer.optimize();

    std::cout << "owner";
    for (int owner : optimizer.owners()) std::cout << ' ' << owner;
    std::cout << '\n';
    std::cout.flush();
    if (!std::cout) {
      std::cerr << "placement: failed to write output\n";
      return 1;
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "placement: " << error.what() << '\n';
    return 1;
  }
}
