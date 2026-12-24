#include "mtStateCredits.h"

#include "common.h"

#include <unordered_map>

namespace {

// State only touches the registers, RAMs, pending slots and reset expressions
// of its own update. Identify those by IR object, not emitted C++ spelling.
// The pending address/data/valid of a port share its ownership and lifetime.
struct Users {
  uint64_t readers = 0;
  uint64_t writers = 0;
};

template <typename Visit>
void readExpression(const ENode* expr, const Visit& visit) {
  if (!expr) return;
  if (expr->nodePtr) visit(expr->nodePtr);
  if (expr->memoryNode) visit(expr->memoryNode);
  for (const ENode* child : expr->child) readExpression(child, visit);
}

template <typename Read, typename Write>
void assignment(const ExpTree* tree, const Read& read, const Write& write) {
  readExpression(tree->getRoot(), read);
  const ENode* target = tree->getlval();
  if (!target) return;
  if (target->nodePtr) write(target->nodePtr);
  for (const ENode* index : target->child) readExpression(index, read);
}

}  // namespace

std::vector<uint64_t> mtStateCredits(const MtTaskPlan& tasks,
                                     const MtWorkerPlan& workers) {
  const size_t taskCount = tasks.tasks_.size();
  const size_t workerCount = workers.stateTasks_.size();
  Assert(workerCount > 1 && workerCount <= 64, "invalid state credit width");
  const uint64_t allWorkers = UINT64_MAX >> (64 - workerCount);

  std::unordered_map<const Node*, Users> users;
  for (const MtStateTask& update : workers.stateTasks_) {
    const uint64_t bit = uint64_t{1} << update.owner;
    auto read = [&](const Node* node) { users[node].readers |= bit; };
    auto write = [&](const Node* node) { users[node].writers |= bit; };
    for (Node* member : update.members) {
      if (member->type == NODE_REG_RESET) {
        // The reset wrapper writes D, or Q for a sparse array, before
        // publication. Its predicate, value and indices must all be stable.
        for (const ExpTree* tree : member->assignTree) assignment(tree, read, write);
        write(member->getResetSrc()->getDst());
      } else {
        write(member);
        if (member->type == NODE_REG_SRC) {
          Node* dst = member->getDst();
          read(dst);  // packed copy, or pending slots on behalf of sparse D
          if (dst->status == CONSTANT_NODE) write(dst);
        }
      }
    }
    for (Node* port : update.memoryWriters) read(port);
    for (Node* port : update.sparseRegisterWriters) read(port);
  }

  std::vector<uint64_t> result(taskCount);
  std::vector<uint64_t> closure(taskCount);
  for (size_t taskId = 0; taskId < taskCount; ++taskId) {
    const MtTask& task = tasks.tasks_[taskId];
    uint64_t required = 0;
    auto touch = [&](const Node* node, bool write) {
      auto it = users.find(node);
      if (it == users.end()) return;
      required |= it->second.writers;
      if (write) required |= it->second.readers;
    };
    auto read = [&](const Node* node) { touch(node, false); };
    auto write = [&](const Node* node) { touch(node, true); };
    if (task.kind == MtTaskKind::ExtModule) required = allWorkers;
    for (Node* member : task.members) {
      if (required == allWorkers) break;
      if (member->type == NODE_SPECIAL) {
        required = allWorkers;
        break;
      }
      write(member);
      auto sparse = tasks.sparseRegisterByDestination_.find(member);
      if (sparse != tasks.sparseRegisterByDestination_.end()) {
        for (const ExpTree* tree : tasks.sparseRegisters_[sparse->second].writeTrees)
          assignment(tree, read, write);
      } else {
        for (const ExpTree* tree : member->assignTree) assignment(tree, read, write);
      }
    }

    // Only true DAG predecessors prove coverage under out-of-order lookahead;
    // mere earlier positions in a worker chain do not. A predecessor's release
    // and the consumer's acquire transitively carry every credit it acquired.
    // A worker also executes its own state update before any compute task.
    uint64_t covered = uint64_t{1} << task.owner;
    for (int predecessor : task.predecessors) {
      Assert(predecessor >= 0 && static_cast<size_t>(predecessor) < taskId,
             "non-forward state credit dependency");
      covered |= closure[predecessor];
    }
    closure[taskId] = required | covered;
    result[taskId] = required & ~covered;
  }
  return result;
}
