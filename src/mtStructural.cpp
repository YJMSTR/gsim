#include "mtStructural.h"

#include "common.h"

#include <algorithm>
#include <cstdio>
#include <map>
#include <set>
#include <tuple>
#include <unordered_set>

namespace {

const ENode* rhs(const Node* node) {
  return node->assignTree.size() == 1 ? node->assignTree.front()->getRoot() : nullptr;
}

const Node* scalarRef(const ENode* expr) {
  if (!expr || !expr->nodePtr || !expr->child.empty()) return nullptr;
  const Node* node = expr->nodePtr;
  return node->status == VALID_NODE && node->dimension.empty() ? node : nullptr;
}

bool pureScalar(const Node* node) {
  return node->status == VALID_NODE && node->type == NODE_OTHERS && node->dimension.empty() &&
         !node->isClock && node->asReset == EMPTY && node->super->superType == SUPER_VALID;
}

bool conditional(const ENode* expr) {
  return expr && (expr->opType == OP_MUX || expr->opType == OP_WHEN) && expr->child.size() == 3;
}

bool alreadyIndexed(const ENode* expr) {
  if (!expr) return false;
  if (expr->opType == OP_INDEX || expr->opType == OP_READ_MEM) return true;
  return std::any_of(expr->child.begin(), expr->child.end(), alreadyIndexed);
}

bool eqAddress(const ENode* expr, const Node*& selector, std::set<std::string>& keys) {
  if (const Node* ref = scalarRef(expr)) expr = rhs(ref);
  if (!expr || expr->opType != OP_EQ || expr->child.size() != 2) return false;
  const ENode* signal = expr->child[0];
  const ENode* key = expr->child[1];
  if (signal->opType == OP_INT) std::swap(signal, key);
  const Node* source = scalarRef(signal);
  if (!source || signal->sign || key->sign || key->opType != OP_INT ||
      signal->width != key->width || (selector && selector != source)) return false;
  selector = source;
  return keys.insert(key->strVal).second;
}

int selectionWays(const ENode* expr) {
  const Node* selector = nullptr;
  std::set<std::string> keys;
  while (conditional(expr)) {
    if (!expr->child[1] || expr->child[1]->opType == OP_INVALID ||
        !eqAddress(expr->child[0], selector, keys)) return 0;
    expr = expr->child[2];
  }
  return expr && expr->opType != OP_INVALID ? static_cast<int>(keys.size()) : 0;
}

bool packLogic(const ENode* expr, int width) {
  if (!expr || expr->sign || expr->width != width || expr->nodePtr) return false;
  switch (expr->opType) {
    case OP_AND: case OP_OR: case OP_XOR:
      return expr->child.size() == 2;
    case OP_NOT:
      return expr->child.size() == 1;
    default:
      return false;
  }
}

struct Lane {
  std::vector<const Node*> nodes;
  std::vector<const Node*> inputs;
  std::string shape;
  int operations = 0;
};

// Isomorphic, lane-preserving one-sink cascades. Match full operand positions,
// not just matching op types. Every non-isomorphic/shared branch is a boundary.
bool laneExpr(const ENode* expr, const Node* consumer, int width, int depth, Lane& lane) {
  if (!expr || expr->width != width || expr->sign) return false;
  if (const Node* node = scalarRef(expr)) {
    if (depth && pureScalar(node) && node->next.size() == 1 && *node->next.begin() == consumer &&
        packLogic(rhs(node), width)) {
      if (std::find(lane.nodes.begin(), lane.nodes.end(), node) != lane.nodes.end()) return false;
      lane.nodes.push_back(node);
      return laneExpr(rhs(node), node, width, depth - 1, lane);
    }
    lane.shape += 'v';
    lane.inputs.push_back(node);
    return true;
  }
  if (expr->opType == OP_INT) {
    lane.shape += 'c';
    return true;
  }
  if (!packLogic(expr, width) || ++lane.operations > 24) return false;
  lane.shape += static_cast<char>('A' + expr->opType);
  return std::all_of(expr->child.begin(), expr->child.end(), [&](const ENode* child) {
    return laneExpr(child, consumer, width, depth, lane);
  });
}

void collectConditionalInputs(const ENode* expr, const std::set<int>& conditions,
                             std::unordered_map<int, std::set<std::set<int>>>& paths) {
  if (!expr) return;
  const bool select = (expr->opType == OP_MUX || expr->opType == OP_WHEN) &&
                      expr->child.size() == 3;
  const ENode* condition = select ? expr->child[0] : nullptr;
  std::set<int> next = conditions;
  if (condition && condition->nodePtr && condition->width == 1 &&
      condition->nodePtr->status == VALID_NODE) next.insert(condition->nodePtr->id);
  if (expr->nodePtr && !conditions.empty()) paths[expr->nodePtr->id].insert(conditions);
  for (const ENode* child : expr->child) collectConditionalInputs(child, next, paths);
}

bool pureExpr(const ENode* expr) {
  if (!expr || expr->width < 0) return false;
  switch (expr->opType) {
    case OP_WHEN: case OP_RESET: case OP_INVALID: case OP_WRITE_MEM: case OP_READ_MEM:
    case OP_INFER_MEM: case OP_PRINTF: case OP_ASSERT: case OP_EXIT: case OP_EXT_FUNC:
      return false;
    default:
      return std::all_of(expr->child.begin(), expr->child.end(), pureExpr);
  }
}

// 0: not demanded, 1: unconditional. Distinct literals join to unconditional
// (conservative union); conjunctive paths keep just their outer requirement.
int demandUnion(int old, int incoming) {
  if (old == 0) return incoming;
  return incoming == 0 || old == incoming ? old : 1;
}

void demandExpr(const ENode* expr, int need, std::vector<int>& demand) {
  if (!expr || !need) return;
  if (expr->nodePtr && static_cast<size_t>(expr->nodePtr->id) < demand.size()) {
    int& target = demand[expr->nodePtr->id];
    target = demandUnion(target, need);
  }
  if (conditional(expr)) {
    demandExpr(expr->child[0], need, demand);
    const Node* guard = scalarRef(expr->child[0]);
    if (need == 1 && guard && guard->width == 1 && !guard->isClock && guard->asReset == EMPTY) {
      demandExpr(expr->child[1], guard->id + 2, demand);
      demandExpr(expr->child[2], -(guard->id + 2), demand);
    } else {
      demandExpr(expr->child[1], need, demand);
      demandExpr(expr->child[2], need, demand);
    }
  } else {
    for (const ENode* child : expr->child) demandExpr(child, need, demand);
  }
}

}  // namespace

MtStructuralSites censusMtStructure(const graph& graph) {
  std::vector<const Node*> live;
  int maxId = 0;
  for (const SuperNode* super : graph.sortedSuper) {
    for (const Node* node : super->member) {
      if (node->status == VALID_NODE) live.push_back(node);
      maxId = std::max(maxId, node->id);
    }
  }
  for (const Node* node : graph.allNodes) maxId = std::max(maxId, node->id);
  std::vector<int> order(maxId + 1, -1), level(maxId + 1), demand(maxId + 1);
  for (size_t i = 0; i < live.size(); ++i) order[live[i]->id] = static_cast<int>(i);
  for (const Node* node : live) {
    for (const Node* previous : node->prev) {
      if (order[previous->id] < order[node->id])
        level[node->id] = std::max(level[node->id], level[previous->id] + 1);
      else
        demand[previous->id] = 1;  // conservative seed for unexpected/cyclic ordering
    }
  }
  // Reset/clock uses are not necessarily present in ordinary RHS fanout.
  for (const Node* node : graph.regsrc) {
    for (const ExpTree* tree : {node->resetTree, node->resetCond, node->resetVal}) {
      if (tree) demandExpr(tree->getRoot(), 1, demand);
    }
    if (node->clock) demand[node->clock->id] = 1;
  }
  for (const SuperNode* super : graph.allReset) {
    for (const Node* node : super->member) {
      for (const ExpTree* tree : node->assignTree) demandExpr(tree->getRoot(), 1, demand);
    }
  }

  MtStructuralSites sites;
  std::unordered_map<int, std::vector<std::pair<int, int>>> compare;
  std::map<std::tuple<int, int, std::string>, std::vector<Lane>> packs;
  for (const Node* node : live) {
    const ENode* expr = rhs(node);
    if (!expr) continue;
    if (alreadyIndexed(expr)) sites[node->id].kinds |= MtStructuralSite::ExistingIndex;
    if (pureScalar(node)) {
      std::unordered_map<int, std::set<std::set<int>>> paths;
      for (const ExpTree* tree : node->assignTree) collectConditionalInputs(tree->getRoot(), {}, paths);
      for (auto& [producerId, alternatives] : paths) {
        if (alternatives.size() != 1 || alternatives.begin()->empty() || order[producerId] < 0) continue;
        const int selectorId = *alternatives.begin()->begin();
        if (selectorId < 0 || selectorId >= static_cast<int>(order.size())) continue;
        const Node* selector = live[order[selectorId]];
        if (selector->status != VALID_NODE || selector->asReset != EMPTY) continue;
        sites[producerId].kinds |= MtStructuralSite::Guard;
        sites[producerId].guard = selectorId + 2;
      }
    }
    const int ways = selectionWays(expr);
    if (ways >= 4 && !alreadyIndexed(expr)) {
      sites[node->id].kinds |= MtStructuralSite::Index;
      sites[node->id].lanes = ways;
    }
    if (pureScalar(node) && expr->opType == OP_EQ && expr->child.size() == 2) {
      const Node* a = scalarRef(expr->child[0]);
      const Node* b = scalarRef(expr->child[1]);
      int width = expr->child[0]->width;
      if (a && b && a != b && width >= 2 && width <= 64 && width == expr->child[1]->width &&
          !expr->child[0]->sign && !expr->child[1]->sign) {
        compare[a->id].emplace_back(b->id, node->id);
        compare[b->id].emplace_back(a->id, node->id);
      }
    }
    if (pureScalar(node) && node->width >= 1 && node->width <= 8 && packLogic(expr, node->width)) {
      Lane lane;
      lane.nodes.push_back(node);
      if (laneExpr(expr, node, node->width, 4, lane) && lane.nodes.size() > 1)
        packs[{level[node->id], node->width, lane.shape}].push_back(std::move(lane));
    }
  }

  int tagGroups = 0;
  for (auto& [query, members] : compare) {
    (void)query;
    std::sort(members.begin(), members.end());
    int peers = 0;
    int last = -1;
    for (const auto& [entry, node] : members) {
      (void)node;
      peers += last != entry;
      last = entry;
    }
    if (peers < 8) continue;
    ++tagGroups;
    for (const auto& [entry, node] : members) {
      (void)entry;
      sites[node].kinds |= MtStructuralSite::Tag;
      sites[node].lanes = std::max(sites[node].lanes, peers);
    }
  }

  // Deep groups first. A node can appear in multiple overlapping pattern
  // proposals, but is charged to at most one B pack.
  std::unordered_set<int> packed;
  int packGroups = 0;
  size_t packedWords = 0, packInputs = 0, packOutputs = 0;
  for (auto it = packs.rbegin(); it != packs.rend(); ++it) {
    const int width = std::get<1>(it->first);
    std::vector<const Lane*> accepted;
    for (const Lane& lane : it->second) {
      if (std::none_of(lane.nodes.begin(), lane.nodes.end(), [&](const Node* node) {
            return packed.count(node->id) != 0;
          })) accepted.push_back(&lane);
    }
    if (accepted.size() < 8) continue;
    ++packGroups;
    const size_t lanesPerWord = 64 / width;
    packedWords += (accepted.size() + lanesPerWord - 1) / lanesPerWord * accepted.front()->operations;
    packOutputs += accepted.size();
    for (const Lane* lane : accepted) {
      packInputs += lane->inputs.size();
      for (const Node* node : lane->nodes) {
        packed.insert(node->id);
        sites[node->id].kinds |= MtStructuralSite::Packed;
        sites[node->id].lanes = std::max(sites[node->id].lanes, static_cast<int>(accepted.size()));
      }
    }
  }

  for (auto it = live.rbegin(); it != live.rend(); ++it) {
    const Node* node = *it;
    if (!pureScalar(node) || node->next.empty()) demand[node->id] = 1;
    for (const ExpTree* tree : node->assignTree) {
      demandExpr(tree->getRoot(), demand[node->id], demand);
      const ENode* target = tree->getlval();
      if (target) for (const ENode* index : target->child) demandExpr(index, 1, demand);
    }
  }
  std::map<int, int> guardSizes;
  for (const Node* node : live) {
    int guard = demand[node->id];
    if (std::abs(guard) <= 1) continue;
    if (!pureScalar(node) || !rhs(node) || rhs(node)->nodePtr ||
        rhs(node)->child.empty() || !pureExpr(rhs(node))) {
      sites[node->id].kinds |= MtStructuralSite::Guard;
      sites[node->id].guard = guard;
      continue;
    }
    const int source = std::abs(guard) - 2;
    if (order[source] < 0 || order[source] >= order[node->id] ||
        level[source] > level[node->id]) continue;
    ++guardSizes[guard];
    MtStructuralSite& site = sites[node->id];
    site.kinds |= MtStructuralSite::Guard;
    site.guard = guard;
    site.demandGuard = true;
  }

  FILE* output = std::fopen((globalConfig.OutputDir + "/mt-structural-nodes.tsv").c_str(), "w");
  Assert(output != nullptr, "cannot create the MT structural census");
  std::fprintf(output, "node\tkinds\tguard\twidth\tlevel\tlanes\tname\n");
  for (const Node* node : live) {
    auto found = sites.find(node->id);
    if (found == sites.end()) continue;
    const MtStructuralSite& site = found->second;
    std::fprintf(output, "%d\t%u\t%d\t%d\t%d\t%d\t%s\n", node->id, site.kinds, site.guard,
                 node->width, level[node->id], site.lanes, node->name.c_str());
  }
  Assert(std::fclose(output) == 0, "cannot finish the MT structural census");
  std::fprintf(stderr, "[mt-structural] live=%zu classified=%zu tag-groups=%d pack-groups=%d "
               "packed-word-ops=%zu pack-input-lanes=%zu unpack-output-lanes=%zu guard-literals=%zu\n",
               live.size(), sites.size(), tagGroups, packGroups, packedWords, packInputs, packOutputs,
               guardSizes.size());
  return sites;
}
int applyMtGuardedExecution(graph& graph, MtStructuralSites& sites) {
  int maxId = 0;
  for (const Node* node : graph.allNodes) maxId = std::max(maxId, node->id);
  for (const SuperNode* super : graph.sortedSuper) {
    for (const Node* node : super->member) maxId = std::max(maxId, node->id);
  }
  std::vector<Node*> byId(maxId + 1, nullptr);
  for (Node* node : graph.allNodes) byId[node->id] = node;
  for (SuperNode* super : graph.sortedSuper) {
    for (Node* node : super->member) byId[node->id] = node;
  }

  int transformed = 0;
  std::set<int> conditions;
  FILE* selected = std::fopen((globalConfig.OutputDir + "/mt-guarded-exec.tsv").c_str(), "w");
  Assert(selected != nullptr, "cannot create guarded-execution report");
  std::fprintf(selected, "node\tguard\tname\n");
  for (SuperNode* super : graph.sortedSuper) {
    for (Node* node : super->member) {
      auto found = sites.find(node->id);
      if (found == sites.end() || !found->second.demandGuard) continue;
      const int encoded = found->second.guard;
      const int sourceId = std::abs(encoded) - 2;
      Assert(sourceId >= 0 && sourceId <= maxId && byId[sourceId] != nullptr,
             "guard source missing for %s", node->name.c_str());
      Node* source = byId[sourceId];
      Assert(pureScalar(node) && node->assignTree.size() == 1 &&
                 source->status == VALID_NODE && source->dimension.empty() &&
                 source->width == 1 && !source->isClock && source->asReset == EMPTY,
             "invalid guarded-execution candidate %s", node->name.c_str());
      ExpTree* tree = node->assignTree.front();
      ENode* original = tree->getRoot();
      Assert(original && !original->nodePtr && !original->child.empty() && pureExpr(original),
             "impure guarded-execution candidate %s", node->name.c_str());

      ENode* condition = new ENode(source);
      condition->setWidth(1, source->sign);
      if (encoded < 0) {
        ENode* negate = new ENode(OP_NOT);
        negate->setWidth(1, false);
        negate->addChild(condition);
        condition = negate;
      }
      ENode* gated = new ENode(OP_WHEN);
      gated->setWidth(node->width, node->sign);
      gated->addChild(condition);
      gated->addChild(original);
      ENode* inactive = new ENode(OP_INVALID);
      inactive->setWidth(node->width, node->sign);
      gated->addChild(inactive);
      tree->setRoot(gated);
      tree->clearInfo();

      // The condition was not necessarily a data input of the original RHS.
      // Add both directions before partitioning so scheduler dependencies,
      // local ordering and ownership include the new control read.
      node->addPrev(source);
      source->addNext(node);
      conditions.insert(sourceId);
      ++transformed;
      std::fprintf(selected, "%d\t%d\t%s\n", node->id, encoded, node->name.c_str());
    }
  }
  Assert(std::fclose(selected) == 0, "cannot finish guarded-execution report");
  std::fprintf(stderr, "[mt-structural] guarded-execution nodes=%d conditions=%zu\n",
               transformed, conditions.size());
  return transformed;
}
