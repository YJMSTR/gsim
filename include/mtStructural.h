#ifndef MT_STRUCTURAL_H
#define MT_STRUCTURAL_H

#include <cstdint>
#include <unordered_map>

class graph;

struct MtStructuralSite {
  enum Kind : unsigned { Index = 1, Tag = 2, Packed = 4, Guard = 8, ExistingIndex = 16 };
  unsigned kinds = 0;
  int guard = 0; // signed (selector node ID + 2)
  int lanes = 0;
  bool demandGuard = false; // backward demand proof; unlike Guard, eligible for execution gating
};

using MtStructuralSites = std::unordered_map<int, MtStructuralSite>;

// Read-only, after graph simplification and before MTask formation.
MtStructuralSites censusMtStructure(const graph& graph);
// Add demand-proven guards and their data dependencies before MTask formation.
int applyMtGuardedExecution(graph& graph, MtStructuralSites& sites);

#endif
