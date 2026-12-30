// Late, basic-block-local SIMD packing of isomorphic integer expression DAGs.
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/Allocator.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Transforms/Utils/Local.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

using namespace llvm;
namespace {
constexpr unsigned MinGroup = 4, MaxLanes = 16, MaxDepth = 192;

bool supported(Type *ty) {
  auto *t = dyn_cast<IntegerType>(ty);
  if (!t) return false;
  unsigned w = t->getBitWidth();
  return w == 1 || w == 8 || w == 16 || w == 32 || w == 64;
}
bool pure(unsigned op) {
  switch (op) {
  case Instruction::And: case Instruction::Or: case Instruction::Xor:
  case Instruction::Add: case Instruction::Sub: case Instruction::Mul:
  case Instruction::Shl: case Instruction::LShr: case Instruction::AShr:
  case Instruction::ICmp: case Instruction::Select:
  case Instruction::ZExt: case Instruction::SExt: case Instruction::Trunc:
    return true;
  default: return false;
  }
}
struct Node {
  Value *v = nullptr;
  Node *arg[3] = {};
  unsigned sig = 0, pos = 0, barrier = 0, depth = 0, work = 0, widest = 0;
  ICmpInst::Predicate pred = ICmpInst::BAD_ICMP_PREDICATE;
  uint64_t offset = 0;
  bool taken = false;
  unsigned bits() const { return v->getType()->getIntegerBitWidth(); }
  Instruction *inst() const { return cast<Instruction>(v); }
};
using Row = ArrayRef<Node *>;
using Key = std::tuple<unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, ConstantInt *>;

// A column is a tuple of actual scalar SSA values, in lane order. Two equal
// tuples are emitted exactly once even for a multiply-referenced DAG node.
struct Column {
  std::array<Node *, MaxLanes> lane;
  Column *child[3] = {};
  Value *value = nullptr;
  bool uniform = false, shuffle = false;
  unsigned span = 0;
  uint64_t base = 0;
  Node *readBefore = nullptr;
};
class Plan {
  Argument *model;
  Row roots;
  unsigned count;
  Node *point;
  BumpPtrAllocator arena;
  DenseMap<Row, Column *> memo;
  SmallVector<Column *, 32> order;
  DenseSet<Node *> retain;
  DenseMap<std::pair<unsigned, uint64_t>, Node *> locations;
  SmallVector<Node *, 64> killed;

  Column *collect(Row row) {
    if (auto *prev = memo.lookup(row)) return prev;
    if (llvm::any_of(row, [](Node *n) { return n->taken; })) return nullptr;
    auto *c = new (arena.Allocate<Column>()) Column;
    std::copy(row.begin(), row.end(), c->lane.begin());
    Node *first = row.front();
    c->uniform = llvm::all_of(row, [first](Node *x) { return first == x; });
    if (c->uniform) {
      retain.insert(first);
    } else if (first->depth) {
      std::array<Node *, MaxLanes> next;
      for (unsigned a = 0; a < first->inst()->getNumOperands(); ++a) {
        for (unsigned j = 0; j < count; ++j) next[j] = row[j]->arg[a];
        c->child[a] = collect(Row(next.data(), count));
        if (!c->child[a]) return nullptr;
      }
    } else {
      for (Node *n : row) locations.try_emplace({n->bits(), n->offset}, n);
    }
    memo.try_emplace(Row(c->lane.data(), count), c);
    order.push_back(c);
    return c;
  }

  // Form a single exact-footprint load only when every element was already
  // read and all those reads may legally observe the same memory version.
  bool contiguous(Column &c) {
    unsigned w = c.lane[0]->bits();
    if (w == 1) return false; // an array of scalar i1 loads is not packed memory
    unsigned step = w / 8, barrier = 0;
    uint64_t lo = UINT64_MAX, hi = 0;
    Node *start = point;
    auto include = [&](Node *v) {
      if (v->pos < start->pos) start = v;
      barrier = std::max(barrier, v->barrier);
    };
    for (Node *v : Row(c.lane.data(), count)) {
      include(v);
      lo = std::min(lo, v->offset);
      hi = std::max(hi, v->offset);
    }
    if (lo == hi || hi - lo + step > 64) return false;
    unsigned span = PowerOf2Ceil((hi - lo) / step + 1);
    for (unsigned j = 0; j < span; ++j) {
      Node *v = locations.lookup({w, lo + j * step});
      if (!v) return false;
      include(v);
    }
    if (barrier >= start->pos) return false;
    bool shuffle = span != count;
    for (unsigned j = 0; j < count; ++j) {
      uint64_t d = c.lane[j]->offset - lo;
      if (d % step) return false;
      shuffle |= d != j * step;
    }
    c.base = lo;
    c.readBefore = start;
    c.span = span;
    c.shuffle = shuffle;
    return true;
  }

  unsigned removable() {
    // Simulate reference-counted DCE, not the sum of the lanes' tree sizes.
    DenseMap<Node *, unsigned> removed;
    killed.append(roots.begin(), roots.end());
    unsigned credit = 0;
    for (unsigned k = 0; k < killed.size(); ++k) {
      Node *n = killed[k];
      auto *i = n->inst();
      if (!isa<TruncInst>(i) && (!isa<ZExtInst>(i) || n->arg[0]->bits() == 1)) ++credit;
      for (Node *x : n->arg) {
        if (!x || !x->pos || retain.contains(x)) continue;
        auto [it, fresh] = removed.try_emplace(x, 0);
        if (fresh) it->second = x->v->getNumUses();
        if (--it->second == 0) killed.push_back(x);
      }
    }
    return credit;
  }

  Value *readVector(Column &c) const {
    IRBuilder<> at(c.readBefore->inst());
    auto *t = FixedVectorType::get(c.lane[0]->v->getType(), c.span);
    auto *p = at.CreateConstGEP1_64(at.getInt8Ty(), model, c.base);
    Value *v = at.CreateAlignedLoad(t, p, Align(1));
    if (!c.shuffle) return v;
    SmallVector<int, MaxLanes> mask;
    for (Node *n : Row(c.lane.data(), count)) mask.push_back((n->offset - c.base) / (n->bits() / 8));
    return at.CreateShuffleVector(v, mask);
  }

  Value *emitOp(IRBuilder<> &b, Column &c, FixedVectorType *ty) const {
    Node *node = c.lane[0];
    Instruction *i = node->inst();
    Value *x = c.child[0]->value;
    if (i->isCast()) return b.CreateCast(Instruction::CastOps(i->getOpcode()), x, ty);
    Value *y = c.child[1]->value;
    if (isa<ICmpInst>(i)) return b.CreateICmp(node->pred, x, y);
    if (isa<SelectInst>(i)) return b.CreateSelect(x, y, c.child[2]->value);
    return b.CreateBinOp(Instruction::BinaryOps(i->getOpcode()), x, y);
  }
public:
  Plan(Argument *arg, Row group) : model(arg), roots(group), count(group.size()), point(group.front()) {}
  bool profitable() {
    // All instructions are in the same block and no promoted read crosses
    // an unknown clobber, an ordering operation, or a write to its bytes.
    if (llvm::any_of(roots, [&](Node *r) { return r->barrier >= point->pos; })) return false;
    if (!collect(roots)) return false;
    unsigned cost = count * (point->bits() == 1 ? 2 : 1) + (point->bits() * count - 1) / 128;
    for (Column *c : order) {
      Node *n = c->lane[0];
      if (c->uniform) cost += n->pos != 0;
      else if (n->depth) {
        bool heavy = n->bits() == 8 && (n->inst()->isShift() || n->inst()->getOpcode() == Instruction::Mul);
        cost += heavy ? 3 : 1;
      } else if (contiguous(*c)) cost += 1 + c->shuffle;
      else {
        cost += count;
        for (Node *x : Row(c->lane.data(), count)) retain.insert(x);
      }
    }
    return removable() >= cost + std::max(2u, count / 2);
  }
  void emit(SmallVectorImpl<WeakTrackingVH> &dead) {
    IRBuilder<> b(point->inst());
    DenseMap<Node *, Value *> advanced;
    for (Column *c : order) {
      Node *n = c->lane[0];
      auto *ty = FixedVectorType::get(n->v->getType(), count);
      if (c->uniform) {
        c->value = b.CreateVectorSplat(count, n->v);
      } else if (n->depth) {
        c->value = emitOp(b, *c, ty);
      } else if (c->span) {
        c->value = readVector(*c);
      } else {
        Value *v = PoisonValue::get(ty);
        for (unsigned j = 0; j < count; ++j) {
          Node *x = c->lane[j];
          Value *val = x->v;
          if (x->pos > point->pos) {
            auto [it, fresh] = advanced.try_emplace(x, nullptr);
            if (fresh) {
              auto *ptr = b.CreateConstGEP1_64(b.getInt8Ty(), model, x->offset);
              it->second = b.CreateAlignedLoad(x->v->getType(), ptr, cast<LoadInst>(x->v)->getAlign());
            }
            val = it->second;
          }
          v = b.CreateInsertElement(v, val, uint64_t(j));
        }
        c->value = v;
      }
    }
    Value *v = order.back()->value;
    for (unsigned j = 0; j < count; ++j) {
      Instruction *root = roots[j]->inst();
      root->replaceAllUsesWith(b.CreateExtractElement(v, uint64_t(j)));
      dead.push_back(root);
    }
    for (Node *n : killed) if (n->depth) n->taken = true;
  }
};

class Block {
  Argument *model;
  const DataLayout &dl;
  BumpPtrAllocator arena;
  DenseMap<Key, unsigned> shapes;
  std::vector<SmallVector<Node *, 4>> classes;
  DenseMap<Value *, Node *> known;
  DenseMap<uint64_t, unsigned> writes;
  unsigned pos = 0, barrier = 0;

  bool address(Value *p, uint64_t &off) const {
    int64_t d;
    if (GetPointerBaseWithConstantOffset(p, d, dl) != model || d < 0) return false;
    off = d;
    return true;
  }
  void remember(Node n) {
    unsigned a[3] = {};
    for (unsigned k = 0; k < 3; ++k) if (n.arg[k]) a[k] = n.arg[k]->sig;
    unsigned op = n.pos ? n.inst()->getOpcode() : 0;
    Key key{op, n.bits(), unsigned(n.pred), a[0], a[1], a[2], dyn_cast<ConstantInt>(n.v)};
    auto [it, fresh] = shapes.try_emplace(key, classes.size() + 1);
    if (fresh) classes.emplace_back();
    n.sig = it->second;
    auto *saved = new (arena.Allocate<Node>()) Node(n);
    known.try_emplace(n.v, saved);
    if (n.work >= 2) classes[n.sig - 1].push_back(saved);
  }
  void noteStore(StoreInst &i) {
    uint64_t off;
    TypeSize bytes = dl.getTypeStoreSize(i.getValueOperand()->getType());
    if (!i.isSimple() || bytes.isScalable() || bytes.getFixedValue() > 64 || !address(i.getPointerOperand(), off)) {
      barrier = pos;
      return;
    }
    for (uint64_t j = 0; j < bytes.getFixedValue(); ++j) writes[off + j] = pos;
  }
  void noteLoad(LoadInst &i) {
    if (!i.isSimple()) { barrier = pos; return; }
    Node n;
    if (!supported(i.getType()) || !address(i.getPointerOperand(), n.offset)) return;
    n.v = &i;
    n.pos = pos;
    n.widest = n.bits();
    n.barrier = barrier;
    for (unsigned k = 0; k < (n.bits() + 7) / 8; ++k)
      n.barrier = std::max(n.barrier, writes.lookup(n.offset + k));
    remember(n);
  }
  void noteOp(Instruction &i) {
    if (!pure(i.getOpcode()) || !supported(i.getType())) return;
    Node n;
    n.v = &i;
    n.pos = pos;
    n.widest = n.bits();
    n.work = 1;
    if (i.isShift()) {
      auto *c = dyn_cast<ConstantInt>(i.getOperand(1));
      if (!c || c->getValue().uge(n.bits())) return;
    }
    for (unsigned k = 0; k < i.getNumOperands(); ++k) {
      Value *v = i.getOperand(k);
      Node *a = known.lookup(v);
      if (!a) {
        if (!isa<ConstantInt>(v) || !supported(v->getType())) return;
        Node imm;
        imm.v = v;
        imm.widest = imm.bits();
        remember(imm);
        a = known.lookup(v);
      }
      n.arg[k] = a;
      n.depth = std::max(n.depth, a->depth + 1);
      n.work = std::min(65535u, n.work + a->work);
      n.barrier = std::max(n.barrier, a->barrier);
      n.widest = std::max(n.widest, a->widest);
    }
    if (n.depth > MaxDepth) return;
    if (auto *cmp = dyn_cast<ICmpInst>(&i)) {
      n.pred = cmp->getPredicate();
      auto swap = cmp->getSwappedPredicate();
      if (n.pred > swap || (n.pred == swap && n.arg[0]->sig > n.arg[1]->sig)) {
        n.pred = swap;
        std::swap(n.arg[0], n.arg[1]);
      }
    } else if (i.isCommutative() && n.arg[0]->sig > n.arg[1]->sig) std::swap(n.arg[0], n.arg[1]);
    remember(n);
  }
public:
  Block(Argument *arg, const DataLayout &layout) : model(arg), dl(layout) {}
  bool run(BasicBlock &bb) {
    for (auto &i : bb) {
      ++pos;
      if (auto *l = dyn_cast<LoadInst>(&i)) noteLoad(*l);
      else if (auto *st = dyn_cast<StoreInst>(&i)) noteStore(*st);
      else if (isa<CallBase, FenceInst>(i) || i.mayHaveSideEffects()) barrier = pos;
      else noteOp(i);
    }
    SmallVector<unsigned, 32> priority;
    for (unsigned j = 0; j < classes.size(); ++j)
      if (classes[j].size() >= MinGroup) priority.push_back(j);
    llvm::sort(priority, [&](unsigned a, unsigned b) {
      Node *x = classes[a][0], *y = classes[b][0];
      if (x->depth != y->depth) return x->depth > y->depth;
      if (x->work != y->work) return x->work > y->work;
      return a < b;
    });
    SmallVector<WeakTrackingVH, 32> dead;
    for (unsigned sig : priority) {
      auto &list = classes[sig];
      llvm::erase_if(list, [](Node *n) { return n->taken; });
      Row tail(list);
      while (tail.size() >= MinGroup) {
        unsigned maxSize = tail.front()->widest > 32 ? 8 : MaxLanes;
        unsigned size = llvm::bit_floor(std::min(size_t(maxSize), tail.size()));
        for (; size >= MinGroup; size /= 2) {
          Plan plan(model, tail.take_front(size));
          if (!plan.profitable()) continue;
          plan.emit(dead);
          break;
        }
        tail = tail.drop_front(size >= MinGroup ? size : 1);
      }
    }
    if (dead.empty()) return false;
    RecursivelyDeleteTriviallyDeadInstructions(dead, nullptr, nullptr);
    return true;
  }
};

struct BitSliceArray : RequiredPassInfoMixin<BitSliceArray> {
  PreservedAnalyses run(Module &m, ModuleAnalysisManager &) {
    bool changed = false;
    for (Function &f : m) {
      if (f.isDeclaration() || f.arg_size() != 1 || !f.getReturnType()->isVoidTy() ||
          !f.getArg(0)->getType()->isPointerTy() || f.getArg(0)->getType()->getPointerAddressSpace() != 0) continue;
      for (BasicBlock &bb : f) changed |= Block(f.getArg(0), m.getDataLayout()).run(bb);
    }
    if (changed && verifyModule(m, &errs())) report_fatal_error("BitSliceArray invalid IR");
    errs() << "gsim-mt: bitslice complete\n";
    return changed ? PreservedAnalyses::none() : PreservedAnalyses::all();
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "BitSliceArray", LLVM_VERSION_STRING, [](PassBuilder &p) {
    p.registerOptimizerLastEPCallback([](ModulePassManager &pm, OptimizationLevel, ThinOrFullLTOPhase) {
      pm.addPass(BitSliceArray());
    });
  }};
}
