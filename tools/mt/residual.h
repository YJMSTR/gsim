#pragma once

#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/PostOrderIterator.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Analysis/ConstantFolding.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/IR/CFG.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>

#include <algorithm>
#include <cstdint>

namespace residual {
using namespace llvm;

inline bool branch(const Instruction& term, unsigned successors) {
  return StringRef(term.getOpcodeName()) == "br" && term.getNumSuccessors() == successors;
}

// Select substitutions, not just checks. A load outside this projection is
// left in the original IR. If folding cannot eliminate it, the residual still
// reads its real value. Only replaced loads can require a runtime certificate.
class Projection {
  DenseMap<Value*, ConstantInt*> known;
  SmallPtrSet<BasicBlock*, 32> reachable;
  SmallPtrSet<Instruction*, 32> live;
  SmallVector<Instruction*, 64> pending;

  ConstantInt* value(Value* v) const {
    if (auto* c = dyn_cast<ConstantInt>(v)) return c;
    return known.lookup(v);
  }

  Value* absorber(Instruction& i) const {
    if ((i.getOpcode() != Instruction::And && i.getOpcode() != Instruction::Or &&
         i.getOpcode() != Instruction::Mul) || i.hasPoisonGeneratingFlags()) return nullptr;
    for (Value* operand : i.operands()) {
      auto* c = value(operand);
      if (c && (i.getOpcode() == Instruction::Or ? c->isMinusOne() : c->isZero())) return operand;
    }
    return nullptr;
  }

  void evaluate(Instruction& i) {
    if (!i.getType()->isIntegerTy() || !isa<BinaryOperator, CastInst, ICmpInst, SelectInst>(i) ||
        i.hasPoisonGeneratingFlags()) return;
    if (auto* select = dyn_cast<SelectInst>(&i)) {
      if (auto* c = value(select->getCondition())) {
        if (auto* v = value(c->isZero() ? select->getFalseValue() : select->getTrueValue())) known[&i] = v;
      }
      return;
    }
    if (auto* op = absorber(i)) {
      known[&i] = value(op);
      return;
    }
    SmallVector<Constant*, 2> operands;
    for (Value* arg : i.operands()) {
      auto* c = value(arg);
      if (!c) return;
      operands.push_back(c);
    }
    if (auto* c = dyn_cast_or_null<ConstantInt>(ConstantFoldInstOperands(&i, operands, i.getFunction()->getDataLayout())))
      known[&i] = c;
  }

  bool possible(BasicBlock* from, BasicBlock* to) const {
    auto* term = from->getTerminator();
    if (branch(*term, 2)) {
      if (auto* c = value(term->getOperand(0))) return term->getSuccessor(c->isZero()) == to;
    }
    return true;
  }

  void demand(Value* v) {
    auto* i = dyn_cast<Instruction>(v);
    if (i && live.insert(i).second) pending.push_back(i);
  }

 public:
  void candidate(LoadInst* load, ConstantInt* guess) { known[load] = guess; }
  ConstantInt* replacement(LoadInst* load) const { return live.contains(load) ? known.lookup(load) : nullptr; }

  void project(Function& f) {
    if (known.empty()) return;
    for (auto* block : ReversePostOrderTraversal<Function*>(&f))
      for (auto& i : *block) evaluate(i);

    SmallVector<BasicBlock*, 16> todo{&f.getEntryBlock()};
    while (!todo.empty()) {
      auto* block = todo.pop_back_val();
      if (!reachable.insert(block).second) continue;
      for (auto* next : successors(block))
        if (possible(block, next)) todo.push_back(next);
      for (auto& i : *block) {
        if (auto* load = dyn_cast<LoadInst>(&i)) {
          demand(load->getPointerOperand());
        } else if (i.isTerminator() || i.mayReadOrWriteMemory() || i.mayHaveSideEffects() || isa<CallBase>(i) ||
                   i.getOpcode() == Instruction::SDiv || i.getOpcode() == Instruction::UDiv ||
                   i.getOpcode() == Instruction::SRem || i.getOpcode() == Instruction::URem) {
          demand(&i);
        }
      }
    }
    while (!pending.empty()) {
      auto* i = pending.pop_back_val();
      if (auto* phi = dyn_cast<PHINode>(i)) {
        for (unsigned j = 0; j < phi->getNumIncomingValues(); ++j) {
          auto* from = phi->getIncomingBlock(j);
          if (reachable.contains(from) && possible(from, phi->getParent())) demand(phi->getIncomingValue(j));
        }
        continue;
      }
      if (auto* select = dyn_cast<SelectInst>(i)) {
        if (auto* c = value(select->getCondition())) {
          demand(select->getCondition());
          demand(c->isZero() ? select->getFalseValue() : select->getTrueValue());
          continue;
        }
      }
      if (auto* op = absorber(*i)) demand(op);
      else for (Value* operand : i->operands()) demand(operand);
    }
  }
};

// In a chain of enabled writes the operands are often computed before every
// enable. Sink single-action work into its existing branch, without moving a
// store, speculating a load, or duplicating an expression shared by actions.
inline unsigned sinkEnabledWrites(Function& f, uint64_t size) {
  if (f.size() < 65) return 0;
  SmallPtrSet<BasicBlock*, 32> actions, visited;
  SmallVector<Instruction*, 64> movable;
  using Span = std::pair<uint64_t, uint64_t>;
  SmallVector<Span, 32> reads, writes;
  auto record = [&](Value* ptr, uint64_t n, auto& spans) {
    int64_t offset = 0;
    if (!n || n > size || GetPointerBaseWithConstantOffset(ptr, offset, f.getDataLayout()) != f.getArg(0) ||
        offset < 0 || uint64_t(offset) > size - n) return false;
    spans.emplace_back(offset, offset + n);
    return true;
  };
  auto width = [](Type* type) -> unsigned {
    return type->isIntegerTy() && type->getIntegerBitWidth() % 8 == 0 ? type->getIntegerBitWidth() / 8 : 0;
  };
  auto inspect = [&](BasicBlock* block, bool action) {
    if (!visited.insert(block).second) return false;
    size_t count = writes.size();
    for (auto& i : *block) {
      if (i.isTerminator()) break;
      if (auto* load = dyn_cast<LoadInst>(&i)) {
        if (!load->isSimple() || !record(load->getPointerOperand(), width(load->getType()), reads)) return false;
      } else if (auto* store = dyn_cast<StoreInst>(&i)) {
        if (!action || !store->isSimple() ||
            !record(store->getPointerOperand(), width(store->getValueOperand()->getType()), writes)) return false;
      } else if (auto* fill = dyn_cast<MemSetInst>(&i)) {
        auto* n = dyn_cast<ConstantInt>(fill->getLength());
        if (!action || fill->isVolatile() || !n || !record(fill->getDest(), n->getLimitedValue(), writes)) return false;
      } else if (!isa<GetElementPtrInst, ICmpInst, SelectInst, ZExtInst, SExtInst, TruncInst, BinaryOperator>(i) ||
                 !isSafeToSpeculativelyExecute(&i)) {
        return false;
      }
      if (!action) movable.push_back(&i);
    }
    return !action || writes.size() > count;
  };
  auto leadsTo = [](BasicBlock* a, BasicBlock* b) {
    auto* term = a->getTerminator();
    return branch(*term, 1) && term->getSuccessor(0) == b;
  };
  BasicBlock* test = &f.getEntryBlock();
  for (;;) {
    if (!inspect(test, false)) return 0;
    auto* term = test->getTerminator();
    if (isa<ReturnInst>(term)) break;
    if (!branch(*term, 2)) return 0;
    auto* action = term->getSuccessor(0);
    auto* next = term->getSuccessor(1);
    if (leadsTo(next, action)) std::swap(action, next);
    if (!leadsTo(action, next) || action->getSinglePredecessor() != test || !inspect(action, true)) return 0;
    actions.insert(action);
    test = next;
  }
  if (visited.size() != f.size() || actions.size() < 32) return 0;
  // Overlapping stores keep their original priority. A read that could
  // observe an earlier write disqualifies the entire transformation.
  llvm::sort(reads);
  llvm::sort(writes);
  auto r = reads.begin();
  for (auto [begin, end] : writes) {
    while (r != reads.end() && r->second <= begin) ++r;
    if (r != reads.end() && r->first < end) return 0;
  }
  bool changed = false;
  for (Instruction* i : llvm::reverse(movable)) {
    if (i->use_empty()) continue;
    auto* block = cast<Instruction>(*i->user_begin())->getParent();
    if (!actions.contains(block) || !llvm::all_of(i->users(), [block](User* u) {
          return cast<Instruction>(u)->getParent() == block;
        })) continue;
    i->moveBefore(*block, block->begin());
    changed = true;
  }
  return changed ? actions.size() : 0;
}
}  // namespace residual
