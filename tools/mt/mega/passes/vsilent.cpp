// Late producer-side suppression of redundant scalar and vector stores.
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"
#include <cstdint>
#include <cstdlib>

using namespace llvm;
namespace {
struct Site {
  StoreInst *store;
  unsigned line, bits;
};

// The comparison reads the destination. Relax write-only contracts on the
// original task and its direct callers, including parents of split tasks.
template<class F> void relax(F &fn) {
  for (unsigned a = 0; a < fn.arg_size(); ++a) {
    fn.removeParamAttr(a, Attribute::Initializes);
    fn.removeParamAttr(a, Attribute::WriteOnly);
  }
  fn.setMemoryEffects(fn.getMemoryEffects() | MemoryEffects::argMemOnly(ModRefInfo::Ref));
}

struct SilentStores : RequiredPassInfoMixin<SilentStores> {
  PreservedAnalyses run(Module &m, ModuleAnalysisManager &) {
    const char *lines = std::getenv("GSIM_MT_LINE_CLASSES");
    const char *bodies = std::getenv("GSIM_MT_BODIES");
    if (!lines || !bodies) report_fatal_error("missing task metadata");
    auto file = MemoryBuffer::getFile(lines, false, false);
    if (!file) report_fatal_error("cannot map static line classes");
    StringRef tags = (*file)->getBuffer();
    SmallVector<StringRef, 32> allowed;
    StringRef(bodies).split(allowed, ',', -1, false);
    StringSet<> names;
    for (StringRef n : allowed) names.insert(n);
    if (names.empty()) report_fatal_error("missing body list");

    const auto &dl = m.getDataLayout();
    SmallPtrSet<Function *, 32> modified;
    for (auto &f : m) {
      if (f.isDeclaration() || !names.contains(f.getName().split(".child.").first)) continue;
      if (f.arg_size() != 1 || !f.getArg(0)->getType()->isPointerTy() || !f.getReturnType()->isVoidTy())
        report_fatal_error("unexpected task ABI");
      DenseMap<unsigned, unsigned> density;
      SmallVector<Site, 64> sites;
      for (auto &i : instructions(f)) {
        auto *s = dyn_cast<StoreInst>(&i);
        if (!s || !s->isSimple() || s->getPointerAddressSpace() != 0) continue;
        int64_t off;
        Value *dst = s->getPointerOperand();
        if (GetPointerBaseWithConstantOffset(dst, off, dl) != f.getArg(0) || off < 0 ||
            uint64_t(off) / 64 >= tags.size()) continue;
        const unsigned line = off / 64;
        if (!tags[line]) continue;
        // Count all simple tagged stores before filtering by width or type.
        ++density[line];
        Type *ty = s->getValueOperand()->getType();
        unsigned bits;
        if (auto *scalar = dyn_cast<IntegerType>(ty)) {
          bits = scalar->getBitWidth();
          if (bits != 8 && bits != 16 && bits != 32 && bits != 64 && bits != 128) continue;
        } else {
          auto *vec = dyn_cast<FixedVectorType>(ty);
          if (!vec || !vec->getElementType()->isIntegerTy()) continue;
          const auto width = vec->getPrimitiveSizeInBits().getFixedValue();
          if (width > 512 || width % 8) continue;
          bits = width;
        }
        if (off % 64 + bits / 8 > 64) continue;
        sites.push_back({s, line, bits});
      }
      for (auto [s, line, bits] : sites) {
        if ((uint8_t(tags[line]) & 15) < 2 || density[line] > 8) continue;
        modified.insert(&f);
        IRBuilder<> b(s);
        // Freeze once for both the original typed store and its whole-value test.
        Value *next = b.CreateFreeze(s->getValueOperand());
        s->setOperand(0, next);
        auto *word = b.getIntNTy(bits);
        Value *newBits = b.CreateBitCast(next, word);
        // Compare the current destination, not a snapshot: preceding stores may
        // already have changed it. Never read padding or another writer's bytes.
        Value *old = b.CreateAlignedLoad(word, s->getPointerOperand(), s->getAlign());
        Value *different = b.CreateICmpNE(b.CreateFreeze(old), newBits);
        auto *term = SplitBlockAndInsertIfThen(different, s, false);
        s->moveBefore(term->getIterator());
      }
    }
    SmallVector<Function *, 32> work(modified.begin(), modified.end());
    while (!work.empty()) {
      auto *f = work.pop_back_val();
      relax(*f);
      for (auto *u : f->users()) {
        auto *c = dyn_cast<CallBase>(u);
        if (!c || c->getCalledFunction() != f) continue;
        relax(*c);
        if (modified.insert(c->getFunction()).second) work.push_back(c->getFunction());
      }
    }
    if (verifyModule(m, &errs())) report_fatal_error("SilentStores invalid IR");
    errs() << "gsim-mt: vsilent complete\n";
    return modified.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION, "SilentStores", LLVM_VERSION_STRING, [](PassBuilder &p) {
    p.registerOptimizerLastEPCallback([](ModulePassManager &pm, OptimizationLevel, ThinOrFullLTOPhase) {
      pm.addPass(SilentStores());
    });
  }};
}
