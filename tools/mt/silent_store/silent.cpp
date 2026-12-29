// LLVM 23 late, producer-side silent-store pass. No runtime profile inputs.
#include <cstdlib>
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Analysis/ValueTracking.h"
#include "llvm/IR/IRBuilder.h"
#include "llvm/IR/InstIterator.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Verifier.h"
#include "llvm/Passes/PassBuilder.h"
#include "llvm/Plugins/PassPlugin.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Transforms/Utils/BasicBlockUtils.h"

using namespace llvm;
namespace {
struct Site {
  StoreInst *store;
  unsigned line, tag, offset, index, bits;
};

// A previous write-only contract is no longer justified. Cover direct callers
// too (in particular the original serial fork parent -> private child calls).
template<class F> void relax(F &fn, bool audit) {
  for (unsigned a=0; a<fn.arg_size(); ++a) {
    fn.removeParamAttr(a,Attribute::Initializes);
    fn.removeParamAttr(a,Attribute::WriteOnly);
  }
  fn.setMemoryEffects(audit ? MemoryEffects::unknown() :
                      fn.getMemoryEffects() | MemoryEffects::argMemOnly(ModRefInfo::Ref));
}

static GlobalVariable *auditStorage(Module &m) {
  auto *ty=ArrayType::get(Type::getInt64Ty(m.getContext()),8);
  auto *v=new GlobalVariable(m,ty,false,GlobalValue::ExternalLinkage,nullptr,
         "astra_counts",nullptr,GlobalVariable::LocalExecTLSModel);
  v->setDSOLocal(true);
  v->setAlignment(Align(64));
  return v;
}

static void account(IRBuilder<> &b, GlobalVariable *v, unsigned idx, Value *add) {
  auto *p=b.CreateInBoundsGEP(v->getValueType(),v,{b.getInt32(0),b.getInt32(idx)});
  b.CreateStore(b.CreateAdd(b.CreateLoad(b.getInt64Ty(),p),add),p);
}

struct SilentStores : RequiredPassInfoMixin<SilentStores> {
  PreservedAnalyses run(Module &m, ModuleAnalysisManager &) {
    const auto mode=StringRef(std::getenv("ASTRA_MODE"));
    const bool audit=mode=="audit";
    const auto variant=StringRef(std::getenv("VS_VEC"));
    if (variant!="0" && variant!="1") report_fatal_error("set VS_VEC to 0 or 1");
    const bool extend=variant=="1";
    std::string selected;
    raw_string_ostream records(selected);
    if (!audit && mode!="sparse" && mode!="broad") report_fatal_error("unknown store policy");
    auto file=MemoryBuffer::getFile(std::getenv("ASTRA_LINES"),false,false);
    if (!file) report_fatal_error("cannot map static line classes");
    StringRef tags=(*file)->getBuffer();
    SmallVector<StringRef,32> allowed;
    StringRef(std::getenv("ASTRA_BODIES")).split(allowed,',',-1,false);
    StringSet<> names;
    for (StringRef n:allowed) names.insert(n);
    if (names.empty()) report_fatal_error("missing body list");
    const auto &dl=m.getDataLayout();
    GlobalVariable *counts=nullptr;
    SmallPtrSet<Function *,32> modified;
    unsigned functions=0,groups=0,totals[4]={},bytes=0;
    for (auto &f:m) {
      if (f.isDeclaration() || !names.contains(f.getName().split(".child.").first)) continue;
      if (f.arg_size()!=1 || !f.getArg(0)->getType()->isPointerTy() || !f.getReturnType()->isVoidTy())
        report_fatal_error("unexpected task ABI");
      ++functions;
      DenseMap<unsigned,unsigned> density;
      SmallVector<Site,64> sites;
      for (auto &i:instructions(f)) {
        auto *s=dyn_cast<StoreInst>(&i);
        if (!s || !s->isSimple() || s->getPointerAddressSpace()!=0) continue;
        int64_t off;
        Value *dst=s->getPointerOperand();
        if (GetPointerBaseWithConstantOffset(dst,off,dl)!=f.getArg(0) || off<0 ||
            uint64_t(off)/64>=tags.size()) continue;
        const unsigned line=off/64, tag=uint8_t(tags[line]);
        if (!tag) continue;
        // Density counts every simple tagged store, even if its type is rejected.
        const unsigned index=++density[line];
        Type *ty=s->getValueOperand()->getType();
        unsigned bits;
        if (auto *scalar=dyn_cast<IntegerType>(ty)) {
          bits=scalar->getBitWidth();
          if (bits!=8 && bits!=16 && bits!=32 && bits!=64 && !(extend && bits==128)) continue;
        } else {
          auto *vec=dyn_cast<FixedVectorType>(ty);
          if (!extend || !vec || !vec->getElementType()->isIntegerTy()) continue;
          const auto width=vec->getPrimitiveSizeInBits().getFixedValue();
          if (width>512 || width%8) continue;
          bits=width;
        }
        if (off%64+bits/8>64) continue;
        sites.push_back({s,line,tag,unsigned(off%64),index,bits});
      }
      DenseMap<unsigned,bool> seen;
      for (auto [s,line,tag,offset,index,bits]:sites) {
        const unsigned n=density[line], ccd=tag&15;
        const bool narrow=ccd>=3 && n<=4;
        if (!narrow && (mode=="sparse" || ccd<2 || n>8)) continue;
        const unsigned bucket=(narrow?0:2)+unsigned((tag&16)!=0);
        if (seen.try_emplace(line,true).second) ++groups;
        ++totals[bucket];
        modified.insert(&f);
        IRBuilder<> b(s);
        Value *next=b.CreateFreeze(s->getValueOperand());
        s->setOperand(0,next);
        records<<"VS-SITE "<<f.getName()<<' '<<line<<' '<<offset<<' '<<index<<' '<<n
               <<' '<<tag<<' '<<bits<<' '<<*next->getType()<<'\n';
        bytes+=bits/8;
        // Freeze once for both the original typed store and its whole-value test.
        auto *word=b.getIntNTy(bits);
        Value *newBits=b.CreateBitCast(next,word);
        // Do not read padding or other producers' bytes. Do not compare a Q copy:
        // earlier stores on this same path can have changed the actual D value.
        Value *old=b.CreateAlignedLoad(word,s->getPointerOperand(),s->getAlign());
        Value *different=b.CreateICmpNE(b.CreateFreeze(old),newBits);
        if (audit) {
          if (!counts) counts=auditStorage(m);
          account(b,counts,2*bucket,b.getInt64(1));
          account(b,counts,2*bucket+1,b.CreateZExt(different,b.getInt64Ty()));
        }
        auto *term=SplitBlockAndInsertIfThen(different,s,false);
        s->moveBefore(term->getIterator());
      }
    }
    SmallVector<Function *,32> work(modified.begin(),modified.end());
    while (!work.empty()) {
      auto *f=work.pop_back_val();
      relax(*f,audit);
      for (auto *u:f->users()) {
        auto *c=dyn_cast<CallBase>(u);
        if (!c || c->getCalledFunction()!=f) continue;
        relax(*c,audit);
        if (modified.insert(c->getFunction()).second) work.push_back(c->getFunction());
      }
    }
    if (verifyModule(m,&errs())) report_fatal_error("IR verification failed");
    errs()<<selected;
    errs()<<"ASTRA-SITES "<<functions<<' '<<groups<<' '<<bytes;
    for (unsigned v:totals) errs()<<' '<<v;
    errs()<<'\n';
    return modified.empty() ? PreservedAnalyses::all() : PreservedAnalyses::none();
  }
};
} // namespace

extern "C" LLVM_ATTRIBUTE_WEAK PassPluginLibraryInfo llvmGetPassPluginInfo() {
  return {LLVM_PLUGIN_API_VERSION,"SilentStores",LLVM_VERSION_STRING,[](PassBuilder &p) {
    p.registerOptimizerLastEPCallback([](ModulePassManager &pm,OptimizationLevel,ThinOrFullLTOPhase) {
      pm.addPass(SilentStores());
    });
  }};
}
