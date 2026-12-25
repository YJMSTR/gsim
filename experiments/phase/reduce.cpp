// Build residuals, not executable entry points. The admission plan must discharge
// every `need` byte in a function before it may issue the corresponding residual.
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Dominators.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Passes/PassBuilder.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/IPO/GlobalDCE.h>
#include <llvm/Transforms/IPO/StripDeadPrototypes.h>
#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <vector>
using namespace llvm;
using namespace std;
using Byte = unsigned char;
static ExitOnError check;
static const Byte *values, *stableBits;
static uint64_t limit;

static int taskId(Function &f) {
    StringRef name=f.getName();
    if (!name.starts_with("_ZN") || !name.ends_with("Ev") || f.arg_size()!=1 || !f.getReturnType()->isVoidTy()) return -1;
    auto pos=name.rfind("mtTask");
    if (pos==StringRef::npos) return -1;
    unsigned id=0;
    return name.drop_front(pos+6).drop_back(2).getAsInteger(10,id) ? -1 : int(id);
}

struct Range {
    unsigned first, end;
    bool operator<(Range b) const {return tie(first,end)<tie(b.first,b.end);}
};

// Only direct natural-width integer loads. Never substitute a load that can
// observe a store by this invocation, even on mutually exclusive control paths.
struct Task {
    Function &f;
    const DataLayout &dl;
    int id;
    vector<pair<Range,LoadInst*>> inputs;
    vector<pair<Range,StoreInst*>> outputs;
    vector<ReturnInst*> exits;
    set<Range> need;
    string reason;
    unsigned replaced=0, reads=0, before=0;
    explicit Task(Function &fn, int t):f(fn),dl(f.getDataLayout()),id(t) {}
    Range address(Value *ptr, uint64_t n) {
        int64_t off=0;
        if (!n || GetPointerBaseWithConstantOffset(ptr,off,dl)!=f.getArg(0) || off<0 || uint64_t(off)+n>limit) return {};
        return {unsigned(off),unsigned(off+n)};
    }
    // A compiler-merged store may select a constant offset from different
    // predecessors. For indexed stores include the full range, including
    // holes, never only the addresses seen in a training run.
    bool boundedWrite(Value *ptr, uint64_t size) {
        auto *gep=dyn_cast<GEPOperator>(ptr);
        if (!gep || gep->getNumIndices()!=1 || !size || size>limit) return false;
        int64_t base=0;
        if(GetPointerBaseWithConstantOffset(gep->getPointerOperand(),base,dl)!=f.getArg(0)
           || base<0 || uint64_t(base)>limit-size) return false;
        auto step=dl.getTypeAllocSize(gep->getSourceElementType()).getFixedValue();
        Value *x=gep->getOperand(1);
        if (!step || !x->getType()->isIntegerTy(64) || dl.getIndexTypeSizeInBits(ptr->getType())!=64) return false;
        uint64_t last=(limit-size-base)/step;
        SmallVector<Range> ranges;
        auto exact=[&](Value *item) {
            auto *index=dyn_cast<ConstantInt>(item);
            if (!index || index->getZExtValue()>last) return false;
            uint64_t start=base+step*index->getZExtValue();
            ranges.push_back({unsigned(start),unsigned(start+size)});
            return true;
        };
        if(auto *phi=dyn_cast<PHINode>(x)) {
            for(Value *v:phi->incoming_values())if(!exact(v))return false;
        } else if(auto *sel=dyn_cast<SelectInst>(x)) {
            if(!exact(sel->getTrueValue()) || !exact(sel->getFalseValue()))return false;
        } else {
            uint64_t bound;
            if(auto *z=dyn_cast<ZExtInst>(x)) {
                bound=(uint64_t(1)<<z->getSrcTy()->getIntegerBitWidth())-1;
            } else if(auto *op=dyn_cast<BinaryOperator>(x);op&&op->getOpcode()==Instruction::And) {
                auto *mask=dyn_cast<ConstantInt>(op->getOperand(1));if(!mask)return false;
                bound=mask->getZExtValue();
            } else return false;
            if(bound>last || step*bound>65536)return false;
            ranges.push_back({unsigned(base),unsigned(base+step*bound+size)});
        }
        for(auto r:ranges)outputs.emplace_back(r,nullptr);
        return !ranges.empty();
    }
    void inspect() {
        for (Instruction &i:instructions(f)) {
            ++before;
            if (auto *ret=dyn_cast<ReturnInst>(&i)) {exits.push_back(ret);continue;}
            if (auto *load=dyn_cast<LoadInst>(&i)) {
                Type *ty=load->getType();
                if (!load->isSimple() || !ty->isIntegerTy() || ty->getIntegerBitWidth()%8) continue;
                auto r=address(load->getPointerOperand(),ty->getIntegerBitWidth()/8);
                if (r.end) {++reads;inputs.emplace_back(r,load);}
                continue;
            }
            if (!i.mayWriteToMemory()) continue;
            if (auto *st=dyn_cast<StoreInst>(&i)) {
                if (!st->isSimple()) {reason="volatile";continue;}
                auto p=st->getPointerOperand();
                if (isa<AllocaInst>(getUnderlyingObject(p))) continue;
                auto n=dl.getTypeStoreSize(st->getValueOperand()->getType()).getFixedValue();
                auto r=address(p,n);
                if (r.end) outputs.emplace_back(r,st);
                else if (!boundedWrite(p,n)) reason="indirect";
            } else if (auto *intr=dyn_cast<MemIntrinsic>(&i)) {
                auto p=intr->getDest(); if(isa<AllocaInst>(getUnderlyingObject(p))) continue;
                auto *len=dyn_cast<ConstantInt>(intr->getLength());
                Range r=len?address(p,len->getZExtValue()):Range{};
                if (!r.end || intr->isVolatile()) reason="bulk"; else outputs.emplace_back(r,nullptr);
            } else if (auto *call=dyn_cast<CallBase>(&i)) {
                Function *target=call->getCalledFunction();
                if (!target) {reason="opaque";continue;}
                StringRef name=target->getName();
                if (name.starts_with("llvm.lifetime.") || name.starts_with("llvm.assume") ||
                    name.starts_with("_Z13mtDeferAssert") || name.starts_with("_Z7gprintf") || name=="fflush") continue;
                reason="call";
            } else reason="other";
        }
    }
    void reduce() {
        if (!reason.empty()) return;
        vector<Range> stores;
        for(auto [r,st]:outputs) stores.push_back(r);
        std::sort(stores.begin(),stores.end());
        vector<Range> cover;
        for(auto r:stores) {
            if (!cover.empty() && r.first<=cover.back().end) cover.back().end=max(cover.back().end,r.end);
            else cover.push_back(r);
        }
        for (auto [r,load]:inputs) {
            auto next=lower_bound(cover.begin(),cover.end(),r.first,[](Range a,unsigned first){return a.end<=first;});
            if(next!=cover.end() && next->first<r.end) continue;
            if(!all_of(stableBits+r.first,stableBits+r.end,[](Byte b){return b==255;})) continue;
            auto n=r.end-r.first;
            SmallVector<uint64_t> data((n+7)/8,0);
            memcpy(data.data(),values+r.first,n);
            load->replaceAllUsesWith(ConstantInt::get(f.getContext(),APInt(n*8,data)));
            load->eraseFromParent();
            need.insert(r);++replaced;
        }
        // A large live kernel still benefits from downstream pure-SSA cuts.
        if(need.empty() && before<768) reason="live";
    }
};

static void summary(Module &m, Function &f, int id, ostream &out) {
    // Any later use of a constant-store certificate requires a single writer,
    // unconditional execution, and a checked path to that use in the task graph.
    Task t(f,id); t.inspect();
    DominatorTree dom(f);
    unsigned folded=0, sure=0;
    for (auto [r,s]:t.outputs) {
        if(!s || t.exits.empty() || !all_of(t.exits.begin(),t.exits.end(),[&dom,writer=s](auto *ret){return dom.dominates(writer,ret);})) continue;
        ++sure;
        auto *k=dyn_cast<ConstantInt>(s->getValueOperand());
        bool same=k && k->getBitWidth()==8*(r.end-r.first) && !memcmp(k->getValue().getRawData(),values+r.first,r.end-r.first);
        folded+=same;
        out<<(same?'K':'V')<<' '<<id<<' '<<r.first<<' '<<r.end<<'\n';
    }
    out<<"A "<<id<<' '<<t.before<<' '<<t.reads<<' '<<t.outputs.size()<<' '<<sure<<' '<<folded<<'\n';
}

static void lower(const string &file, const string &dest) {
    LLVMContext ctx;
    auto raw=check(errorOrToExpected(MemoryBuffer::getFile(file)));
    auto mod=check(parseBitcodeFile(raw->getMemBufferRef(),ctx));
    auto &m=*mod;
    if(!m.getDataLayout().isLittleEndian()) report_fatal_error("target byte order");
    ofstream out(dest+".map");
    map<Function*,int> keep;
    for (Function &f:m) {
        if (f.isDeclaration()) continue;
        int id=taskId(f);
        if(id>=0) {
            Task t(f,id);t.inspect();t.reduce();
            out<<"T "<<id<<' '<<t.before<<' '<<t.reads<<' '<<t.outputs.size()<<' '<<t.replaced<<' '<<(t.reason.empty()?"ok":t.reason)<<'\n';
            for(auto [r,st]:t.outputs) out<<"W "<<id<<' '<<r.first<<' '<<r.end<<'\n';
            for(auto r:t.need) out<<"R "<<id<<' '<<r.first<<' '<<r.end<<'\n';
            if (t.reason.empty()) {
                keep[&f]=id; f.setName("phase_body_"+to_string(id));
                f.setLinkage(GlobalValue::ExternalLinkage);
                f.removeParamAttr(0,Attribute::Initializes);
                for (auto &i:instructions(f)) {i.setMetadata(LLVMContext::MD_tbaa,nullptr); i.setMetadata(LLVMContext::MD_tbaa_struct,nullptr);}
                continue;
            }
        }
        f.deleteBody(); f.setComdat(nullptr);
    }
    if (!out) report_fatal_error("output");
    if (keep.empty()) return;
    for(auto &g:m.globals()) {
        if (!g.isDeclaration() && !g.hasLocalLinkage()) {
            if(g.hasAppendingLinkage()) g.setLinkage(GlobalValue::InternalLinkage);
            else if (!g.isConstant()) {g.setInitializer(nullptr);g.setLinkage(GlobalValue::ExternalLinkage);g.setComdat(nullptr);}
            else {g.setLinkage(GlobalValue::PrivateLinkage);g.setComdat(nullptr);}
        }
    }
    for(auto name:{"llvm.global_ctors","llvm.global_dtors","llvm.used","llvm.compiler.used"})
        if(auto *g=m.getGlobalVariable(name,true)) g->eraseFromParent();
    // Native constructors/destructors can have more than one ABI spelling.
    // Residuals never replace these; discard aliases of the removed definitions.
    for (auto &a:make_early_inc_range(m.aliases())) {
        if (!a.use_empty()) report_fatal_error("task uses an unmodelled alias");
        a.eraseFromParent();
    }
    PassBuilder pb;
    LoopAnalysisManager lam; FunctionAnalysisManager fam; CGSCCAnalysisManager cgam; ModuleAnalysisManager mam;
    pb.registerModuleAnalyses(mam);pb.registerCGSCCAnalyses(cgam);pb.registerFunctionAnalyses(fam);pb.registerLoopAnalyses(lam);
    pb.crossRegisterProxies(lam,fam,cgam,mam);
    ModulePassManager pipeline;
    check(pb.parsePassPipeline(pipeline,"globaldce,strip-dead-prototypes,function(simplifycfg,instcombine<max-iterations=64>,simplifycfg,early-cse,instcombine<max-iterations=64>,adce),globaldce,strip-dead-prototypes"));
    pipeline.run(m,mam);
    if(verifyModule(m,&errs()))report_fatal_error("invalid reduced module");
    for(auto [f,id]:keep)summary(m,*f,id,out);
    out.close();if(!out)report_fatal_error("write");
    error_code ec;raw_fd_ostream bc(dest+".bc",ec);if(ec)report_fatal_error("bitcode open");
    WriteBitcodeToFile(m,bc);
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    auto marks=check(errorOrToExpected(MemoryBuffer::getFile(argv[1])));
    limit=marks->getBufferSize()/2;
    values=reinterpret_cast<const Byte*>(marks->getBufferStart());stableBits=values+limit;
    ifstream files(argv[2]);string file,dest;
    while(files>>file>>dest)lower(file,dest);
    return files.eof()?0:2;
}
