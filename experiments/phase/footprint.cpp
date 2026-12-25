#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/IntrinsicInst.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/MemoryBuffer.h>
#include <algorithm>
#include <fstream>
#include <map>
#include <set>
#include <string>
using namespace llvm;
using namespace std;
static ExitOnError check;
static void census(string path,string dest){
    LLVMContext ctx;auto buf=check(errorOrToExpected(MemoryBuffer::getFile(path)));
    auto mod=check(parseBitcodeFile(buf->getMemBufferRef(),ctx));auto &dl=mod->getDataLayout();
    ofstream out(dest);
    for(auto &f:*mod){
        StringRef s=f.getName();unsigned id;
        if(f.isDeclaration())continue;
        if(s.starts_with("phase_body_"))s=s.drop_front(11);
        else if(s.contains("mtTask")&&s.ends_with("Ev"))s=s.drop_front(s.rfind("mtTask")+6).drop_back(2);
        else continue;
        if(s.getAsInteger(10,id))continue;
        unsigned indirect=0,effect=0,count=0,unsafe=0;
        set<pair<int,unsigned>> loads,writes;
        auto capture=[&](bool read,Value *p,unsigned n){
            if(isa<AllocaInst>(getUnderlyingObject(p)))return;
            int64_t off=0;
            if(GetPointerBaseWithConstantOffset(p,off,dl)!=f.getArg(0)||off<0||!n){if(read)++indirect;else ++unsafe;return;}
            (read?loads:writes).emplace(off,n);
        };
        for(Instruction&i:instructions(f)){
            ++count;
            if(auto *ld=dyn_cast<LoadInst>(&i)){
                if(!ld->isSimple())++unsafe;
                capture(true,ld->getPointerOperand(),dl.getTypeStoreSize(ld->getType()));
            }else if(auto *st=dyn_cast<StoreInst>(&i)){
                if(!st->isSimple())++unsafe;
                capture(false,st->getPointerOperand(),dl.getTypeStoreSize(st->getValueOperand()->getType()));
            }else if(auto *mem=dyn_cast<MemIntrinsic>(&i)){
                auto *n=dyn_cast<ConstantInt>(mem->getLength());
                if(!n||mem->isVolatile()){++unsafe;continue;}
                capture(false,mem->getDest(),n->getZExtValue());
                if(auto *cp=dyn_cast<MemTransferInst>(mem))capture(true,cp->getSource(),n->getZExtValue());
            }else if(auto *call=dyn_cast<CallBase>(&i)){
                auto *target=call->getCalledFunction();
                if(!target||!target->isIntrinsic()){++effect;continue;}
                switch(target->getIntrinsicID()){
                    case Intrinsic::lifetime_start:case Intrinsic::lifetime_end:
                    case Intrinsic::fshl:case Intrinsic::fshr:case Intrinsic::ctpop:
                    case Intrinsic::ctlz:case Intrinsic::cttz:case Intrinsic::bswap:
                    case Intrinsic::bitreverse:case Intrinsic::umin:case Intrinsic::umax:
                    case Intrinsic::smin:case Intrinsic::smax:case Intrinsic::abs:break;
                    default:++effect;
                }
            }else if(i.mayReadOrWriteMemory()||i.mayHaveSideEffects()||isa<FenceInst>(i))++unsafe;
        }
        out<<id<<' '<<count<<' '<<indirect<<' '<<effect<<' '<<unsafe;
        for(auto [a,n]:loads)out<<' '<<a<<':'<<n;
        out<<" |";
        for(auto [a,n]:writes)out<<' '<<a<<':'<<n;
        out<<'\n';
    }
    if(!out)report_fatal_error("footprint");
}
int main(int argc,char **argv){
    if(argc!=2)return 2;ifstream tasks(argv[1]);string a,b;
    while(tasks>>a>>b)census(a,b);
    return tasks.eof()?0:3;
}
