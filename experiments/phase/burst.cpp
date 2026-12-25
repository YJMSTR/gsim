// Select a complete, unconditional transfer block. Evaluation of the control
// flow entering the block stays on its original worker. No speculative access.
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <algorithm>
#include <fstream>
#include <sstream>
#include <vector>
using namespace llvm;
using namespace std;
static ExitOnError check;
struct Interval { uint64_t start,size; };
struct Move { StoreInst *store; uint64_t dest,size,source; bool literal; };
static vector<Interval> current,nextState;
static bool offset(Value *p,Function &f,uint64_t &a){
    int64_t pos=0;
    if(GetPointerBaseWithConstantOffset(p,pos,f.getDataLayout())!=f.getArg(0)||pos<0)return false;
    a=pos;return true;
}
static bool covers(const vector<Interval>& regions,uint64_t start,uint64_t n){
    for(auto r:regions)if(n<=r.size&&start>=r.start&&start-r.start<=r.size-n)return true;
    return false;
}
static unsigned bytes(Type *ty){
    if(!ty->isIntegerTy())return 0;
    switch(unsigned n=ty->getIntegerBitWidth()){
        case 8:case 16:case 32:case 64:return n/8;
        default:return 0;
    }
}
static bool eligible(BasicBlock &bb,vector<Move>& out){
    if(bb.size()<513)return false;
    Function &f=*bb.getParent();
    for(Instruction &i:bb){
        if(auto *gep=dyn_cast<GetElementPtrInst>(&i)){
            uint64_t unused;if(!gep->hasAllConstantIndices()||!offset(gep,f,unused))return false;
        }else if(auto *ld=dyn_cast<LoadInst>(&i)){
            uint64_t src=0;unsigned n=bytes(ld->getType());
            if(!n||!ld->isSimple()||!offset(ld->getPointerOperand(),f,src)||!covers(current,src,n))return false;
            for(User *use:ld->users()){
                auto *st=dyn_cast<StoreInst>(use);
                if(!st||st->getParent()!=&bb||st->getValueOperand()!=ld)return false;
            }
        }else if(auto *st=dyn_cast<StoreInst>(&i)){
            Value *v=st->getValueOperand();uint64_t src=0,dst=0;unsigned n=bytes(v->getType());
            if(!n||!st->isSimple()||!offset(st->getPointerOperand(),f,dst)||!covers(nextState,dst,n))return false;
            if(auto *k=dyn_cast<ConstantInt>(v))src=k->getZExtValue();
            else if(auto *ld=dyn_cast<LoadInst>(v)){
                if(ld->getParent()!=&bb||!offset(ld->getPointerOperand(),f,src))return false;
            }else return false;
            out.push_back({st,dst,n,src,isa<ConstantInt>(v)});
        }else if(!isa<UncondBrInst,ReturnInst>(i))return false;
    }
    if(out.size()<512)return false;
    std::sort(out.begin(),out.end(),[](const auto& a,const auto& b){return a.dest<b.dest;});
    for(size_t j=1;j<out.size();++j)if(out[j-1].dest+out[j-1].size>out[j].dest)return false;
    return true;
}
static void transform(string path,string name){
    LLVMContext context;
    auto buf=check(errorOrToExpected(MemoryBuffer::getFile(path)));
    auto mod=check(parseBitcodeFile(buf->getMemBufferRef(),context));
    if(!mod->getDataLayout().isLittleEndian())report_fatal_error("byte order");
    ofstream out(name+".burst");unsigned changed=0;
    for(auto &f:*mod){
        unsigned t;StringRef key=f.getName();
        if(f.isDeclaration()||!key.consume_front("phase_body_")||key.getAsInteger(10,t)||
           !f.getReturnType()->isVoidTy()||f.arg_size()!=1||!f.getArg(0)->getType()->isPointerTy())continue;
        vector<Move> selected;
        for(auto &bb:f){
            vector<Move> v;
            if(eligible(bb,v)&&v.size()>selected.size())selected=std::move(v);
        }
        if(selected.empty())continue;
        auto *bb=selected[0].store->getParent();IRBuilder<> builder(bb->getTerminator());
        auto run=mod->getOrInsertFunction("spindle_group",FunctionType::get(builder.getVoidTy(),{builder.getPtrTy(),builder.getInt32Ty()},false));
        builder.CreateCall(run,{f.getArg(0),builder.getInt32(t)});
        f.setAttributes(AttributeList{});
        for(auto a:selected){
            out<<t<<' '<<a.dest<<' '<<a.size<<' '<<a.literal<<' '<<a.source<<'\n';
            a.store->eraseFromParent();
        }
        for(auto &i:make_early_inc_range(*bb))if(isa<LoadInst>(i)&&i.use_empty())i.eraseFromParent();
        ++changed;
    }
    out.close();if(!out)report_fatal_error("transfer records");
    if(!changed)return;
    if(verifyModule(*mod,&errs()))report_fatal_error("invalid group");
    error_code ec;raw_fd_ostream dest(name+".bc",ec);if(ec)report_fatal_error("write failed");
    WriteBitcodeToFile(*mod,dest);
}
int main(int argc,char **argv){
    if(argc!=3)return 2;
    ifstream layout(argv[1]);string line;
    while(getline(layout,line)){
        istringstream s(line);string tag;s>>tag;if(tag!="bank")continue;
        uint64_t q,d,n;if(!(s>>q>>d>>n)||!n||q>UINT32_MAX||d>UINT32_MAX||n>UINT32_MAX)return 2;
        current.push_back({q,n});nextState.push_back({d,n});
    }
    if(current.empty())return 2;
    for(auto q:current)for(auto d:nextState)if(q.start<d.start+d.size&&d.start<q.start+q.size)return 2;
    ifstream files(argv[2]);string path,name;
    while(files>>path>>name)transform(path,name);
    return files.eof()?0:2;
}
