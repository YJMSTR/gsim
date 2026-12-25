// A dataflow cut, not a saved simulation. Every modeled load, store, call,
// branch and all pointer arithmetic remain in the original function.
#include <llvm/ADT/SetVector.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>
#include <fstream>

using namespace llvm;
using namespace std;
using Bundle=SetVector<Value*>;
static ExitOnError check;
static bool movable(Instruction &i){
    if(!i.getType()->isIntegerTy())return false;
    for(auto &arg:i.operands())if(!arg->getType()->isIntegerTy() || isa<UndefValue>(arg))return false;
    switch(i.getOpcode()){
    case Instruction::And:case Instruction::Or:case Instruction::Xor:
    case Instruction::Shl:case Instruction::LShr:case Instruction::AShr:
    case Instruction::Add:case Instruction::Sub:case Instruction::Mul:
    case Instruction::Trunc:case Instruction::ZExt:case Instruction::SExt:
    case Instruction::ICmp:case Instruction::Select:return true;
    default:return false;
    }
}

// Narrow values never straddle a key word. A wider field gets its own
// little-endian word sequence, including its high, possibly partial word.
struct Format {
    struct Part { Value *v;unsigned index,shift; };
    SmallVector<Part> parts;
    unsigned words=0;
    explicit Format(const Bundle &values){
        unsigned at=64;
        for(Value *v:values){
            unsigned width=v->getType()->getIntegerBitWidth();
            if(width>64){
                parts.push_back({v,words,0});
                words+=(width+63)/64;at=64;
            }else{
                if(at+width>64){++words;at=0;}
                parts.push_back({v,words-1,at});at+=width;
            }
        }
    }
    SmallVector<Value*> pack(IRBuilder<> &b){
        SmallVector<Value*> result(words,b.getInt64(0));
        for(auto [v,i,s]:parts){
            Value *frozen=b.CreateFreeze(v);
            unsigned bits=v->getType()->getIntegerBitWidth();
            if(bits>64){
                for(unsigned j=0;j<bits;j+=64)
                    result[i+j/64]=b.CreateTrunc(b.CreateLShr(frozen,j),b.getInt64Ty());
            }else{
                Value *part=b.CreateZExt(frozen,b.getInt64Ty());
                result[i]=b.CreateOr(result[i],b.CreateShl(part,s));
            }
        }
        return result;
    }
    void unpack(IRBuilder<> &b,Value *base,unsigned start,DenseMap<Value*,Value*> &values){
        SmallVector<Value*> raw;
        for(unsigned j=0;j<words;j++)raw.push_back(b.CreateLoad(b.getInt64Ty(),b.CreateConstGEP1_64(b.getInt64Ty(),base,start+j)));
        for(auto [v,i,s]:parts){
            Type *ty=v->getType();unsigned bits=ty->getIntegerBitWidth();
            if(bits>64){
                Value *whole=b.CreateZExt(raw[i],ty);
                for(unsigned j=64;j<bits;j+=64)
                    whole=b.CreateOr(whole,b.CreateShl(b.CreateZExt(raw[i+j/64],ty),j));
                values[v]=whole;
            }else values[v]=b.CreateTrunc(b.CreateLShr(raw[i],s),ty);
        }
    }
};

struct Cut {
    Instruction *end;
    SmallVector<Instruction*> nodes;
    Bundle inputs,outputs;
    SmallVector<Use*> replace;
    explicit Cut(Instruction *stop):end(stop){}
    bool collect(ArrayRef<Instruction*> window){
        if(window.size()<256)return false;
        // Keep dependencies of loads and every non-movable instruction in place.
        // A missed interior use would let the new result fail to dominate it.
        SmallPtrSet<Instruction*,32> pinned,candidates;
        for(Instruction *i:reverse(window)){
            if(movable(*i) && !pinned.contains(i)){candidates.insert(i);continue;}
            for(Value *v:i->operands())if(auto *ref=dyn_cast<Instruction>(v))pinned.insert(ref);
        }
        if(candidates.size()<256)return false;
        for(Instruction *i:window){
            if(!candidates.contains(i))continue;
            nodes.push_back(i);
            for(Value *v:i->operands())if(!isa<ConstantInt>(v) && !candidates.contains(dyn_cast<Instruction>(v)))inputs.insert(v);
            for(Use &u:i->uses())if(!candidates.contains(cast<Instruction>(u.getUser()))){outputs.insert(i);replace.push_back(&u);}
        }
        return !outputs.empty() && !inputs.empty() && nodes.size()>=12*(inputs.size()+outputs.size());
    }
    bool build(unsigned ordinal,ostream &log){
        Function &f=*end->getFunction();Module &m=*f.getParent();auto &c=m.getContext();
        Format key(inputs),payload(outputs);
        unsigned stride=1+key.words+payload.words;
        if(stride>64 || nodes.size()<48*stride)return false;
        unsigned entries=nodes.size()>=2048?64:nodes.size()>=768?16:4;
        while(entries*stride>2048)entries/=2;
        string tag=f.getName().str()+"_p"+to_string(ordinal);
        IRBuilder<> b(end);
        auto *u64=b.getInt64Ty();auto *ptr=b.getPtrTy();
        auto *ty=ArrayType::get(u64,stride*entries);
        auto *storage=new GlobalVariable(m,ty,false,GlobalValue::InternalLinkage,ConstantAggregateZero::get(ty),tag+"_table");
        storage->setAlignment(Align(64));
        auto *calc=Function::Create(FunctionType::get(b.getVoidTy(),{ptr},false),GlobalValue::InternalLinkage,tag+"_calc",m);
        calc->addFnAttr(Attribute::NoInline);calc->addFnAttr(Attribute::Cold);calc->addFnAttr(Attribute::NoUnwind);
        auto *compute=BasicBlock::Create(c,"compute",calc);IRBuilder<> cold(compute);
        DenseMap<Value*,Value*> decoded;
        auto *slot=calc->getArg(0);key.unpack(cold,slot,1,decoded);
        // Scan windows in source order, so no later cut can leave dangling uses
        // of earlier outputs. The helper is a pure function of key words only.
        for(auto *i:nodes){
            for(Use &u:i->operands())if(auto it=decoded.find(u.get());it!=decoded.end())u.set(it->second);
            i->removeFromParent();cold.Insert(i);
        }
        auto out=payload.pack(cold);
        for(unsigned j=0;j<out.size();++j)cold.CreateStore(out[j],cold.CreateConstGEP1_64(u64,slot,1+key.words+j));
        cold.CreateStore(cold.getInt64(1),slot);cold.CreateRetVoid();
        f.removeFnAttr(Attribute::Memory);f.removeFnAttr(Attribute::Speculatable);
        auto packed=key.pack(b);
        Value *hash=b.getInt64(0);
        for(Value *word:packed)hash=b.CreateXor(b.CreateMul(hash,b.getInt64(0x100000001b3ULL)),word);
        hash=b.CreateMul(hash,b.getInt64(0x9e3779b97f4a7c15ULL));
        Value *index=b.CreateLShr(hash,64-Log2_32(entries));
        auto *pos=b.CreateGEP(u64,storage,b.CreateMul(index,b.getInt64(stride)));
        Value *diff=b.CreateXor(b.CreateLoad(u64,pos),b.getInt64(1));
        for(unsigned j=0;j<packed.size();++j){
            auto *actual=b.CreateLoad(u64,b.CreateConstGEP1_64(u64,pos,j+1));
            diff=b.CreateOr(diff,b.CreateXor(packed[j],actual));
        }
        auto *miss=b.CreateIsNotNull(diff);
        auto *before=SplitBlockAndInsertIfThen(miss,end->getIterator(),false,MDBuilder(c).createBranchWeights(1,16));
        IRBuilder<> fill(before);
        for(unsigned j=0;j<packed.size();++j)fill.CreateStore(packed[j],fill.CreateConstGEP1_64(u64,pos,j+1));
        fill.CreateCall(calc,{pos});
        b.SetInsertPoint(end);
        auto *audit=m.getGlobalVariable("pulse_audit");
        if(!audit)audit=new GlobalVariable(m,b.getInt8Ty(),true,GlobalValue::ExternalLinkage,nullptr,"pulse_audit");
        auto *want=b.CreateIsNotNull(b.CreateLoad(b.getInt8Ty(),audit));
        auto *test=SplitBlockAndInsertIfThen(b.CreateAnd(want,b.CreateNot(miss)),end->getIterator(),false,MDBuilder(c).createBranchWeights(1,10000));
        IRBuilder<> dbg(test);
        auto *verify=cast<Function>(m.getOrInsertFunction("pulse_check",FunctionType::get(b.getVoidTy(),{ptr,ptr,b.getInt32Ty()},false)).getCallee());
        dbg.CreateCall(verify,{pos,calc,dbg.getInt32(stride)});
        b.SetInsertPoint(end);
        decoded.clear();payload.unpack(b,pos,1+key.words,decoded);
        for(Use *u:replace)u->set(decoded.lookup(u->get()));
        log<<tag<<' '<<nodes.size()<<' '<<inputs.size()<<' '<<outputs.size()<<' '<<key.words<<' '<<payload.words<<' '<<entries<<'\n';
        return true;
    }
};

static void transform(string path,string out){
    LLVMContext context;
    auto buf=check(errorOrToExpected(MemoryBuffer::getFile(path)));
    auto mod=check(parseBitcodeFile(buf->getMemBufferRef(),context));
    ofstream log(out+".cuts");unsigned count=0;
    for(Function &f:*mod){
        if(f.isDeclaration() || !f.getName().starts_with("phase_body_") || f.getName().ends_with("_calc"))continue;
        SmallVector<Instruction*> win;SmallVector<Instruction*> linear;
        for(Instruction &i:instructions(f))linear.push_back(&i);
        for(auto *i:linear){
            if(i->isTerminator() || i->mayWriteToMemory() || isa<CallBase>(i) || isa<PHINode>(i)){
                Cut cut(i);if(cut.collect(win) && cut.build(count,log))++count;
                win.clear();
            }else win.push_back(i);
        }
    }
    log.close();if(!log)report_fatal_error("cut log");
    if(!count)return;
    if(verifyModule(*mod,&errs()))report_fatal_error("bad SSA cut");
    error_code ec;raw_fd_ostream dest(out+".bc",ec);if(ec)report_fatal_error("could not create output");
    WriteBitcodeToFile(*mod,dest);
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    ifstream list(argv[1]);string path,out;
    while(list>>path>>out)transform(path,out);
    return list.eof()?0:2;
}
