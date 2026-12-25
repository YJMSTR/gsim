// Split a single, pure store into independent word ranges. No training values
// enter the slice: even a miss of every speculative guard has the same result.
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>
#include <fstream>
#include <map>
#include <set>

using namespace llvm;
using namespace std;
static ExitOnError check;
using Range=pair<unsigned,unsigned>;
using Loads=map<Value*,Range>;
static unsigned bits(Value *v){return v->getType()->getIntegerBitWidth();}

// No conditional or indexed access. Replacing a load by a second load later
// in the same ready task is legal only on this disjoint, effect-free domain.
static StoreInst *eligible(Function &f, Range dest, uint64_t size, Loads &loads){
    if(f.size()!=1 || f.arg_size()!=1 || !f.getReturnType()->isVoidTy())return nullptr;
    const auto &dl=f.getDataLayout();
    const auto address=[&](Value *ptr, Type *ty)->Range{
        int64_t off=0;
        if(!ty->isIntegerTy() || ty->getIntegerBitWidth()%8 ||
           GetPointerBaseWithConstantOffset(ptr,off,dl)!=f.getArg(0) || off<0)return {};
        unsigned n=ty->getIntegerBitWidth()/8;
        if(uint64_t(off)+n>size)return {};
        return {unsigned(off),n};
    };
    StoreInst *out=nullptr;
    for(Instruction &i:f.front()){
        if(auto *st=dyn_cast<StoreInst>(&i)){
            if(out || !st->isSimple() || address(st->getPointerOperand(),st->getValueOperand()->getType())!=dest)return nullptr;
            out=st;
        }else if(auto *ld=dyn_cast<LoadInst>(&i)){
            auto [a,n]=address(ld->getPointerOperand(),ld->getType());
            if(!ld->isSimple() || !n || (a<dest.first+dest.second && dest.first<a+n))return nullptr;
            loads[ld]={a,n};
        }else if(isa<GetElementPtrInst,ReturnInst>(i))continue;
        else{
            if(!i.getType()->isIntegerTy() || !isa<CastInst,BinaryOperator,ICmpInst,SelectInst>(i))return nullptr;
            for(Value *v:i.operands())if(!v->getType()->isIntegerTy() || (!isa<ConstantInt>(v)&&!isa<Instruction>(v)))return nullptr;
        }
    }
    return out;
}

struct Slice {
    IRBuilder<> b;
    const Loads &loads;
    Value *model;
    DenseMap<Value*,Value*> memo;
    set<Range> reads;
    Slice(Function &fn,const Loads &inputs):b(BasicBlock::Create(fn.getContext(),"slice",&fn)),loads(inputs),model(fn.getArg(0)){}
    Value *whole(Value *v){
        if(isa<ConstantInt>(v))return v;
        if(auto *cached=memo.lookup(v))return cached;
        Value *r;
        if(auto *ld=dyn_cast<LoadInst>(v)){
            auto [a,n]=loads.at(ld);reads.emplace(a,n);
            auto *p=b.CreateConstGEP1_64(b.getInt8Ty(),model,a);
            r=b.CreateAlignedLoad(ld->getType(),p,Align(1));
        }else{
            auto *op=cast<Instruction>(v)->clone();op->dropUnknownNonDebugMetadata();op->setDebugLoc({});
            for(Use &u:op->operands())u.set(whole(u.get()));
            r=b.Insert(op);
        }
        memo[v]=r;return r;
    }
    // Exactly [lo,lo+n), with zeros above the original operand width.
    // Scalar arithmetic that can carry across a cut is computed before slicing.
    Value *part(Value *v,unsigned lo,unsigned n){
        auto *ty=b.getIntNTy(n);auto *zero=ConstantInt::get(ty,0);
        if(lo>=bits(v))return zero;
        if(lo+n>bits(v))return b.CreateZExt(part(v,lo,bits(v)-lo),ty);
        if(auto *k=dyn_cast<ConstantInt>(v))return ConstantInt::get(ty,k->getValue().extractBits(n,lo));
        auto &i=*cast<Instruction>(v);
        if(bits(v)>64){
            auto *x=i.getOperand(0);
            switch(i.getOpcode()){
            case Instruction::Trunc:case Instruction::ZExt:return part(x,lo,n);
            case Instruction::Or:case Instruction::And:case Instruction::Xor:{
                auto *a=part(x,lo,n);auto *y=part(i.getOperand(1),lo,n);
                if(i.getOpcode()==Instruction::Or)return b.CreateOr(a,y);
                if(i.getOpcode()==Instruction::And)return b.CreateAnd(a,y);
                return b.CreateXor(a,y);
            }
            case Instruction::Shl:case Instruction::LShr:{
                auto *k=dyn_cast<ConstantInt>(i.getOperand(1));
                if(!k || k->getValue().uge(bits(v)))break;
                unsigned s=k->getZExtValue();
                if(i.getOpcode()==Instruction::LShr)return part(x,lo+s,n);
                if(lo>=s)return part(x,lo-s,n);
                if(lo+n<=s)return zero;
                unsigned z=s-lo;
                return b.CreateShl(b.CreateZExt(part(x,0,n-z),ty),z);
            }
            default:break;
            }
        }
        Value *value=whole(v);
        if(lo)value=b.CreateLShr(value,lo);
        return b.CreateTruncOrBitCast(value,ty);
    }
};

int main(int argc,char **argv){
    if(argc!=5)return 2;
    ifstream jobs(argv[1]);ofstream log(argv[2]);unsigned stripe=stoul(argv[4]);
    if(stripe<8 || stripe%8)return 2;
    unsigned id,offset,bytes,size;string path;
    LLVMContext ctx;Module result("weft",ctx);
    while(jobs>>path>>id>>offset>>bytes>>size){
        auto buf=check(errorOrToExpected(MemoryBuffer::getFile(path)));
        auto mod=check(parseBitcodeFile(buf->getMemBufferRef(),ctx));
        if(!mod->getDataLayout().isLittleEndian() || !bytes || bytes%8 || uint64_t(offset)+bytes>size)return 3;
        result.setTargetTriple(mod->getTargetTriple());result.setDataLayout(mod->getDataLayout());
        string suffix="mtTask"+to_string(id)+"Ev";Function *src=nullptr;
        for(Function &f:*mod)if(!f.isDeclaration() && f.getName().ends_with(suffix)){
            if(src)return 4;
            src=&f;
        }
        if(!src)return 5;
        Loads loads;auto *st=eligible(*src,{offset,bytes},size,loads);
        if(!st){log<<"reject "<<id<<' '<<src->size()<<'\n';continue;}
        auto *ptr=PointerType::getUnqual(ctx);
        auto *ty=FunctionType::get(Type::getVoidTy(ctx),{ptr,ptr},false);
        for(unsigned start=0;start<bytes;start+=stripe){
            unsigned n=min(bytes-start,stripe);
            string name="weft_"+to_string(id)+"_"+to_string(start);
            auto *fn=Function::Create(ty,GlobalValue::ExternalLinkage,name,result);
            fn->addParamAttr(0,Attribute::ReadOnly);fn->addParamAttr(1,Attribute::NoAlias);
            Slice cut(*fn,loads);auto &b=cut.b;
            for(unsigned i=start;i<start+n;i+=8){
                auto *word=cut.part(st->getValueOperand(),8*i,64);
                auto *dst=b.CreateConstGEP1_64(b.getInt8Ty(),fn->getArg(1),i);
                b.CreateAlignedStore(word,dst,Align(1));
            }
            b.CreateRetVoid();
            log<<id<<' '<<start<<' '<<n<<' '<<fn->getInstructionCount();
            for(auto [a,len]:cut.reads)log<<' '<<a<<':'<<len;
            log<<'\n';
        }
    }
    log.close();if(!jobs.eof() || !log || verifyModule(result,&errs()))return 6;
    error_code ec;raw_fd_ostream bc(argv[3],ec);if(ec)return 7;
    WriteBitcodeToFile(result,bc);
}
