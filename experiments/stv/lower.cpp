// Extract total, straight-line integer RTL from the *optimized* sealed IR.
// No calls, PHIs, speculative addresses, writes before loads, or host state.
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Operator.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/Error.h>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <map>
#include <regex>
#include <sstream>
#include <vector>
using namespace llvm;
using namespace std;

static bool word(Type* t){return t->isIntegerTy() && t->getIntegerBitWidth()<=64;}
static string lower(Function &fn,const DataLayout& dl,ostream &file){
  if(fn.size()!=1||fn.arg_size()!=1)return "flow";
  map<Value*,int> defs;
  map<int64_t,unsigned> read,write;
  ostringstream text;
  unsigned ops=0;
  for(auto &i:fn.front()){
    if(isa<ReturnInst>(i)||isa<GetElementPtrInst>(i))continue;
    const auto id=int(defs.size());
    auto operand=[&](Value *v){
      if(!word(v->getType()))return false;
      text<<' '<<v->getType()->getIntegerBitWidth()<<':';
      if(auto *n=dyn_cast<ConstantInt>(v)) text<<n->getZExtValue();
      else if(defs.count(v))text<<'v'<<defs.at(v);
      else return false;
      return true;
    };
    if(isa<LoadInst>(i)||isa<StoreInst>(i)){
      bool input=isa<LoadInst>(i);
      auto *p=input?cast<LoadInst>(i).getPointerOperand():cast<StoreInst>(i).getPointerOperand();
      if(!(input?cast<LoadInst>(i).isSimple():cast<StoreInst>(i).isSimple()))return "volatile";
      int64_t off=0;
      if(GetPointerBaseWithConstantOffset(p,off,dl)!=fn.getArg(0)||off<0)return "address";
      auto *t=input?i.getType():i.getOperand(0)->getType();
      if(!word(t))return "wide";
      unsigned w=t->getIntegerBitWidth();
      if(w!=8&&w!=16&&w!=32&&w!=64)return "partial";
      auto &table=input?read:write;
      if(off%(w/8)||write.count(off)||(read.count(off)&&(!input||read.at(off)!=w)))return "alias";
      table[off]=w;
      if(input){text<<"load "<<w<<' '<<off;defs[&i]=id;}
      else {text<<"store "<<w<<' '<<off;if(!operand(i.getOperand(0)))return "operand";}
    } else {
      if(!word(i.getType()))return "nonword";
      const auto w=i.getType()->getIntegerBitWidth();
      switch(i.getOpcode()){
      case Instruction::Shl:case Instruction::LShr:case Instruction::AShr:{
        auto *n=dyn_cast<ConstantInt>(i.getOperand(1));if(!n||n->getZExtValue()>=w)return "shift";break;
      }
      case Instruction::Add:case Instruction::Sub:case Instruction::Mul:
      case Instruction::And:case Instruction::Or:case Instruction::Xor:
      case Instruction::Select:case Instruction::ICmp:case Instruction::Trunc:
      case Instruction::ZExt:case Instruction::SExt:break;
      default:return i.getOpcodeName();
      }
      text<<i.getOpcodeName()<<' '<<w;
      if(auto *c=dyn_cast<ICmpInst>(&i))text<<' '<<ICmpInst::getPredicateName(c->getPredicate()).str();
      for(auto &v:i.operands())if(!operand(v.get()))return "operand";
      defs[&i]=id;++ops;
    }
    text<<'\n';
  }
  if(!ops||read.empty()||write.empty())return "empty";
  auto accesses=read;accesses.insert(write.begin(),write.end());
  int64_t end=0;
  for(auto [a,w]:accesses){if(a<end)return "overlap";end=a+w/8;}
  file<<text.str();
  return "ok";
}
int main(int argc,char **argv){
  if(argc!=3)return 2;
  ExitOnError check;
  ifstream inputs(argv[1]);string path;
  regex task("_ZN7SSimTop[0-9]+mtTask([0-9]+)Ev");
  while(getline(inputs,path)){
    LLVMContext c;
    auto data=check(errorOrToExpected(MemoryBuffer::getFile(path)));
    auto module=check(getLazyBitcodeModule(data->getMemBufferRef(),c));
    for(Function &f:*module){
      auto name=f.getName().str();smatch match;
      if(!regex_match(name,match,task)||!f.isMaterializable())continue;
      check(f.materialize());ostringstream buf;
      string r=lower(f,module->getDataLayout(),buf);
      if(r=="ok"){
        ofstream out(string(argv[2])+"/"+match[1].str()+".ir");out<<buf.str();if(!out)return 3;
      }
      cout<<match[1].str()<<' '<<r<<'\n';
    }
  }
  return inputs.eof()?0:4;
}
