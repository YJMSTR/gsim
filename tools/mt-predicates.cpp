// Compare packed control signals without first assembling the whole word.
// This pass only constructs integer expressions at the original comparison.
// It never duplicates a load, hoists a condition or moves a side effect.
#include <llvm/ADT/DenseMap.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/CommandLine.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/ToolOutputFile.h>

#include <functional>
#include <map>

using namespace llvm;

namespace {

constexpr unsigned MaxWidth = 512;
constexpr unsigned MaxDepth = 128;

// A set bit means "possibly one". Unknown producers, including PHIs and
// variable shifts, contribute no facts. Cache only within one function and
// do not mutate any original operands until all queries have finished.
class Support {
  DenseMap<Value*, APInt> known;

  APInt compute(Value* value, unsigned depth) {
    unsigned width = value->getType()->getIntegerBitWidth();
    if (auto it = known.find(value); it != known.end()) return it->second;
    if (depth >= MaxDepth) return APInt::getAllOnes(width);

    APInt result = APInt::getAllOnes(width);
    if (auto* constant = dyn_cast<ConstantInt>(value)) {
      result = constant->getValue();
    } else if (auto* inst = dyn_cast<Instruction>(value)) {
      auto operand = [&](unsigned i) { return compute(inst->getOperand(i), depth + 1); };
      switch (inst->getOpcode()) {
        case Instruction::And: result = operand(0) & operand(1); break;
        case Instruction::Or:
        case Instruction::Xor: result = operand(0) | operand(1); break;
        case Instruction::Select: result = operand(1) | operand(2); break;
        case Instruction::Shl:
        case Instruction::LShr: {
          auto* count = dyn_cast<ConstantInt>(inst->getOperand(1));
          if (!count || count->getValue().uge(width)) break;
          unsigned shift = count->getZExtValue();
          result = inst->getOpcode() == Instruction::Shl ? operand(0).shl(shift)
                                                       : operand(0).lshr(shift);
          break;
        }
        case Instruction::ZExt: result = operand(0).zext(width); break;
        case Instruction::Trunc:
          if (inst->getOperand(0)->getType()->getIntegerBitWidth() <= MaxWidth)
            result = operand(0).trunc(width);
          break;
        default: break;
      }
    }
    known.try_emplace(value, result);
    return result;
  }

 public:
  APInt bits(Value* value) { return compute(value, 0); }
};

// Avoid expanding small predicates. Limit the search even for a DAG with
// shared subexpressions. Only follow edges over which masks can propagate.
bool packed(Value* root) {
  SmallVector<Value*, 16> stack{root};
  unsigned count = 0;
  for (unsigned budget = 64; !stack.empty() && budget; --budget) {
    auto* inst = dyn_cast<Instruction>(stack.pop_back_val());
    if (!inst) continue;
    switch (inst->getOpcode()) {
      case Instruction::Or:
        if (++count == 6) return true;
        stack.push_back(inst->getOperand(1));
        break;
      case Instruction::And:
      case Instruction::Shl:
      case Instruction::LShr:
        if (!isa<ConstantInt>(inst->getOperand(1))) continue;
        break;
      case Instruction::Trunc:
      case Instruction::ZExt: break;
      default: continue;
    }
    stack.push_back(inst->getOperand(0));
  }
  return false;
}

struct Key {
  Value* value;
  APInt mask, target;

  bool operator<(const Key& other) const {
    if (value != other.value) return std::less<Value*>{}(value, other.value);
    if (mask != other.mask) return mask.ult(other.mask);
    return target.ult(other.target);
  }
};

// Reuse an earlier predicate only in the same basic block, where it dominates
// subsequent uses. A budget limits code growth, not the validity of a match.
class Predicates {
  Support& support;
  IRBuilder<> builder;
  std::map<Key, Value*> cache;
  unsigned remaining = 0;

  static bool alwaysTrue(Value* value) {
    auto* c = dyn_cast<ConstantInt>(value);
    return c && c->isOne();
  }

  // Return (value & mask) == target, where target is a submask of mask.
  Value* equal(Value* value, APInt mask, const APInt& target, unsigned depth) {
    mask &= support.bits(value);
    if (!(target & ~mask).isZero()) return builder.getFalse();
    if (mask.isZero()) return builder.getTrue();
    Key key{value, mask, target};
    if (auto it = cache.find(key); it != cache.end()) return it->second;

    Value* result = nullptr;
    if (depth < MaxDepth && remaining && isa<Instruction>(value)) {
      --remaining;
      result = split(cast<Instruction>(value), mask, target, depth + 1);
    }
    if (!result) {
      if (mask.getBitWidth() == 1) {
        result = target.isZero() ? builder.CreateNot(value) : value;
      } else {
        Value* bits = mask.isAllOnes() ? value : builder.CreateAnd(value, mask);
        result = builder.CreateICmpEQ(bits, builder.getInt(target));
      }
    }
    cache.emplace(std::move(key), result);
    return result;
  }

  Value* split(Instruction* inst, const APInt& mask, const APInt& target, unsigned depth) {
    switch (inst->getOpcode()) {
      case Instruction::Or: {
        Value* a = inst->getOperand(0);
        Value* b = inst->getOperand(1);
        APInt x = support.bits(a) & mask;
        APInt y = support.bits(b) & mask;
        // A zero requires both producers to be zero. For a one we must
        // identify a unique producer, or retain this part of the packed OR.
        if (!(x & y & target).isZero()) return nullptr;
        Value* left = equal(a, x, target & x, depth);
        Value* right = equal(b, y, target & y, depth);
        if (left == right || alwaysTrue(right)) return left;
        return alwaysTrue(left) ? right : builder.CreateAnd(left, right);
      }
      case Instruction::And:
        // The support mask already accounts for a constant AND operand.
        if (!isa<ConstantInt>(inst->getOperand(1))) return nullptr;
        return equal(inst->getOperand(0), mask, target, depth);
      case Instruction::LShr:
      case Instruction::Shl: {
        auto* count = dyn_cast<ConstantInt>(inst->getOperand(1));
        if (!count || count->getValue().uge(mask.getBitWidth())) return nullptr;
        unsigned shift = count->getZExtValue();
        if (inst->getOpcode() == Instruction::Shl)
          return equal(inst->getOperand(0), mask.lshr(shift), target.lshr(shift), depth);
        return equal(inst->getOperand(0), mask.shl(shift), target.shl(shift), depth);
      }
      case Instruction::ZExt:
      case Instruction::Trunc: {
        Value* source = inst->getOperand(0);
        unsigned width = source->getType()->getIntegerBitWidth();
        if (width > MaxWidth) return nullptr;
        return equal(source, mask.zextOrTrunc(width), target.zextOrTrunc(width), depth);
      }
      case Instruction::Select: {
        auto* a = dyn_cast<ConstantInt>(inst->getOperand(1));
        auto* b = dyn_cast<ConstantInt>(inst->getOperand(2));
        if (!a || !b) return nullptr;
        bool yes = (a->getValue() & mask) == target;
        bool no = (b->getValue() & mask) == target;
        if (yes == no) return builder.getInt1(yes);
        return yes ? inst->getOperand(0) : builder.CreateNot(inst->getOperand(0));
      }
      default: return nullptr;
    }
  }

 public:
  Predicates(Support& facts, LLVMContext& context) : support(facts), builder(context) {}

  Value* lower(ICmpInst& cmp) {
    if (!cmp.isEquality() || cmp.use_empty()) return nullptr;
    auto* target = dyn_cast<ConstantInt>(cmp.getOperand(1));
    Value* value = cmp.getOperand(0);
    if (!target || target->getBitWidth() > MaxWidth || !packed(value)) return nullptr;
    builder.SetInsertPoint(&cmp);
    remaining = 2048;
    Value* result = equal(value, APInt::getAllOnes(target->getBitWidth()), target->getValue(), 0);
    return cmp.getPredicate() == CmpInst::ICMP_NE ? builder.CreateNot(result) : result;
  }
};

// Native C++ task methods and the C entry points of specialized task bodies.
// Leave the simulator control loop, the host and external callbacks alone.
bool isTask(StringRef name) {
  if (name.starts_with("phase_body_")) return true;
  if (!name.starts_with("_ZN") || !name.consume_back("Ev")) return false;
  auto pos = name.rfind("mtTask");
  unsigned index;
  return pos != StringRef::npos && !name.drop_front(pos + 6).getAsInteger(10, index);
}

size_t lower(Module& module, StringRef observer) {
  SmallVector<std::pair<ICmpInst*, Value*>> replacements;
  for (Function& fn : module) {
    if (fn.isDeclaration() || !isTask(fn.getName())) continue;
    Support facts;
    for (BasicBlock& block : fn) {
      Predicates predicates(facts, module.getContext());
      for (Instruction& inst : block) {
        auto* cmp = dyn_cast<ICmpInst>(&inst);
        if (!cmp) continue;
        if (Value* value = predicates.lower(*cmp)) replacements.emplace_back(cmp, value);
      }
    }
  }
  for (auto [cmp, value] : reverse(replacements)) cmp->replaceAllUsesWith(value);

  if (!observer.empty() && !replacements.empty()) {
    auto& context = module.getContext();
    auto* word = Type::getInt32Ty(context);
    auto check = module.getOrInsertFunction(observer, Type::getVoidTy(context), word, word, word);
    unsigned index = 0;
    for (auto [cmp, value] : replacements) {
      auto* fn = cmp->getFunction();
      fn->removeFnAttr(Attribute::Memory);
      fn->removeFnAttr(Attribute::Speculatable);
      IRBuilder<> builder(cmp->getNextNode());
      builder.CreateCall(check, {builder.getInt32(index++), builder.CreateZExt(cmp, word),
                                 builder.CreateZExt(value, word)});
    }
  }
  return replacements.size();
}

}  // namespace

int main(int argc, char** argv) {
  cl::opt<std::string> input(cl::Positional, cl::Required, cl::desc("input.bc"));
  cl::opt<std::string> output("o", cl::Required, cl::desc("Output bitcode"));
  cl::opt<std::string> observer("check", cl::desc("Call a C observer with (site, original, lowered)"));
  cl::ParseCommandLineOptions(argc, argv, "Lower packed comparisons in GSIM task bitcode\n");
  if (sys::fs::equivalent(input, output)) {
    errs() << "input and output must be different files\n";
    return 1;
  }
  ExitOnError check;
  LLVMContext context;
  auto buffer = check(errorOrToExpected(MemoryBuffer::getFile(input)));
  auto module = check(parseBitcodeFile(buffer->getMemBufferRef(), context));
  if (verifyModule(*module, &errs())) return 1;
  size_t count = lower(*module, observer);
  if (count && verifyModule(*module, &errs())) return 1;

  std::error_code error;
  ToolOutputFile out(output, error, sys::fs::OF_None);
  if (error) {
    errs() << output << ": " << error.message() << '\n';
    return 1;
  }
  if (count) WriteBitcodeToFile(*module, out.os());
  else out.os() << buffer->getBuffer();
  out.os().close();
  if (out.os().has_error()) {
    errs() << output << ": " << out.os().error().message() << '\n';
    out.os().clear_error();
    return 1;
  }
  out.keep();
  errs() << input << ": " << count << " packed comparisons\n";
}
