// Split a pure single-store task body into independent byte ranges.
// Every emitted slice computes its destination bits only from non-overlapping
// simple loads of the model, so a cache miss still executes the exact inputs.
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DataLayout.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>

using namespace llvm;

namespace {

constexpr uint64_t StripeBytes = 128;

using Range = std::pair<unsigned, unsigned>;
using Loads = std::map<Value*, Range>;

unsigned bitWidth(Value* value) {
  return value->getType()->getIntegerBitWidth();
}

// No conditional or indexed access. Replacing a load by a load in the slice
// function is legal only when every load is simple and disjoint from the store.
StoreInst* eligibleStore(Function& function, Range destination, uint64_t modelSize,
                         Loads& loads) {
  if (function.size() != 1 || function.arg_size() != 1 ||
      !function.getReturnType()->isVoidTy())
    return nullptr;

  const DataLayout& layout = function.getDataLayout();
  auto address = [&](Value* pointer, Type* type) -> Range {
    int64_t offset = 0;
    if (!type->isIntegerTy() || type->getIntegerBitWidth() % 8 ||
        GetPointerBaseWithConstantOffset(pointer, offset, layout) != function.getArg(0) ||
        offset < 0)
      return {};
    uint64_t width = type->getIntegerBitWidth() / 8;
    if (static_cast<uint64_t>(offset) + width > modelSize ||
        static_cast<uint64_t>(offset) + width > std::numeric_limits<unsigned>::max())
      return {};
    return {static_cast<unsigned>(offset), static_cast<unsigned>(width)};
  };

  StoreInst* result = nullptr;
  const uint64_t destBegin = destination.first;
  const uint64_t destEnd = destBegin + destination.second;
  for (Instruction& instruction : function.front()) {
    if (auto* store = dyn_cast<StoreInst>(&instruction)) {
      if (result || !store->isSimple() ||
          address(store->getPointerOperand(), store->getValueOperand()->getType()) != destination)
        return nullptr;
      result = store;
    } else if (auto* load = dyn_cast<LoadInst>(&instruction)) {
      auto [begin, width] = address(load->getPointerOperand(), load->getType());
      if (!load->isSimple() || !width ||
          (begin < destEnd && destBegin < static_cast<uint64_t>(begin) + width))
        return nullptr;
      loads[load] = {begin, width};
    } else if (isa<GetElementPtrInst, ReturnInst>(instruction)) {
      continue;
    } else {
      if (!instruction.getType()->isIntegerTy() ||
          !isa<CastInst, BinaryOperator, ICmpInst, SelectInst>(instruction))
        return nullptr;
      for (Value* operand : instruction.operands()) {
        if (!operand->getType()->isIntegerTy() ||
            (!isa<ConstantInt>(operand) && !isa<Instruction>(operand)))
          return nullptr;
      }
    }
  }
  return result;
}

class Slice {
 public:
  IRBuilder<> builder;
  const Loads& loads;
  Value* model;
  DenseMap<Value*, Value*> memo;
  std::set<Range> reads;

  Slice(Function& function, const Loads& inputs)
      : builder(BasicBlock::Create(function.getContext(), "slice", &function)),
        loads(inputs),
        model(function.getArg(0)) {}

  Value* whole(Value* value) {
    if (isa<ConstantInt>(value))
      return value;
    if (Value* cached = memo.lookup(value))
      return cached;
    Value* result = nullptr;
    if (auto* load = dyn_cast<LoadInst>(value)) {
      auto [begin, width] = loads.at(load);
      reads.emplace(begin, width);
      Value* pointer = builder.CreateConstGEP1_64(builder.getInt8Ty(), model, begin);
      result = builder.CreateAlignedLoad(load->getType(), pointer, Align(1));
    } else {
      auto* copy = cast<Instruction>(value)->clone();
      copy->dropUnknownNonDebugMetadata();
      copy->setDebugLoc({});
      for (Use& operand : copy->operands())
        operand.set(whole(operand.get()));
      result = builder.Insert(copy);
    }
    memo[value] = result;
    return result;
  }

  // Exactly [lo, lo+count), with zeros above the original operand width.
  Value* part(Value* value, unsigned lo, unsigned count) {
    auto* type = builder.getIntNTy(count);
    auto* zero = ConstantInt::get(type, 0);
    if (lo >= bitWidth(value))
      return zero;
    if (lo + count > bitWidth(value))
      return builder.CreateZExt(part(value, lo, bitWidth(value) - lo), type);
    if (auto* constant = dyn_cast<ConstantInt>(value))
      return ConstantInt::get(type, constant->getValue().extractBits(count, lo));

    auto& instruction = *cast<Instruction>(value);
    if (bitWidth(value) > 64) {
      Value* source = instruction.getOperand(0);
      switch (instruction.getOpcode()) {
        case Instruction::Trunc:
        case Instruction::ZExt:
          return part(source, lo, count);
        case Instruction::Or:
        case Instruction::And:
        case Instruction::Xor: {
          Value* left = part(source, lo, count);
          Value* right = part(instruction.getOperand(1), lo, count);
          if (instruction.getOpcode() == Instruction::Or)
            return builder.CreateOr(left, right);
          if (instruction.getOpcode() == Instruction::And)
            return builder.CreateAnd(left, right);
          return builder.CreateXor(left, right);
        }
        case Instruction::Shl:
        case Instruction::LShr: {
          auto* shiftConstant = dyn_cast<ConstantInt>(instruction.getOperand(1));
          if (!shiftConstant || shiftConstant->getValue().uge(bitWidth(value)))
            break;
          unsigned shift = shiftConstant->getZExtValue();
          if (instruction.getOpcode() == Instruction::LShr)
            return part(source, lo + shift, count);
          if (lo >= shift)
            return part(source, lo - shift, count);
          if (lo + count <= shift)
            return zero;
          unsigned highPart = shift - lo;
          return builder.CreateShl(builder.CreateZExt(part(source, 0, count - highPart), type),
                                   highPart);
        }
        default:
          break;
      }
    }

    Value* result = whole(value);
    if (lo)
      result = builder.CreateLShr(result, lo);
    return builder.CreateTruncOrBitCast(result, type);
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 5) {
    errs() << "usage: slices jobs.txt chunks.txt output.bc 128\n";
    return 1;
  }

  uint64_t stripe = 0;
  if (StringRef(argv[4]).getAsInteger(10, stripe) || stripe != StripeBytes) {
    errs() << "stripe size must be 128 bytes: " << argv[4] << '\n';
    return 2;
  }

  std::ifstream jobs(argv[1]);
  if (!jobs) {
    errs() << "cannot open jobs file: " << argv[1] << '\n';
    return 1;
  }
  std::ofstream chunks(argv[2]);
  if (!chunks) {
    errs() << "cannot open chunks file: " << argv[2] << '\n';
    return 1;
  }

  ExitOnError check;
  LLVMContext context;
  Module result("slices", context);
  std::string path;
  uint64_t idValue = 0, offset = 0, bytes = 0, limit = 0;
  constexpr uint64_t maxUnsigned = std::numeric_limits<unsigned>::max();

  while (jobs >> path) {
    if (!(jobs >> idValue >> offset >> bytes >> limit) || path.empty() || path.front() == '/' ||
        idValue > maxUnsigned || offset > maxUnsigned || bytes > maxUnsigned ||
        limit > maxUnsigned) {
      errs() << "invalid job row: " << path << '\n';
      return 2;
    }
    if (!bytes || bytes % 8 || offset + bytes > limit) {
      errs() << "invalid destination range for task " << idValue << '\n';
      return 3;
    }

    auto buffer = check(errorOrToExpected(MemoryBuffer::getFile(path)));
    auto module = check(parseBitcodeFile(buffer->getMemBufferRef(), context));
    if (!module->getDataLayout().isLittleEndian()) {
      errs() << "bitcode is not little endian: " << path << '\n';
      return 3;
    }
    result.setTargetTriple(module->getTargetTriple());
    result.setDataLayout(module->getDataLayout());

    unsigned id = static_cast<unsigned>(idValue);
    std::string suffix = "mtTask" + std::to_string(id) + "Ev";
    Function* source = nullptr;
    for (Function& function : *module) {
      if (!function.isDeclaration() && function.getName().ends_with(suffix)) {
        if (source) {
          errs() << "multiple task bodies for task " << id << " in " << path << '\n';
          return 4;
        }
        source = &function;
      }
    }
    if (!source) {
      errs() << "task body not found for task " << id << " in " << path << '\n';
      return 5;
    }

    Loads loads;
    StoreInst* store = eligibleStore(*source, {static_cast<unsigned>(offset),
                                               static_cast<unsigned>(bytes)},
                                     limit, loads);
    if (!store) {
      chunks << "reject " << id << ' ' << source->size() << '\n';
      continue;
    }

    auto* pointerType = PointerType::getUnqual(context);
    auto* functionType = FunctionType::get(Type::getVoidTy(context),
                                           {pointerType, pointerType}, false);
    for (unsigned start = 0; start < bytes; start += static_cast<unsigned>(StripeBytes)) {
      unsigned count = std::min<unsigned>(static_cast<unsigned>(bytes) - start,
                                          static_cast<unsigned>(StripeBytes));
      std::string name = "weft_" + std::to_string(id) + "_" + std::to_string(start);
      auto* function = Function::Create(functionType, GlobalValue::ExternalLinkage, name, result);
      function->addParamAttr(0, Attribute::ReadOnly);
      function->addParamAttr(1, Attribute::NoAlias);

      Slice cut(*function, loads);
      auto& builder = cut.builder;
      for (unsigned i = start; i < start + count; i += 8) {
        Value* word = cut.part(store->getValueOperand(), 8 * i, 64);
        Value* destination = builder.CreateConstGEP1_64(builder.getInt8Ty(), function->getArg(1), i);
        builder.CreateAlignedStore(word, destination, Align(1));
      }
      builder.CreateRetVoid();

      chunks << id << ' ' << start << ' ' << count << ' ' << function->getInstructionCount();
      for (const auto& entry : cut.reads)
        chunks << ' ' << entry.first << ':' << entry.second;
      chunks << '\n';
    }
  }

  if (!jobs.eof() || jobs.bad()) {
    errs() << "failed while reading jobs file\n";
    return 6;
  }
  chunks.close();
  if (!chunks || verifyModule(result, &errs())) {
    errs() << "invalid output module or chunks write failure\n";
    return 6;
  }

  std::error_code error;
  raw_fd_ostream bitcode(argv[3], error);
  if (error) {
    errs() << "cannot open bitcode output " << argv[3] << ": " << error.message() << '\n';
    return 7;
  }
  WriteBitcodeToFile(result, bitcode);
  bitcode.close();
  if (bitcode.has_error()) {
    errs() << "failed writing bitcode output " << argv[3] << '\n';
    return 7;
  }
  return 0;
}
