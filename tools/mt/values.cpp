// Extract pure integer value cuts from phase_body_* functions into cold
// thread-local memoized helpers. Loads, stores, calls, branches, PHIs and all
// pointer arithmetic stay in place; the cache never moves or replays a memory
// access. Each table entry holds a valid word, the exact key words and the
// packed result words.
#include <llvm/ADT/DenseMap.h>
#include <llvm/ADT/SetVector.h>
#include <llvm/ADT/SmallPtrSet.h>
#include <llvm/ADT/SmallVector.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Attributes.h>
#include <llvm/IR/Constants.h>
#include <llvm/IR/DerivedTypes.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalVariable.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instruction.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/MDBuilder.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Type.h>
#include <llvm/IR/Use.h>
#include <llvm/IR/Value.h>
#include <llvm/IR/Verifier.h>
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MathExtras.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/ToolOutputFile.h>
#include <llvm/Support/raw_ostream.h>
#include <llvm/Transforms/Utils/BasicBlockUtils.h>

#include <cstdint>
#include <fstream>
#include <string>
#include <system_error>

using namespace llvm;

namespace {

using ValueBundle = SetVector<Value*>;

// Pure integer computations only: every operand and the result are integers
// and no operand is undef. Pointer and memory operations never qualify.
bool isMovableValueOp(const Instruction& inst) {
  if (!inst.getType()->isIntegerTy()) return false;
  for (const Use& operand : inst.operands()) {
    if (!operand->getType()->isIntegerTy() || isa<UndefValue>(operand)) return false;
  }
  switch (inst.getOpcode()) {
    case Instruction::And:
    case Instruction::Or:
    case Instruction::Xor:
    case Instruction::Shl:
    case Instruction::LShr:
    case Instruction::AShr:
    case Instruction::Add:
    case Instruction::Sub:
    case Instruction::Mul:
    case Instruction::Trunc:
    case Instruction::ZExt:
    case Instruction::SExt:
    case Instruction::ICmp:
    case Instruction::Select:
      return true;
    default:
      return false;
  }
}

// Narrow values never straddle a key word. A wider field gets its own
// little-endian word sequence, including its high, possibly partial word.
struct WordFormat {
  struct Part {
    Value* value;
    unsigned wordIndex;
    unsigned shift;
  };

  SmallVector<Part> parts;
  unsigned words = 0;

  explicit WordFormat(const ValueBundle& values) {
    unsigned offset = 64;
    for (Value* value : values) {
      unsigned width = value->getType()->getIntegerBitWidth();
      if (width > 64) {
        parts.push_back({value, words, 0});
        words += (width + 63) / 64;
        offset = 64;
      } else {
        if (offset + width > 64) {
          ++words;
          offset = 0;
        }
        parts.push_back({value, words - 1, offset});
        offset += width;
      }
    }
  }

  SmallVector<Value*> pack(IRBuilder<>& builder) const {
    SmallVector<Value*> packed(words, builder.getInt64(0));
    for (const Part& part : parts) {
      Value* frozen = builder.CreateFreeze(part.value);
      unsigned bits = part.value->getType()->getIntegerBitWidth();
      if (bits > 64) {
        for (unsigned shift = 0; shift < bits; shift += 64) {
          packed[part.wordIndex + shift / 64] =
              builder.CreateTrunc(builder.CreateLShr(frozen, shift), builder.getInt64Ty());
        }
      } else {
        Value* field = builder.CreateZExt(frozen, builder.getInt64Ty());
        packed[part.wordIndex] =
            builder.CreateOr(packed[part.wordIndex], builder.CreateShl(field, part.shift));
      }
    }
    return packed;
  }

  void unpack(IRBuilder<>& builder, Value* base, unsigned startWord,
              DenseMap<Value*, Value*>& decoded) const {
    SmallVector<Value*> rawWords;
    for (unsigned i = 0; i < words; ++i) {
      rawWords.push_back(builder.CreateLoad(
          builder.getInt64Ty(),
          builder.CreateConstGEP1_64(builder.getInt64Ty(), base, startWord + i)));
    }
    for (const Part& part : parts) {
      Type* type = part.value->getType();
      unsigned bits = type->getIntegerBitWidth();
      if (bits > 64) {
        Value* whole = builder.CreateZExt(rawWords[part.wordIndex], type);
        for (unsigned shift = 64; shift < bits; shift += 64) {
          whole = builder.CreateOr(
              whole, builder.CreateShl(builder.CreateZExt(rawWords[part.wordIndex + shift / 64], type), shift));
        }
        decoded[part.value] = whole;
      } else {
        decoded[part.value] =
            builder.CreateTrunc(builder.CreateLShr(rawWords[part.wordIndex], part.shift), type);
      }
    }
  }
};

struct ValueCut {
  Instruction* end;
  SmallVector<Instruction*> nodes;
  ValueBundle inputs;
  ValueBundle outputs;
  SmallVector<Use*> replaceUses;

  explicit ValueCut(Instruction* stop) : end(stop) {}

  bool collect(ArrayRef<Instruction*> window) {
    if (window.size() < 256) return false;
    // Keep dependencies of loads and every non-movable instruction in place.
    // A missed interior use would let the new result fail to dominate it.
    SmallPtrSet<Instruction*, 32> pinned;
    SmallPtrSet<Instruction*, 32> candidates;
    for (Instruction* inst : reverse(window)) {
      if (isMovableValueOp(*inst) && !pinned.contains(inst)) {
        candidates.insert(inst);
        continue;
      }
      for (Value* operand : inst->operands()) {
        if (auto* producer = dyn_cast<Instruction>(operand)) pinned.insert(producer);
      }
    }
    if (candidates.size() < 256) return false;

    for (Instruction* inst : window) {
      if (!candidates.contains(inst)) continue;
      nodes.push_back(inst);
      for (Value* operand : inst->operands()) {
        if (!isa<ConstantInt>(operand) && !candidates.contains(dyn_cast<Instruction>(operand))) {
          inputs.insert(operand);
        }
      }
      for (Use& use : inst->uses()) {
        if (!candidates.contains(cast<Instruction>(use.getUser()))) {
          outputs.insert(inst);
          replaceUses.push_back(&use);
        }
      }
    }
    return !outputs.empty() && !inputs.empty() &&
           nodes.size() >= 12 * (inputs.size() + outputs.size());
  }

  bool build(unsigned ordinal, std::ostream& log) {
    Function& function = *end->getFunction();
    Module& module = *function.getParent();
    LLVMContext& context = module.getContext();
    WordFormat keyFormat(inputs);
    WordFormat payloadFormat(outputs);
    unsigned stride = 1 + keyFormat.words + payloadFormat.words;
    if (stride > 64 || nodes.size() < 48 * stride) return false;

    unsigned entries = nodes.size() >= 2048 ? 64 : nodes.size() >= 768 ? 16 : 4;
    while (entries * stride > 2048) entries /= 2;

    std::string tag = function.getName().str() + "_p" + std::to_string(ordinal);
    IRBuilder<> builder(end);
    Type* i64 = builder.getInt64Ty();
    Type* ptr = builder.getPtrTy();

    auto* tableType = ArrayType::get(i64, stride * entries);
    auto* table = new GlobalVariable(module, tableType, false, GlobalValue::InternalLinkage,
                                     ConstantAggregateZero::get(tableType), tag + "_table");
    table->setAlignment(Align(64));
    // Each thread owns its entire cache table, so concurrent instances and
    // worker threads never race on entry words.
    table->setThreadLocalMode(GlobalValue::GeneralDynamicTLSModel);

    auto* calcType = FunctionType::get(builder.getVoidTy(), {ptr}, false);
    auto* calc = Function::Create(calcType, GlobalValue::InternalLinkage, tag + "_calc", module);
    calc->addFnAttr(Attribute::NoInline);
    calc->addFnAttr(Attribute::Cold);
    calc->addFnAttr(Attribute::NoUnwind);

    auto* compute = BasicBlock::Create(context, "compute", calc);
    IRBuilder<> coldBuilder(compute);
    DenseMap<Value*, Value*> decoded;
    Value* slot = calc->getArg(0);
    keyFormat.unpack(coldBuilder, slot, 1, decoded);

    // Move nodes in source order, so no later cut can leave dangling uses of
    // earlier outputs. The helper is a pure function of key words only.
    for (Instruction* inst : nodes) {
      for (Use& operand : inst->operands()) {
        if (auto it = decoded.find(operand.get()); it != decoded.end()) operand.set(it->second);
      }
      inst->removeFromParent();
      coldBuilder.Insert(inst);
    }
    SmallVector<Value*> payloadWords = payloadFormat.pack(coldBuilder);
    for (unsigned j = 0; j < payloadWords.size(); ++j) {
      coldBuilder.CreateStore(payloadWords[j],
                              coldBuilder.CreateConstGEP1_64(i64, slot, 1 + keyFormat.words + j));
    }
    coldBuilder.CreateStore(coldBuilder.getInt64(1), slot);
    coldBuilder.CreateRetVoid();

    function.removeFnAttr(Attribute::Memory);
    function.removeFnAttr(Attribute::Speculatable);

    SmallVector<Value*> packedKey = keyFormat.pack(builder);
    Value* hash = builder.getInt64(0);
    for (Value* word : packedKey) {
      hash = builder.CreateXor(builder.CreateMul(hash, builder.getInt64(0x100000001b3ULL)), word);
    }
    hash = builder.CreateMul(hash, builder.getInt64(0x9e3779b97f4a7c15ULL));
    Value* index = builder.CreateLShr(hash, 64 - Log2_32(entries));
    Value* entryPtr = builder.CreateGEP(i64, table, builder.CreateMul(index, builder.getInt64(stride)));

    // Require the valid flag and every key word to match before a cache hit.
    Value* diff = builder.CreateXor(builder.CreateLoad(i64, entryPtr), builder.getInt64(1));
    for (unsigned j = 0; j < packedKey.size(); ++j) {
      Value* actual = builder.CreateLoad(i64, builder.CreateConstGEP1_64(i64, entryPtr, j + 1));
      diff = builder.CreateOr(diff, builder.CreateXor(packedKey[j], actual));
    }
    Value* miss = builder.CreateIsNotNull(diff);
    Instruction* missBranch = SplitBlockAndInsertIfThen(
        miss, end->getIterator(), false, MDBuilder(context).createBranchWeights(1, 16));
    IRBuilder<> fillBuilder(missBranch);
    for (unsigned j = 0; j < packedKey.size(); ++j) {
      fillBuilder.CreateStore(packedKey[j],
                              fillBuilder.CreateConstGEP1_64(i64, entryPtr, j + 1));
    }
    fillBuilder.CreateCall(calc, {entryPtr});

    builder.SetInsertPoint(end);
    auto* audit = module.getGlobalVariable("pulse_audit");
    if (!audit) {
      audit = new GlobalVariable(module, builder.getInt8Ty(), true, GlobalValue::ExternalLinkage,
                                 nullptr, "pulse_audit");
    }
    Value* wantAudit = builder.CreateIsNotNull(builder.CreateLoad(builder.getInt8Ty(), audit));
    Instruction* auditBranch = SplitBlockAndInsertIfThen(
        builder.CreateAnd(wantAudit, builder.CreateNot(miss)), end->getIterator(), false,
        MDBuilder(context).createBranchWeights(1, 10000));
    IRBuilder<> auditBuilder(auditBranch);
    Type* checkTypeArgs[] = {ptr, ptr, builder.getInt32Ty()};
    FunctionType* checkType = FunctionType::get(builder.getVoidTy(), checkTypeArgs, false);
    auto* verify = cast<Function>(module.getOrInsertFunction("pulse_check", checkType).getCallee());
    auditBuilder.CreateCall(verify, {entryPtr, calc, auditBuilder.getInt32(stride)});

    builder.SetInsertPoint(end);
    decoded.clear();
    payloadFormat.unpack(builder, entryPtr, 1 + keyFormat.words, decoded);
    for (Use* use : replaceUses) use->set(decoded.lookup(use->get()));

    log << tag << ' ' << nodes.size() << ' ' << inputs.size() << ' ' << outputs.size() << ' '
        << keyFormat.words << ' ' << payloadFormat.words << ' ' << entries << '\n';
    return true;
  }
};

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    errs() << "usage: " << (argc > 0 ? argv[0] : "values") << " input.bc output-stem\n";
    return 2;
  }

  const std::string inputPath = argv[1];
  const std::string outputStem = argv[2];
  if (outputStem.empty()) {
    errs() << "error: output stem must not be empty\n";
    return 1;
  }
  const std::string cutsPath = outputStem + ".cuts";
  const std::string bitcodePath = outputStem + ".bc";
  if (sys::fs::equivalent(inputPath, cutsPath) || sys::fs::equivalent(inputPath, bitcodePath)) {
    errs() << "error: input bitcode must differ from output paths\n";
    return 1;
  }

  auto bufferOrError = MemoryBuffer::getFile(inputPath);
  if (!bufferOrError) {
    errs() << "error: cannot read '" << inputPath << "': " << bufferOrError.getError().message() << '\n';
    return 1;
  }

  LLVMContext context;
  auto moduleOrError = parseBitcodeFile(bufferOrError.get()->getMemBufferRef(), context);
  if (!moduleOrError) {
    logAllUnhandledErrors(moduleOrError.takeError(), errs(), inputPath + ": ");
    return 1;
  }
  std::unique_ptr<Module> module = std::move(*moduleOrError);
  if (verifyModule(*module, &errs())) {
    errs() << "error: input module failed verification\n";
    return 1;
  }

  std::ofstream log(cutsPath);
  if (!log) {
    errs() << "error: cannot open cut log '" << cutsPath << "'\n";
    return 1;
  }

  unsigned cutCount = 0;
  for (Function& function : *module) {
    if (function.isDeclaration() || !function.getName().starts_with("phase_body_") ||
        function.getName().ends_with("_calc")) {
      continue;
    }
    SmallVector<Instruction*> window;
    SmallVector<Instruction*> linear;
    for (Instruction& inst : instructions(function)) linear.push_back(&inst);
    for (Instruction* inst : linear) {
      if (inst->isTerminator() || inst->mayWriteToMemory() || isa<CallBase>(inst) ||
          isa<PHINode>(inst)) {
        ValueCut cut(inst);
        if (cut.collect(window) && cut.build(cutCount, log)) ++cutCount;
        window.clear();
      } else {
        window.push_back(inst);
      }
    }
  }
  log.close();
  if (!log) {
    errs() << "error: failed writing cut log '" << cutsPath << "'\n";
    return 1;
  }

  if (cutCount == 0) {
    // No transformation: leave an empty .cuts and no .bc artifact.
    if (std::error_code ec = sys::fs::remove(bitcodePath); ec) {
      errs() << "error: cannot remove stale output '" << bitcodePath << "': " << ec.message() << '\n';
      return 1;
    }
    return 0;
  }

  if (verifyModule(*module, &errs())) {
    errs() << "error: transformed module failed verification\n";
    return 1;
  }

  std::error_code ec;
  ToolOutputFile out(bitcodePath, ec, sys::fs::OF_None);
  if (ec) {
    errs() << "error: cannot create '" << bitcodePath << "': " << ec.message() << '\n';
    return 1;
  }
  WriteBitcodeToFile(*module, out.os());
  out.os().close();
  if (out.os().has_error()) {
    errs() << "error: failed writing '" << bitcodePath << "': "
           << out.os().error().message() << '\n';
    out.os().clear_error();
    return 1;
  }
  out.keep();
  return 0;
}
