// Build pure task residuals from a bitcode module and a byte stability prediction.
// Only GSIM-native mtTask methods with the original single-context-pointer ABI
// are eligible. Every residual is renamed to phase_body_ID and keeps its original
// pointer argument ABI; non-residual definitions are stripped and pruned.
#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/SmallVector.h>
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
#include <llvm/Support/Error.h>
#include <llvm/Support/FileSystem.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/ToolOutputFile.h>
#include <llvm/Support/raw_ostream.h>

#include "residual.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

using namespace llvm;

namespace {

constexpr char PassPipeline[] =
    "globaldce,strip-dead-prototypes,function(simplifycfg,"
    "instcombine<max-iterations=64>,simplifycfg,early-cse,"
    "instcombine<max-iterations=64>,adce),globaldce,strip-dead-prototypes";
constexpr uint64_t MaxIndexedSpan = 65536;

using Byte = uint8_t;

int fail(const std::string& message) {
  errs() << "reduce: " << message << '\n';
  return 1;
}

struct Prediction {
  const Byte* values;
  const Byte* stableMask;
  uint64_t size;
};

struct Range {
  unsigned first;
  unsigned end;

  bool operator<(const Range& other) const {
    return first != other.first ? first < other.first : end < other.end;
  }
};

// Returns the numeric task id only for a GSIM-native C++ method of the form
// ...mtTask<ID>Ev taking one context pointer and returning void.
int taskId(const Function& function) {
  StringRef name = function.getName();
  if (!name.starts_with("_ZN") || !name.ends_with("Ev") || function.arg_size() != 1 ||
      !function.getReturnType()->isVoidTy() || function.isVarArg() ||
      !function.getArg(0)->getType()->isPointerTy())
    return -1;
  size_t pos = name.rfind("mtTask");
  if (pos == StringRef::npos || pos + 6 > name.size() - 2) return -1;
  StringRef digits = name.drop_front(pos + 6).drop_back(2);
  unsigned id = 0;
  if (digits.getAsInteger(10, id) || id > static_cast<unsigned>(std::numeric_limits<int>::max()))
    return -1;
  return static_cast<int>(id);
}

// Only direct natural-width integer loads are considered for substitution.
// A load that can observe a store by this invocation is never substituted,
// even on mutually exclusive control paths.
class Task {
 public:
  Function& function;
  const DataLayout& dataLayout;
  uint64_t stateSize;
  int id;
  std::vector<std::pair<Range, LoadInst*>> inputs;
  std::vector<std::pair<Range, StoreInst*>> outputs;
  std::vector<ReturnInst*> exits;
  std::set<Range> need;
  std::string reason;
  unsigned replaced = 0;
  unsigned reads = 0;
  unsigned before = 0;

  Task(Function& fn, int taskIndex, uint64_t limit)
      : function(fn), dataLayout(fn.getDataLayout()), stateSize(limit), id(taskIndex) {}

  std::optional<Range> addressRange(Value* pointer, uint64_t size) const {
    if (!size || size > stateSize || !pointer->getType()->isPointerTy()) return std::nullopt;
    int64_t offset = 0;
    if (GetPointerBaseWithConstantOffset(pointer, offset, dataLayout) != function.getArg(0) ||
        offset < 0)
      return std::nullopt;
    uint64_t start = static_cast<uint64_t>(offset);
    if (start > stateSize - size) return std::nullopt;
    return Range{static_cast<unsigned>(start), static_cast<unsigned>(start + size)};
  }

  // A compiler-merged store may select a constant offset from different
  // predecessors. For indexed stores include the full range, including holes,
  // never only the addresses observed in a training run.
  bool boundedWrite(Value* pointer, uint64_t size) {
    auto* gep = dyn_cast<GEPOperator>(pointer);
    if (!gep || gep->getNumIndices() != 1 || !size || size > stateSize) return false;
    int64_t baseOffset = 0;
    if (GetPointerBaseWithConstantOffset(gep->getPointerOperand(), baseOffset, dataLayout) !=
            function.getArg(0) ||
        baseOffset < 0 || static_cast<uint64_t>(baseOffset) > stateSize - size)
      return false;
    TypeSize elementSize = dataLayout.getTypeAllocSize(gep->getSourceElementType());
    if (elementSize.isScalable()) return false;
    uint64_t step = elementSize.getFixedValue();
    Value* index = gep->getOperand(1);
    if (!step || !index->getType()->isIntegerTy(64) ||
        dataLayout.getIndexTypeSizeInBits(pointer->getType()) != 64)
      return false;
    uint64_t base = static_cast<uint64_t>(baseOffset);
    uint64_t last = (stateSize - size - base) / step;

    SmallVector<Range, 8> ranges;
    auto exact = [&](Value* item) {
      auto* constant = dyn_cast<ConstantInt>(item);
      if (!constant || constant->getZExtValue() > last) return false;
      uint64_t start = base + step * constant->getZExtValue();
      ranges.push_back({static_cast<unsigned>(start), static_cast<unsigned>(start + size)});
      return true;
    };

    if (auto* phi = dyn_cast<PHINode>(index)) {
      for (Value* incoming : phi->incoming_values())
        if (!exact(incoming)) return false;
    } else if (auto* select = dyn_cast<SelectInst>(index)) {
      if (!exact(select->getTrueValue()) || !exact(select->getFalseValue())) return false;
    } else {
      uint64_t bound = 0;
      if (auto* zext = dyn_cast<ZExtInst>(index)) {
        unsigned width = zext->getSrcTy()->getIntegerBitWidth();
        bound = width < 64 ? ((uint64_t(1) << width) - 1) : std::numeric_limits<uint64_t>::max();
      } else if (auto* op = dyn_cast<BinaryOperator>(index);
                 op && op->getOpcode() == Instruction::And) {
        auto* mask = dyn_cast<ConstantInt>(op->getOperand(1));
        if (!mask) return false;
        bound = mask->getZExtValue();
      } else {
        return false;
      }
      if (bound > last || step * bound > MaxIndexedSpan) return false;
      ranges.push_back(
          {static_cast<unsigned>(base), static_cast<unsigned>(base + step * bound + size)});
    }

    for (const Range& range : ranges) outputs.emplace_back(range, nullptr);
    return !ranges.empty();
  }

  void inspect() {
    for (Instruction& inst : instructions(function)) {
      ++before;
      if (auto* ret = dyn_cast<ReturnInst>(&inst)) {
        exits.push_back(ret);
        continue;
      }
      if (auto* load = dyn_cast<LoadInst>(&inst)) {
        Type* type = load->getType();
        if (!load->isSimple() || !type->isIntegerTy() || type->getIntegerBitWidth() % 8) continue;
        uint64_t size = type->getIntegerBitWidth() / 8;
        if (auto range = addressRange(load->getPointerOperand(), size)) {
          ++reads;
          inputs.emplace_back(*range, load);
        }
        continue;
      }
      if (!inst.mayWriteToMemory()) continue;
      if (auto* store = dyn_cast<StoreInst>(&inst)) {
        if (!store->isSimple()) {
          reason = "volatile";
          continue;
        }
        Value* pointer = store->getPointerOperand();
        if (isa<AllocaInst>(getUnderlyingObject(pointer))) continue;
        TypeSize storeSize = dataLayout.getTypeStoreSize(store->getValueOperand()->getType());
        if (storeSize.isScalable()) {
          reason = "other";
          continue;
        }
        uint64_t size = storeSize.getFixedValue();
        if (auto range = addressRange(pointer, size))
          outputs.emplace_back(*range, store);
        else if (!boundedWrite(pointer, size))
          reason = "indirect";
      } else if (auto* intrinsic = dyn_cast<MemIntrinsic>(&inst)) {
        Value* dest = intrinsic->getDest();
        if (isa<AllocaInst>(getUnderlyingObject(dest))) continue;
        auto* length = dyn_cast<ConstantInt>(intrinsic->getLength());
        uint64_t bytes = length ? length->getValue().getLimitedValue() : 0;
        std::optional<Range> range = length ? addressRange(dest, bytes) : std::nullopt;
        if (!range || intrinsic->isVolatile())
          reason = "bulk";
        else
          outputs.emplace_back(*range, nullptr);
      } else if (auto* call = dyn_cast<CallBase>(&inst)) {
        Function* target = call->getCalledFunction();
        if (!target) {
          reason = "opaque";
          continue;
        }
        StringRef name = target->getName();
        if (name.starts_with("llvm.lifetime.") || name.starts_with("llvm.assume") ||
            name.starts_with("_Z13mtDeferAssert") || name.starts_with("_Z7gprintf") ||
            name == "fflush")
          continue;
        reason = "call";
      } else {
        reason = "other";
      }
    }
  }

  bool reduce(const Prediction& prediction) {
    if (!reason.empty()) return true;
    std::vector<Range> stores;
    stores.reserve(outputs.size());
    for (const auto& entry : outputs) stores.push_back(entry.first);
    std::sort(stores.begin(), stores.end());

    std::vector<Range> cover;
    for (const Range& range : stores) {
      if (!cover.empty() && range.first <= cover.back().end)
        cover.back().end = std::max(cover.back().end, range.end);
      else
        cover.push_back(range);
    }

    residual::Projection projection;
    for (const auto& entry : inputs) {
      const Range& range = entry.first;
      LoadInst* load = entry.second;
      auto next = std::lower_bound(
          cover.begin(), cover.end(), range.first,
          [](const Range& a, unsigned first) { return a.end <= first; });
      if (next != cover.end() && next->first < range.end) continue;
      if (!std::all_of(prediction.stableMask + range.first, prediction.stableMask + range.end,
                       [](Byte byte) { return byte == 255; }))
        continue;
      uint64_t byteCount = range.end - range.first;
      if (byteCount > std::numeric_limits<unsigned>::max() / 8) return false;
      unsigned numBytes = static_cast<unsigned>(byteCount);
      SmallVector<uint64_t, 8> data((numBytes + 7) / 8, 0);
      std::memcpy(data.data(), prediction.values + range.first, numBytes);
      projection.candidate(load, ConstantInt::get(function.getContext(), APInt(numBytes * 8, data)));
    }
    projection.project(function);
    for (auto [range, load] : inputs) {
      auto* replacement = projection.replacement(load);
      if (!replacement) continue;
      load->replaceAllUsesWith(replacement);
      load->eraseFromParent();
      need.insert(range);
      ++replaced;
    }

    // A large live kernel still benefits from downstream pure-SSA cuts.
    if (need.empty() && before < 768) reason = "live";
    return true;
  }
};

void writeSummary(Function& function, int id, const Prediction& prediction, raw_ostream& out) {
  Task task(function, id, prediction.size);
  task.inspect();
  DominatorTree dominators(function);
  unsigned folded = 0;
  unsigned sure = 0;
  for (const auto& entry : task.outputs) {
    const Range& range = entry.first;
    StoreInst* store = entry.second;
    if (!store || task.exits.empty()) continue;
    bool dominatesAll = std::all_of(
        task.exits.begin(), task.exits.end(),
        [&](ReturnInst* ret) { return dominators.dominates(store, ret); });
    if (!dominatesAll) continue;
    ++sure;
    auto* constant = dyn_cast<ConstantInt>(store->getValueOperand());
    uint64_t size = range.end - range.first;
    bool same = constant && uint64_t(constant->getBitWidth()) == size * 8 &&
                std::memcmp(constant->getValue().getRawData(), prediction.values + range.first,
                            static_cast<size_t>(size)) == 0;
    if (same) ++folded;
    out << (same ? 'K' : 'V') << ' ' << id << ' ' << range.first << ' ' << range.end << '\n';
  }
  out << "A " << id << ' ' << task.before << ' ' << task.reads << ' ' << task.outputs.size() << ' '
      << sure << ' ' << folded << '\n';
}

// Emit the footprint census for one final residual in the exact line protocol:
// id instructions indirect effect unsafe deferred-asserts reads... | stores...
bool writeAccessLine(Function& function, int id, raw_ostream& out) {
  const DataLayout& dataLayout = function.getDataLayout();
  unsigned indirect = 0;
  unsigned effect = 0;
  unsigned deferred = 0;
  unsigned count = 0;
  unsigned unsafe = 0;
  std::set<std::pair<uint64_t, uint64_t>> loads;
  std::set<std::pair<uint64_t, uint64_t>> writes;

  auto fixedStoreSize = [&](Type* type, uint64_t& bytes) -> bool {
    TypeSize size = dataLayout.getTypeStoreSize(type);
    if (size.isScalable()) return false;
    bytes = size.getFixedValue();
    return true;
  };

  auto capture = [&](bool read, Value* pointer, uint64_t size) {
    if (isa<AllocaInst>(getUnderlyingObject(pointer))) return;
    int64_t offset = 0;
    if (GetPointerBaseWithConstantOffset(pointer, offset, dataLayout) != function.getArg(0) ||
        offset < 0 || !size) {
      if (read)
        ++indirect;
      else
        ++unsafe;
      return;
    }
    (read ? loads : writes).emplace(static_cast<uint64_t>(offset), size);
  };

  for (Instruction& inst : instructions(function)) {
    ++count;
    if (auto* load = dyn_cast<LoadInst>(&inst)) {
      if (!load->isSimple()) ++unsafe;
      uint64_t bytes = 0;
      if (!fixedStoreSize(load->getType(), bytes)) return false;
      capture(true, load->getPointerOperand(), bytes);
    } else if (auto* store = dyn_cast<StoreInst>(&inst)) {
      if (!store->isSimple()) ++unsafe;
      uint64_t bytes = 0;
      if (!fixedStoreSize(store->getValueOperand()->getType(), bytes)) return false;
      capture(false, store->getPointerOperand(), bytes);
    } else if (auto* mem = dyn_cast<MemIntrinsic>(&inst)) {
      auto* length = dyn_cast<ConstantInt>(mem->getLength());
      if (!length || mem->isVolatile()) {
        ++unsafe;
        continue;
      }
      uint64_t bytes = length->getValue().getLimitedValue();
      capture(false, mem->getDest(), bytes);
      if (auto* transfer = dyn_cast<MemTransferInst>(mem))
        capture(true, transfer->getSource(), bytes);
    } else if (auto* call = dyn_cast<CallBase>(&inst)) {
      Function* target = call->getCalledFunction();
      // Only the generator's append-only diagnostic callback is observable
      // through the per-worker event queue. Other calls cannot be cached.
      if (target && target->getName() == "_Z13mtDeferAssertPKcz" && isa<CallInst>(inst)) {
        ++deferred;
        continue;
      }
      if (!target || !target->isIntrinsic()) {
        ++effect;
        continue;
      }
      switch (target->getIntrinsicID()) {
        case Intrinsic::lifetime_start:
        case Intrinsic::lifetime_end:
        case Intrinsic::fshl:
        case Intrinsic::fshr:
        case Intrinsic::ctpop:
        case Intrinsic::ctlz:
        case Intrinsic::cttz:
        case Intrinsic::bswap:
        case Intrinsic::bitreverse:
        case Intrinsic::umin:
        case Intrinsic::umax:
        case Intrinsic::smin:
        case Intrinsic::smax:
        case Intrinsic::abs:
          break;
        default:
          ++effect;
      }
    } else if (inst.mayReadOrWriteMemory() || inst.mayHaveSideEffects() || isa<FenceInst>(inst)) {
      ++unsafe;
    }
  }

  out << id << ' ' << count << ' ' << indirect << ' ' << effect << ' ' << unsafe << ' ' << deferred;
  for (const auto& entry : loads) out << ' ' << entry.first << ':' << entry.second;
  out << " |";
  for (const auto& entry : writes) out << ' ' << entry.first << ':' << entry.second;
  out << '\n';
  return true;
}

bool closeAndCheck(ToolOutputFile& file, const std::string& path) {
  file.os().close();
  if (file.os().has_error()) {
    file.os().clear_error();
    fail("cannot write output file '" + path + "'");
    return false;
  }
  return true;
}

int run(int argc, char** argv) {
  if (argc != 4) {
    errs() << "usage: " << argv[0] << " prediction input.bc output-stem\n";
    return 2;
  }
  const std::string predictionPath = argv[1];
  const std::string inputPath = argv[2];
  const std::string outputStem = argv[3];

  auto predictionBufferOrErr = MemoryBuffer::getFile(predictionPath);
  if (!predictionBufferOrErr)
    return fail("cannot read prediction file '" + predictionPath + "': " +
                predictionBufferOrErr.getError().message());
  std::unique_ptr<MemoryBuffer> predictionBuffer = std::move(*predictionBufferOrErr);
  uint64_t predictionBytes = predictionBuffer->getBufferSize();
  if (!predictionBytes || predictionBytes % 2 != 0)
    return fail("prediction size must be a non-zero even number of bytes");
  uint64_t stateSize = predictionBytes / 2;
  if (stateSize > std::numeric_limits<unsigned>::max())
    return fail("prediction state size exceeds supported address range");
  const Byte* values = reinterpret_cast<const Byte*>(predictionBuffer->getBufferStart());
  Prediction prediction{values, values + stateSize, stateSize};

  auto inputBufferOrErr = MemoryBuffer::getFile(inputPath);
  if (!inputBufferOrErr)
    return fail("cannot read input bitcode '" + inputPath + "': " +
                inputBufferOrErr.getError().message());
  std::unique_ptr<MemoryBuffer>& inputBuffer = *inputBufferOrErr;
  LLVMContext context;
  auto moduleOrErr = parseBitcodeFile(inputBuffer->getMemBufferRef(), context);
  if (!moduleOrErr)
    return fail("cannot parse input bitcode '" + inputPath + "': " +
                toString(moduleOrErr.takeError()));
  std::unique_ptr<Module> moduleOwner = std::move(*moduleOrErr);
  Module& module = *moduleOwner;
  if (verifyModule(module, &errs())) return fail("invalid input module");
  if (!module.getDataLayout().isLittleEndian()) return fail("target data layout is not little-endian");

  std::string mapText;
  raw_string_ostream mapStream(mapText);
  std::vector<std::pair<Function*, int>> kept;

  for (Function& function : module) {
    if (function.isDeclaration()) continue;
    int id = taskId(function);
    if (id >= 0) {
      Task task(function, id, stateSize);
      task.inspect();
      if (!task.reduce(prediction)) return fail("load range size overflow in task");
      mapStream << "T " << id << ' ' << task.before << ' ' << task.reads << ' '
                << task.outputs.size() << ' ' << task.replaced << ' '
                << (task.reason.empty() ? "ok" : task.reason) << '\n';
      for (const auto& entry : task.outputs)
        mapStream << "W " << id << ' ' << entry.first.first << ' ' << entry.first.end << '\n';
      for (const Range& range : task.need)
        mapStream << "R " << id << ' ' << range.first << ' ' << range.end << '\n';
      if (task.reason.empty()) {
        kept.emplace_back(&function, id);
        function.setName("phase_body_" + std::to_string(id));
        function.setLinkage(GlobalValue::ExternalLinkage);
        function.removeParamAttr(0, Attribute::Initializes);
        for (Instruction& inst : instructions(function)) {
          inst.setMetadata(LLVMContext::MD_tbaa, nullptr);
          inst.setMetadata(LLVMContext::MD_tbaa_struct, nullptr);
        }
        continue;
      }
    }
    function.deleteBody();
    function.setComdat(nullptr);
  }

  const std::string mapPath = outputStem + ".map";
  const std::string accessPath = outputStem + ".access";
  const std::string bitcodePath = outputStem + ".bc";

  if (!kept.empty()) {
    for (GlobalVariable& global : module.globals()) {
      if (!global.isDeclaration() && !global.hasLocalLinkage()) {
        if (global.hasAppendingLinkage()) {
          global.setLinkage(GlobalValue::InternalLinkage);
        } else if (!global.isConstant()) {
          global.setInitializer(nullptr);
          global.setLinkage(GlobalValue::ExternalLinkage);
          global.setComdat(nullptr);
        } else {
          global.setLinkage(GlobalValue::PrivateLinkage);
          global.setComdat(nullptr);
        }
      }
    }
    for (const char* name :
         {"llvm.global_ctors", "llvm.global_dtors", "llvm.used", "llvm.compiler.used"}) {
      if (GlobalVariable* global = module.getGlobalVariable(name, true)) global->eraseFromParent();
    }
    for (GlobalAlias& alias : make_early_inc_range(module.aliases())) {
      if (!alias.use_empty()) return fail("task uses an unmodelled alias");
      alias.eraseFromParent();
    }

    PassBuilder passBuilder;
    LoopAnalysisManager loopAnalyses;
    FunctionAnalysisManager functionAnalyses;
    CGSCCAnalysisManager cgsccAnalyses;
    ModuleAnalysisManager moduleAnalyses;
    passBuilder.registerModuleAnalyses(moduleAnalyses);
    passBuilder.registerCGSCCAnalyses(cgsccAnalyses);
    passBuilder.registerFunctionAnalyses(functionAnalyses);
    passBuilder.registerLoopAnalyses(loopAnalyses);
    passBuilder.crossRegisterProxies(loopAnalyses, functionAnalyses, cgsccAnalyses, moduleAnalyses);
    ModulePassManager pipeline;
    if (Error error = passBuilder.parsePassPipeline(pipeline, PassPipeline))
      return fail("cannot build pass pipeline: " + toString(std::move(error)));
    pipeline.run(module, moduleAnalyses);
    for (auto [function, id] : kept) {
      if (unsigned n = residual::sinkEnabledWrites(*function, stateSize))
        mapStream << "L " << id << ' ' << n << '\n';
    }
    if (verifyModule(module, &errs())) return fail("invalid reduced module");

    for (const auto& entry : kept) writeSummary(*entry.first, entry.second, prediction, mapStream);
  }

  // Compute access lines on the final residuals only, after the optimization
  // pipeline has run and the reduced module has verified cleanly.
  std::string accessText;
  raw_string_ostream accessStream(accessText);
  for (const auto& entry : kept)
    if (!writeAccessLine(*entry.first, entry.second, accessStream))
      return fail("unsupported scalable access size in final residual");

  std::error_code mapEc;
  ToolOutputFile mapFile(mapPath, mapEc, sys::fs::OF_Text);
  if (mapEc) return fail("cannot open output file '" + mapPath + "': " + mapEc.message());
  std::error_code accessEc;
  ToolOutputFile accessFile(accessPath, accessEc, sys::fs::OF_Text);
  if (accessEc) return fail("cannot open output file '" + accessPath + "': " + accessEc.message());

  mapFile.os() << mapText;
  accessFile.os() << accessText;
  if (!closeAndCheck(mapFile, mapPath)) return 1;
  if (!closeAndCheck(accessFile, accessPath)) return 1;

  if (!kept.empty()) {
    std::error_code bitcodeEc;
    ToolOutputFile bitcodeFile(bitcodePath, bitcodeEc, sys::fs::OF_None);
    if (bitcodeEc)
      return fail("cannot open output file '" + bitcodePath + "': " + bitcodeEc.message());
    WriteBitcodeToFile(module, bitcodeFile.os());
    bitcodeFile.os().close();
    if (bitcodeFile.os().has_error()) {
      bitcodeFile.os().clear_error();
      return fail("cannot write output file '" + bitcodePath + "'");
    }
    bitcodeFile.keep();
  } else {
    std::error_code removeEc = sys::fs::remove(bitcodePath);
    if (removeEc && removeEc != std::errc::no_such_file_or_directory)
      return fail("cannot remove stale bitcode file '" + bitcodePath + "': " + removeEc.message());
  }

  mapFile.keep();
  accessFile.keep();
  return 0;
}

}  // namespace

int main(int argc, char** argv) { return run(argc, argv); }
