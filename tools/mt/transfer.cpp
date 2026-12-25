#include <llvm/ADT/STLExtras.h>
#include <llvm/ADT/StringRef.h>
#include <llvm/Analysis/ValueTracking.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/Attributes.h>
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
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

struct Interval {
  uint64_t start;
  uint64_t size;
};

struct BankRegions {
  std::vector<Interval> current;
  std::vector<Interval> next;
};

struct Move {
  llvm::StoreInst *store;
  uint64_t dest;
  uint64_t size;
  uint64_t source;
  bool literal;
};

bool isStateOffset(llvm::Value *pointer, llvm::Function &function,
                   uint64_t &address) {
  int64_t position = 0;
  if (llvm::GetPointerBaseWithConstantOffset(
          pointer, position, function.getDataLayout()) != function.getArg(0) ||
      position < 0)
    return false;
  address = static_cast<uint64_t>(position);
  return true;
}

bool isCovered(const std::vector<Interval> &regions, uint64_t start,
               uint64_t size) {
  for (const Interval &region : regions)
    if (size <= region.size && start >= region.start &&
        start - region.start <= region.size - size)
      return true;
  return false;
}

unsigned transferWidth(llvm::Type *type) {
  if (!type->isIntegerTy())
    return 0;
  switch (type->getIntegerBitWidth()) {
  case 8:
  case 16:
  case 32:
  case 64:
    return type->getIntegerBitWidth() / 8;
  default:
    return 0;
  }
}

bool isTransferBlock(llvm::BasicBlock &block, const BankRegions &banks,
                     std::vector<Move> &moves) {
  if (block.size() < 513)
    return false;
  llvm::Function &function = *block.getParent();
  for (llvm::Instruction &instruction : block) {
    if (auto *gep = llvm::dyn_cast<llvm::GetElementPtrInst>(&instruction)) {
      uint64_t unused = 0;
      if (!gep->hasAllConstantIndices() ||
          !isStateOffset(gep, function, unused))
        return false;
    } else if (auto *load = llvm::dyn_cast<llvm::LoadInst>(&instruction)) {
      uint64_t source = 0;
      unsigned size = transferWidth(load->getType());
      if (!size || !load->isSimple() ||
          !isStateOffset(load->getPointerOperand(), function, source) ||
          !isCovered(banks.current, source, size))
        return false;
      for (llvm::User *user : load->users()) {
        auto *store = llvm::dyn_cast<llvm::StoreInst>(user);
        if (!store || store->getParent() != &block ||
            store->getValueOperand() != load)
          return false;
      }
    } else if (auto *store = llvm::dyn_cast<llvm::StoreInst>(&instruction)) {
      llvm::Value *value = store->getValueOperand();
      uint64_t source = 0, dest = 0;
      unsigned size = transferWidth(value->getType());
      if (!size || !store->isSimple() ||
          !isStateOffset(store->getPointerOperand(), function, dest) ||
          !isCovered(banks.next, dest, size))
        return false;
      if (auto *constant = llvm::dyn_cast<llvm::ConstantInt>(value)) {
        source = constant->getZExtValue();
      } else if (auto *load = llvm::dyn_cast<llvm::LoadInst>(value)) {
        if (load->getParent() != &block ||
            !isStateOffset(load->getPointerOperand(), function, source))
          return false;
      } else {
        return false;
      }
      moves.push_back({store, dest, size, source,
                       llvm::isa<llvm::ConstantInt>(value)});
    } else if (!llvm::isa<llvm::UncondBrInst, llvm::ReturnInst>(instruction)) {
      return false;
    }
  }
  if (moves.size() < 512)
    return false;
  std::sort(moves.begin(), moves.end(),
            [](const Move &a, const Move &b) { return a.dest < b.dest; });
  for (size_t index = 1; index < moves.size(); ++index)
    if (moves[index - 1].dest + moves[index - 1].size > moves[index].dest)
      return false;
  return true;
}

bool parseBanks(const std::string &layoutPath, BankRegions &banks) {
  std::ifstream layout(layoutPath);
  if (!layout) {
    llvm::errs() << "error: cannot open layout file: " << layoutPath << '\n';
    return false;
  }
  std::string line;
  size_t lineNumber = 0;
  while (std::getline(layout, line)) {
    ++lineNumber;
    std::istringstream fields(line);
    std::string tag;
    fields >> tag;
    if (tag != "bank")
      continue;
    uint64_t q = 0, d = 0, n = 0;
    if (!(fields >> q >> d >> n) || !n || q > UINT32_MAX || d > UINT32_MAX ||
        n > UINT32_MAX) {
      llvm::errs() << "error: invalid bank row at line " << lineNumber << '\n';
      return false;
    }
    banks.current.push_back({q, n});
    banks.next.push_back({d, n});
  }
  if (layout.bad()) {
    llvm::errs() << "error: failed reading layout file: " << layoutPath << '\n';
    return false;
  }
  for (const Interval &q : banks.current)
    for (const Interval &d : banks.next)
      if (q.start < d.start + d.size && d.start < q.start + q.size) {
        llvm::errs() << "error: bank source and destination ranges overlap\n";
        return false;
      }
  return true;
}

int transform(const std::string &inputPath, const std::string &outputStem,
              const BankRegions &banks) {
  llvm::LLVMContext context;
  auto bufferOrError = llvm::MemoryBuffer::getFile(inputPath);
  if (!bufferOrError) {
    llvm::errs() << "error: cannot read bitcode file " << inputPath << ": "
                 << bufferOrError.getError().message() << '\n';
    return 1;
  }
  auto moduleOrError =
      llvm::parseBitcodeFile((*bufferOrError)->getMemBufferRef(), context);
  if (!moduleOrError) {
    llvm::errs() << "error: invalid bitcode file " << inputPath << ": "
                 << llvm::toString(moduleOrError.takeError()) << '\n';
    return 1;
  }
  std::unique_ptr<llvm::Module> module = std::move(*moduleOrError);
  if (!module->getDataLayout().isLittleEndian()) {
    llvm::errs() << "error: bitcode module must be little-endian\n";
    return 1;
  }

  const std::string movesPath = outputStem + ".moves";
  std::ofstream movesFile(movesPath);
  if (!movesFile) {
    llvm::errs() << "error: cannot write move records file: " << movesPath << '\n';
    return 1;
  }

  unsigned changedFunctions = 0;
  for (llvm::Function &function : *module) {
    llvm::StringRef name = function.getName();
    unsigned taskId = 0;
    if (function.isDeclaration() || !name.consume_front("phase_body_") ||
        name.getAsInteger(10, taskId) ||
        !function.getReturnType()->isVoidTy() || function.arg_size() != 1 ||
        !function.getArg(0)->getType()->isPointerTy())
      continue;

    std::vector<Move> selected;
    for (llvm::BasicBlock &block : function) {
      std::vector<Move> candidates;
      if (isTransferBlock(block, banks, candidates) &&
          candidates.size() > selected.size())
        selected = std::move(candidates);
    }
    if (selected.empty())
      continue;

    llvm::BasicBlock *block = selected[0].store->getParent();
    llvm::IRBuilder<> builder(block->getTerminator());
    llvm::FunctionCallee groupFunction = module->getOrInsertFunction(
        "spindle_group",
        llvm::FunctionType::get(builder.getVoidTy(),
                                {builder.getPtrTy(), builder.getInt32Ty()},
                                false));
    builder.CreateCall(groupFunction,
                       {function.getArg(0), builder.getInt32(taskId)});
    function.setAttributes(llvm::AttributeList{});

    for (const Move &move : selected) {
      movesFile << taskId << ' ' << move.dest << ' ' << move.size << ' '
                << (move.literal ? 1 : 0) << ' ' << move.source << '\n';
      move.store->eraseFromParent();
    }
    for (llvm::Instruction &instruction :
         llvm::make_early_inc_range(*block))
      if (llvm::isa<llvm::LoadInst>(instruction) && instruction.use_empty())
        instruction.eraseFromParent();
    ++changedFunctions;
  }

  movesFile.close();
  if (!movesFile) {
    llvm::errs() << "error: failed writing move records file: " << movesPath
                 << '\n';
    return 1;
  }

  if (!changedFunctions)
    return 0;

  if (llvm::verifyModule(*module, &llvm::errs())) {
    llvm::errs() << "error: transformed module failed verification\n";
    return 1;
  }
  const std::string bitcodePath = outputStem + ".bc";
  std::error_code ec;
  llvm::raw_fd_ostream bitcodeFile(bitcodePath, ec);
  if (ec) {
    llvm::errs() << "error: cannot write bitcode file " << bitcodePath << ": "
                 << ec.message() << '\n';
    return 1;
  }
  llvm::WriteBitcodeToFile(*module, bitcodeFile);
  bitcodeFile.flush();
  if (bitcodeFile.has_error()) {
    llvm::errs() << "error: failed writing bitcode file: " << bitcodePath << '\n';
    return 1;
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 4) {
    llvm::errs() << "usage: transfer <layout.txt> <input.bc> <output-stem>\n";
    return 2;
  }
  BankRegions banks;
  if (!parseBanks(argv[1], banks))
    return 1;
  return transform(argv[2], argv[3], banks);
}
