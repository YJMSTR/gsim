#include "model.h"

// Called by the controlling thread before it releases a new generation. Never
// sample worker control fields, pointers, or memory beyond the model's data.
namespace {

struct Profile : Model::MtExtension {
  unsigned first, count, begin, end;
  std::vector<Byte> ones, zeros, previous;
  std::vector<unsigned> changes;
  FILE* activity;

  explicit Profile(Model* model) {
    first = std::stoul(std::getenv("GSIM_SAMPLE_START"));
    count = std::stoul(std::getenv("GSIM_SAMPLE_COUNT"));
    auto offset = [model](auto& field) {
      return reinterpret_cast<uintptr_t>(&field) - reinterpret_cast<uintptr_t>(model);
    };
    if (sizeof(Model) > UINT32_MAX) std::abort();
    begin = offset(model->mtRegisterSrcW0);
    end = offset(model->_var_end);
    ones.resize(end);
    zeros.resize(end);
    previous.resize(end);
    FILE* layout = open("layout.txt");
    std::fprintf(layout, "region %u %u\n", begin, end);
    auto bank = [&](auto& q, auto& d) {
      std::fprintf(layout, "bank %zu %zu %zu\n", offset(q), offset(d), sizeof(q));
    };
#include "banks.inc"
    if (std::fclose(layout)) std::abort();
    activity = open("activity.bin");
    sample = [](Model* d) { static_cast<Profile*>(d->mtExtension)->observe(d); };
  }

  static FILE* open(const char* name) {
    auto path = std::string(std::getenv("GSIM_PROFILE_DIR")) + '/' + name;
    FILE* file = std::fopen(path.c_str(), "wbx");
    if (!file) {
      std::perror(path.c_str());
      std::abort();
    }
    return file;
  }

  void observe(Model* model) {
    if (model->cycles < first) return;
    auto* bytes = reinterpret_cast<const Byte*>(model);
    const auto index = model->cycles - first;
    // Bound activity data independently of the constant sampling interval.
    // Only byte offsets that changed are recorded, not their values.
    const bool record = index && index <= 512;
    changes.clear();
    for (unsigned i = begin; i < end; ++i) {
      Byte value = bytes[i];
      ones[i] |= value;
      zeros[i] |= ~value;
      if (record && value != previous[i]) changes.push_back(i);
      if (index < 512) previous[i] = value;
    }
    if (record) {
      unsigned size = changes.size();
      if (std::fwrite(&size, sizeof(size), 1, activity) != 1 ||
          (size && std::fwrite(changes.data(), sizeof(unsigned), size, activity) != size))
        std::abort();
    }
    if (index + 1 != count) return;
    if (std::fclose(activity)) std::abort();
    FILE* out = open("observed.bin");
    for (const auto* values : {&ones, &zeros}) {
      if (std::fwrite(values->data(), 1, end, out) != end) std::abort();
    }
    if (std::fclose(out)) std::abort();
    sample = nullptr;
  }

  ~Profile() override {
    if (sample) {
      std::fprintf(stderr, "[gsim-mt] driver stopped before the sampling window ended\n");
      std::abort();
    }
  }
};

}  // namespace

void Model::mtInstallExtension() {
  if (std::getenv("GSIM_PROFILE_DIR") && std::getenv("GSIM_SAMPLE_START") &&
      std::getenv("GSIM_SAMPLE_COUNT"))
    mtExtension = new Profile(this);
}
