#ifndef MT_STATE_CREDITS_H
#define MT_STATE_CREDITS_H

#include "mtTaskSchedule.h"

#include <cstdint>
#include <vector>

// Bit w asks a compute task to acquire worker w's completed state update.
// The vector is indexed by compute MTask ID.
std::vector<uint64_t> mtStateCredits(const MtTaskPlan& tasks,
                                     const MtWorkerPlan& workers);

#endif
