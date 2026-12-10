#pragma once

#include "common/types.h"

#include <string>

namespace ps2 {

class EeBus;
class GsCore;

class GifDma {
public:
    void reset();
    [[nodiscard]] bool service(EeBus& bus, GsCore& gs, std::string& error);
    // True when the chain ends once the current QWC is transferred.
    [[nodiscard]] bool end_after_qwc() const { return end_after_qwc_; }

private:
    [[nodiscard]] bool complete(EeBus& bus, u32 chcr);
    bool end_after_qwc_ = false;
};

} // namespace ps2
