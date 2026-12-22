#pragma once

#include "params.h"

namespace gfx9::decode {

template<typename ElementT>
void run_flash_mla_combine_kernel(CombineParams &params);

void run_flash_mla_wave_local_combine_kernel(CombineParams &params);

}
