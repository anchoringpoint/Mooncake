// Copyright 2026 KVCache.AI
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef MOONCAKE_EP_TOPK_BOUNDS_H
#define MOONCAKE_EP_TOPK_BOUNDS_H

#include <limits>

namespace mooncake {

inline constexpr int kEpKernelMaxTopk = 17;

inline bool validTopkShape(int num_tokens, int num_topk, int max_tokens) {
    // The dispatch counting loop advances its signed index by 32 per warp.
    constexpr int max_elements = std::numeric_limits<int>::max() - 31;
    return num_tokens >= 0 && num_tokens <= max_tokens && num_topk > 0 &&
           num_topk <= kEpKernelMaxTopk &&
           num_tokens <= max_elements / num_topk;
}

}  // namespace mooncake

#endif  // MOONCAKE_EP_TOPK_BOUNDS_H
