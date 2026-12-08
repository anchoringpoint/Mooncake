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

#include <gtest/gtest.h>
#include <mooncake_ep_topk_bounds.h>

namespace mooncake {
namespace {

TEST(TopkBoundsTest, AcceptsEmptyAndLargeBatches) {
    EXPECT_TRUE(validTopkShape(0, 1, 1024));
    EXPECT_TRUE(validTopkShape(1024, 17, 1024));
    EXPECT_TRUE(validTopkShape(4097, 8, 8192));
}

TEST(TopkBoundsTest, RejectsInvalidDimensionsAndCapacity) {
    EXPECT_FALSE(validTopkShape(-1, 8, 1024));
    EXPECT_FALSE(validTopkShape(0, 8, -1));
    EXPECT_FALSE(validTopkShape(1025, 8, 1024));
    EXPECT_FALSE(validTopkShape(1, 0, 1024));
    EXPECT_FALSE(validTopkShape(1, -1, 1024));
    EXPECT_FALSE(validTopkShape(1, 18, 1024));
}

TEST(TopkBoundsTest, ChecksIndexRangeBeforeMultiplication) {
    constexpr int limit = std::numeric_limits<int>::max();
    constexpr int count = (limit - 31) / 17;
    EXPECT_TRUE(validTopkShape(count, 17, limit));
    EXPECT_FALSE(validTopkShape(count + 1, 17, limit));
    EXPECT_FALSE(validTopkShape(limit, limit, limit));
}

}  // namespace
}  // namespace mooncake
