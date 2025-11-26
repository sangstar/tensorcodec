//
// Created by Sanger Steel on 11/24/25.
//

#include <fstream>
#include <catch2/catch_test_macros.hpp>
#include <sys/sysctl.h>

#include "gguf_utils.h"



TEST_CASE("Test open file") {
    std::ifstream f("../example.gguf", std::ios::binary);
    if (!f) throw std::runtime_error("failed to open file");
    ggufHeader header(f);
    REQUIRE(header.magic[0] == 'G');
}

TEST_CASE("Test kv metadata") {
    std::ifstream f("../example.gguf", std::ios::binary);
    if (!f) throw std::runtime_error("failed to open file");
    ggufHeader header(f);
    REQUIRE(header.magic[0] == 'G');
    ggufKVMetadata kv_metadata(f, header.num_kv_pairs);
    REQUIRE(kv_metadata.kv_pairs[0].key == "general.architecture");
    ggufTensorMetadata tensor_metadata(f, header.num_tensors);
    ggufTensors tensors = ggufTensors(f, tensor_metadata, kv_metadata.get_alignment());
    auto view = tensors.tensors[0].view();
    auto dbg = tensors.tensors[0].debug_view();
    REQUIRE(kv_metadata.kv_pairs[0].key == "general.architecture");
}

TEST_CASE("test gguf load") {
    ggufData data("../example.gguf");
    REQUIRE(data.header.magic[0] == 'G');
}
