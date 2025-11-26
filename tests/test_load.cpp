//
// Created by Sanger Steel on 11/25/25.
//

#include <catch2/catch_test_macros.hpp>
#include "gguf_utils.h"

template <typename T>
concept TensorViewer = requires(T t, uint64_t idx)
{
    { t.view_tensor(idx) } -> std::same_as<TensorView>;
    { t.num_tensors() } -> std::same_as<uint64_t>;
};

using u16Blob = std::vector<uint16_t>;

template <typename TensorViewer, typename T>
using AlgoFn = u16Blob(*)(TensorDataView<T>*);

struct BasicAlgo {
    template <typename T>
    u16Blob operator()(TensorDataView<T>* arg) const {
        u16Blob blob;
        T previous{};
        T current{};
        uint64_t sames = 0;

        for (int i = 0; i < arg->size; ++i) {
            current = arg->data[i];
            if (current == previous) {
                sames++;
            } else if (sames > 0) {
                blob.push_back(sames + 1);
                blob.push_back(static_cast<uint16_t>(current));
                sames = 0;
            }
            previous = current;
        }

        if (sames > 0) {
            blob.push_back(sames + 1);
            blob.push_back(static_cast<uint16_t>(current));
        }

        return blob;
    }
};

template <typename TV, typename Algo>
u16Blob apply_compression_algorithm(TV* tv, const Algo& algo) {
    u16Blob blob;

    for (uint64_t i = 0; i < tv->num_tensors(); i++) {
        auto tensor = tv->view_tensor(i);

        u16Blob b = std::visit(
            [&](auto& view) { return algo(&view); },
            tensor.data
        );

        blob.insert(blob.end(), b.begin(), b.end());
    }

    return blob;
}


TEST_CASE("test tensorview") {
    ggufData data("../example.gguf");
    auto tensor = data.view_tensor(0);
    apply_compression_algorithm(&data, BasicAlgo{});
    REQUIRE(1==1);
}