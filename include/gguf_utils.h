//
// Created by Sanger Steel on 11/24/25.
//

#ifndef TENSORCODEC_ENUMS_H
#define TENSORCODEC_ENUMS_H

#include <fstream>
#include <sys/sysctl.h>

namespace enums {
    enum class ggufType : int32_t {
        GGUF_TYPE_UINT8   = 0,
        GGUF_TYPE_INT8    = 1,
        GGUF_TYPE_UINT16  = 2,
        GGUF_TYPE_INT16   = 3,
        GGUF_TYPE_UINT32  = 4,
        GGUF_TYPE_INT32   = 5,
        GGUF_TYPE_FLOAT32 = 6,
        GGUF_TYPE_BOOL    = 7,
        GGUF_TYPE_STRING  = 8,
        GGUF_TYPE_ARRAY   = 9,
        GGUF_TYPE_UINT64  = 10,
        GGUF_TYPE_INT64   = 11,
        GGUF_TYPE_FLOAT64 = 12,
        GGUF_TYPE_COUNT,       // marks the end of the enum
    };
    enum class ggmlType : int32_t {
        GGML_TYPE_F32     = 0,
        GGML_TYPE_F16     = 1,
        GGML_TYPE_Q4_0    = 2,
        GGML_TYPE_Q4_1    = 3,
        // GGML_TYPE_Q4_2 = 4, support has been removed
        // GGML_TYPE_Q4_3 = 5, support has been removed
        GGML_TYPE_Q5_0    = 6,
        GGML_TYPE_Q5_1    = 7,
        GGML_TYPE_Q8_0    = 8,
        GGML_TYPE_Q8_1    = 9,
        GGML_TYPE_Q2_K    = 10,
        GGML_TYPE_Q3_K    = 11,
        GGML_TYPE_Q4_K    = 12,
        GGML_TYPE_Q5_K    = 13,
        GGML_TYPE_Q6_K    = 14,
        GGML_TYPE_Q8_K    = 15,
        GGML_TYPE_IQ2_XXS = 16,
        GGML_TYPE_IQ2_XS  = 17,
        GGML_TYPE_IQ3_XXS = 18,
        GGML_TYPE_IQ1_S   = 19,
        GGML_TYPE_IQ4_NL  = 20,
        GGML_TYPE_IQ3_S   = 21,
        GGML_TYPE_IQ2_S   = 22,
        GGML_TYPE_IQ4_XS  = 23,
        GGML_TYPE_I8      = 24,
        GGML_TYPE_I16     = 25,
        GGML_TYPE_I32     = 26,
        GGML_TYPE_I64     = 27,
        GGML_TYPE_F64     = 28,
        GGML_TYPE_IQ1_M   = 29,
        GGML_TYPE_BF16    = 30,
        // GGML_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
        // GGML_TYPE_Q4_0_4_8 = 32,
        // GGML_TYPE_Q4_0_8_8 = 33,
        GGML_TYPE_TQ1_0   = 34,
        GGML_TYPE_TQ2_0   = 35,
        // GGML_TYPE_IQ4_NL_4_4 = 36,
        // GGML_TYPE_IQ4_NL_4_8 = 37,
        // GGML_TYPE_IQ4_NL_8_8 = 38,
        GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
        GGML_TYPE_COUNT   = 40,
    };
}


size_t ggml_type_size(enums::ggmlType t);


template <typename T>
struct TensorDataView {
    using value_type = T;
    const T* data;
    const std::vector<uint64_t>* shape{};
    size_t size{};
    TensorDataView(T* d, const std::vector<uint64_t>* s, size_t n)
    : data(d), shape(s), size(n) {}
};


using TensorDataIntegralView = std::variant<
    TensorDataView<int8_t>, TensorDataView<int16_t>, TensorDataView<int32_t>,
    TensorDataView<int64_t>, TensorDataView<uint8_t>, TensorDataView<uint16_t>,
    TensorDataView<uint32_t>, TensorDataView<uint64_t>, TensorDataView<float>, TensorDataView<double>
>;



using tensorValue = std::variant<uint8_t, uint16_t, uint32_t, uint64_t,
    int8_t, int16_t, int32_t, int64_t, float, double, bool, std::string>;

struct ggufTensor;
using ReadFn = tensorValue(*)(std::ifstream&);
using ViewFn = TensorDataIntegralView(*)(const ggufTensor*);

template <typename T>
static auto try_cast_integral = [](auto&& arg) -> T {
    using T_ = std::decay_t<decltype(arg)>;
    if constexpr (std::is_integral_v<T_>) {
        return static_cast<T>(arg);
    } else {
        throw std::runtime_error("dimension is not an integral type");
    }
};



struct typeOps {
    const char* name;
    ReadFn read_fn;
    ViewFn view_fn;
};



struct ggufTensor {
    std::vector<uint8_t> data;
    std::vector<uint64_t> shape;
    enums::ggmlType type;


    template <typename T>
    [[nodiscard]] TensorDataView<T> view_as() const {
        size_t desired_size = sizeof(T);
        size_t actual_size = ggml_type_size(type);

        if (desired_size != actual_size)
            throw std::runtime_error("Wrong element type in TensorView");

        T* view = reinterpret_cast<T*>(const_cast<uint8_t*>(data.data()));
        size_t size = actual_size / sizeof(T);
        size = size * len();
        return TensorDataView{view, &shape, size};
    }

    [[nodiscard]] uint64_t len() const;

    [[nodiscard]] TensorDataIntegralView view() const;

    [[nodiscard]] std::vector<tensorValue> debug_view() const;
};


template <typename T>
TensorDataIntegralView view_fn(const ggufTensor* t) {
    return t->view_as<T>();
}


inline auto try_cast_u64 = [](auto&& arg) -> uint64_t {
    using T = std::decay_t<decltype(arg)>;
    if constexpr (std::is_integral_v<T>) {
        return static_cast<uint64_t>(arg);
    } else {
        throw std::runtime_error("dimension is not an integer type");
    }
};

template <typename T>
tensorValue read_fn(std::ifstream& f) {
    T value;
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
    return value;
}

typeOps ops_for_ggmlType(enums::ggmlType t);


tensorValue read_str(std::ifstream& f);


ReadFn fn_for_ggufType(enums::ggufType t);

ReadFn fn_for_ggmlType(enums::ggmlType t);

ReadFn fn_for_ggmlType(int32_t t);


ReadFn fn_for_ggufType(int64_t t);


std::vector<tensorValue> read_arr(std::ifstream& f);


struct ggufHeader {
    char magic[4]{};
    uint32_t version{};
    int64_t num_tensors{};
    int64_t num_kv_pairs{};
    explicit ggufHeader(std::ifstream &f);
};

struct ggufKVPair {
    std::string key;
    tensorValue value;
    enums::ggufType type;
    explicit ggufKVPair(std::ifstream& f);
};

struct ggufKVMetadata {
    std::vector<ggufKVPair> kv_pairs;
    size_t num_kv_pairs;
    ggufKVMetadata(std::ifstream& f, size_t num_pairs) : num_kv_pairs(num_pairs) {
        kv_pairs.reserve(num_kv_pairs);
        for (int i = 0; i < num_pairs; ++i) {
            kv_pairs.emplace_back(f);
        }
    }
    [[nodiscard]] uint64_t get_alignment() const {
        uint64_t alignment_default = 32;
        for (const auto& kv : kv_pairs) {
            if (strstr(kv.key.c_str(), "alignment") != nullptr) {
                return std::visit(try_cast_u64, kv.value);
            }
        }
        return alignment_default;
    }
};

struct ggufTensorData {
    tensorValue name;
    tensorValue n_dimensions;
    enums::ggmlType type;
    uint64_t offset;
    std::vector<uint64_t> dimensions;
    explicit ggufTensorData(std::ifstream& f);

    [[nodiscard]] uint64_t get_n_elems() const;
};

struct ggufTensorMetadata {
    std::vector<ggufTensorData> tensors;
    ggufTensorMetadata(std::ifstream& f, size_t num_tensors) {
        for (int i = 0; i < num_tensors; ++i) {
            tensors.emplace_back(f);
        }
    }
};

constexpr uint64_t align_up_safe(uint64_t n, uint64_t alignment) {
    if (alignment == 0) return n;
    uint64_t rem = n % alignment;
    if (rem == 0) return n;

    // Check overflow
    if (n > std::numeric_limits<std::size_t>::max() - (alignment - rem))
        throw std::overflow_error("align_up overflow");

    return n + (alignment - rem);
}

struct ggufTensors {
    std::vector<ggufTensor> tensors;
    ggufTensors(std::ifstream& f, ggufTensorMetadata& tensor_metadata, uint64_t alignment);
};

struct TensorView {
    TensorDataIntegralView data;
    const char* name;
};

struct ggufData {
    std::ifstream f;
    ggufHeader header;
    ggufKVMetadata kv_metadata;
    ggufTensorMetadata tensor_metadata;
    ggufTensors tensors;
    explicit ggufData(const char* filename) :
        f(filename, std::ios::binary),
        header(f),
        kv_metadata(f, header.num_kv_pairs),
        tensor_metadata(f, header.num_tensors),
    tensors(f, tensor_metadata, kv_metadata.get_alignment())
    {
        if (!f) throw std::runtime_error("failed to open file");
    };

    TensorView view_tensor(size_t idx) const {
        return TensorView{tensors.tensors[idx].view(), std::get<std::string>(tensor_metadata.tensors[idx].name).c_str() };
    }

    uint64_t num_tensors() const {
        return header.num_tensors;
    }
};


#endif //TENSORCODEC_ENUMS_H