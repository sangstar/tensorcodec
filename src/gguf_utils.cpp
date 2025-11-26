//
// Created by Sanger Steel on 11/25/25.
//

#include "gguf_utils.h"

uint64_t ggufTensor::len() const {
    uint64_t len = 1;
    for (const auto& dim : shape) {
        len *= dim;
    }
    return len;
}

TensorDataIntegralView ggufTensor::view() const {
    ViewFn fn = ops_for_ggmlType(type).view_fn;
    return fn(this);
}

std::vector<tensorValue> ggufTensor::debug_view() const {
    auto variant_view = this->view();

    return std::visit([](auto&& tv) -> std::vector<tensorValue> {
        using T = typename std::decay_t<decltype(tv)>::value_type;

        std::vector<tensorValue> out;
        out.reserve(tv.size);

        const T* ptr = tv.data;

        for (size_t i = 0; i < tv.size; ++i) {
            out.emplace_back(static_cast<tensorValue>(ptr[i]));
        }

        return out;
    }, variant_view);
}


typeOps ops_for_ggmlType(enums::ggmlType t) {
    switch (t) {
        case enums::ggmlType::GGML_TYPE_F16: return { "f16", read_fn<float>, view_fn<float> };
        case enums::ggmlType::GGML_TYPE_F32: return { "f32", read_fn<float>, view_fn<float> };
        case enums::ggmlType::GGML_TYPE_BF16: return { "f16", read_fn<float>, view_fn<float> };
        case enums::ggmlType::GGML_TYPE_I8: return { "i8", read_fn<int8_t>, view_fn<int8_t> };
        case enums::ggmlType::GGML_TYPE_I16: return { "i16", read_fn<int16_t>, view_fn<int16_t> };
        case enums::ggmlType::GGML_TYPE_I32: return { "i32", read_fn<int32_t>, view_fn<int32_t> };
        case enums::ggmlType::GGML_TYPE_I64: return { "i64", read_fn<int64_t>, view_fn<int64_t> };
        default:
            throw std::runtime_error("no op for ggmlType provided");
    }
}

tensorValue read_str(std::ifstream& f) {
    uint64_t len = 0;
    f.read(reinterpret_cast<char*>(&len), sizeof(uint64_t));
    std::string s(len, '\0');
    f.read(reinterpret_cast<char*>(s.data()), len * sizeof(char));
    return s;
}

ReadFn fn_for_ggufType(enums::ggufType t) {
    switch (t) {
        case enums::ggufType::GGUF_TYPE_UINT8: return read_fn<uint8_t>;
        case enums::ggufType::GGUF_TYPE_INT8: return read_fn<int8_t>;
        case enums::ggufType::GGUF_TYPE_UINT16: return read_fn<uint16_t>;
        case enums::ggufType::GGUF_TYPE_INT16: return read_fn<int16_t>;
        case enums::ggufType::GGUF_TYPE_UINT32: return read_fn<uint32_t>;
        case enums::ggufType::GGUF_TYPE_INT32: return read_fn<int32_t>;
        case enums::ggufType::GGUF_TYPE_FLOAT32: return read_fn<float>;
        case enums::ggufType::GGUF_TYPE_BOOL: return read_fn<bool>;
        case enums::ggufType::GGUF_TYPE_STRING: return read_str;
        case enums::ggufType::GGUF_TYPE_UINT64: return read_fn<uint64_t>;
        case enums::ggufType::GGUF_TYPE_INT64: return read_fn<int64_t>;
        case enums::ggufType::GGUF_TYPE_FLOAT64: return read_fn<double>;
        default:
            throw std::runtime_error("unsupported ggufType (no read fn implemented)");
    }
}

ReadFn fn_for_ggmlType(enums::ggmlType t) {
    switch (t) {
        case enums::ggmlType::GGML_TYPE_F32: return read_fn<float>;
        case enums::ggmlType::GGML_TYPE_F16: return read_fn<float>;
        case enums::ggmlType::GGML_TYPE_BF16: return read_fn<float>;
        case enums::ggmlType::GGML_TYPE_F64: return read_fn<float>;
        case enums::ggmlType::GGML_TYPE_I8: return read_fn<int8_t>;
        case enums::ggmlType::GGML_TYPE_I16: return read_fn<int16_t>;
        case enums::ggmlType::GGML_TYPE_I32: return read_fn<int32_t>;
        case enums::ggmlType::GGML_TYPE_I64: return read_fn<int64_t>;
        default:
            throw std::runtime_error("unsupported ggmlType (no read fn implemented)");    }
}

ReadFn fn_for_ggmlType(int32_t t) {
    auto e = static_cast<enums::ggmlType>(t);
    return fn_for_ggmlType(e);
}

ReadFn fn_for_ggufType(int64_t t) {
    auto e = static_cast<enums::ggufType>(t);
    return fn_for_ggufType(e);
}

size_t ggml_type_size(enums::ggmlType t) {
    switch (t) {
        case enums::ggmlType::GGML_TYPE_F32: return sizeof(float);
        case enums::ggmlType::GGML_TYPE_F16: return sizeof(float);
        case enums::ggmlType::GGML_TYPE_BF16: return sizeof(float);
        case enums::ggmlType::GGML_TYPE_F64: return sizeof(float);
        case enums::ggmlType::GGML_TYPE_I8: return sizeof(int8_t);
        case enums::ggmlType::GGML_TYPE_I16: return sizeof(int16_t);
        case enums::ggmlType::GGML_TYPE_I32: return sizeof(int32_t);
        case enums::ggmlType::GGML_TYPE_I64: return sizeof(int64_t);
        default:
            throw std::runtime_error("unsupported tensor type");
    }
}

std::vector<tensorValue> read_arr(std::ifstream& f) {
    std::vector<tensorValue> vec;
    int32_t arrType;
    f.read(reinterpret_cast<char*>(&arrType), sizeof(int32_t));
    tensorValue len = read_fn<uint32_t>(f);
    size_t size = std::get<uint32_t>(len);
    vec.reserve(size);
    ReadFn fn = fn_for_ggufType(arrType);
    for (int i = 0; i < size; ++i) {
        vec.emplace_back(fn(f));
    }
}

ggufHeader::ggufHeader(std::ifstream& f) {
    if (f.tellg() != 0) throw std::runtime_error("not at start of file");
    f.read(reinterpret_cast<char*>(this), sizeof(ggufHeader));
}

ggufKVPair::ggufKVPair(std::ifstream& f) : type{} {
    uint64_t key_length = 0;
    f.read(reinterpret_cast<char*>(&key_length), sizeof(uint64_t));
    std::string buf(key_length, '\0');
    f.read(reinterpret_cast<char*>(buf.data()), sizeof(char) * key_length);
    key = std::move(buf);
    f.read(reinterpret_cast<char*>(&type), sizeof(type));
    ReadFn fn = fn_for_ggufType(type);
    value = fn(f);
}

ggufTensorData::ggufTensorData(std::ifstream& f) : type{} {
    name = read_str(f);
    n_dimensions = read_fn<uint32_t>(f);
    uint32_t n_dims = std::get<uint32_t>(n_dimensions);
    for (int i = 0; i < n_dims; ++i) {
        tensorValue read_val = read_fn<uint64_t>(f);
        dimensions.emplace_back(std::visit(try_cast_u64, read_val));
    }
    f.read(reinterpret_cast<char*>(&type), sizeof(type));
    offset = std::get<uint64_t>(read_fn<uint64_t>(f));
}

uint64_t ggufTensorData::get_n_elems() const {
    uint64_t len = 1;
    for (const auto& dim : dimensions) {
        len *= dim;
    }
    return len;
}

ggufTensors::ggufTensors(std::ifstream& f, ggufTensorMetadata& tensor_metadata, uint64_t alignment) {
    size_t start_byte = align_up_safe(f.tellg(), alignment);
    f.seekg(static_cast<long long>(start_byte));
    for (auto& metadata : tensor_metadata.tensors) {
        struct ggufTensor t;
        uint64_t len = metadata.get_n_elems();
        size_t total_bytes = len * ggml_type_size(metadata.type);
        t.data.resize(total_bytes);
        f.read(reinterpret_cast<char*>(t.data.data()), total_bytes);
        t.type = metadata.type;
        t.shape = metadata.dimensions;
        tensors.emplace_back(std::move(t));
    }
}
