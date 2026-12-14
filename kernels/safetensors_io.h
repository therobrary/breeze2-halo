#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef HALO_HIP_CHECK
#define HALO_HIP_CHECK(call) do { \
    hipError_t halo_err__ = (call); \
    if (halo_err__ != hipSuccess) { \
        std::fprintf(stderr, "HIP error %s:%d: %s\\n", __FILE__, __LINE__, hipGetErrorString(halo_err__)); \
        std::abort(); \
    } \
} while (0)
#endif

struct HaloStTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

inline const char* halo_skip_ws(const char* p, const char* end) {
    while (p < end && std::isspace(static_cast<unsigned char>(*p)) != 0) ++p;
    return p;
}

inline bool halo_json_string(const char*& p, const char* end, std::string& value) {
    p = halo_skip_ws(p, end);
    if (p == end || *p++ != '"') return false;
    value.clear();
    while (p < end && *p != '"') {
        if (*p == '\\') {
            ++p;
            if (p == end) return false;
            switch (*p) {
                case '"': case '\\': case '/': value.push_back(*p++); break;
                case 'b': value.push_back('\b'); ++p; break;
                case 'f': value.push_back('\f'); ++p; break;
                case 'n': value.push_back('\n'); ++p; break;
                case 'r': value.push_back('\r'); ++p; break;
                case 't': value.push_back('\t'); ++p; break;
                case 'u':
                    if (end - p < 5) return false;
                    value.push_back('?');
                    p += 5;
                    break;
                default: return false;
            }
        } else {
            value.push_back(*p++);
        }
    }
    if (p == end) return false;
    ++p;
    return true;
}

inline bool halo_json_u64(const char*& p, const char* end, uint64_t& value) {
    p = halo_skip_ws(p, end);
    if (p == end || !std::isdigit(static_cast<unsigned char>(*p))) return false;
    value = 0;
    do {
        const unsigned int digit = static_cast<unsigned int>(*p - '0');
        if (value > (std::numeric_limits<uint64_t>::max() - digit) / 10) return false;
        value = value * 10 + digit;
        ++p;
    } while (p < end && std::isdigit(static_cast<unsigned char>(*p)) != 0);
    return true;
}

inline bool halo_skip_json_value(const char*& p, const char* end) {
    p = halo_skip_ws(p, end);
    if (p == end) return false;
    if (*p == '"') { std::string ignored; return halo_json_string(p, end, ignored); }
    if (*p == '{' || *p == '[') {
        const char open = *p++;
        const char close = open == '{' ? '}' : ']';
        while (p < end) {
            p = halo_skip_ws(p, end);
            if (*p == close) { ++p; return true; }
            if (*p == ',' || *p == ':') { ++p; continue; }
            if (!halo_skip_json_value(p, end)) return false;
        }
        return false;
    }
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           std::isspace(static_cast<unsigned char>(*p)) == 0) ++p;
    return true;
}

inline bool halo_parse_safetensors_header(const char* json, size_t len,
        std::unordered_map<std::string, HaloStTensorMeta>& tensors) {
    const char* p = halo_skip_ws(json, json + len);
    const char* end = json + len;
    if (p == end || *p++ != '{') return false;
    while (p < end) {
        p = halo_skip_ws(p, end);
        if (p < end && *p == '}') return true;
        std::string name;
        if (!halo_json_string(p, end, name)) return false;
        p = halo_skip_ws(p, end);
        if (p == end || *p++ != ':') return false;
        p = halo_skip_ws(p, end);
        if (name == "__metadata__") {
            if (!halo_skip_json_value(p, end)) return false;
        } else {
            if (p == end || *p++ != '{') return false;
            HaloStTensorMeta meta;
            bool have_dtype = false, have_shape = false, have_offsets = false;
            while (p < end) {
                p = halo_skip_ws(p, end);
                if (*p == '}') { ++p; break; }
                std::string field;
                if (!halo_json_string(p, end, field)) return false;
                p = halo_skip_ws(p, end);
                if (p == end || *p++ != ':') return false;
                p = halo_skip_ws(p, end);
                if (field == "dtype") {
                    have_dtype = halo_json_string(p, end, meta.dtype);
                    if (!have_dtype) return false;
                } else if (field == "shape") {
                    if (p == end || *p++ != '[') return false;
                    while (true) {
                        p = halo_skip_ws(p, end);
                        if (p < end && *p == ']') { ++p; break; }
                        uint64_t dim = 0;
                        if (!halo_json_u64(p, end, dim) || dim > static_cast<uint64_t>(INT64_MAX)) return false;
                        meta.shape.push_back(static_cast<int64_t>(dim));
                        p = halo_skip_ws(p, end);
                        if (p < end && *p == ',') ++p;
                        else if (p == end || *p != ']') return false;
                    }
                    have_shape = true;
                } else if (field == "data_offsets") {
                    if (p == end || *p++ != '[' || !halo_json_u64(p, end, meta.off0)) return false;
                    p = halo_skip_ws(p, end);
                    if (p == end || *p++ != ',' || !halo_json_u64(p, end, meta.off1)) return false;
                    p = halo_skip_ws(p, end);
                    if (p == end || *p++ != ']') return false;
                    have_offsets = true;
                } else if (!halo_skip_json_value(p, end)) return false;
                p = halo_skip_ws(p, end);
                if (p < end && *p == ',') ++p;
            }
            if (!have_dtype || !have_shape || !have_offsets || meta.off1 < meta.off0 ||
                tensors.emplace(name, std::move(meta)).second == false) return false;
        }
        p = halo_skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    return false;
}

struct HaloStFile {
    void* mapped = MAP_FAILED;
    size_t file_sz = 0;
    const uint8_t* data_base = nullptr;
    size_t data_sz = 0;
    std::unordered_map<std::string, HaloStTensorMeta> meta;

    bool open_file(const char* path) {
        if (path == nullptr) return false;
        const int fd = open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 8) { close(fd); return false; }
        file_sz = static_cast<size_t>(st.st_size);
        mapped = mmap(nullptr, file_sz, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (mapped == MAP_FAILED) return false;
        const uint8_t* raw = static_cast<const uint8_t*>(mapped);
        uint64_t header_sz = 0;
        std::memcpy(&header_sz, raw, sizeof(header_sz));
        if (header_sz > file_sz - 8) { close_file(); return false; }
        data_base = raw + 8 + static_cast<size_t>(header_sz);
        data_sz = file_sz - 8 - static_cast<size_t>(header_sz);
        if (!halo_parse_safetensors_header(reinterpret_cast<const char*>(raw + 8),
                                           static_cast<size_t>(header_sz), meta)) {
            close_file();
            return false;
        }
        for (const auto& entry : meta) {
            if (entry.second.off1 > data_sz) { close_file(); return false; }
        }
        return true;
    }

    void close_file() {
        if (mapped != MAP_FAILED) munmap(mapped, file_sz);
        mapped = MAP_FAILED; file_sz = 0; data_base = nullptr; data_sz = 0; meta.clear();
    }
    ~HaloStFile() { close_file(); }

    const HaloStTensorMeta* tensor(const std::string& name) const {
        const auto it = meta.find(name);
        return it == meta.end() ? nullptr : &it->second;
    }
    const HaloStTensorMeta* find(const std::string& name) const { return tensor(name); }
    bool copy_host(const std::string& name, void* dst, size_t expected_bytes) const {
        const HaloStTensorMeta* item = tensor(name);
        if (item == nullptr || dst == nullptr || item->off1 - item->off0 != expected_bytes) return false;
        std::memcpy(dst, data_base + item->off0, expected_bytes);
        return true;
    }
    template <typename T>
    T* upload(std::vector<void*>& owned, const std::string& name) const {
        const HaloStTensorMeta* item = tensor(name);
        if (item == nullptr) return nullptr;
        const size_t bytes = static_cast<size_t>(item->off1 - item->off0);
        T* device = nullptr;
        if (hipMalloc(reinterpret_cast<void**>(&device), bytes) != hipSuccess) return nullptr;
        if (hipMemcpy(device, data_base + item->off0, bytes, hipMemcpyHostToDevice) != hipSuccess) {
            hipFree(device);
            return nullptr;
        }
        owned.push_back(device);
        return device;
    }
};
