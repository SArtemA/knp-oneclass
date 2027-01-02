#pragma once
// Целевой поднабор ZIP от экспортёра: STORED, без комментариев, шифрования и дескрипторов.
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <zlib.h>

namespace stored
{
using View = std::string_view;
inline void require(bool ok, const char *message = "invalid stored archive")
{
    if (!ok)
        throw std::runtime_error(message);
}
inline uint32_t word(View v, size_t i)
{
    return uint32_t(uint8_t(v.at(i))) | (uint32_t(uint8_t(v.at(i + 1))) << 8);
}
inline uint32_t dword(View v, size_t i) { return word(v, i) | (word(v, i + 2) << 16); }
using Files = std::map<std::string, View>;
inline Files unpack(View data, size_t expected)
{
    require(data.size() >= 22);
    const size_t end = data.size() - 22;
    require(dword(data, end) == 0x06054b50 && !dword(data, end + 4) &&
            word(data, end + 8) == expected && word(data, end + 10) == expected &&
            !word(data, end + 20));
    const size_t directory = dword(data, end + 16);
    require(directory + dword(data, end + 12) == end);
    size_t pos = directory, local = 0;
    Files files;
    for (size_t i = 0; i < expected; ++i)
    {
        require(dword(data, pos) == 0x02014b50 && !dword(data, pos + 8) && !word(data, pos + 34) &&
                dword(data, pos + 42) == local);
        const size_t len = word(data, pos + 28), size = dword(data, pos + 24);
        const auto crc = dword(data, pos + 16);
        require(size == dword(data, pos + 20) && len > 0 && len < 64 &&
                dword(data, local) == 0x04034b50 && !dword(data, local + 6) &&
                dword(data, local + 14) == crc && word(data, local + 26) == len);
        auto name = data.substr(pos + 46, len);
        require(name == data.substr(local + 30, len));
        const size_t extra = local + 30 + len;
        const auto ext = word(data, local + 28);
        // numpy.savez writes the two local sizes in a ZIP64 extra field, even for small arrays.
        if (ext)
        {
            require(ext == 20 && word(data, extra) == 1 && word(data, extra + 2) == 16 &&
                    (dword(data, local + 18) == UINT32_MAX || dword(data, local + 18) == size) &&
                    (dword(data, local + 22) == UINT32_MAX || dword(data, local + 22) == size));
            for (size_t j : {4, 12})
                require(dword(data, extra + j) == size && !dword(data, extra + j + 4));
        }
        else
            require(dword(data, local + 18) == size && dword(data, local + 22) == size);
        local = extra + ext;
        require(local + size <= directory);
        auto bytes = data.substr(local, size);
        require(crc32(0, reinterpret_cast<const Bytef *>(bytes.data()), size) == crc &&
                files.emplace(std::string(name), bytes).second);
        local += size;
        pos += 46 + len + word(data, pos + 30) + word(data, pos + 32);
    }
    require(pos == end && local == directory);
    return files;
}
} // namespace stored