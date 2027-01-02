#include "portable.hpp"
#include "stored.hpp"
#include <algorithm>
#include <boost/json.hpp>
#include <cmath>
#include <fstream>
#include <numeric>
#include <openssl/sha.h>

namespace
{
namespace json = boost::json;
using namespace stored;
using namespace std::string_view_literals;
std::string digest(View bytes)
{
    unsigned char result[SHA256_DIGEST_LENGTH];
    require(SHA256(reinterpret_cast<const unsigned char *>(bytes.data()), bytes.size(), result) !=
            nullptr);
    const char *hex = "0123456789abcdef";
    std::string out;
    for (auto byte : result)
    {
        out += hex[byte >> 4];
        out += hex[byte & 15];
    }
    return out;
}
json::object object(View bytes)
{
    json::parse_options options;
    options.max_depth = 32;
    return json::parse({bytes.data(), bytes.size()}, {}, options).as_object();
}
size_t dimension(const json::value &value, int max)
{
    auto n = value.as_int64();
    require(n >= 1 && n <= max, "invalid dimension");
    return n;
}
double number(const json::value &v)
{
    double x = v.to_number<double>();
    require(std::isfinite(x), "nonfinite parameter");
    return x;
}
std::vector<double> vector_param(const json::value &v, size_t d, bool positive)
{
    const auto &a = v.as_array();
    require(a.size() == d, "encoder size");
    std::vector<double> values;
    for (const auto &y : a)
    {
        double x = number(y);
        require(!positive || x > 0, "invalid scale");
        values.push_back(x);
    }
    return values;
}
// Only NPY 1.0 from the framework; never evaluate a Python header.
std::vector<uint16_t> array(View bytes, const std::string &dtype, const std::string &shape,
                            size_t rows, size_t cols)
{
    require(bytes.substr(0, 8) == "\x93NUMPY\x01\x00"sv, "expected NPY 1.0");
    const size_t len = word(bytes, 8);
    require(len > 0 && len <= 4096 && bytes.size() == 10 + len + 2 * rows * cols &&
                bytes[9 + len] == '\n',
            "array length");
    auto header = bytes.substr(10, len - 1);
    header = header.substr(0, header.find_last_not_of(' ') + 1);
    auto expected = [&](std::string order)
    {
        return "{'descr': '" + dtype + "', 'fortran_order': " + order + ", 'shape': (" + shape +
               "), }";
    };
    bool column = header == expected("True");
    require(column || header == expected("False"), "invalid NPY layout");
    std::vector<uint16_t> out(rows * cols);
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = word(bytes, 10 + len + 2 * (column ? (i % cols) * rows + i / cols : i));
    return out;
}
} // namespace
Detector read_detector(const std::string &path)
{
    constexpr size_t cap = 2 * 1024 * 1024;
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "cannot read model");
    std::string raw(cap + 1, '\0');
    in.read(raw.data(), raw.size());
    require(!in.bad() && size_t(in.gcount()) <= cap, "model too large");
    raw.resize(in.gcount());
    auto files = unpack(raw, 6);
    auto sums = object(files.at("checksums.json"));
    files.erase("checksums.json");
    require(sums.size() == 5);
    for (const auto &[name, data] : files)
        require(sums.at(name).as_string() == digest(data), "SHA-256 mismatch");
    auto manifest = object(files.at("manifest.json"));
    require(manifest.size() == 5 && manifest.at("format") == "knp-oneclass" &&
                manifest.at("version").as_int64() == 1 && manifest.at("target") == "altai-2" &&
                manifest.at("protocol") == "oneclass_runner-v1" &&
                manifest.at("metadata").is_object(),
            "unsupported profile");
    auto arch = object(files.at("architecture.json"));
    auto enc = object(files.at("encoder.json"));
    auto cal = object(files.at("calibration.json"));
    require(arch.size() == 4 && cal.size() == 1);
    Detector m;
    m.model_hash = digest(raw);
    m.kind = arch.at("kind").as_string().c_str();
    const bool first = m.kind == "prototype", hybrid = m.kind == "hybrid";
    require((first || hybrid || m.kind == "population") &&
                arch.at("kind").as_string().size() == m.kind.size(),
            "unsupported architecture");
    size_t n = dimension(arch.at("neurons"), 192),
           d = dimension(arch.at("features"), first ? 2048 : 512);
    m.features = d;
    m.cols = d * (hybrid ? 3 : 1);
    m.steps = dimension(arch.at("steps"), 65535);
    m.batch_limit = std::min(
        {size_t(32), 2048 / m.cols, 192 / (n + 3 * hybrid), 32000000 / (m.steps * m.cols)});
    require(m.batch_limit && (!hybrid || n % 2 == 0) && (first || d >= 2), "KNP limits");
    m.threshold = number(cal.at("threshold"));
    require(m.threshold >= 0 && m.threshold <= (hybrid ? 3 : n) * m.steps + 1 &&
                (first || (m.threshold >= 1 && std::floor(m.threshold) == m.threshold)),
            "invalid cutoff");
    if (first)
    {
        require(enc.size() == 1);
        m.offset = number(enc.at("offset"));
    }
    else
    {
        require(enc.size() == size_t(3 + hybrid));
        m.median = enc.at("missing") == "median";
        require(m.median || enc.at("missing") == "raise");
        m.center = vector_param(enc.at("center"), d, false);
        m.scale = vector_param(enc.at("scale"), d, true);
        if (hybrid)
            m.width = vector_param(enc.at("width"), d, true);
    }
    auto arrays = unpack(files.at("weights.npz"), 2);
    auto w = array(arrays.at("weights.npy"), "<i2",
                   std::to_string(n) + ", " + std::to_string(m.cols), n, m.cols);
    m.levels = array(arrays.at("levels.npy"), "<u2", first ? "" : std::to_string(n) + ",",
                     first ? 1 : n, 1);
    for (auto weight : w)
    {
        require(weight <= 255, "invalid weight");
        m.weights.push_back(weight);
    }
    for (size_t i = 0; i < n; ++i)
    {
        auto start = w.begin() + i * m.cols;
        auto h = m.levels[i % m.levels.size()];
        require(h && std::accumulate(start, start + m.cols, int(h)) <= 32767, "charge limit");
    }
    return m;
}

size_t checked_batch(const Detector &m, const std::string &path, const std::string &backend)
{
    auto file = [](const std::string &name, size_t cap)
    {
        std::ifstream in(name, std::ios::binary | std::ios::ate);
        auto length = in.tellg();
        require(length > 0 && size_t(length) <= cap, "invalid deployment file");
        std::string bytes(size_t(length), '\0');
        in.seekg(0);
        require(bool(in.read(bytes.data(), length)), "deployment read failed");
        return bytes;
    };
    const auto p = object(file(path, 4096));
    constexpr size_t cap = 128 * 1024 * 1024;
    require(p.size() == 5 && p.at("version").as_int64() == 1 &&
                p.at("model").as_string() == m.model_hash &&
                p.at("runtime").as_string() == digest(file("/proc/self/exe", cap)) &&
                p.at("library").as_string() == digest(file(backend, cap)),
            "deployment profile mismatch; rerun preflight");
    return dimension(p.at("batch"), int(m.batch_limit));
}
