#include "network.hpp"
#include "portable.hpp"
#include <charconv>
#include <cmath>
#include <cstdio>
#include <memory>
#include <numeric>
#include <unistd.h>
namespace
{
double parse(std::string field, const Detector &m, size_t j)
{
    auto a = field.find_first_not_of(" \t\r");
    field = a == std::string::npos ? "" : field.substr(a, field.find_last_not_of(" \t\r") - a + 1);
    if (m.median && (field.empty() || field == "na" || field == "NA" || field == "NaN" ||
                     field == "nan" || field == "NAN"))
        return m.center.at(j);
    double v{};
    const auto *p = field.data(), *end = p + field.size();
    if (field.size() > 1 && *p == '+' && p[1] != '-')
        ++p;
    auto r = std::from_chars(p, end, v);
    if (r.ec != std::errc{} || r.ptr != end || !std::isfinite(v))
        throw std::runtime_error("invalid numeric field");
    return v;
}
void encode(const Detector &m, const std::string &line, std::vector<uint16_t> &counts)
{
    const size_t d = m.features;
    std::vector<double> rates(m.cols);
    bool first = m.kind == "prototype";
    size_t pos = 0;
    for (size_t j = 0; j < d; ++j)
    {
        auto end = line.find(',', pos);
        if ((end == std::string::npos) != (j + 1 == d))
            throw std::runtime_error("wrong column count");
        double x = parse(line.substr(pos, end - pos), m, j);
        if (end != std::string::npos)
            pos = end + 1;
        if (first)
        {
            rates[j] = std::max(0., x - m.offset);
            continue;
        }
        double z = (x - m.center[j]) / m.scale[j];
        if (m.kind == "population")
        {
            double a = std::min(std::abs(z), 100.) / 2.5;
            rates[j] = 1 / (1 + a * a);
        }
        else
        {
            z = std::clamp(z, -30., 30.);
            double s = std::tanh(z / 3), a = z / m.width[j];
            rates[j] = 1 + s;
            rates[d + j] = 1 - s;
            rates[2 * d + j] = 1 / (1 + a * a);
        }
    }
    if (first || m.kind == "hybrid")
    {
        size_t n = first ? d : 2 * d;
        double norm =
            std::sqrt(std::inner_product(rates.begin(), rates.begin() + n, rates.begin(), 0.));
        if (!std::isfinite(norm))
            throw std::runtime_error("norm overflow");
        if (norm > 0)
            for (size_t j = 0; j < n; ++j)
                rates[j] /= norm;
    }
    for (double rate : rates)
    {
        double scaled = rate * 1e6;
        double rounded = std::nearbyint(scaled) / 1e6;
        if (std::abs(scaled - std::floor(scaled) - 0.5) < 1e-8)
        {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%.6f", rate);
            rounded = std::stod(buf);
        }
        counts.push_back(static_cast<uint16_t>(std::floor(rounded * m.steps + 0.5)));
    }
}
void stream(const Detector &m, size_t limit, const std::string &backend)
{
    // Reserve original stdout for CSV; send SDK messages to stderr.
    int fd = dup(STDOUT_FILENO);
    if (fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0)
        throw std::runtime_error("stdout");
    std::unique_ptr<FILE, decltype(&fclose)> output(fdopen(fd, "w"), fclose);
    if (!output)
        throw std::runtime_error("output stream");
    knp::framework::BackendLoader loader;
    std::vector<uint16_t> counts;
    auto flush = [&]()
    {
        if (counts.empty())
            return;
        auto scores =
            run_batch(loader, backend, m.weights, counts.data(), m.cols, counts.size() / m.cols,
                      m.steps, m.levels, m.kind != "prototype", m.kind == "hybrid");
        for (auto s : scores)
            if (std::fprintf(output.get(), "%d,%zu\n", s >= m.threshold ? 1 : -1, s) < 0)
                throw std::runtime_error("write failed");
        if (std::fflush(output.get()))
            throw std::runtime_error("flush failed");
        counts.clear();
    };
    std::string line;
    for (char ch; std::cin.get(ch);)
    {
        if (ch != '\n')
        {
            if (line.size() >= 262144)
                throw std::runtime_error("row too long");
            line.push_back(ch);
            continue;
        }
        if (line.empty() || line == "\r")
            flush();
        else
            encode(m, line, counts);
        if (counts.size() == limit * m.cols)
            flush();
        line.clear();
    }
    if (!std::cin.eof())
        throw std::runtime_error("read failed");
    if (!line.empty())
        encode(m, line, counts);
    flush();
}
} // namespace
int main(int argc, char **argv)
try
{
    if (argc < 2 || std::string(argv[1]) == "--help")
    {
        std::cerr << "knp-runtime MODEL.knpmodel [--check] [--batch 1..32 | --profile FILE] "
                     "[--backend altai|cpu]\n";
        return argc < 2 ? 2 : 0;
    }
    auto m = read_detector(argv[1]);
    if (argc == 3 && std::string(argv[2]) == "--check")
    {
        std::cout << m.kind << " features=" << m.features << " steps=" << m.steps
                  << " max_batch=" << m.batch_limit << '\n';
        return 0;
    }
    size_t limit = 1;
    std::string backend = "/usr/lib/libknp-altai-backend.so";
    if (argc == 4 && std::string(argv[2]) == "--profile")
    {
        // Hold the same immutable inode through verification and every loader.load().
        std::unique_ptr<FILE, decltype(&fclose)> library(fopen(backend.c_str(), "rb"), fclose);
        if (!library)
            throw std::runtime_error("cannot open AltAI backend");
        backend = "/proc/self/fd/" + std::to_string(fileno(library.get()));
        stream(m, checked_batch(m, argv[3], backend), backend);
        return 0;
    }
    for (int i = 2; i < argc; i += 2)
    {
        if (i + 1 >= argc)
            throw std::runtime_error("missing argument");
        std::string key = argv[i], val = argv[i + 1];
        if (key == "--batch")
        {
            auto r = std::from_chars(val.data(), val.data() + val.size(), limit);
            if (r.ec != std::errc{} || r.ptr != val.data() + val.size() || !limit ||
                limit > m.batch_limit)
                throw std::runtime_error("invalid batch; see --check");
        }
        else if (key == "--probe-fd" && i == 2 && argc == 6 && std::string(argv[4]) == "--batch")
        {
            // Internal preflight protocol: inherited library descriptor, never a pathname.
            int fd{};
            auto r = std::from_chars(val.data(), val.data() + val.size(), fd);
            if (r.ec != std::errc{} || r.ptr != val.data() + val.size() || fd < 3)
                throw std::runtime_error("invalid backend descriptor");
            backend = "/proc/self/fd/" + std::to_string(fd);
        }
        else if (key == "--backend" && val == "cpu")
            backend = "/usr/lib/libknp-cpu-single-threaded-backend.so";
        else if (key == "--backend" && val == "altai")
            backend = "/usr/lib/libknp-altai-backend.so";
        else
            throw std::runtime_error("invalid option");
    }
    stream(m, limit, backend);
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 2;
}