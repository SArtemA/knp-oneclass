#include "network.hpp"

template <class T> void read_exact(T *p, size_t n)
{
    if (!std::cin.read(reinterpret_cast<char *>(p), n * sizeof(T)))
        throw std::runtime_error("short binary input");
}

int main(int argc, char **argv)
try
{
    if (argc != 2)
        throw std::runtime_error("expected backend path");
    std::array<uint32_t, 6> header;
    read_exact(header.data(), header.size());
    const auto [rows, cols, k, steps, act, limit] = header;
    const bool hybrid = act == 65536;
    if (!rows || rows > 1000000 || !cols || cols > 65536 || !k || k > 4096 || !steps ||
        steps > 65535 || act > 65536 || !limit || limit > 32 || cols * limit > 2048 ||
        (k + (hybrid ? 3 : 0)) * limit > 192 || uint64_t(cols) * k * limit > 4000000 ||
        uint64_t(cols) * steps * limit > 32000000)
        throw std::runtime_error("invalid dimensions or parameters");
    // act=0 denotes a vector of k independent thresholds; nonzero preserves v1.
    std::vector<uint16_t> levels(k, act);
    if (!act || hybrid)
        read_exact(levels.data(), k);
    for (auto value : levels)
        if (!value)
            throw std::runtime_error("zero neuron threshold");
    std::vector<int16_t> weights(cols * k);
    read_exact(weights.data(), weights.size());
    for (auto w : weights)
        if (w < -255 || w > 255)
            throw std::runtime_error("invalid weight");
    knp::framework::BackendLoader loader;
    std::vector<uint16_t> counts(cols * limit);
    for (size_t i = 0; i < rows; i += limit)
    {
        size_t b = std::min<size_t>(limit, rows - i);
        read_exact(counts.data(), cols * b);
        auto scores = run_batch(loader, argv[1], weights, counts.data(), cols, b, steps, levels,
                                act == 0 || hybrid, hybrid);
        for (auto s : scores)
            std::cout << "KNP_SCORE " << s << '\n';
    }
}
catch (const std::exception &e)
{
    std::cerr << e.what() << '\n';
    return 2;
}