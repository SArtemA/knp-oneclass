// KNP spatial batching: each sample owns a disjoint set of input and output neurons.
#include <algorithm>
#include <array>
#include <knp/core/messaging/messaging.h>
#include <knp/framework/backend_loader.h>
#include <knp/framework/model.h>
#include <knp/framework/model_executor.h>
#include <knp/framework/network.h>
#include <knp/neuron-traits/altai_lif.h>
#include <knp/synapse-traits/delta.h>
#include <stdexcept>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using AltAILIFPopulation = knp::core::Population<knp::neuron_traits::AltAILIF>;
using DeltaProjection = knp::core::Projection<knp::synapse_traits::DeltaSynapse>;

static std::vector<size_t> run_batch(knp::framework::BackendLoader &loader,
                                     const std::string &backend_path,
                                     const std::vector<int16_t> &weights, const uint16_t *counts,
                                     size_t n_in, size_t batch, size_t steps,
                                     const std::vector<uint16_t> &levels, bool flush, bool hybrid)
{
    const size_t width = weights.size() / n_in;
    const size_t n_hidden = width * batch;
    // Neuron parameters: strict LIF, no leak, hard reset.
    auto neuron_generator = [&levels](size_t index)
    {
        knp::neuron_traits::neuron_parameters<knp::neuron_traits::AltAILIF> p{};
        p.activation_threshold_ = levels[index % levels.size()];
        p.negative_activation_threshold_ = 0;
        p.potential_leak_ = 0;
        p.is_reset_ = true;
        p.potential_reset_value_ = 0;
        return p;
    };

    AltAILIFPopulation population{neuron_generator, n_hidden};

    // Dense input projection: synapse (n, k) carries weight of prototype k, feature n.
    auto synapse_generator = [&weights, n_in,
                              width](size_t index) -> std::optional<DeltaProjection::Synapse>
    {
        const size_t n = index % n_in;
        const size_t k = index / n_in;
        const int w = weights[index % weights.size()];
        const auto type = w >= 0 ? knp::synapse_traits::OutputType::EXCITATORY
                                 : knp::synapse_traits::OutputType::INHIBITORY_CURRENT;
        const float weight = static_cast<float>(w >= 0 ? w : -w);
        if (weight == 0.f)
            return std::nullopt;
        const knp::synapse_traits::synapse_parameters<knp::synapse_traits::DeltaSynapse> params{
            weight, 1, type};
        return std::make_tuple(params, n + (k / width) * n_in, k);
    };

    DeltaProjection input_projection{knp::core::UID{false}, population.get_uid(), synapse_generator,
                                     n_in * n_hidden};

    knp::core::UID input_uid = input_projection.get_uid();
    knp::core::UID output_uid = population.get_uid();

    knp::framework::Network network;
    // Each sample has its own readout bank. No cross-sample projections.
    constexpr size_t readouts = 3;
    if (hybrid)
    {
        auto output_neuron = [](size_t index)
        {
            knp::neuron_traits::neuron_parameters<knp::neuron_traits::AltAILIF> p{};
            p.activation_threshold_ = 2 + 2 * (index % readouts);
            p.potential_leak_ = 0;
            p.is_reset_ = true;
            p.potential_reset_value_ = 0;
            p.negative_activation_threshold_ = 0;
            return p;
        };
        AltAILIFPopulation output{output_neuron, batch * readouts};
        auto link = [width](size_t i) -> std::optional<DeltaProjection::Synapse>
        {
            const knp::synapse_traits::synapse_parameters<knp::synapse_traits::DeltaSynapse> params{
                1.f, 1, knp::synapse_traits::OutputType::EXCITATORY};
            const auto src = i / readouts;
            return std::make_tuple(params, src, (src / width) * readouts + i % readouts);
        };
        DeltaProjection fuse{population.get_uid(), output.get_uid(), link, n_hidden * readouts};
        output_uid = output.get_uid();
        network.add_population(std::move(output));
        network.add_projection(std::move(fuse));
    }
    network.add_population(std::move(population));
    network.add_projection(std::move(input_projection));

    knp::core::UID i_channel_uid, o_channel_uid;
    knp::framework::Model model(std::move(network));
    model.add_input_channel(i_channel_uid, input_uid);
    model.add_output_channel(o_channel_uid, output_uid);

    std::vector<knp::core::messaging::SpikeData> events(steps);
    for (size_t n = 0; n < n_in * batch; ++n)
    {
        const size_t count = counts[n];
        if (count > steps)
            throw std::runtime_error("invalid spike count");
        for (size_t j = 0; j < count; ++j)
            events[j * steps / count].push_back(n);
    }
    auto input_gen = [&events](knp::core::Step step) -> knp::core::messaging::SpikeData
    {
        if (step >= events.size())
            return {};
        return events[step];
    };
    auto backend = loader.load(backend_path);
    knp::framework::ModelExecutor executor(model, backend, {{i_channel_uid, input_gen}});
    auto &out_channel = executor.get_loader().get_output_channel(o_channel_uid);

    // Vector protocol: drain the one-step DeltaSynapse delay without new events.
    // Legacy streams retain their original horizon for reference comparisons.
    executor.start([steps, flush, hybrid](size_t step)
                   { return step < steps + size_t(flush) + size_t(hybrid); });

    std::vector<size_t> scores(batch);
    for (const auto &msg : out_channel.update())
        for (auto id : msg.neuron_indexes_)
            ++scores.at(id / (hybrid ? readouts : width));
    return scores;
}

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