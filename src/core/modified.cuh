__global__ void selectModified(const double* fitness, PairPlan* plans, int* winners,
                               int* competitors, Rng* pairStates, Rng* islandStates, Config cfg) {
    __shared__ int order[256];
    const int island = static_cast<int>(blockIdx.x);
    const int first = island * cfg.islandSize;
    const int half = cfg.islandSize / 2;
    if (threadIdx.x == 0) {
        auto state = islandStates[island];
        for (int i = 0; i < cfg.islandSize; ++i) order[i] = first + i;
        for (int i = cfg.islandSize - 1; i > 0; --i) {
            const int j = randomIndex(state, i + 1);
            const int value = order[i]; order[i] = order[j]; order[j] = value;
        }
        islandStates[island] = state;
    }
    __syncthreads();
    for (int pair = static_cast<int>(threadIdx.x); pair < half; pair += blockDim.x) {
        const int a = order[2 * pair], b = order[2 * pair + 1];
        competitors[first + 2 * pair] = a;
        competitors[first + 2 * pair + 1] = b;
        const int better = fitness[a] <= fitness[b] ? a : b;
        const int worse = better == a ? b : a;
        auto state = pairStates[island * half + pair];
        winners[island * half + pair] = uniform(state) < cfg.tournamentWinProbability ? better : worse;
        pairStates[island * half + pair] = state;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        auto state = islandStates[island];
        for (int i = half - 1; i > 0; --i) {
            const int j = randomIndex(state, i + 1);
            const int a = island * half + i, b = island * half + j;
            const int value = winners[a]; winners[a] = winners[b]; winners[b] = value;
        }
        islandStates[island] = state;
    }
    __syncthreads();
    for (int pair = static_cast<int>(threadIdx.x); pair < half / 2; pair += blockDim.x) {
        auto state = pairStates[island * half + pair];
        PairPlan plan{};
        plan.parentA = winners[island * half + 2 * pair];
        plan.parentB = winners[island * half + 2 * pair + 1];
        plan.crossover = uniform(state) < cfg.crossoverProbability;
        plan.cutA = randomIndex(state, 2);
        plan.cutB = randomIndex(state, 2);
        plans[island * (half / 2) + pair] = plan;
        pairStates[island * half + pair] = state;
    }
}

__global__ void reproduceModified(const float* input, float* output, const PairPlan* plans,
                                  const int* winners, Rng* states, Config cfg, int generation) {
    const int individual = static_cast<int>(blockIdx.x);
    const int island = individual / cfg.islandSize;
    const int local = individual % cfg.islandSize;
    const int half = cfg.islandSize / 2;
    for (int gene = static_cast<int>(threadIdx.x); gene < cfg.dimensions; gene += blockDim.x) {
        const auto index = static_cast<std::size_t>(individual) * cfg.dimensions + gene;
        if (local < half) {
            output[index] = input[static_cast<std::size_t>(winners[island * half + local]) * cfg.dimensions + gene];
            continue;
        }
        const int child = local - half;
        const auto plan = plans[island * (half / 2) + child / 2];
        Rng state;
        if (cfg.counterRng) curand_init(cfg.seed, index, 1ull + 3ull * generation, &state);
        else state = states[index];
        const double r = uniform(state);
        const double a = input[static_cast<std::size_t>(plan.parentA) * cfg.dimensions + gene];
        const double b = input[static_cast<std::size_t>(plan.parentB) * cfg.dimensions + gene];
        double value = plan.crossover ? a + r * (b - a) : ((child % 2 ? plan.cutB : plan.cutA) ? b : a);
        const double probability = uniform(state);
        const double delta = cfg.mutationAmplitude * (2 * uniform(state) - 1);
        if (probability < cfg.mutationProbability) value += delta;
        output[index] = static_cast<float>(fmin(100.0, fmax(-100.0, value)));
        if (!cfg.counterRng) states[index] = state;
    }
}

template<int P> __global__ void rankIsland(const double* fitness, int* ranked, int islandSize) {
    constexpr int ITEMS = 256 / P;
    using Sort = cub::BlockRadixSort<double, P, ITEMS, int>;
    __shared__ typename Sort::TempStorage storage;
    double keys[ITEMS];
    int values[ITEMS];
    for (int item = 0; item < ITEMS; ++item) {
        const int local = static_cast<int>(threadIdx.x) * ITEMS + item;
        keys[item] = local < islandSize ? fitness[blockIdx.x * islandSize + local] : 1.7976931348623157e308;
        values[item] = local;
    }
    Sort(storage).Sort(keys, values);
    for (int item = 0; item < ITEMS; ++item) {
        const int local = static_cast<int>(threadIdx.x) * ITEMS + item;
        if (local < islandSize) ranked[blockIdx.x * islandSize + local] = values[item];
    }
}
