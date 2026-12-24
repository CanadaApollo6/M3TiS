// CPU placement shared by the host expert kernels.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdio>
#include <pthread.h>
#include <sched.h>
#include <vector>

namespace m3tis_cpu {

struct alignas(64) Counter {
    std::atomic<size_t> value{0};
};

// One logical CPU per physical core before SMT siblings, respecting cpusets.
inline std::vector<int> core_order(size_t& physical) {
    cpu_set_t allowed;
    std::vector<int> first, siblings;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &allowed))
                continue;
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list",
                          i);
            int lead = i;
            if (auto* f = std::fopen(path, "r")) {
                if (std::fscanf(f, "%d", &lead) != 1)
                    lead = i;
                std::fclose(f);
            }
            (lead != i && CPU_ISSET(lead, &allowed) ? siblings : first).push_back(i);
        }
    }
    physical = std::max<size_t>(1, first.size());
    first.insert(first.end(), siblings.begin(), siblings.end());
    return first;
}

// `core_order` without the E-cores of a hybrid Intel CPU. Linux lists the P-cores of those in
// `/sys/devices/cpu_core/cpus`; without that file every core counts as a P-core.
inline std::vector<int> performance_cores(size_t& physical) {
    auto cpus = core_order(physical);
    auto* f = std::fopen("/sys/devices/cpu_core/cpus", "r");
    if (!f)
        return cpus;
    cpu_set_t fast;
    CPU_ZERO(&fast);
    for (int from; std::fscanf(f, "%d", &from) == 1;) {
        int to = from;
        if (std::fscanf(f, "-%d", &to) != 1)
            to = from;
        for (int i = from; i <= to && i < CPU_SETSIZE; ++i)
            CPU_SET(i, &fast);
        if (std::fgetc(f) != ',')
            break;
    }
    std::fclose(f);
    std::vector<int> kept;
    size_t cores = 0;
    for (size_t i = 0; i < cpus.size(); ++i) {
        if (!CPU_ISSET(cpus[i], &fast))
            continue;
        cores += i < physical;
        kept.push_back(cpus[i]);
    }
    if (kept.empty()) // A cpuset of E-cores only.
        return cpus;
    physical = std::max<size_t>(1, cores);
    return kept;
}

inline void pin_to(int cpu) {
    if (cpu < 0)
        return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

} // namespace m3tis_cpu
