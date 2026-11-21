#pragma once
// A tiny fork-join pool tuned for many short, back-to-back parallel loops
// (a fluid solver issues ~100 of them per frame). Workers spin briefly
// before sleeping on std::atomic::wait, so dispatch latency stays in the
// microsecond range while the simulation is running, yet idle workers
// do not burn a core forever.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define AURORA_CPU_RELAX() _mm_pause()
#else
#define AURORA_CPU_RELAX() std::this_thread::yield()
#endif

namespace aurora {

class ThreadPool {
public:
    static unsigned default_workers() noexcept {
        const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
        return std::min(hw - 1, 31u);  // the calling thread also works
    }

    explicit ThreadPool(unsigned workers = default_workers()) {
        workers_.reserve(workers);
        for (unsigned i = 0; i < workers; ++i)
            workers_.emplace_back([this] { worker_loop(); });
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();
        // std::jthread joins on destruction.
    }

    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    [[nodiscard]] unsigned thread_count() const noexcept { return unsigned(workers_.size()) + 1; }

    // Calls fn(i) for every i in [begin, end), split into chunks of `grain`.
    // Blocks until all iterations are done. Not re-entrant.
    template <class F>
    void parallel_for(int begin, int end, F&& fn, int grain = 0) {
        if (end <= begin) return;
        const int n = end - begin;
        if (grain <= 0) grain = std::max(1, n / int(thread_count() * 4));
        if (workers_.empty() || n <= grain) {
            for (int i = begin; i < end; ++i) fn(i);
            return;
        }

        using Fn = std::remove_reference_t<F>;
        ctx_ = const_cast<void*>(static_cast<const void*>(std::addressof(fn)));
        invoke_ = [](void* c, int a, int b) {
            Fn& f = *static_cast<Fn*>(c);
            for (int i = a; i < b; ++i) f(i);
        };
        end_ = end;
        grain_ = grain;
        next_.store(begin, std::memory_order_relaxed);
        pending_.store(int(workers_.size()), std::memory_order_relaxed);

        generation_.fetch_add(1, std::memory_order_release);  // publish the job
        generation_.notify_all();

        run_chunks();

        int spins = 0;
        for (int p = pending_.load(std::memory_order_acquire); p != 0;
             p = pending_.load(std::memory_order_acquire)) {
            if (++spins < kSpin) AURORA_CPU_RELAX();
            else pending_.wait(p, std::memory_order_acquire);
        }
    }

private:
    static constexpr int kSpin = 8000;

    void run_chunks() {
        for (;;) {
            const int s = next_.fetch_add(grain_, std::memory_order_relaxed);
            if (s >= end_) return;
            invoke_(ctx_, s, std::min(s + grain_, end_));
        }
    }

    void worker_loop() {
        std::uint32_t seen = 0;  // generation is 0 until the first dispatch
        for (;;) {
            std::uint32_t g;
            int spins = 0;
            while ((g = generation_.load(std::memory_order_acquire)) == seen) {
                if (++spins < kSpin) AURORA_CPU_RELAX();
                else generation_.wait(seen, std::memory_order_acquire);
            }
            seen = g;
            if (stop_.load(std::memory_order_relaxed)) return;
            run_chunks();
            if (pending_.fetch_sub(1, std::memory_order_acq_rel) == 1) pending_.notify_one();
        }
    }

    // Job description (written by the caller before bumping generation_).
    void (*invoke_)(void*, int, int) = nullptr;
    void* ctx_ = nullptr;
    int end_ = 0;
    int grain_ = 1;

    alignas(64) std::atomic<std::uint32_t> generation_{0};
    alignas(64) std::atomic<int> next_{0};
    alignas(64) std::atomic<int> pending_{0};
    std::atomic<bool> stop_{false};

    std::vector<std::jthread> workers_;  // last: destroyed (joined) first
};

}  // namespace aurora
