// How long Hydra took to read the scene's prims of one kind for a picture, told in the log in one line (ROSTRUM_PERF): a
// line a prim would cost more than most prims do. Prims are read side by side: `wall` is from the first one's start to the
// last one's end, `work` all of them added.
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string_view>

// Whether `perf-info` lines are printed: the engine's own rule (renderer.rs perf_info_on).
inline bool RtPerfOn()
{
    static bool const on = [] {
        char const *const v = std::getenv("ROSTRUM_PERF");
        if (!v) return false;
        std::string_view const s(v);
        return !(s.empty() || s == "0" || s == "false" || s == "no" || s == "off");
    }();
    return on;
}

class RtSyncTimes {
public:
    // one prim's reading, while it lives
    class Span {
    public:
        explicit Span(RtSyncTimes &to) : _to(RtPerfOn() ? &to : nullptr)
        {
            if (_to) _from = Now();
        }
        ~Span()
        {
            if (!_to) return;
            int64_t const now = Now();
            for (int64_t was = _to->_first; _from < was && !_to->_first.compare_exchange_weak(was, _from);) {}
            for (int64_t was = _to->_last; now > was && !_to->_last.compare_exchange_weak(was, now);) {}
            _to->_work += now - _from;
            ++_to->_prims;
        }
        Span(Span const &) = delete;
        Span &operator=(Span const &) = delete;

    private:
        RtSyncTimes *_to;
        int64_t _from = 0;
    };

    // Says what was read since the last time, if it took a millisecond, and begins again. (No prim is being read then.)
    void Say(char const *what)
    {
        uint32_t const prims = _prims.exchange(0);
        double const wall = double(_last.exchange(0) - _first.exchange(INT64_MAX)) * 1e-6, work = double(_work.exchange(0)) * 1e-6;
        if (prims > 0 && wall >= 1.0)
            std::fprintf(stderr, "perf-info 3d %s %.1f ms prims=%u work=%.1f ms\n", what, wall, prims, work);
    }

private:
    static int64_t Now()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    std::atomic<int64_t> _first{INT64_MAX}, _last{0}, _work{0};
    std::atomic<uint32_t> _prims{0};
};
