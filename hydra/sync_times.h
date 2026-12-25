// How long Hydra took to read the scene's prims of one kind for a picture, told in the log in one line (ROSTRUM_PERF): a
// line a prim would cost more than most prims do. Prims are read side by side, those of the other kinds among them: `wall`
// is the time in which at least one of this kind was being read, `work` all of them added. (From the first one's start to the
// last one's end, the street's 9 strands items said 282 ms for 19 ms of work: the meshes read between them.)
#pragma once

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <utility>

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
            if (!_to) return;
            std::lock_guard<std::mutex> const l(_to->_lock);
            _from = Now();
            if (_to->_reading++ == 0) _to->_since = _from;
        }
        ~Span()
        {
            if (!_to) return;
            std::lock_guard<std::mutex> const l(_to->_lock);
            int64_t const now = Now();
            if (--_to->_reading == 0) _to->_wall += now - _to->_since;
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
        if (!RtPerfOn()) return;
        std::lock_guard<std::mutex> const l(_lock);
        uint32_t const prims = std::exchange(_prims, 0u);
        double const wall = double(std::exchange(_wall, 0)) * 1e-6, work = double(std::exchange(_work, 0)) * 1e-6;
        if (prims > 0 && wall >= 1.0)
            std::fprintf(stderr, "perf-info 3d %s %.1f ms prims=%u work=%.1f ms\n", what, wall, prims, work);
    }

private:
    static int64_t Now()
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    std::mutex _lock;       // (taken with ROSTRUM_PERF alone)
    int _reading = 0;       // prims being read now, since when at least one is
    int64_t _since = 0, _wall = 0, _work = 0;
    uint32_t _prims = 0;
};
