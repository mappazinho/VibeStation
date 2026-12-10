#include "sample_profiler.h"

#if defined(_WIN32)

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <timeapi.h>
#include <tlhelp32.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <unordered_map>

namespace sample_profiler {
namespace {

constexpr size_t kMaxSamples = 1u << 20;
// Optional caller capture (VIBESTATION_SAMPLE_STACKS=1) for inclusive
// per-function totals. Unwinding stops at frames without unwind data, such
// as generated JIT code.
constexpr size_t kStackDepth = 24;
constexpr size_t kMaxStackSamples = 1u << 17;
bool g_stacks = false;
std::vector<uintptr_t> g_stack_frames;

// Normally the thread that called start(). With
// VIBESTATION_SAMPLE_OTHER_THREADS=1, every other thread that exists at
// start() (for example renderer workers) instead.
std::vector<HANDLE> g_targets;
std::thread g_sampler;
std::atomic<bool> g_running{false};
// Preallocated: nothing may allocate while the target is suspended, since it
// could be holding the process heap lock.
std::vector<uintptr_t> g_samples;
size_t g_sample_count = 0;

void sampler_loop(unsigned interval_us) {
  const auto interval = std::chrono::microseconds(interval_us);
  auto next = std::chrono::steady_clock::now();
  while (g_running.load(std::memory_order_relaxed) &&
         g_sample_count < kMaxSamples) {
    next += interval;
    std::this_thread::sleep_until(next);
    for (const HANDLE target : g_targets) {
    if (g_sample_count >= kMaxSamples) {
      break;
    }
    if (SuspendThread(target) == static_cast<DWORD>(-1)) {
      continue;
    }
    CONTEXT context{};
    context.ContextFlags = g_stacks ? CONTEXT_FULL : CONTEXT_CONTROL;
    const bool captured = GetThreadContext(target, &context) != FALSE;
    if (captured && g_stacks && g_sample_count < kMaxStackSamples) {
      uintptr_t *frames = &g_stack_frames[g_sample_count * kStackDepth];
      CONTEXT unwind = context;
      for (size_t depth = 0; depth < kStackDepth; ++depth) {
        DWORD64 image_base = 0;
        RUNTIME_FUNCTION *function =
            RtlLookupFunctionEntry(unwind.Rip, &image_base, nullptr);
        if (function == nullptr) {
          break;
        }
        void *handler_data = nullptr;
        DWORD64 establisher = 0;
        RtlVirtualUnwind(UNW_FLAG_NHANDLER, image_base, unwind.Rip, function,
                         &unwind, &handler_data, &establisher, nullptr);
        if (unwind.Rip == 0) {
          break;
        }
        frames[depth] = static_cast<uintptr_t>(unwind.Rip - 1);
      }
    }
    ResumeThread(target);
    if (captured) {
      g_samples[g_sample_count++] = static_cast<uintptr_t>(context.Rip);
    }
    }
  }
}

} // namespace

bool start(unsigned interval_us) {
  if (g_running.load()) {
    return false;
  }
  constexpr DWORD kAccess = THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT |
                            THREAD_QUERY_INFORMATION;
  g_targets.clear();
  const char *others = std::getenv("VIBESTATION_SAMPLE_OTHER_THREADS");
  if (others != nullptr && others[0] == '1') {
    const HANDLE snapshot = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if (snapshot != INVALID_HANDLE_VALUE) {
      THREADENTRY32 entry{};
      entry.dwSize = sizeof(entry);
      for (BOOL more = Thread32First(snapshot, &entry); more;
           more = Thread32Next(snapshot, &entry)) {
        if (entry.th32OwnerProcessID != GetCurrentProcessId() ||
            entry.th32ThreadID == GetCurrentThreadId()) {
          continue;
        }
        if (const HANDLE thread =
                OpenThread(kAccess, FALSE, entry.th32ThreadID)) {
          g_targets.push_back(thread);
        }
      }
      CloseHandle(snapshot);
    }
  } else {
    HANDLE self = nullptr;
    if (DuplicateHandle(GetCurrentProcess(), GetCurrentThread(),
                        GetCurrentProcess(), &self, kAccess, FALSE, 0)) {
      g_targets.push_back(self);
    }
  }
  if (g_targets.empty()) {
    return false;
  }
  g_samples.assign(kMaxSamples, 0u);
  const char *stacks = std::getenv("VIBESTATION_SAMPLE_STACKS");
  g_stacks = stacks != nullptr && stacks[0] == '1';
  g_stack_frames.assign(g_stacks ? kMaxStackSamples * kStackDepth : 0u, 0u);
  g_sample_count = 0;
  timeBeginPeriod(1);
  g_running.store(true);
  g_sampler = std::thread(sampler_loop, std::max(100u, interval_us));
  return true;
}

void stop_and_report(std::FILE *out, size_t top_n,
                     const std::vector<CodeRange> &ranges) {
  if (!g_running.exchange(false)) {
    return;
  }
  g_sampler.join();
  timeEndPeriod(1);
  for (const HANDLE target : g_targets) {
    CloseHandle(target);
  }
  g_targets.clear();
  g_samples.resize(g_sample_count);

  const HANDLE process = GetCurrentProcess();
  SymSetOptions(SYMOPT_UNDNAME | SYMOPT_DEFERRED_LOADS | SYMOPT_LOAD_LINES);
  const bool symbols = SymInitialize(process, nullptr, TRUE) != FALSE;

  std::unordered_map<uintptr_t, std::string> name_cache;
  std::unordered_map<std::string, size_t> buckets;
  alignas(SYMBOL_INFO) char symbol_storage[sizeof(SYMBOL_INFO) + 512];
  std::vector<const CodeRange *> sorted_ranges;
  sorted_ranges.reserve(ranges.size());
  for (const CodeRange &range : ranges) {
    sorted_ranges.push_back(&range);
  }
  std::sort(sorted_ranges.begin(), sorted_ranges.end(),
            [](const CodeRange *a, const CodeRange *b) {
              return a->begin < b->begin;
            });
  const auto resolve = [&](uintptr_t ip) -> std::string {
    std::string name;
    auto after = std::upper_bound(
        sorted_ranges.begin(), sorted_ranges.end(), ip,
        [](uintptr_t value, const CodeRange *range) {
          return value < range->begin;
        });
    if (after != sorted_ranges.begin()) {
      const CodeRange *range = *(after - 1);
      if (ip < range->end) {
        name = range->name;
      }
    }
    if (name.empty()) {
      auto cached = name_cache.find(ip);
      if (cached != name_cache.end()) {
        name = cached->second;
      } else {
        auto *symbol = reinterpret_cast<SYMBOL_INFO *>(symbol_storage);
        symbol->SizeOfStruct = sizeof(SYMBOL_INFO);
        symbol->MaxNameLen = 511;
        DWORD64 displacement = 0;
        if (symbols && SymFromAddr(process, ip, &displacement, symbol)) {
          name.assign(symbol->Name, symbol->NameLen);
        } else {
          char unknown[64];
          std::snprintf(unknown, sizeof(unknown), "<unknown %p>",
                        reinterpret_cast<void *>(ip & ~uintptr_t{0xFFF}));
          name = unknown;
        }
        name_cache.emplace(ip, name);
      }
    }
    return name;
  };
  for (const uintptr_t ip : g_samples) {
    ++buckets[resolve(ip)];
  }
  // VIBESTATION_SAMPLE_LINES=<substring>: source lines of the samples in
  // functions whose name contains the substring.
  std::unordered_map<std::string, size_t> lines;
  size_t line_samples = 0;
  const char *line_filter = std::getenv("VIBESTATION_SAMPLE_LINES");
  if (line_filter != nullptr && symbols) {
    for (const uintptr_t ip : g_samples) {
      if (resolve(ip).find(line_filter) == std::string::npos) {
        continue;
      }
      ++line_samples;
      IMAGEHLP_LINE64 line{};
      line.SizeOfStruct = sizeof(line);
      DWORD displacement = 0;
      char key[64];
      if (SymGetLineFromAddr64(process, ip, &displacement, &line)) {
        std::snprintf(key, sizeof(key), "line %lu", line.LineNumber);
      } else {
        std::snprintf(key, sizeof(key), "ip %p",
                      reinterpret_cast<void *>(ip));
      }
      ++lines[key];
    }
  }
  // Inclusive totals: each function counted once per sample it appears in.
  // Paths: the innermost few frames, leaf first, for "who calls this".
  std::unordered_map<std::string, size_t> inclusive;
  std::unordered_map<std::string, size_t> paths;
  const size_t stack_samples = std::min(g_samples.size(), kMaxStackSamples);
  if (g_stacks) {
    std::vector<std::string> seen;
    for (size_t i = 0; i < stack_samples; ++i) {
      seen.clear();
      seen.push_back(resolve(g_samples[i]));
      for (size_t depth = 0; depth < kStackDepth; ++depth) {
        const uintptr_t ip = g_stack_frames[i * kStackDepth + depth];
        if (ip == 0) {
          break;
        }
        seen.push_back(resolve(ip));
      }
      std::string path;
      for (size_t depth = 0; depth < seen.size() && depth < 5; ++depth) {
        if (depth != 0) {
          path += " < ";
        }
        path += seen[depth];
      }
      ++paths[path];
      std::sort(seen.begin(), seen.end());
      seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
      for (const std::string &name : seen) {
        ++inclusive[name];
      }
    }
  }
  if (symbols) {
    SymCleanup(process);
  }

  std::vector<std::pair<size_t, std::string>> sorted;
  sorted.reserve(buckets.size());
  for (auto &entry : buckets) {
    sorted.emplace_back(entry.second, entry.first);
  }
  std::sort(sorted.begin(), sorted.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });
  const double total = static_cast<double>(g_samples.size());
  std::fprintf(out, "SAMPLE_PROFILE samples=%zu buckets=%zu\n",
               g_samples.size(), sorted.size());
  for (size_t i = 0; i < sorted.size() && i < top_n; ++i) {
    std::fprintf(out, "SAMPLE_PROFILE %6.2f%% %7zu  %s\n",
                 total > 0.0 ? 100.0 * static_cast<double>(sorted[i].first) /
                                   total
                             : 0.0,
                 sorted[i].first, sorted[i].second.c_str());
  }
  if (g_stacks) {
    std::vector<std::pair<size_t, std::string>> by_inclusive;
    for (auto &entry : inclusive) {
      by_inclusive.emplace_back(entry.second, entry.first);
    }
    std::sort(by_inclusive.begin(), by_inclusive.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    for (size_t i = 0; i < by_inclusive.size() && i < top_n; ++i) {
      std::fprintf(out, "SAMPLE_INCLUSIVE %6.2f%% %7zu  %s\n",
                   100.0 * static_cast<double>(by_inclusive[i].first) /
                       static_cast<double>(stack_samples),
                   by_inclusive[i].first, by_inclusive[i].second.c_str());
    }
  }
  if (g_stacks) {
    std::vector<std::pair<size_t, std::string>> by_path;
    for (auto &entry : paths) {
      by_path.emplace_back(entry.second, entry.first);
    }
    std::sort(by_path.begin(), by_path.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    for (size_t i = 0; i < by_path.size() && i < top_n; ++i) {
      std::fprintf(out, "SAMPLE_PATH %6.2f%% %7zu  %s\n",
                   100.0 * static_cast<double>(by_path[i].first) /
                       static_cast<double>(stack_samples),
                   by_path[i].first, by_path[i].second.c_str());
    }
  }
  if (!lines.empty()) {
    std::vector<std::pair<size_t, std::string>> by_line;
    for (auto &entry : lines) {
      by_line.emplace_back(entry.second, entry.first);
    }
    std::sort(by_line.begin(), by_line.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });
    for (size_t i = 0; i < by_line.size() && i < top_n; ++i) {
      std::fprintf(out, "SAMPLE_LINE %6.2f%% %7zu  %s\n",
                   100.0 * static_cast<double>(by_line[i].first) /
                       static_cast<double>(line_samples),
                   by_line[i].first, by_line[i].second.c_str());
    }
  }
  g_stack_frames.clear();
  g_stack_frames.shrink_to_fit();
}

} // namespace sample_profiler

#else

namespace sample_profiler {
bool start(unsigned) { return false; }
void stop_and_report(std::FILE *, size_t, const std::vector<CodeRange> &) {}
} // namespace sample_profiler

#endif
