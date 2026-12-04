#pragma once
// Optional exclusive phase accounting. No random stream or sampler setting is
// accessed here. Disabled scopes perform no clock reads or allocations.
#include <array>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <iomanip>
#include <ostream>
#if defined(__unix__) || defined(__APPLE__)
#include <sys/resource.h>
#endif

namespace weftmc { namespace profiling {
enum class Phase { initialization, target, reservoir, integration, tree_summaries,
                   diagnostics, output, other, count };
inline constexpr std::size_t phase_count=static_cast<std::size_t>(Phase::count);
inline constexpr const char* phase_names[]={"initialization","target","reservoir",
  "integration","tree_summaries","diagnostics","output","other"};
inline std::uint64_t peak_memory_bytes(){
#if defined(__unix__) || defined(__APPLE__)
  rusage usage{};if(getrusage(RUSAGE_SELF,&usage)!=0)return 0;
#ifdef __APPLE__
  return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
  return static_cast<std::uint64_t>(usage.ru_maxrss)*1024;
#endif
#else
  return 0;
#endif
}
class Recorder;
inline thread_local Recorder* active=nullptr;
class Recorder {
  using Clock=std::chrono::steady_clock;
  Clock::time_point last_=Clock::now();std::clock_t last_cpu_=std::clock();
  Phase current_=Phase::other;
public:
  std::array<double,phase_count> elapsed{},cpu{};
  std::uint64_t gradient_attempts=0,target_exceptions=0;
  std::uint64_t reservoir_slots=0,reservoir_normals=0,workspace_peak_bytes=0;
  Phase enter(Phase next){
    checkpoint();const auto previous=current_;current_=next;return previous;
  }
  void checkpoint(){
    const auto now=Clock::now();const auto process=std::clock();
    const auto index=static_cast<std::size_t>(current_);
    elapsed[index]+=std::chrono::duration<double>(now-last_).count();
    if(process!=std::clock_t(-1)&&last_cpu_!=std::clock_t(-1))
      cpu[index]+=double(process-last_cpu_)/CLOCKS_PER_SEC;
    last_=now;last_cpu_=process;
  }
  void write_json(std::ostream& out,bool completed,std::uint64_t accounted_gradients){
    checkpoint();double wall_total=0,cpu_total=0;
    for(std::size_t i=0;i<phase_count;++i){wall_total+=elapsed[i];cpu_total+=cpu[i];}
    out<<std::setprecision(17)<<"{\n  \"format\": \"WEFTMC_PHASE_PROFILE\", \"version\": 1,\n"
       <<"  \"completed\": "<<(completed?"true":"false")<<",\n"
       <<"  \"exclusive_elapsed_seconds\": "<<wall_total<<", \"process_cpu_seconds\": "<<cpu_total<<",\n"
       <<"  \"gradient_attempts\": "<<gradient_attempts<<", \"target_exceptions\": "<<target_exceptions<<",\n"
       <<"  \"accounted_gradients\": "<<accounted_gradients<<", \"gradient_accounting_reconciles\": "
       <<(gradient_attempts==accounted_gradients?"true":"false")<<",\n"
       <<"  \"generated_reservoir_slots\": "<<reservoir_slots<<", \"generated_reservoir_normals\": "<<reservoir_normals<<",\n"
       <<"  \"allocated_workspace_peak_bound_bytes\": "<<workspace_peak_bytes<<",\n"
       <<"  \"process_peak_rss_bytes\": "<<peak_memory_bytes()<<",\n  \"phases\": {\n";
    for(std::size_t i=0;i<phase_count;++i)
      out<<"    \""<<phase_names[i]<<"\": {\"elapsed_seconds\": "<<elapsed[i]
         <<", \"cpu_seconds\": "<<cpu[i]<<"}"<<(i+1==phase_count?"\n":",\n");
    out<<"  }\n}\n";
  }
};
class Activation {
  Recorder* previous_;
public:
  explicit Activation(Recorder* record):previous_(active){active=record;}
  ~Activation(){active=previous_;}
  Activation(const Activation&)=delete;Activation& operator=(const Activation&)=delete;
};
class Scope {
  Recorder* record_;Phase previous_=Phase::other;
public:
  explicit Scope(Phase phase):record_(active){if(record_)previous_=record_->enter(phase);}
  ~Scope(){if(record_)record_->enter(previous_);}
  Scope(const Scope&)=delete;Scope& operator=(const Scope&)=delete;
};
inline void record_workspace(std::uint64_t bytes){
  if(active)active->workspace_peak_bytes=std::max(active->workspace_peak_bytes,bytes);
}
inline void record_reservoir(std::uint64_t slots,std::uint64_t normals){
  if(active){active->reservoir_slots+=slots;active->reservoir_normals+=normals;}
}
} }
