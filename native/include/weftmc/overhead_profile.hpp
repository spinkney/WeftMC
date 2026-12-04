#pragma once
// Compile-time CPU attribution for overhead studies (build with -DWEFTMC_OVERHEAD_PROFILE=ON).
// Without WEFTMC_OVERHEAD_PROFILE every macro below expands to nothing: no clock reads, no state,
// no change to the sampler or its output. With it, time is charged EXCLUSIVELY to the innermost
// active category, separately for each phase (setup, pilot, warmup probes, warmup, retained
// sampling, final output). Geometry applications are also tallied by the category that called
// them. The report is written as JSON to the path in WEFTMC_OVERHEAD_REPORT at the end of main.
#if defined(WEFTMC_OVERHEAD_PROFILE)
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#if defined(__APPLE__)
#include <mach/mach_time.h>
#endif
namespace weftmc { namespace overhead {
enum Category : int { other, model_gradient, target_wrapper, geometry, reservoir, momentum, integrator, tree_build,
                      features, uturn, selection, diagnostics, moments, adaptation, pilot, output_format, output_constrain,
                      category_count };
enum Phase : int { setup, pilot_phase, warmup_probe, warmup, sampling, final_output, phase_count };
inline constexpr const char* category_names[]={"other","model_gradient","target_wrapper","geometry","reservoir","momentum",
  "integrator","tree_build","features","uturn","selection","diagnostics","moments","adaptation","pilot","output_format",
  "output_constrain"};
inline constexpr const char* phase_names[]={"setup","pilot","warmup_probe","warmup","sampling","final_output"};
inline std::uint64_t now(){
#if defined(__APPLE__)
  return mach_absolute_time();
#else
  return static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
#endif
}
inline double tick_seconds(){
#if defined(__APPLE__)
  mach_timebase_info_data_t info{};mach_timebase_info(&info);return 1e-9*double(info.numer)/double(info.denom);
#else
  return double(std::chrono::steady_clock::period::num)/double(std::chrono::steady_clock::period::den);
#endif
}
struct State {
  std::uint64_t ticks[phase_count][category_count]{},calls[phase_count][category_count]{};
  std::uint64_t geometry_by_caller[phase_count][category_count]{},gradients[phase_count]{};
  int current=other,phase=setup,geometry_caller=other;std::uint64_t last=now();
};
inline State& state(){static State s;return s;}
inline void charge(std::uint64_t t){
  auto& s=state();const auto dt=t-s.last;s.ticks[s.phase][s.current]+=dt;
  if(s.current==geometry)s.geometry_by_caller[s.phase][s.geometry_caller]+=dt;
  s.last=t;
}
class Scope {
  int previous_,caller_;
public:
  explicit Scope(int category){
    charge(now());auto& s=state();previous_=s.current;caller_=s.geometry_caller;
    if(category==geometry&&s.current!=geometry)s.geometry_caller=s.current;
    s.current=category;++s.calls[s.phase][category];
  }
  ~Scope(){charge(now());auto& s=state();s.current=previous_;s.geometry_caller=caller_;}
  Scope(const Scope&)=delete;Scope& operator=(const Scope&)=delete;
};
// Change the category of the enclosing scope for the code that follows (restored at its end).
inline void switch_to(int category){charge(now());auto& s=state();s.current=category;++s.calls[s.phase][category];}
class PhaseScope {
  int previous_;
public:
  explicit PhaseScope(int phase){charge(now());previous_=state().phase;state().phase=phase;}
  ~PhaseScope(){charge(now());state().phase=previous_;}
  PhaseScope(const PhaseScope&)=delete;PhaseScope& operator=(const PhaseScope&)=delete;
};
inline void set_phase(int phase){charge(now());state().phase=phase;}
inline void count_gradient(){++state().gradients[state().phase];}
inline void write_report(){
  const char* path=std::getenv("WEFTMC_OVERHEAD_REPORT");if(!path)return;
  charge(now());auto& s=state();const double unit=tick_seconds();
  std::FILE* f=std::fopen(path,"w");if(!f)return;
  std::fprintf(f,"{\n \"format\": \"WEFTMC_OVERHEAD_PROFILE\", \"version\": 1, \"clock\": \"%s\",\n \"phases\": {\n",
#if defined(__APPLE__)
    "mach_absolute_time"
#else
    "steady_clock"
#endif
  );
  for(int p=0;p<phase_count;++p){
    std::fprintf(f,"  \"%s\": {\"gradients\": %llu, \"seconds\": {",phase_names[p],(unsigned long long)s.gradients[p]);
    for(int c=0;c<category_count;++c)std::fprintf(f,"%s\"%s\": %.9f",c?", ":"",category_names[c],unit*double(s.ticks[p][c]));
    std::fprintf(f,"}, \"calls\": {");
    for(int c=0;c<category_count;++c)std::fprintf(f,"%s\"%s\": %llu",c?", ":"",category_names[c],(unsigned long long)s.calls[p][c]);
    std::fprintf(f,"}, \"geometry_by_caller_seconds\": {");
    for(int c=0;c<category_count;++c)std::fprintf(f,"%s\"%s\": %.9f",c?", ":"",category_names[c],unit*double(s.geometry_by_caller[p][c]));
    std::fprintf(f,"}}%s\n",p+1==phase_count?"":",");
  }
  std::fprintf(f," }\n}\n");std::fclose(f);
}
} }
#define WEFTMC_OVH_CONCAT2(a,b) a##b
#define WEFTMC_OVH_CONCAT(a,b) WEFTMC_OVH_CONCAT2(a,b)
#define WEFTMC_OVH(category) ::weftmc::overhead::Scope WEFTMC_OVH_CONCAT(weftmc_ovh_scope_,__LINE__)(::weftmc::overhead::category)
#define WEFTMC_OVH_SWITCH(category) ::weftmc::overhead::switch_to(::weftmc::overhead::category)
#define WEFTMC_OVH_PHASE(phase) ::weftmc::overhead::PhaseScope WEFTMC_OVH_CONCAT(weftmc_ovh_phase_,__LINE__)(::weftmc::overhead::phase)
#define WEFTMC_OVH_SET_PHASE(phase) ::weftmc::overhead::set_phase(::weftmc::overhead::phase)
#define WEFTMC_OVH_GRADIENT() ::weftmc::overhead::count_gradient()
#define WEFTMC_OVH_WRITE() ::weftmc::overhead::write_report()
#else
#define WEFTMC_OVH(category) ((void)0)
#define WEFTMC_OVH_SWITCH(category) ((void)0)
#define WEFTMC_OVH_PHASE(phase) ((void)0)
#define WEFTMC_OVH_SET_PHASE(phase) ((void)0)
#define WEFTMC_OVH_GRADIENT() ((void)0)
#define WEFTMC_OVH_WRITE() ((void)0)
#endif
