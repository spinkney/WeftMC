#pragma once
#include "core.hpp"
#include <array>

namespace weftmc {

enum class PreparationPhase {
  user_initialization,
  affine_fitting,
  direction_selection,
  nonlinear_fitting,
  validation,
  start_generation,
  fallback_validation,
  count
};

inline constexpr std::size_t preparation_phase_count=
  static_cast<std::size_t>(PreparationPhase::count);
inline constexpr const char* preparation_phase_names[]={
  "user_initialization","affine_fitting","direction_selection","nonlinear_fitting","validation",
  "start_generation","fallback_validation"
};

struct PreparationWork {
  std::uint64_t attempts=0,succeeded=0,failed=0,discarded=0;
};

struct PreparationLedger {
  std::array<PreparationWork,preparation_phase_count> phases{};
  std::uint64_t attempts()const{
    std::uint64_t out=0;for(const auto& phase:phases)out+=phase.attempts;return out;
  }
  std::uint64_t failures()const{
    std::uint64_t out=0;for(const auto& phase:phases)out+=phase.failed;return out;
  }
};

// One wrapper owns the physical-target preparation ledger. Nested fitting
// budgets sit above this wrapper, so a budget refusal is not misreported as a
// physical target attempt.
class PreparationLedgerTarget final:public Target {
  const Target& target_;
  mutable PreparationPhase phase_=PreparationPhase::affine_fitting;
public:
  mutable PreparationLedger ledger;
  explicit PreparationLedgerTarget(const Target& target):target_(target){}
  std::size_t dimension()const override{return target_.dimension();}
  std::uint64_t cache_revision()const override{return target_.cache_revision();}
  PreparationPhase phase()const{return phase_;}
  void phase(PreparationPhase next)const{phase_=next;}
  void evaluate(const Vec& q,double& U,Vec& gradient)const override{
    auto& work=ledger.phases[static_cast<std::size_t>(phase_)];++work.attempts;++work.discarded;
    try{target_.evaluate(q,U,gradient);bool valid=std::isfinite(U)&&gradient.size()==dimension();
      for(double value:gradient)valid=valid&&std::isfinite(value);if(valid)++work.succeeded;else ++work.failed;}
    catch(...){++work.failed;throw;}
  }
};

class PreparationPhaseScope {
  const PreparationLedgerTarget* target_=nullptr;
  PreparationPhase previous_=PreparationPhase::affine_fitting;
public:
  PreparationPhaseScope(const Target& target,PreparationPhase phase){
    target_=dynamic_cast<const PreparationLedgerTarget*>(&target);
    if(target_){previous_=target_->phase();target_->phase(phase);}
  }
  ~PreparationPhaseScope(){if(target_)target_->phase(previous_);}
  PreparationPhaseScope(const PreparationPhaseScope&)=delete;
  PreparationPhaseScope& operator=(const PreparationPhaseScope&)=delete;
};

} // namespace weftmc
