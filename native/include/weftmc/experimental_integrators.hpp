#pragma once
// Experimental fixed-macro HMC kernels. These are deliberately independent of
// NUTS tree growth: their acceptance law is NOT a NUTS leaf-weight correction.
#include "core.hpp"

namespace weftmc { namespace experimental {

enum class MicrostepScheme { leapfrog, gaussian_reference };

struct MacroOptions {
  double interval=1.;
  MicrostepScheme scheme=MicrostepScheme::leapfrog;
  // Bound the TOTAL Gaussian reference phase, including all microsteps. Energy
  // fidelity alone cannot detect a full-period, nonmoving exact Gaussian orbit.
  double reference_phase_limit=1.57079632679489661923;
};

struct PhasePoint {
  Vec q,p,grad;
  double U=0;
  double energy()const{return U+.5*dot(p,p);}
};

struct TrialRecord {
  std::size_t level=0,microsteps=0,completed_microsteps=0,gradient_evaluations=0;
  bool valid=false;
  double energy_span=0,energy_error=0;
  PhasePoint endpoint;
  std::string failure;
  Vec failed_position;
};

// q = origin + B z; linear_gradient is the FIXED pilot-frame vector b.
// For a pilot expansion, b = B^T grad U(origin). Any fixed finite b is valid:
// residual force B^T grad U(q) - b - z makes the splitting exact as h -> 0.
// No pilot evaluation occurs secretly in the constructor.
class MacroIntegrator {
  const Target& target_;
  std::size_t d_;
  MacroOptions options_;
  Preconditioner B_;
  Vec origin_,linear_gradient_;

  void evaluate(PhasePoint& s,std::size_t& calls)const{
    ++calls; // Count attempted calls even when the target throws.
    target_.evaluate(s.q,s.U,s.grad);
    require(s.grad.size()==d_,"experimental target gradient dimension mismatch");
    finite(s.U,"experimental potential");finite(s.grad,"experimental gradient");
  }
  Vec reference_position(const Vec& q)const{
    Vec z=q;for(std::size_t j=0;j<d_;++j)z[j]-=origin_[j];
    return B_.apply(z,false,true);
  }
  void microstep(PhasePoint& s,double h,std::size_t& calls)const{
    Vec force=B_.apply(s.grad,true);
    if(options_.scheme==MicrostepScheme::leapfrog){
      for(std::size_t j=0;j<d_;++j)s.p[j]-=.5*h*force[j];
      const Vec velocity=B_.apply(s.p);
      for(std::size_t j=0;j<d_;++j)s.q[j]+=h*velocity[j];
    }else{
      Vec z=reference_position(s.q);
      const double cosine=std::cos(h),sine=std::sin(h);
      for(std::size_t j=0;j<d_;++j){
        s.p[j]-=.5*h*(force[j]-linear_gradient_[j]-z[j]);
        const double centered=z[j]+linear_gradient_[j],momentum=s.p[j];
        z[j]=cosine*centered+sine*momentum-linear_gradient_[j];
        s.p[j]=cosine*momentum-sine*centered;
      }
      s.q=B_.apply(z);
      for(std::size_t j=0;j<d_;++j)s.q[j]+=origin_[j];
    }
    finite(s.q,"experimental microstep position");
    evaluate(s,calls);
    force=B_.apply(s.grad,true);
    if(options_.scheme==MicrostepScheme::gaussian_reference){
      const Vec z=reference_position(s.q);
      for(std::size_t j=0;j<d_;++j)force[j]-=linear_gradient_[j]+z[j];
    }
    for(std::size_t j=0;j<d_;++j)s.p[j]-=.5*h*force[j];
    finite(s.p,"experimental microstep momentum");
    finite(s.energy(),"experimental microstep energy");
  }
public:
  MacroIntegrator(const Target& target,MacroOptions options={},Vec B={},
                  Vec origin={},Vec linear_gradient={},
                  std::shared_ptr<const LowRankBasis> basis={})
      :target_(target),d_(target.dimension()),options_(options),
       B_(d_,std::move(B),std::move(basis)),origin_(std::move(origin)),
       linear_gradient_(std::move(linear_gradient)){
    require(std::isfinite(options_.interval)&&options_.interval>0,
            "experimental macro interval must be positive and finite");
    require(options_.scheme==MicrostepScheme::leapfrog||
            options_.scheme==MicrostepScheme::gaussian_reference,"unknown experimental microstep scheme");
    require(std::isfinite(options_.reference_phase_limit)&&options_.reference_phase_limit>0&&
            options_.reference_phase_limit<=1.57079632679489661923,
            "reference phase limit must lie in (0, pi/2]");
    if(options_.scheme==MicrostepScheme::gaussian_reference)
      require(options_.interval<=options_.reference_phase_limit,
              "Gaussian reference macro interval exceeds phase limit");
    if(origin_.empty())origin_.assign(d_,0);
    if(linear_gradient_.empty())linear_gradient_.assign(d_,0);
    require(origin_.size()==d_&&linear_gradient_.size()==d_,"experimental reference dimension mismatch");
    finite(origin_,"reference origin");finite(linear_gradient_,"reference linear gradient");
  }
  std::size_t dimension()const{return d_;}
  std::uint64_t target_cache_revision()const{return target_.cache_revision();}
  PhasePoint root(Vec q,Vec p,std::size_t& gradient_evaluations)const{
    require(q.size()==d_&&p.size()==d_,"experimental root dimension mismatch");
    finite(q,"experimental root position");finite(p,"experimental root momentum");
    PhasePoint out;out.q=std::move(q);out.p=std::move(p);
    evaluate(out,gradient_evaluations);finite(out.energy(),"experimental root energy");return out;
  }
  // A fixed level is a symmetric, volume-preserving composition. On failure,
  // return an invalid trial, never an ad-hoc smaller step or reflected endpoint.
  TrialRecord integrate(const PhasePoint& root,std::size_t level,int direction=1)const{
    profiling::Scope phase(profiling::Phase::integration);
    require(level<=16,"experimental refinement level exceeds bounded work limit");
    require(direction==1||direction==-1,"experimental direction must be +/-1");
    require(root.q.size()==d_&&root.p.size()==d_&&root.grad.size()==d_,
            "experimental integration state dimension mismatch");
    finite(root.q,"experimental input position");finite(root.p,"experimental input momentum");
    finite(root.grad,"experimental input gradient");finite(root.energy(),"experimental input energy");
    TrialRecord trial;trial.level=level;trial.microsteps=std::size_t(1)<<level;
    trial.endpoint=root;
    const double initial_energy=root.energy(),h=direction*options_.interval/trial.microsteps;
    double lo=initial_energy,hi=initial_energy;
    try{
      for(std::size_t step=0;step<trial.microsteps;++step){
        microstep(trial.endpoint,h,trial.gradient_evaluations);
        ++trial.completed_microsteps;
        const double energy=trial.endpoint.energy();
        lo=std::min(lo,energy);hi=std::max(hi,energy);
        trial.energy_span=hi-lo;
      }
      trial.energy_error=trial.endpoint.energy()-initial_energy;
      trial.valid=true;
    }catch(const NumericalError& error){
      trial.failure=error.what();trial.failed_position=trial.endpoint.q;
    }
    return trial;
  }
};

struct RefinementOptions {
  std::size_t max_level=3;
  double energy_scale=.5;
  double work_penalty=.5; // log score subtracts work_penalty * log(microsteps).
  double uniform_mixture=.05; // Positive support for every finite trial.
  // When present, run ordinary fixed-integration-time HMC at exactly this
  // level. There is no level-selection auxiliary variable and consequently no
  // reverse refinement enumeration or selection-probability correction.
  std::optional<std::size_t> fixed_level;
};

struct RefinementRecord {
  std::vector<TrialRecord> trials;
  Vec probabilities;
  std::size_t gradient_evaluations=0;
  bool has_support=false;
};

struct MacroTransition {
  PhasePoint root,selected,proposal;
  RefinementRecord forward,reverse;
  std::size_t selected_level=std::numeric_limits<std::size_t>::max();
  std::size_t selected_trial_index=std::numeric_limits<std::size_t>::max();
  std::size_t gradient_evaluations=0,root_gradient_evaluations=0;
  double forward_probability=0,reverse_probability=0;
  double log_acceptance=-std::numeric_limits<double>::infinity();
  double selection_uniform=0,acceptance_uniform=0;
  bool accepted=false,zero_reverse_support=false,root_cache_reused=false;
};

// An independent, valid fixed-macro HMC experiment. There is no reservoir,
// damping, adaptive tree, progressive selection, or state-dependent geometry.
// Trial records are deterministic functions of the phase point and fixed
// settings; the only extra discrete auxiliary variable is the selected level.
class RefinedMacroKernel {
  MacroIntegrator integrator_;
  RefinementOptions options_;
  mutable PhasePoint cached_selected_;
  mutable bool cached_selected_valid_=false;
  mutable std::uint64_t cached_target_revision_=0;

  MacroTransition transition_from_root(PhasePoint root,std::size_t root_gradients,
                                       double select_uniform,double accept_uniform)const{
    require(std::isfinite(select_uniform)&&select_uniform>=0&&select_uniform<1&&
            std::isfinite(accept_uniform)&&accept_uniform>0&&accept_uniform<1,
            "experimental uniforms outside their support");
    MacroTransition out;out.selection_uniform=select_uniform;out.acceptance_uniform=accept_uniform;
    out.root=std::move(root);out.root_gradient_evaluations=root_gradients;
    out.root_cache_reused=bool(options_.fixed_level)&&root_gradients==0;
    out.gradient_evaluations=root_gradients;out.selected=out.root;
    out.forward=refinements(out.root);
    out.gradient_evaluations+=out.forward.gradient_evaluations;
    if(options_.fixed_level){
      out.selected_trial_index=0;
    }
    if(!out.forward.has_support)return out;
    if(options_.fixed_level){
      out.selected_level=*options_.fixed_level;
    }else{
      double cumulative=0;
      for(std::size_t k=0;k<out.forward.probabilities.size();++k){
        if(out.forward.probabilities[k]==0)continue;
        out.selected_level=k; // Last valid entry handles cumulative roundoff.
        cumulative+=out.forward.probabilities[k];
        if(select_uniform<cumulative)break;
      }
      out.selected_trial_index=out.selected_level;
    }
    out.forward_probability=out.forward.probabilities[out.selected_trial_index];
    out.proposal=out.forward.trials[out.selected_trial_index].endpoint;
    // F_k = R Phi_k, with R(q,p)=(q,-p), is an involution. This momentum
    // reversal is part of the proposal, not a second independent random draw.
    for(double& momentum:out.proposal.p)momentum=-momentum;
    if(options_.fixed_level){
      out.reverse_probability=1;
      out.log_acceptance=std::min(0.,out.root.energy()-out.proposal.energy());
      out.accepted=std::log(accept_uniform)<out.log_acceptance;
      if(out.accepted)out.selected=out.proposal;
      return out;
    }
    out.reverse=refinements(out.proposal);
    out.gradient_evaluations+=out.reverse.gradient_evaluations;
    out.reverse_probability=out.reverse.probabilities[out.selected_level];
    if(out.reverse_probability==0){out.zero_reverse_support=true;return out;}
    out.log_acceptance=std::min(0.,out.root.energy()-out.proposal.energy()+
                                std::log(out.reverse_probability)-std::log(out.forward_probability));
    out.accepted=std::log(accept_uniform)<out.log_acceptance;
    if(out.accepted)out.selected=out.proposal;
    return out;
  }

  void remember(const MacroTransition& transition)const{
    if(!options_.fixed_level)return;
    cached_selected_=transition.selected;cached_selected_valid_=true;
    cached_target_revision_=integrator_.target_cache_revision();
  }
public:
  RefinedMacroKernel(MacroIntegrator integrator,RefinementOptions options={})
      :integrator_(std::move(integrator)),options_(options){
    require(options_.max_level<=16,"experimental max refinement exceeds bounded work limit");
    require(!options_.fixed_level||*options_.fixed_level<=16,
            "experimental fixed level exceeds bounded work limit");
    require(std::isfinite(options_.energy_scale)&&options_.energy_scale>0,"invalid refinement energy scale");
    require(std::isfinite(options_.work_penalty)&&options_.work_penalty>=0,"invalid refinement work penalty");
    require(std::isfinite(options_.uniform_mixture)&&options_.uniform_mixture>0&&
            options_.uniform_mixture<=1,"refinement uniform mixture must lie in (0,1]");
  }
  const MacroIntegrator& integrator()const{return integrator_;}
  // Includes every trial this kernel mode performs and, unless cached_root is
  // true for a fixed-level kernel, one root evaluation. A failed trial can use
  // fewer than its planned calls.
  std::size_t gradient_evaluation_bound(bool cached_root=false)const{
    if(options_.fixed_level)return (cached_root?0:1)+(std::size_t(1)<<*options_.fixed_level);
    return 1+2*((std::size_t(1)<<(options_.max_level+1))-1);
  }
  std::size_t cache_storage_bytes()const{
    return sizeof(cached_selected_)+sizeof(double)*(cached_selected_.q.capacity()+
      cached_selected_.p.capacity()+cached_selected_.grad.capacity());
  }
  void clear_target_cache()const{cached_selected_valid_=false;}
  void prime_target_cache(Vec q,double U,Vec gradient)const{
    require(bool(options_.fixed_level),"target-cache priming requires a fixed-level kernel");
    require(q.size()==integrator_.dimension()&&gradient.size()==integrator_.dimension(),
            "experimental cached target dimension mismatch");
    finite(q,"experimental cached position");finite(U,"experimental cached potential");
    finite(gradient,"experimental cached gradient");
    cached_selected_={std::move(q),Vec(integrator_.dimension(),0),std::move(gradient),U};
    cached_selected_valid_=true;cached_target_revision_=integrator_.target_cache_revision();
  }
  RefinementRecord refinements(const PhasePoint& root)const{
    profiling::Scope phase(profiling::Phase::diagnostics);
    RefinementRecord record;
    if(options_.fixed_level){
      auto trial=integrator_.integrate(root,*options_.fixed_level);
      record.gradient_evaluations=trial.gradient_evaluations;
      record.probabilities={trial.valid?1.:0.};
      record.has_support=trial.valid;
      record.trials.push_back(std::move(trial));
      return record;
    }
    record.probabilities.assign(options_.max_level+1,0);
    Vec log_scores(options_.max_level+1,-std::numeric_limits<double>::infinity());
    double maximum=-std::numeric_limits<double>::infinity();
    std::size_t valid=0;
    for(std::size_t k=0;k<=options_.max_level;++k){
      auto trial=integrator_.integrate(root,k);
      record.gradient_evaluations+=trial.gradient_evaluations;
      if(trial.valid){
        // Capping the finite score avoids arithmetic underflow; the positive
        // uniform component also prevents accidental loss of valid support.
        log_scores[k]=-std::min(700.,trial.energy_span/options_.energy_scale+
                              options_.work_penalty*std::log(double(trial.microsteps)));
        maximum=std::max(maximum,log_scores[k]);++valid;
      }
      record.trials.push_back(std::move(trial));
    }
    if(valid==0)return record;
    double sum=0;
    for(double score:log_scores)if(std::isfinite(score))sum+=std::exp(score-maximum);
    for(std::size_t k=0;k<log_scores.size();++k)if(std::isfinite(log_scores[k]))
      record.probabilities[k]=(1-options_.uniform_mixture)*std::exp(log_scores[k]-maximum)/sum+
                              options_.uniform_mixture/valid;
    record.has_support=true;
    return record;
  }
  MacroTransition transition_given(Vec q,Vec p,double select_uniform,double accept_uniform)const{
    std::size_t root_gradients=0;
    auto root=integrator_.root(std::move(q),std::move(p),root_gradients);
    return transition_from_root(std::move(root),root_gradients,select_uniform,accept_uniform);
  }
  // Stateful fixed-level entry point. The cached target evaluation is reused
  // only for an exactly matching selected position and target revision. A
  // rejection therefore keeps the previous valid cache; an acceptance carries
  // the proposal endpoint's already-computed target evaluation forward.
  MacroTransition transition_given_cached(Vec q,Vec p,double select_uniform,double accept_uniform)const{
    require(bool(options_.fixed_level),"cached transitions require a fixed-level kernel");
    require(q.size()==integrator_.dimension()&&p.size()==integrator_.dimension(),
            "experimental root dimension mismatch");
    finite(q,"experimental root position");finite(p,"experimental root momentum");
    const bool reuse=cached_selected_valid_&&cached_target_revision_==integrator_.target_cache_revision()&&
                     q==cached_selected_.q;
    PhasePoint root;std::size_t root_gradients=0;
    if(reuse){root=cached_selected_;root.p=std::move(p);}
    else root=integrator_.root(std::move(q),std::move(p),root_gradients);
    auto out=transition_from_root(std::move(root),root_gradients,select_uniform,accept_uniform);
    remember(out);return out;
  }
  MacroTransition draw(const Vec& q,RNG& rng)const{
    Vec momentum(integrator_.dimension());for(double& p:momentum)p=rng.normal();
    // Fixed-level HMC has no level-selection auxiliary variable. Record a
    // deterministic placeholder and consume only the MH acceptance uniform.
    const double selection=options_.fixed_level?0.:rng.uniform(),acceptance=rng.uniform();
    if(options_.fixed_level)
      return transition_given_cached(q,std::move(momentum),selection,acceptance);
    return transition_given(q,std::move(momentum),selection,acceptance);
  }
};

}} // namespace weftmc::experimental
