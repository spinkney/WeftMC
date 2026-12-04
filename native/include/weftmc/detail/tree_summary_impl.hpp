#pragma once
#include <array>

namespace weftmc {

// Normalized centered moments; long-double accumulation keeps a large common
// coordinate offset from contaminating the between-child variance correction.
struct CenteredDiagonalSummary {
  std::vector<long double> mean,variance,origin,offset;
  static CenteredDiagonalSummary point(const Vec& value){
    finite(value,"summary value");return {{value.begin(),value.end()},std::vector<long double>(value.size(),0),{value.begin(),value.end()},std::vector<long double>(value.size(),0)};
  }
  DiagonalMoments moments()const {
    DiagonalMoments out;out.mean.assign(mean.begin(),mean.end());out.variance.assign(variance.begin(),variance.end());
    finite(out.mean,"summary mean");finite(out.variance,"summary variance");return out;
  }
  static CenteredDiagonalSummary combine(const CenteredDiagonalSummary& left,const CenteredDiagonalSummary& right,long double a,long double b){
    if(a==0)return right;if(b==0)return left;
    require(left.mean.size()==right.mean.size(),"summary dimension mismatch");
    CenteredDiagonalSummary out;out.mean.resize(left.mean.size());out.variance.resize(left.mean.size());
    out.origin=left.origin;out.offset.resize(left.mean.size());
    for(std::size_t j=0;j<out.mean.size();++j){
      const long double delta=(right.origin[j]-left.origin[j])+(right.offset[j]-left.offset[j]);
      out.offset[j]=left.offset[j]+b*delta;out.mean[j]=out.origin[j]+out.offset[j];
      const long double scaled=std::sqrt(a)*std::sqrt(b)*delta;
      out.variance[j]=a*left.variance[j]+b*right.variance[j]+scaled*scaled;
    }return out;
  }
  std::size_t storage_bytes()const{return sizeof(long double)*(mean.capacity()+variance.capacity()+origin.capacity()+offset.capacity());}
};

// A reusable constant-size summary of generation-corrected tree support.
// join() omits the parent continuation factor: use it for the terminal root.
// For every proper internal ancestor, call join_nonterminal(..., log(c)).
// log(c) == -infinity also represents an ineligible hard block.
//
// Compensated high/low log masses preserve small relative factors after huge
// common energy/generation constants, even where long double is only 64 bits.
// Unsupported overflow of log arithmetic is rejected explicitly. The one
// retained representative follows exp(-H) times the proper-ancestor factors.
// This helper does not itself replace Sampler's retained tree/trace storage.
class TreeSummary {
  static constexpr long double negative_infinity=-std::numeric_limits<long double>::infinity();
  struct LogMass {
    long double high=0,low=0;
    // Error-free TwoSum for finite sums. Do not build this with fast-math:
    // reassociation would discard the compensation that the tree law needs.
    static LogMass two_sum(long double a,long double b){
      const long double sum=a+b;
      require(std::isfinite(sum),"summary compensated log arithmetic overflow");
      const long double recovered_b=sum-a;
      const long double error=(a-(sum-recovered_b))+(b-recovered_b);
      require(std::isfinite(error),"summary compensated log residual overflow");
      return {sum,error};
    }
    LogMass plus(const LogMass& other)const {
      const auto major=two_sum(high,other.high),minor=two_sum(low,other.low);
      const auto combined=two_sum(major.high,major.low+minor.high);
      return two_sum(combined.high,combined.low+minor.low);
    }
    LogMass minus(const LogMass& other)const{return plus({-other.high,-other.low});}
    long double difference_for_weights(const LogMass& other)const{
      // An infinite log-ratio represents a zero-probability branch, not an
      // invalid mass. Preserve compensated differences whenever finite.
      const long double major=high-other.high;if(std::isinf(major))return major;
      return minus(other).value();
    }
    long double value()const {
      const long double out=high+low;
      require(std::isfinite(out),"summary compensated log value overflow");return out;
    }
  };
  bool supported_=false;
  // Store logarithms in quarter units. For finite E and finite cumulative
  // log-generation, -2E+log(G) may exceed floating-point range even though
  // all normalized statistics are valid. Quarter scaling is exact in binary
  // and leaves room for all three terms without discarding compensation.
  std::array<LogMass,3> log_masses_{};
  LogMass log_weight_square_{},mean_energy_{};
  long double entropy_=0;
  static LogMass add_logs(const LogMass& a,const LogMass& b){
    const long double delta=a.difference_for_weights(b);
    const auto& dominant=delta>=0?a:b;
    return dominant.plus({ .25L*std::log1p(std::exp(-4*std::abs(delta))),0});
  }
public:
  std::size_t leaves=0,support=0;
  long double minimum_generation=0,maximum_generation=0;
  CenteredDiagonalSummary position,gradient,features,pilot_position,pilot_gradient;
  std::vector<long double> expectations;
  // Transform/diagnostic failures on subsequently excluded or numerically
  // zero-mass leaves must not invalidate an otherwise supported summary.
  std::string moment_failure;
  State representative;std::size_t representative_index=0;
  bool empty()const{return !supported_;}
  static TreeSummary leaf(State state,const Vec& position,const Vec& gradient,std::size_t index=0){
    require(position.size()==gradient.size()&&!position.empty(),"invalid summary moment dimensions");
    TreeSummary out;const double energy=state.energy();finite(energy,"summary energy");
    out.log_masses_[1]={-.25L*static_cast<long double>(energy),0};
    out.log_masses_[2]=out.log_masses_[1].plus(out.log_masses_[1]);
    out.supported_=true;out.leaves=out.support=1;
    out.log_weight_square_=out.log_masses_[1];out.mean_energy_={.25L*energy,0};
    out.position=CenteredDiagonalSummary::point(position);out.gradient=CenteredDiagonalSummary::point(gradient);
    out.representative=std::move(state);out.representative_index=index;return out;
  }
  void multiply_log_factor(long double log_factor){
    require(!std::isnan(log_factor)&&log_factor<=0,"summary factor must be a log probability");
    if(empty())return;
    if(log_factor==negative_infinity){
      supported_=false;support=0;log_masses_={};
      representative=State{};position=gradient=features=pilot_position=pilot_gradient=CenteredDiagonalSummary{};expectations.clear();moment_failure.clear();return;
    }
    // Commit all three masses together, so a rejected overflow leaves a usable
    // original summary instead of a partially scaled probability law.
    auto next=log_masses_;
    for(auto& mass:next)mass=mass.plus({.25L*log_factor,0});
    const auto square=log_weight_square_.plus({.25L*log_factor,0});
    const long double minimum=minimum_generation+log_factor,maximum=maximum_generation+log_factor;
    require(std::isfinite(minimum)&&std::isfinite(maximum),"summary cumulative generation arithmetic overflow");
    log_masses_=next;log_weight_square_=square;minimum_generation=minimum;maximum_generation=maximum;
  }
  long double log_mass(unsigned beta)const {
    require(beta<=2,"summary beta must be 0, 1 or 2");
    if(empty())return negative_infinity;
    return 4*log_masses_[beta].value();
  }
  long double log_fidelity()const {
    require(!empty(),"empty summary fidelity support");
    const auto first=log_masses_[1].minus(log_masses_[0]);
    const auto second=log_masses_[1].minus(log_masses_[2]);
    return std::min(0.L,4*first.plus(second).value());
  }
  double fidelity()const{return static_cast<double>(std::exp(log_fidelity()));}
  double weight_ess()const{
    require(!empty(),"empty summary candidate support");
    return static_cast<double>(std::exp(8*log_masses_[1].minus(log_weight_square_).value()));
  }
  double entropy_bits()const{return static_cast<double>(entropy_/std::log(2.L));}
  double energy_kl_bits()const{
    require(!empty(),"empty summary candidate support");
    return static_cast<double>(std::max(0.L,4*log_masses_[0].minus(log_masses_[1]).minus(mean_energy_).value())/std::log(2.L));
  }
  double probability(double energy,long double log_generation)const{
    if(!std::isfinite(log_generation))return 0;
    return static_cast<double>(std::exp(4*LogMass{-.25L*static_cast<long double>(energy),0}.plus({.25L*log_generation,0}).difference_for_weights(log_masses_[1])));
  }
  static TreeSummary join(const TreeSummary& left,const TreeSummary& right,double select_uniform){
    require(std::isfinite(select_uniform)&&select_uniform>=0&&select_uniform<1,"summary selection uniform must lie in [0,1)");
    if(left.empty()){auto out=right;out.leaves+=left.leaves;return out;}
    if(right.empty()){auto out=left;out.leaves+=right.leaves;return out;}
    TreeSummary out;out.supported_=true;out.leaves=left.leaves+right.leaves;out.support=left.support+right.support;
    out.minimum_generation=std::min(left.minimum_generation,right.minimum_generation);
    out.maximum_generation=std::max(left.maximum_generation,right.maximum_generation);
    const long double square_delta=left.log_weight_square_.difference_for_weights(right.log_weight_square_);
    out.log_weight_square_=(square_delta>=0?left.log_weight_square_:right.log_weight_square_).plus({.125L*std::log1p(std::exp(-8*std::abs(square_delta))),0});
    for(unsigned beta=0;beta<3;++beta)
      out.log_masses_[beta]=add_logs(left.log_masses_[beta],right.log_masses_[beta]);
    // Form both weights from the same stable logistic; their sum is one even
    // when energy/generation log masses differ by thousands of units.
    const long double delta=4*right.log_masses_[1].difference_for_weights(left.log_masses_[1]);
    const long double a=delta>=0?std::exp(-delta)/(1+std::exp(-delta)):1/(1+std::exp(delta));
    const long double b=delta>=0?1/(1+std::exp(-delta)):std::exp(delta)/(1+std::exp(delta));
    out.features=CenteredDiagonalSummary::combine(left.features,right.features,a,b);
    if(a>0&&!left.moment_failure.empty())out.moment_failure=left.moment_failure;
    else if(b>0&&!right.moment_failure.empty())out.moment_failure=right.moment_failure;
    if(out.moment_failure.empty()){
      out.position=CenteredDiagonalSummary::combine(left.position,right.position,a,b);
      out.gradient=CenteredDiagonalSummary::combine(left.gradient,right.gradient,a,b);
      out.pilot_position=CenteredDiagonalSummary::combine(left.pilot_position,right.pilot_position,a,b);
      out.pilot_gradient=CenteredDiagonalSummary::combine(left.pilot_gradient,right.pilot_gradient,a,b);
      if(a==0)out.expectations=right.expectations;
      else if(b==0)out.expectations=left.expectations;
      else{
        require(left.expectations.size()==right.expectations.size(),"summary expectation dimensions differ");
        out.expectations.resize(left.expectations.size());
        for(std::size_t j=0;j<out.expectations.size();++j)out.expectations[j]=a*left.expectations[j]+b*right.expectations[j];
      }
    }
    out.entropy_=a*left.entropy_+b*right.entropy_-(a>0?a*std::log(a):0)-(b>0?b*std::log(b):0);
    out.mean_energy_=left.mean_energy_.plus({b*right.mean_energy_.minus(left.mean_energy_).value(),0});
    const auto& chosen=select_uniform<a?left:right;
    out.representative=chosen.representative;out.representative_index=chosen.representative_index;return out;
  }
  static TreeSummary join_nonterminal(const TreeSummary& left,const TreeSummary& right,double select_uniform,long double log_factor){
    auto out=join(left,right,select_uniform);out.multiply_log_factor(log_factor);return out;
  }
  std::size_t storage_bytes()const {
    return sizeof(*this)+position.storage_bytes()+gradient.storage_bytes()+features.storage_bytes()+
      pilot_position.storage_bytes()+pilot_gradient.storage_bytes()+moment_failure.capacity()+sizeof(long double)*expectations.capacity()+sizeof(double)*
      (representative.q.capacity()+representative.p.capacity()+representative.grad.capacity());
  }
};
} // namespace weftmc
