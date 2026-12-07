#pragma once
#include "warmup_pilot.hpp"
#include "preparation_ledger.hpp"

namespace weftmc {
namespace variational_detail {
using pilot_detail::inner;
struct BudgetExhausted:std::runtime_error {BudgetExhausted():std::runtime_error("variational fitting budget exhausted"){};};
class BudgetTarget:public Target {
  const Target& target_;std::size_t limit_;
public:
  mutable std::size_t used=0;
  BudgetTarget(const Target& target,std::size_t limit):target_(target),limit_(limit){}
  std::size_t dimension()const override{return target_.dimension();}
  bool available()const{return used<limit_;}
  void evaluate(const Vec& q,double& U,Vec& g)const override {
    if(!available())throw BudgetExhausted();++used;target_.evaluate(q,U,g);
  }
};

// Limited-memory inverse BFGS, in caller-supplied coordinate units. Every
// retained secant has s'y > 0, so a positive initial diagonal stays SPD.
struct InverseSecants {
  Vec diagonal;
  std::vector<Vec> steps,differences;
  std::size_t capacity;
  explicit InverseSecants(std::size_t d,std::size_t history=8):diagonal(d,1),capacity(history) {
    require(history>0&&history<=64,"variational history must be in [1,64]");
  }
  Vec apply(Vec x)const {
    Vec a(steps.size());
    for(std::size_t k=steps.size();k-->0;){
      a[k]=inner(steps[k],x)/inner(steps[k],differences[k]);
      for(std::size_t j=0;j<x.size();++j)x[j]-=a[k]*differences[k][j];
    }
    for(std::size_t j=0;j<x.size();++j)x[j]*=diagonal[j];
    for(std::size_t k=0;k<steps.size();++k){
      const double b=inner(differences[k],x)/inner(steps[k],differences[k]);
      for(std::size_t j=0;j<x.size();++j)x[j]+=(a[k]-b)*steps[k][j];
    }
    return x;
  }
  bool add(Vec s,Vec y) {
    const double sy=inner(s,y),ss=inner(s,s),yy=inner(y,y);
    if(!std::isfinite(sy)||sy<=1e-10*std::sqrt(ss)*std::sqrt(yy))return false;
    // Gilbert--Lemarechal diagonal scaling (also used by Pathfinder).
    long double yay=0,sas=0;
    for(std::size_t j=0;j<s.size();++j){yay+=y[j]*diagonal[j]*y[j];sas+=s[j]*s[j]/diagonal[j];}
    Vec next=diagonal;bool valid=true;
    for(std::size_t j=0;j<s.size();++j){
      const long double a=diagonal[j],u=s[j]/a;
      next[j]=static_cast<double>(sy/(yay/a+y[j]*y[j]-(yay/sas)*u*u));
      valid=valid&&std::isfinite(next[j])&&next[j]>0;
    }
    if(valid)diagonal=std::move(next);
    if(steps.size()==capacity){steps.erase(steps.begin());differences.erase(differences.begin());}
    steps.push_back(std::move(s));differences.push_back(std::move(y));return true;
  }
  std::shared_ptr<const LowRankBasis> factor(const Vec& units)const {
    const auto d=diagonal.size();Vec D(d);
    for(std::size_t j=0;j<d;++j)D[j]=std::sqrt(diagonal[j]);
    // The difference from the base diagonal is confined to span(D^-1 S,D Y).
    // Two-pass QR and all factorizations operate on at most 2*history vectors.
    std::vector<Vec> Q;
    for(std::size_t k=0;k<steps.size();++k)for(bool score:{false,true}){
      Vec v(d);for(std::size_t j=0;j<d;++j)v[j]=score?D[j]*differences[k][j]:steps[k][j]/D[j];
      const double before=std::sqrt(inner(v,v));
      for(int pass=0;pass<2;++pass)for(const auto& u:Q){
        const double a=inner(u,v);for(std::size_t j=0;j<d;++j)v[j]-=a*u[j];
      }
      const double norm=std::sqrt(inner(v,v));
      if(!(norm>1e-10*before)||!std::isfinite(norm))continue;
      for(double& x:v)x/=norm;Q.push_back(std::move(v));
    }
    const auto n=Q.size();Vec A(n*n,0);
    for(std::size_t k=0;k<n;++k){
      Vec v=Q[k];for(std::size_t j=0;j<d;++j)v[j]/=D[j];
      v=apply(std::move(v));for(std::size_t j=0;j<d;++j)v[j]/=D[j];
      for(std::size_t i=0;i<n;++i)A[i*n+k]=inner(Q[i],v);
    }
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<i;++j)A[i*n+j]=A[j*n+i]=.5*(A[i*n+j]+A[j*n+i]);
    Vec values,V;pilot_detail::symmetric_eigen(std::move(A),n,values,V);
    std::vector<Vec> directions;Vec factors;
    for(std::size_t k=0;k<n;++k){
      if(!(values[k]>0)||!std::isfinite(values[k]))throw NumericalError("indefinite secant covariance");
      Vec v(d,0);for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<d;++j)v[j]+=Q[i][j]*V[i*n+k];
      directions.push_back(std::move(v));factors.push_back(std::sqrt(values[k]));
    }
    for(std::size_t j=0;j<d;++j)D[j]*=units[j];
    return std::make_shared<LowRankBasis>(std::move(D),std::move(directions),std::move(factors));
  }
  std::shared_ptr<const LowRankBasis> factor_desingularized(const Vec& units,double rel_floor=1e-8)const {
    const auto d=diagonal.size();Vec D(d);
    for(std::size_t j=0;j<d;++j){
      const double dj=(std::isfinite(diagonal[j])&&diagonal[j]>0.)?std::clamp(diagonal[j],1e-16,1e16):1.;
      D[j]=std::sqrt(dj);
    }
    std::vector<Vec> Q;
    for(std::size_t k=0;k<steps.size();++k)for(bool score:{false,true}){
      Vec v(d);for(std::size_t j=0;j<d;++j)v[j]=score?D[j]*differences[k][j]:steps[k][j]/D[j];
      const double before=std::sqrt(inner(v,v));
      if(!(before>0.)||!std::isfinite(before))continue;
      for(int pass=0;pass<2;++pass)for(const auto& u:Q){
        const double a=inner(u,v);for(std::size_t j=0;j<d;++j)v[j]-=a*u[j];
      }
      const double norm=std::sqrt(inner(v,v));
      if(!(norm>1e-10*before)||!std::isfinite(norm))continue;
      for(double& x:v)x/=norm;
      bool ortho_ok=true;
      for(const auto& u:Q)if(std::abs(dot(u,v))>=1e-9){ortho_ok=false;break;}
      if(ortho_ok)Q.push_back(std::move(v));
    }
    const auto n=Q.size();
    if(n==0){
      for(std::size_t j=0;j<d;++j)D[j]=std::clamp(D[j]*units[j],1e-12,1e12);
      return std::make_shared<LowRankBasis>(std::move(D),std::vector<Vec>{},Vec{});
    }
    Vec A(n*n,0);
    for(std::size_t k=0;k<n;++k){
      Vec v=Q[k];for(std::size_t j=0;j<d;++j)v[j]/=D[j];
      v=apply(std::move(v));for(std::size_t j=0;j<d;++j)v[j]/=D[j];
      for(std::size_t i=0;i<n;++i)A[i*n+k]=inner(Q[i],v);
    }
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<i;++j)A[i*n+j]=A[j*n+i]=.5*(A[i*n+j]+A[j*n+i]);
    Vec values,V;pilot_detail::symmetric_eigen(std::move(A),n,values,V);
    double max_ev=1.;
    for(double ev:values)if(std::isfinite(ev)&&ev>max_ev)max_ev=ev;
    const double floor_ev=std::max(1e-14,rel_floor*max_ev);
    const double ceil_ev=std::min(1e14,(1./rel_floor)*max_ev);
    std::vector<Vec> directions;Vec factors;
    for(std::size_t k=0;k<n;++k){
      const double clean_ev=std::isfinite(values[k])?std::clamp(values[k],floor_ev,ceil_ev):1.;
      Vec v(d,0);for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<d;++j)v[j]+=Q[i][j]*V[i*n+k];
      const double before=std::sqrt(dot(v,v));
      if(!(before>0.5)||!std::isfinite(before))continue;
      for(int pass=0;pass<2;++pass)for(const auto& u:directions){
        const double proj=dot(u,v);for(std::size_t j=0;j<d;++j)v[j]-=proj*u[j];
      }
      const double nrm=std::sqrt(dot(v,v));
      if(!(nrm>0.5*before)||!std::isfinite(nrm))continue;
      for(double& x:v)x/=nrm;
      bool ortho_ok=true;
      for(const auto& u:directions)if(std::abs(dot(u,v))>=1e-9){ortho_ok=false;break;}
      if(ortho_ok){directions.push_back(std::move(v));factors.push_back(std::sqrt(clean_ev));}
    }
    for(std::size_t j=0;j<d;++j)D[j]=std::clamp(D[j]*units[j],1e-12,1e12);
    return std::make_shared<LowRankBasis>(std::move(D),std::move(directions),std::move(factors));
  }
};

struct Evidence {
  double mean=-std::numeric_limits<double>::infinity(),mcse=std::numeric_limits<double>::infinity();
  double log_ratio_sd=std::numeric_limits<double>::infinity();
  std::size_t invalid=0,pairs=0;
};

// Reparameterized Gaussian free energy. Coordinates are (mean displacement,
// log residual standard deviations) relative to a fixed affine reference.
// The objective is E[U] - sum(log s), up to constants. No target approximation
// is made in the evaluations. Fixed antithetic normals give a differentiable
// finite-sample objective; a fresh holdout must audit its overfitting.
class GaussianObjective:public Target {
  const Target& target_;const Vec& origin_;const LowRankBasis& B_;
  std::size_t pairs_;std::uint64_t seed_;
  // The fixed antithetic normals: every evaluation reseeds the same stream and draws the same
  // pairs_ blocks of d normals in the same order, so they are drawn once and kept (exact).
  mutable std::vector<Vec> normals_;
public:
  GaussianObjective(const Target& t,const Vec& origin,const LowRankBasis& B,
                    std::size_t pairs,std::uint64_t seed):target_(t),origin_(origin),B_(B),pairs_(pairs),seed_(seed){}
  std::size_t dimension()const override{return 2*origin_.size();}
  void evaluate(const Vec& x,double& U,Vec& gradient)const override {
    const auto d=origin_.size();require(x.size()==2*d,"Gaussian objective dimension mismatch");
    if(normals_.size()!=pairs_||(pairs_&&normals_[0].size()!=d)){
      RNG random(seed_);normals_.assign(pairs_,Vec(d));for(auto& e:normals_)for(double& v:e)v=random.normal();}
    Vec scales(d);U=0;gradient.assign(2*d,0);
    // Keep the actual energies. An unbiased quadratic control variate can
    // make this finite-sample objective unbounded below when optimized over
    // scales. Antithetic pairing retains nonnegative quadratic curvature.
    for(std::size_t j=0;j<d;++j){scales[j]=std::exp(x[d+j]);U-=x[d+j];gradient[d+j]=-1;}
    finite(scales,"variational scales");
    for(double scale:scales)if(!(scale>0))throw NumericalError("underflowed variational scale");
    for(std::size_t k=0;k<pairs_;++k){
      const Vec& e=normals_[k];
      for(double sign:{-1.,1.}){
        Vec z(d);for(std::size_t j=0;j<d;++j)z[j]=x[j]+sign*scales[j]*e[j];
        Vec q=B_.apply(z);for(std::size_t j=0;j<d;++j)q[j]+=origin_[j];
        double energy;Vec g;target_.evaluate(q,energy,g);finite(energy,"variational energy");finite(g,"variational score");
        U+=energy/(2*pairs_);g=B_.apply(g,true);
        for(std::size_t j=0;j<d;++j){gradient[j]+=g[j]/(2*pairs_);gradient[d+j]+=g[j]*sign*scales[j]*e[j]/(2*pairs_);}
      }
    }
    finite(U,"Gaussian free energy");finite(gradient,"Gaussian free energy gradient");
  }
};

// Curvature of the expected energy, not curvature at the Gaussian mean.
// Offsets stay fixed across HVP differences. This is used ONLY to construct a
// preconditioner; every sampling evaluation still uses the original target.
class ExpectedEnergy:public Target {
  const Target& target_;const LowRankBasis& distribution_;
  std::size_t pairs_;std::uint64_t seed_;
  // Every evaluation reseeds the same stream: the normals are drawn once (exact), and each
  // offset distribution_.apply(normals_[k]) is computed where the loop first needs it and kept,
  // so a failing application still happens at the same point, after the same target calls.
  mutable std::vector<Vec> normals_,offsets_;
public:
  ExpectedEnergy(const Target& target,const LowRankBasis& distribution,std::size_t pairs=8,
                 std::uint64_t seed=498641):target_(target),distribution_(distribution),pairs_(pairs),seed_(seed){}
  std::size_t dimension()const override{return target_.dimension();}
  void evaluate(const Vec& q,double& U,Vec& g)const override {
    if(normals_.size()!=pairs_||(pairs_&&normals_[0].size()!=q.size())){
      RNG random(seed_);normals_.assign(pairs_,Vec(q.size()));for(auto& e:normals_)for(double& x:e)x=random.normal();offsets_.clear();}
    U=0;g.assign(q.size(),0);
    for(std::size_t k=0;k<pairs_;++k){if(offsets_.size()==k)offsets_.push_back(distribution_.apply(normals_[k]));const Vec& e=offsets_[k];
      for(double sign:{-1.,1.}){Vec point=q;for(std::size_t j=0;j<q.size();++j)point[j]+=sign*e[j];
        double value;Vec gradient;target_.evaluate(point,value,gradient);finite(value,"expected energy");finite(gradient,"expected score");
        require(gradient.size()==q.size(),"expected-energy gradient dimension mismatch");
        U+=value/(2*pairs_);for(std::size_t j=0;j<q.size();++j)g[j]+=gradient[j]/(2*pairs_);
      }
    }
  }
};

// Fold right-side diagonal scales into an equivalent symmetric low-rank
// covariance factor. The physical covariance is unchanged, even though the
// factor's orthogonal momentum orientation can change (use scalar damping).
inline std::shared_ptr<const LowRankBasis> residual_factor(const LowRankBasis& base,const Vec& scales) {
  const auto d=scales.size();Vec D(d);for(std::size_t j=0;j<d;++j)D[j]=base.diagonal[j]*scales[j];
  std::vector<Vec> Q;
  for(const auto& direction:base.directions)for(bool inverse:{false,true}){
    Vec v=direction;for(std::size_t j=0;j<d;++j)v[j]*=inverse?1/scales[j]:scales[j];
    const double before=std::sqrt(inner(v,v));
    for(int pass=0;pass<2;++pass)for(const auto& u:Q){const double a=inner(u,v);for(std::size_t j=0;j<d;++j)v[j]-=a*u[j];}
    const double norm=std::sqrt(inner(v,v));if(!(norm>1e-10*before)||!std::isfinite(norm))continue;
    for(double& x:v)x/=norm;Q.push_back(std::move(v));
  }
  const auto n=Q.size();require(n<=256,"refined variational rank exceeds budget");Vec A(n*n,0);
  for(std::size_t k=0;k<n;++k){
    Vec v=Q[k];for(std::size_t j=0;j<d;++j)v[j]/=D[j];v=base.apply(v,true);
    for(std::size_t j=0;j<d;++j)v[j]*=scales[j]*scales[j];v=base.apply(v);
    for(std::size_t j=0;j<d;++j)v[j]/=D[j];for(std::size_t i=0;i<n;++i)A[i*n+k]=inner(Q[i],v);
  }
  for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<i;++j)A[i*n+j]=A[j*n+i]=.5*(A[i*n+j]+A[j*n+i]);
  Vec eigen,V;pilot_detail::symmetric_eigen(std::move(A),n,eigen,V);
  std::vector<std::size_t> order(n);for(std::size_t k=0;k<n;++k)order[k]=k;
  for(std::size_t k=0;k<n;++k)if(!(eigen[k]>0)||!std::isfinite(eigen[k]))throw NumericalError("indefinite refined covariance");
  if(n>128){
    std::sort(order.begin(),order.end(),[&](std::size_t a,std::size_t b){
      return std::abs(std::log(eigen[a]))>std::abs(std::log(eigen[b]));
    });
    order.resize(128);
  }
  std::vector<Vec> vectors;Vec factors;
  for(std::size_t k:order){
    Vec v(d,0);for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<d;++j)v[j]+=Q[i][j]*V[i*n+k];
    vectors.push_back(std::move(v));factors.push_back(std::sqrt(eigen[k]));
  }
  return std::make_shared<LowRankBasis>(std::move(D),std::move(vectors),std::move(factors));
}

// Antithetic pairs are the independent units. Include the sampled Gaussian
// energy: this control variate gives exactly constant log ratios for a matched
// Gaussian. Any invalid point invalidates the estimate; never truncate Q by
// silently deleting failures. Independent holdout uses a different seed.
inline Evidence evidence(const Target& target,const Vec& mean,const LowRankBasis& B,
                         std::size_t pairs,std::uint64_t seed) {
  RNG random(seed);double logdet=0;
  for(double x:B.diagonal)logdet+=std::log(x);
  for(double x:B.multipliers)logdet+=std::log(x);
  Evidence out;double average=0,m2=0,raw_mean=0,raw_m2=0;std::size_t raw_count=0;
  for(std::size_t k=0;k<pairs;++k){
    Vec e(mean.size());for(double& x:e)x=random.normal();
    const double gaussian=.5*inner(e,e)+logdet;const Vec offset=B.apply(e);double value=0;
    for(double sign:{-1.,1.})try{
      Vec q=mean;for(std::size_t j=0;j<q.size();++j)q[j]+=sign*offset[j];
      double U;Vec g;target.evaluate(q,U,g);finite(U,"variational potential");finite(g,"variational gradient");
      const double ratio=gaussian-U;value+=.5*ratio;
      const double delta=ratio-raw_mean;raw_mean+=delta/(++raw_count);raw_m2+=delta*(ratio-raw_mean);
    }catch(const NumericalError&){++out.invalid;}
    const double delta=value-average;average+=delta/(k+1);m2+=delta*(value-average);
  }
  out.pairs=pairs;if(!out.invalid){out.mean=average;out.mcse=pairs>1?std::sqrt(std::max(0.,m2)/(pairs*(pairs-1))):out.mcse;}
  if(!out.invalid&&raw_count>1)out.log_ratio_sd=std::sqrt(std::max(0.,raw_m2)/(raw_count-1));
  return out;
}

inline Evidence ensure_valid_evidence(const Target& target,const Vec& mean,
                                      std::shared_ptr<const LowRankBasis>& B,
                                      std::size_t pairs,std::uint64_t seed) {
  auto ev=evidence(target,mean,*B,pairs,seed);
  if(!ev.invalid)return ev;
  double u_c;Vec g_c;
  target.evaluate(mean,u_c,g_c);
  finite(u_c,"variational center potential");finite(g_c,"variational center gradient");
  if(mean.size()<=128){
    Vec msd=B->marginal_scales();
    bool coord_shrunk=false;
    for(std::size_t j=0;j<mean.size();++j){
      for(int step=0;step<12;++step){
        bool ok=true;
        for(double sgn:{-4.5,4.5}){
          Vec probe=mean;probe[j]+=sgn*msd[j];
          try{
            double u_p;Vec g_p;target.evaluate(probe,u_p,g_p);
            finite(u_p,"boundary probe potential");finite(g_p,"boundary probe gradient");
          }catch(const NumericalError&){ok=false;break;}
        }
        if(ok)break;
        msd[j]*=0.5;coord_shrunk=true;
      }
    }
    if(coord_shrunk){
      B=std::make_shared<LowRankBasis>(std::move(msd),std::vector<Vec>{},Vec{});
      ev=evidence(target,mean,*B,pairs,seed);
    }
  }
  for(int step=0;step<8&&ev.invalid;++step){
    Vec shrunk_D=B->diagonal;for(double& x:shrunk_D)x*=0.5;
    B=std::make_shared<LowRankBasis>(std::move(shrunk_D),B->directions,B->multipliers);
    ev=evidence(target,mean,*B,pairs,seed);
  }
  return ev;
}
} // namespace variational_detail

struct VariationalPilot {
  Vec mean,start,gradient;
  std::shared_ptr<const LowRankBasis> basis;
  std::shared_ptr<const LowRankBasis> geometry;
  variational_detail::Evidence training,holdout;
  std::size_t iterations=0,candidates=0,selected_iteration=0,invalid_candidates=0;
  std::size_t refinement_iterations=0;
  std::size_t paths=1,failed_paths=0,selected_path=0;
  std::size_t fit_evaluations=0;
  bool fitting_budget_exhausted=false,curvature_start=false;
};

// Experimental initializer only: draws from Q are discarded before retained
// sampling. This is NOT an assertion that Q approximates every posterior mode.
inline VariationalPilot variational_path(const Target& target,const Vec& initial,const Vec& units,
    RNG& random,std::size_t iterations=300,std::size_t history=8,std::size_t pairs=8,
    std::size_t refinement_iterations=400,std::size_t fit_budget=8000) {
  using namespace pilot_detail;using variational_detail::InverseSecants;
  require(initial.size()==units.size()&&!initial.empty(),"variational pilot dimension mismatch");
  require(pairs>0&&fit_budget>=1+2*pairs,"variational fitting budget cannot cover initial score");
  for(double x:units)require(std::isfinite(x)&&x>0,"invalid variational coordinate units");
  variational_detail::BudgetTarget work(target,fit_budget);
  const std::size_t lbfgs_limit=refinement_iterations?std::max<std::size_t>(1+2*pairs,(3*fit_budget)/5):fit_budget;
  InverseSecants inverse(initial.size(),history);auto current=evaluate(work,initial,units);
  VariationalPilot out;double radius=5;
  // Separate training and holdout randomness; do not repeatedly optimize the
  // held-out score. Fixed training normals make checkpoint comparisons paired.
  const auto seed=static_cast<std::uint64_t>(random.uniform()*0x1p52);
  {
    auto B=std::make_shared<LowRankBasis>(units,std::vector<Vec>{},Vec{});
    auto score=variational_detail::evidence(work,current.q,*B,pairs,seed);++out.candidates;
    if(!score.invalid){out.mean=current.q;out.basis=std::move(B);out.training=score;}
    else ++out.invalid_candidates;
  }
  try{for(std::size_t iteration=0;iteration<iterations&&work.used<lbfgs_limit;++iteration){
    Vec direction=inverse.apply(current.g);for(double& x:direction)x=-x;
    if(!(inner(current.g,direction)<0)){
      inverse=InverseSecants(initial.size(),history);
      direction=current.g;for(double& x:direction)x=-x;
      if(!(inner(current.g,direction)<0))break;
    }
    Evaluation next;
    if(!line_search(work,units,current,direction,next,radius)){
      if(inverse.steps.empty())break;
      inverse=InverseSecants(initial.size(),history);
      direction=current.g;for(double& x:direction)x=-x;
      if(!line_search(work,units,current,direction,next,radius))break;
    }
    Vec s(initial.size()),y(initial.size());
    for(std::size_t j=0;j<s.size();++j){s[j]=(next.q[j]-current.q[j])/units[j];y[j]=next.g[j]-current.g[j];}
    inverse.add(std::move(s),std::move(y));current=std::move(next);out.iterations=iteration+1;
    if(iteration<4||(iteration<40&&(iteration+1)%5==0)||(iteration+1)%15==0||iteration+1==iterations)try{
      auto B=inverse.factor(units);Vec mean=current.q;const auto shift=inverse.apply(current.g);
      for(std::size_t j=0;j<mean.size();++j)mean[j]-=units[j]*shift[j];
      auto score=variational_detail::evidence(work,mean,*B,pairs,seed);++out.candidates;
      if(score.invalid){++out.invalid_candidates;continue;}
      if(score.mean>out.training.mean){out.mean=std::move(mean);out.basis=std::move(B);out.training=score;out.selected_iteration=iteration+1;}
    }catch(const NumericalError&){++out.invalid_candidates;}
  }}catch(const variational_detail::BudgetExhausted&){out.fitting_budget_exhausted=true;}
  if(!out.basis){
    // Hard unconstrained support boundaries (e.g. data-dependent positivity) can invalidate unit-width
    // secant Gaussians even when `current.q` is strictly interior. Calibrate locally and shrink
    // boundary-adjacent coordinates individually before falling back to uniform radial shrinkage.
    variational_detail::BudgetTarget rescue(target,768);
    std::shared_ptr<const LowRankBasis> local_B;
    try{
      local_B=pilot_detail::matrix_free_basis(rescue,current.q,units,std::min<std::size_t>(initial.size(),24),4);
    }catch(const variational_detail::BudgetExhausted&){}
    catch(const NumericalError&){}
    if(!local_B)local_B=std::make_shared<LowRankBasis>(units,std::vector<Vec>{},Vec{});
    try{
      auto score0=variational_detail::evidence(rescue,current.q,*local_B,pairs,seed);++out.candidates;
      if(!score0.invalid){out.mean=current.q;out.basis=local_B;out.training=score0;}
      else ++out.invalid_candidates;
    }catch(const variational_detail::BudgetExhausted&){}
    catch(const NumericalError&){++out.invalid_candidates;}
    if(!out.basis&&initial.size()<=128&&rescue.available()){
      Vec msd=local_B->marginal_scales();
      bool coord_shrunk=false;
      for(std::size_t j=0;j<initial.size()&&rescue.available();++j){
        for(int step=0;step<10&&rescue.available();++step){
          bool ok=true;
          for(double sgn:{-3.5,3.5}){
            Vec probe=current.q;probe[j]+=sgn*msd[j];
            try{
              double u_p;Vec g_p;rescue.evaluate(probe,u_p,g_p);
              finite(u_p,"rescue coordinate potential");finite(g_p,"rescue coordinate gradient");
            }catch(const variational_detail::BudgetExhausted&){ok=true;break;}
            catch(const NumericalError&){ok=false;break;}
          }
          if(ok)break;
          msd[j]*=0.5;coord_shrunk=true;
        }
      }
      if(coord_shrunk)local_B=std::make_shared<LowRankBasis>(std::move(msd),std::vector<Vec>{},Vec{});
    }
    double shrink=1.0;
    for(int attempt=0;!out.basis&&attempt<10&&rescue.available();++attempt,shrink*=0.25){
      try{
        Vec shrunk_D=local_B->diagonal;for(double& x:shrunk_D)x*=shrink;
        auto cand_B=std::make_shared<LowRankBasis>(std::move(shrunk_D),local_B->directions,local_B->multipliers);
        auto score=variational_detail::evidence(rescue,current.q,*cand_B,pairs,seed);++out.candidates;
        if(!score.invalid){out.mean=current.q;out.basis=std::move(cand_B);out.training=score;break;}
        ++out.invalid_candidates;
      }catch(const variational_detail::BudgetExhausted&){break;}
      catch(const NumericalError&){++out.invalid_candidates;}
    }
    work.used+=rescue.used;
  }
  if(!out.basis)throw NumericalError("variational pilot found no finite Gaussian approximation");
  const bool exact_gaussian=(out.training.log_ratio_sd<=1e-8&&std::abs(out.training.mean)<1e9);
  if(refinement_iterations&&!exact_gaussian&&work.available()){
    const Vec original_mean=out.mean;const auto original_basis=out.basis;const auto original_training=out.training;
    variational_detail::GaussianObjective objective(work,out.mean,*out.basis,32,seed^0xa0761d6478bd642fULL);
    Vec unit(objective.dimension(),1);Evaluation at;bool initialized=false;
    InverseSecants metric(unit.size(),history);double radius=2;
    try{at=evaluate(objective,Vec(unit.size(),0),unit);initialized=true;
    for(std::size_t k=0;k<refinement_iterations;++k){
      Vec direction=metric.apply(at.g);for(double& x:direction)x=-x;
      if(!(inner(at.g,direction)<0))break;
      Evaluation next;
      if(!line_search(objective,unit,at,direction,next,radius)){
        if(metric.steps.empty())break;
        metric=InverseSecants(unit.size(),history);
        direction=at.g;for(double& x:direction)x=-x;
        if(!line_search(objective,unit,at,direction,next,radius))break;
      }
      Vec s(unit.size()),y(unit.size());for(std::size_t j=0;j<s.size();++j){s[j]=next.q[j]-at.q[j];y[j]=next.g[j]-at.g[j];}
      metric.add(std::move(s),std::move(y));at=std::move(next);out.refinement_iterations=k+1;
      if(inner(at.g,at.g)<1e-6)break;
    }}catch(const variational_detail::BudgetExhausted&){out.fitting_budget_exhausted=true;}
    catch(const NumericalError&){}
    if(initialized)try{
    const auto d=initial.size();Vec offset(at.q.begin(),at.q.begin()+d),scales(d);
    offset=out.basis->apply(offset);for(std::size_t j=0;j<d;++j){out.mean[j]+=offset[j];scales[j]=std::exp(at.q[d+j]);}
    double logdet=0;for(double x:out.basis->diagonal)logdet+=std::log(x);
    for(double x:out.basis->multipliers)logdet+=std::log(x);
    out.training.mean=-at.U+logdet+.5*d;
    // The path-selection MCSE is not the uncertainty of this optimized score.
    out.training.mcse=std::numeric_limits<double>::quiet_NaN();
    out.basis=variational_detail::residual_factor(*out.basis,scales);
    // This comparison is validation, not an untouched final audit. Reject
    // overfit refinements and keep a separate seed for the reported holdout.
    const auto validation_seed=seed^0xe7037ed1a0b428dbULL;
    PreparationPhaseScope validation(target,PreparationPhase::validation);
    const auto before=variational_detail::evidence(target,original_mean,*original_basis,32,validation_seed);
    const auto after=variational_detail::evidence(target,out.mean,*out.basis,32,validation_seed);
    if(after.invalid||!(after.mean>before.mean)){
      out.mean=original_mean;out.basis=original_basis;out.training=original_training;
    }
    }catch(const NumericalError&){
      out.mean=original_mean;out.basis=original_basis;out.training=original_training;
    }
  }
  out.fit_evaluations=work.used;
  {
    PreparationPhaseScope validation(target,PreparationPhase::validation);
    out.holdout=variational_detail::ensure_valid_evidence(target,out.mean,out.basis,32,seed^0x9e3779b97f4a7c15ULL);
    if(out.holdout.invalid)throw NumericalError("variational pilot has nonfinite held-out target evaluations");
    double U;target.evaluate(out.mean,U,out.gradient);finite(U,"variational center potential");finite(out.gradient,"variational center gradient");
  }
  {
    PreparationPhaseScope generation(target,PreparationPhase::start_generation);
    bool start_ok=false;
    for(int attempt=0;attempt<8&&!start_ok;++attempt){
      Vec e(initial.size());for(double& x:e)x=random.normal();
      out.start=out.basis->apply(e);
      for(std::size_t j=0;j<e.size();++j)out.start[j]+=out.mean[j];
      try{
        double U;Vec g;target.evaluate(out.start,U,g);
        finite(U,"variational starting potential");finite(g,"variational starting gradient");
        start_ok=true;
      }catch(const NumericalError&){}
    }
    if(!start_ok){
      out.start=out.mean;
      double U;Vec g;target.evaluate(out.start,U,g);
      finite(U,"variational starting potential");finite(g,"variational starting gradient");
    }
  }
  return out;
}

inline VariationalPilot variational_pilot(const Target& target,const Vec& initial,const Vec& units,
    RNG& random,std::size_t iterations=300,std::size_t history=8,std::size_t pairs=8,
    std::size_t refinements=400,std::size_t paths=2,std::size_t fit_budget=8000,
    std::size_t rank=16,std::size_t probes=8,bool first_valid=false,bool preserve_basin=false) {
  require(paths>0&&paths<=8,"variational path budget must lie in [1,8]");
  // first_valid (opt-in, --pilot-first-valid): later paths are fallbacks. They run only when every
  // earlier path failed, so the curvature basis and its audits are computed for the accepted path only.
  // preserve_basin keeps both primary scouts anchored at the chain's supplied initial vector so
  // dispersed multi-chain starts are not pulled to a shared origin before sampling begins.
  VariationalPilot best;std::size_t failed=0,attempted=0,total_fit=0;
  auto try_scout=[&](const Vec& start,std::size_t path_iterations,std::size_t label){
    ++attempted;
    try{
      auto candidate=variational_path(target,start,units,random,path_iterations,history,pairs,refinements,fit_budget);
      total_fit+=candidate.fit_evaluations;
      try{
        variational_detail::ExpectedEnergy expected(target,*candidate.basis);
        candidate.geometry=pilot_detail::matrix_free_basis(
            expected,candidate.mean,candidate.basis->marginal_scales(),rank,probes);
      }catch(const NumericalError&){
        candidate.geometry=candidate.basis;
      }
      // A noisy variational covariance can accumulate substantial radial error
      // in high dimensions. Audit the curvature-calibrated Gaussian as another
      // starting family instead of assuming the fitted scales are best.
      const auto comparison_seed=static_cast<std::uint64_t>(random.uniform()*0x1p52);
      PreparationPhaseScope validation(target,PreparationPhase::validation);
      auto fitted=variational_detail::evidence(target,candidate.mean,*candidate.basis,32,comparison_seed);
      const auto calibrated=(candidate.geometry==candidate.basis)
          ?fitted
          :variational_detail::evidence(target,candidate.mean,*candidate.geometry,32,comparison_seed);
      candidate.holdout=fitted;
      if(!calibrated.invalid&&(fitted.invalid||calibrated.mean>fitted.mean)){
        candidate.basis=candidate.geometry;candidate.holdout=calibrated;candidate.curvature_start=true;
      }
      if(candidate.holdout.invalid){
        candidate.holdout=variational_detail::ensure_valid_evidence(
            target,candidate.mean,candidate.basis,32,comparison_seed);
      }
      if(candidate.holdout.invalid||!std::isfinite(candidate.holdout.mean))
        throw NumericalError("both variational starting families failed validation");
      if(!best.basis||candidate.holdout.mean>best.holdout.mean){best=std::move(candidate);best.selected_path=label;}
    }catch(const NumericalError&){++failed;}
  };
  for(std::size_t k=0;k<paths;++k){
    Vec start=initial;
    const std::size_t path_iters=(k==0)?0:iterations;
    if(!preserve_basin){
      if(k==0)start.assign(initial.size(),0);
      else if(k>1){
        for(std::size_t j=0;j<start.size();++j)
          start[j]=(4*random.uniform()-2)*units[j];
      }
    }else if(k>1){
      for(std::size_t j=0;j<start.size();++j)
        start[j]=initial[j]+(0.5*random.uniform()-0.25)*units[j];
    }
    try_scout(start,path_iters,k);
    if(best.basis&&best.holdout.log_ratio_sd<1e-7&&std::abs(best.holdout.mean)<1e9){
      const Vec gw=best.basis->apply(best.gradient,true);
      if(std::sqrt(pilot_detail::inner(gw,gw))<1e-3)break;
    }
    if(best.basis&&first_valid)break;
  }
  if(!best.basis&&preserve_basin){
    try_scout(Vec(initial.size(),0),0,paths);
    if(!best.basis)try_scout(Vec(initial.size(),0),iterations,paths+1);
  }
  if(!best.basis)throw NumericalError("all variational initialization paths failed");
  best.paths=attempted;best.failed_paths=failed;best.fit_evaluations=total_fit;
  const auto audit_seed=static_cast<std::uint64_t>(random.uniform()*0x1p52);
  {PreparationPhaseScope validation(target,PreparationPhase::validation);
  best.holdout=variational_detail::ensure_valid_evidence(target,best.mean,best.basis,64,audit_seed);}
  if(best.holdout.invalid)throw NumericalError("selected variational family failed the final audit");
  // New draw after selection: candidate draws used during path construction
  // must not inadvertently become importance-resampled or duplicated starts.
  {
    PreparationPhaseScope generation(target,PreparationPhase::start_generation);
    bool start_ok=false;
    for(int attempt=0;attempt<8&&!start_ok;++attempt){
      Vec e(initial.size());for(double& x:e)x=random.normal();
      best.start=best.basis->apply(e);
      for(std::size_t j=0;j<e.size();++j)best.start[j]+=best.mean[j];
      try{
        double U;Vec g;target.evaluate(best.start,U,g);
        finite(U,"variational initial energy");finite(g,"variational initial score");
        start_ok=true;
      }catch(const NumericalError&){}
    }
    if(!start_ok){
      best.start=best.mean;
      double U;Vec g;target.evaluate(best.start,U,g);
      finite(U,"variational initial energy");finite(g,"variational initial score");
    }
  }
  return best;
}
} // namespace weftmc
