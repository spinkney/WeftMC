#pragma once
#include "core.hpp"

namespace weftmc {

struct WarmupPilot {
  Vec q,B,gradient;
  Vec center; // Empty for the legacy point pilot; a variational start differs from its mean.
  Vec full_B,precision_L; // row-major: H0=L L^T, full_B=L^{-T}
  std::shared_ptr<const LowRankBasis> basis;
  std::shared_ptr<const BandedBasis> banded; // opt-in banded-precision pilot geometry (exclusive with basis)
  std::size_t iterations=0;
  std::size_t reference_candidates=0,selected_checkpoint=0;
  bool localized=false,dense_curvature=false,calibrated=false;
  double scaled_gradient=std::numeric_limits<double>::infinity();
};

// These routines are used only before discarded warmup transitions. They do
// not approximate posterior draws or modify a retained transition kernel.
namespace pilot_detail {
inline double inner(const Vec& a,const Vec& b) {
  long double s=0;for(std::size_t j=0;j<a.size();++j)s+=static_cast<long double>(a[j])*b[j];
  return static_cast<double>(s);
}
inline bool cholesky(const Vec& matrix,std::size_t d,Vec& L) {
  L.assign(d*d,0);
  for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<=i;++j){
    long double v=matrix[i*d+j];
    for(std::size_t k=0;k<j;++k)v-=static_cast<long double>(L[i*d+k])*L[j*d+k];
    if(i==j){if(!(v>0)||!std::isfinite(v))return false;L[i*d+j]=std::sqrt(v);}
    else L[i*d+j]=static_cast<double>(v/L[j*d+j]);
  }
  return true;
}
inline Vec solve(const Vec& L,Vec b) {
  const std::size_t d=b.size();
  for(std::size_t i=0;i<d;++i){for(std::size_t j=0;j<i;++j)b[i]-=L[i*d+j]*b[j];b[i]/=L[i*d+i];}
  for(std::size_t i=d;i-->0;){for(std::size_t j=i+1;j<d;++j)b[i]-=L[j*d+i]*b[j];b[i]/=L[i*d+i];}
  return b;
}
struct Evaluation { Vec q,g;double U=0; };
inline Evaluation evaluate(const Target& target,Vec q,const Vec& scale) {
  Evaluation e;e.q=std::move(q);target.evaluate(e.q,e.U,e.g);
  require(e.g.size()==scale.size(),"pilot gradient dimension mismatch");
  finite(e.U,"pilot potential");finite(e.g,"pilot gradient");
  for(std::size_t j=0;j<scale.size();++j)e.g[j]*=scale[j];
  finite(e.g,"scaled pilot gradient");return e;
}
inline bool line_search(const Target& target,const Vec& scale,const Evaluation& from,
                        Vec direction,Evaluation& next,double& radius) {
  double largest=0;for(double x:direction)largest=std::max(largest,std::abs(x));
  if(!std::isfinite(largest)||largest==0)return false;
  const double slope=inner(from.g,direction);
  if(!std::isfinite(slope)||slope>=0)return false;
  // Strong Wolfe search. Expanding tiny secant steps is essential after a
  // large transient gradient; Armijo backtracking alone can stall there.
  const double maximum=radius/largest;
  auto accept=[&](Evaluation candidate,double step){
    if(step*largest>=.8*radius)radius=std::min(1e100,2*radius);
    next=std::move(candidate);return true;
  };
  double step=std::min(1.,maximum),previous=0,previous_U=from.U;
  double low=0,high=0,low_U=from.U;bool zoom=false;
  Evaluation best;bool have_best=false;
  for(int trial=0;trial<60;++trial){
    Vec q=from.q;for(std::size_t j=0;j<q.size();++j)q[j]+=step*scale[j]*direction[j];
    if(q==from.q)break;
    Evaluation candidate;bool valid=false;
    try{candidate=evaluate(target,std::move(q),scale);valid=true;}
    catch(const NumericalError&){/* Failed trials count as pilot work. */}
    const double U=valid?candidate.U:std::numeric_limits<double>::infinity();
    const bool armijo=valid&&U<=from.U+1e-4*step*slope;
    if(armijo&&(!have_best||U<best.U)){best=candidate;have_best=true;}
    if(zoom){
      if(!armijo||U>=low_U)high=step;
      else{
        const double derivative=inner(candidate.g,direction);
        if(std::abs(derivative)<=-.9*slope)return accept(std::move(candidate),step);
        if(derivative*(high-low)>=0)high=low;
        low=step;low_U=U;
      }
      step=.5*low+.5*high;
    }else{
      if(!armijo||(trial>0&&U>=previous_U)){
        low=previous;low_U=previous_U;high=step;zoom=true;
      }else{
        const double derivative=inner(candidate.g,direction);
        if(std::abs(derivative)<=-.9*slope||step==maximum)return accept(std::move(candidate),step);
        if(derivative>=0){low=step;low_U=U;high=previous;zoom=true;}
        else{previous=step;previous_U=U;step=std::min(2*step,maximum);}
      }
      if(zoom)step=.5*low+.5*high;
    }
  }
  if(have_best){next=std::move(best);return true;}
  return false;
}

// Full curvature is confined to small targets. Large targets use bounded HVP
// probes below, never a loop of one gradient pair per coordinate.
inline bool curvature(const Target& target,const Evaluation& at,const Vec& scale,
                      Vec& diagonal,Vec& L) {
  const std::size_t d=scale.size();const bool dense=d<=96;
  require(dense,"full pilot curvature exceeds dense budget");
  Vec H(dense?d*d:d,0);diagonal.resize(d);L.clear();
  for(std::size_t j=0;j<d;++j){
    double delta=std::cbrt(std::numeric_limits<double>::epsilon())*
                 std::max(scale[j],std::abs(at.q[j]));
    bool success=false;
    for(int retry=0;retry<8;++retry,delta*=.5){
      Vec plus=at.q,minus=at.q;plus[j]+=delta;minus[j]-=delta;
      if(plus[j]==minus[j])break;
      try{
        auto p=evaluate(target,std::move(plus),scale),m=evaluate(target,std::move(minus),scale);
        for(std::size_t i=0;i<d;++i)if(dense||i==j){
          const double h=(p.g[i]-m.g[i])/(2*delta)*scale[j];
          if(dense)H[i*d+j]=h;else H[j]=h;
        }
        success=true;break;
      }catch(const NumericalError&){ }
    }
    if(!success)return false;
    diagonal[j]=dense?H[j*d+j]:H[j];
    if(!(diagonal[j]>0)||!std::isfinite(diagonal[j]))return false;
  }
  if(!dense)return true;
  for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<i;++j)
    H[i*d+j]=H[j*d+i]=.5*H[i*d+j]+.5*H[j*d+i];
  // Factor in correlation coordinates to avoid a unit-dependent ridge.
  Vec R=H;
  for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)
    R[i*d+j]/=std::sqrt(diagonal[i])*std::sqrt(diagonal[j]);
  if(!cholesky(R,d,L))return false;
  for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<=i;++j)L[i*d+j]*=std::sqrt(diagonal[i]);
  return true;
}
// Central-difference HVP in D coordinates. The number of evaluations is
// independent of d. Domain failures shrink the probe, not the retained kernel.
inline bool hessian_product(const Target& target,const Vec& q,const Vec& D,const Vec& v,Vec& product) {
  double largest=0;for(double x:v)largest=std::max(largest,std::abs(x));
  if(largest==0){product.assign(v.size(),0);return true;}
  double delta=std::cbrt(std::numeric_limits<double>::epsilon())/largest;
  for(int retry=0;retry<10;++retry,delta*=.5){
    Vec plus=q,minus=q;
    for(std::size_t j=0;j<q.size();++j){plus[j]+=delta*D[j]*v[j];minus[j]-=delta*D[j]*v[j];}
    if(plus==minus)return false;
    try{
      auto p=evaluate(target,std::move(plus),D),m=evaluate(target,std::move(minus),D);
      product.resize(q.size());
      for(std::size_t j=0;j<q.size();++j)product[j]=(p.g[j]-m.g[j])/(2*delta);
      finite(product,"pilot Hessian product");return true;
    }catch(const NumericalError&){ }
  }
  return false;
}

// Jacobi eigensystem for the small symmetric Krylov projection. Columns of V
// are orthonormal; this routine is never called on a d-by-d target matrix.
inline void symmetric_eigen(Vec A,std::size_t n,Vec& values,Vec& V) {
  V.assign(n*n,0);for(std::size_t i=0;i<n;++i)V[i*n+i]=1;
  for(std::size_t sweep=0;sweep<80;++sweep){
    double off=0,scale=0;for(std::size_t i=0;i<n;++i)scale=std::max(scale,std::abs(A[i*n+i]));
    for(std::size_t p=0;p<n;++p)for(std::size_t q=p+1;q<n;++q){
      const double apq=A[p*n+q];off=std::max(off,std::abs(apq));
      if(std::abs(apq)<=1e-14*std::max(scale,1e-100))continue;
      const double tau=(A[q*n+q]-A[p*n+p])/(2*apq);
      const double t=std::copysign(1.,tau)/(std::abs(tau)+std::hypot(1.,tau));
      const double c=1/std::hypot(1.,t),s=t*c;
      A[p*n+p]-=t*apq;A[q*n+q]+=t*apq;A[p*n+q]=A[q*n+p]=0;
      for(std::size_t k=0;k<n;++k){
        if(k!=p&&k!=q){const double x=A[k*n+p],y=A[k*n+q];
          A[k*n+p]=A[p*n+k]=c*x-s*y;A[k*n+q]=A[q*n+k]=s*x+c*y;}
        const double x=V[k*n+p],y=V[k*n+q];V[k*n+p]=c*x-s*y;V[k*n+q]=s*x+c*y;
      }
    }
    if(off<=1e-12*std::max(scale,1e-100))break;
  }
  values.resize(n);for(std::size_t j=0;j<n;++j)values[j]=A[j*n+j];
}

inline std::shared_ptr<const LowRankBasis> matrix_free_basis(const Target& target,const Vec& q,
    const Vec& initial_B,std::size_t rank,std::size_t probes) {
  const auto d=q.size();require(rank<=128&&probes>=1&&probes<=64,"invalid matrix-free pilot budget");
  Vec trial=initial_B,diagonal(d,0),rms(d,0),v(d),Hv;
  for(std::size_t j=0;j<d;++j)trial[j]=std::max(trial[j],std::abs(q[j]));
  auto at=evaluate(target,q,trial);
  RNG random(418913);std::size_t successful=0;
  for(std::size_t k=0;k<probes;++k){
    for(double& x:v)x=random.direction();
    if(!hessian_product(target,q,trial,v,Hv))continue;
    ++successful;
      for(std::size_t j=0;j<d;++j){diagonal[j]+=v[j]*Hv[j]/probes;rms[j]=std::hypot(rms[j],Hv[j]/std::sqrt(double(probes)));}
  }
  if(!successful)throw NumericalError("pilot checkpoint has no finite two-sided curvature probes");
  Vec D=initial_B;
  if(successful)for(std::size_t j=0;j<d;++j){
    // Per-coordinate calibration: no global eigenvalue or unit-scale floor.
    const double c=std::max(diagonal[j]*probes/successful,.1*rms[j]*std::sqrt(double(probes)/successful));
    // Score regularization vanishes at a stationary point. In an optimizer's
    // transient, nearly zero curvature with a nonzero score must not produce
    // an enormous covariance reference (e.g. saturated bounded coefficients).
    const double denominator=std::hypot(std::sqrt(std::max(0.,c)),at.g[j]);
    const double b=denominator>0?trial[j]/denominator:initial_B[j];
    if(std::isfinite(b)&&b>0)D[j]=b;
  }
  // Repeat diagonal probing after balancing units. Otherwise large-curvature
  // coordinates can swamp Hutchinson estimates in broad coordinates through
  // off-diagonal terms, wasting the low-rank budget on scale-estimation noise.
  Vec balanced_diagonal(d,0),balanced_rms(d,0);std::size_t balanced_successful=0;
  for(std::size_t k=0;k<probes;++k){
    for(double& x:v)x=random.direction();
    if(!hessian_product(target,q,D,v,Hv))continue;
    ++balanced_successful;
    for(std::size_t j=0;j<d;++j){balanced_diagonal[j]+=v[j]*Hv[j]/probes;
      balanced_rms[j]=std::hypot(balanced_rms[j],Hv[j]/std::sqrt(double(probes)));}
  }
  if(balanced_successful)for(std::size_t j=0;j<d;++j){
    const double c=std::max(balanced_diagonal[j]*probes/balanced_successful,
      .1*balanced_rms[j]*std::sqrt(double(probes)/balanced_successful));
    const double denominator=std::hypot(std::sqrt(std::max(0.,c)),D[j]*(at.g[j]/trial[j]));
    const double b=denominator>0?D[j]/denominator:D[j];
    if(std::isfinite(b)&&b>0)D[j]=b;
  }
  std::vector<Vec> Q,HQ;
  for(double& x:v)x=random.direction()/std::sqrt(double(d));
  for(std::size_t k=0;k<std::min(d,rank);++k){
    if(!hessian_product(target,q,D,v,Hv))break;
    for(std::size_t j=0;j<d;++j){const double score=D[j]*(at.g[j]/trial[j]);Hv[j]+=score*score*v[j];}
    Q.push_back(v);HQ.push_back(Hv);
    const double original_norm=std::sqrt(inner(Hv,Hv));
    for(int pass=0;pass<2;++pass)for(const auto& basis:Q){
      const double a=inner(basis,Hv);for(std::size_t j=0;j<d;++j)Hv[j]-=a*basis[j];}
    const double norm=std::sqrt(inner(Hv,Hv));
    if(!std::isfinite(norm)||norm<=1e-10*std::max(original_norm,1e-100))break;
    v=std::move(Hv);for(double& x:v)x/=norm;
  }
  const auto n=Q.size();Vec A(n*n),values,V;
  for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<n;++j)
    A[i*n+j]=.5*inner(Q[i],HQ[j])+.5*inner(Q[j],HQ[i]);
  symmetric_eigen(std::move(A),n,values,V);
  std::vector<Vec> directions;Vec multipliers;
  for(std::size_t k=0;k<n;++k){
    // Nonpositive curvature is not a covariance estimate. Keep the calibrated
    // diagonal in that direction and let discarded warmup learn residuals.
    if(!(values[k]>0)||!std::isfinite(values[k])||std::abs(std::log(values[k]))<.05)continue;
    Vec direction(d,0);
    for(std::size_t i=0;i<n;++i)for(std::size_t j=0;j<d;++j)direction[j]+=Q[i][j]*V[i*n+k];
    directions.push_back(std::move(direction));
    multipliers.push_back(1/std::sqrt(std::clamp(values[k],1e-8,1e8)));
  }
  return std::make_shared<LowRankBasis>(std::move(D),std::move(directions),std::move(multipliers));
}
} // namespace pilot_detail

inline WarmupPilot warmup_pilot(const Target& target,const Vec& q,const Vec& initial_B,
                               std::size_t max_iterations=300,std::size_t rank=16,
                               std::size_t probes=8,bool matrix_free=false) {
  using namespace pilot_detail;
  const std::size_t d=q.size();
  require(d>0&&initial_B.size()==d,"pilot requires diagonal scaling");
  for(double b:initial_B)require(std::isfinite(b)&&b>0,"invalid pilot scaling");
  auto current=evaluate(target,q,initial_B);
  // A finite but exponentially extreme random start can saturate constrained
  // transforms before quasi-Newton geometry becomes useful. Compare a single
  // deterministic central scout, requiring a two-sided finite neighborhood.
  // This is discarded initialization work; all evaluations are counted.
  if(q!=Vec(d,0))try{
    auto central=evaluate(target,Vec(d,0),initial_B);
    if(central.U<current.U){Vec plus(d),minus(d);
      for(std::size_t j=0;j<d;++j){plus[j]=1e-4*initial_B[j];minus[j]=-plus[j];}
      evaluate(target,std::move(plus),initial_B);evaluate(target,std::move(minus),initial_B);
      current=std::move(central);
    }
  }catch(const NumericalError&){ }
  WarmupPilot out;out.q=q;out.B=initial_B;
  std::vector<Evaluation> checkpoints{current};
  // BFGS for small problems, L-BFGS (12 pairs) above the dense budget. All
  // coordinates are in initial-B units; secants are not posterior moments.
  const bool dense=d<=96&&!matrix_free;Vec inverse;double radius=5;
  auto reset_inverse=[&]{inverse.assign(d*d,0);for(std::size_t j=0;j<d;++j)inverse[j*d+j]=1;};
  if(dense)reset_inverse();
  std::vector<Vec> steps,differences;Vec reciprocals;std::size_t stalled=0;
  for(std::size_t iteration=0;iteration<max_iterations;++iteration){
    Vec direction=current.g,alpha(steps.size());
    if(dense){
      std::fill(direction.begin(),direction.end(),0);
      for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)direction[i]+=inverse[i*d+j]*current.g[j];
    }else{
      for(std::size_t k=steps.size();k-->0;){alpha[k]=reciprocals[k]*inner(steps[k],direction);
        for(std::size_t j=0;j<d;++j)direction[j]-=alpha[k]*differences[k][j];}
      double scaling=1;
      if(!steps.empty())scaling=inner(steps.back(),differences.back())/inner(differences.back(),differences.back());
      for(double& x:direction)x*=scaling;
      for(std::size_t k=0;k<steps.size();++k){double beta=reciprocals[k]*inner(differences[k],direction);
        for(std::size_t j=0;j<d;++j)direction[j]+=steps[k][j]*(alpha[k]-beta);}
    }
    double decrement=inner(current.g,direction);
    double largest_gradient=0;for(double g:current.g)largest_gradient=std::max(largest_gradient,std::abs(g));
    if(largest_gradient==0)break;
    if(!std::isfinite(decrement)||decrement<1e-12){
      if(dense)reset_inverse();steps.clear();differences.clear();reciprocals.clear();direction=current.g;
    }
    for(double& x:direction)x=-x;
    Evaluation next;
    if(!line_search(target,initial_B,current,direction,next,radius)){
      // A secant direction can point outside hard support even when the score
      // points inward. Restart once with steepest descent before giving up.
      if(dense)reset_inverse();steps.clear();differences.clear();reciprocals.clear();
      direction=current.g;for(double& x:direction)x=-x;
      if(!line_search(target,initial_B,current,direction,next,radius))break;
    }
    Vec s(d),y(d);for(std::size_t j=0;j<d;++j){s[j]=(next.q[j]-current.q[j])/initial_B[j];y[j]=next.g[j]-current.g[j];}
    const double sy=inner(s,y),ss=inner(s,s),yy=inner(y,y);
    if(std::isfinite(sy)&&sy>1e-10*std::sqrt(ss)*std::sqrt(yy)){
      if(dense){
        Vec Hy(d,0);for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)Hy[i]+=inverse[i*d+j]*y[j];
        const double yHy=inner(y,Hy);
        for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)
          inverse[i*d+j]+=(1+yHy/sy)*(s[i]/sy)*s[j]-(s[i]/sy)*Hy[j]-Hy[i]*(s[j]/sy);
      }else{
        if(steps.size()==12){steps.erase(steps.begin());differences.erase(differences.begin());reciprocals.erase(reciprocals.begin());}
        steps.push_back(std::move(s));differences.push_back(std::move(y));reciprocals.push_back(1/sy);
      }
    }
    stalled=std::abs(next.U-current.U)<=1e-12*std::max(1.,std::abs(current.U))?stalled+1:0;
    current=std::move(next);out.iterations=iteration+1;
    if(((iteration+1)&iteration)==0)checkpoints.push_back(current);
    if(stalled>=3){
      if(largest_gradient<1e-5)break;
      if(dense)reset_inverse();steps.clear();differences.clear();reciprocals.clear();stalled=0;
    }
  }
  Vec diagonal,L;
  // Refine and verify with actual local curvature rather than trusting an
  // optimizer's stopping flag or its secant approximation.
  for(int refinement=0;dense&&refinement<12;++refinement){
    if(!curvature(target,current,initial_B,diagonal,L))break;
    Vec direction=current.g;
    if(L.empty())for(std::size_t j=0;j<d;++j)direction[j]/=diagonal[j];
    else direction=solve(L,direction);
    const double decrement=inner(current.g,direction);
    out.scaled_gradient=std::sqrt(std::max(0.,decrement));
    if(std::isfinite(decrement)&&decrement>=0&&decrement<=.01){
      for(std::size_t j=0;j<d;++j){
        double variance;
        if(L.empty())variance=1/diagonal[j];
        else{Vec unit(d,0);unit[j]=1;variance=solve(L,std::move(unit))[j];}
        out.B[j]=initial_B[j]*std::sqrt(variance);
      }
      if(!L.empty()){
        out.precision_L=L;out.full_B.assign(d*d,0);
        for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<=i;++j)
          out.precision_L[i*d+j]/=initial_B[i];
        // The Hessian above was formed in initial-B units. In physical
        // coordinates the covariance factor is D_initial * L_scaled^{-T}.
        for(std::size_t j=0;j<d;++j){
          Vec column(d,0);column[j]=1;
          for(std::size_t i=d;i-->0;){
            for(std::size_t k=i+1;k<d;++k)column[i]-=L[k*d+i]*column[k];
            column[i]/=L[i*d+i];out.full_B[i*d+j]=initial_B[i]*column[i];
          }
        }
        finite(out.full_B,"pilot full covariance factor");finite(out.precision_L,"pilot precision factor");
      }
      finite(out.B,"pilot covariance factor");out.localized=true;out.calibrated=true;out.dense_curvature=!L.empty();break;
    }
    for(double& x:direction)x=-x;
    Evaluation next;if(!line_search(target,initial_B,current,direction,next,radius))break;
    current=std::move(next);++out.iterations;
  }
  if(!out.calibrated){
    // An unconverged optimizer's last iterate may sit in a collapsed funnel.
    // Compare a bounded number of path checkpoints using -U + log|det B0|.
    // This local volume heuristic is initialization only, not posterior draws,
    // an ELBO guarantee, or evidence that a window is ready to learn moments.
    if(checkpoints.back().q!=current.q)checkpoints.push_back(current);
    double best=-std::numeric_limits<double>::infinity();Evaluation selected;
    for(std::size_t k=0;k<checkpoints.size();++k)try{
      auto basis=matrix_free_basis(target,checkpoints[k].q,initial_B,rank,probes);
      double score=-checkpoints[k].U;
      for(double x:basis->diagonal)score+=std::log(x);
      for(double x:basis->multipliers)score+=std::log(x);
      ++out.reference_candidates;
      if(std::isfinite(score)&&score>best){best=score;selected=checkpoints[k];out.basis=std::move(basis);out.selected_checkpoint=k;}
    }catch(const NumericalError&){ }
    if(!out.basis)throw NumericalError("pilot could not calibrate a finite interior checkpoint");
    // Logarithmic checkpoints can straddle the useful width of a funnel.
    // Refine locally with at most six finite midpoint candidates; this keeps
    // derivative work and vector storage bounded independently of dimension.
    Vec left=checkpoints[out.selected_checkpoint?out.selected_checkpoint-1:0].q;
    Vec right=checkpoints[std::min(out.selected_checkpoint+1,checkpoints.size()-1)].q;
    for(int refinement=0;refinement<3;++refinement){
      const Vec origin=selected.q;int side=0;
      for(int direction:{-1,1})try{
        const Vec& edge=direction<0?left:right;Vec midpoint(d);
        for(std::size_t j=0;j<d;++j)midpoint[j]=.5*origin[j]+.5*edge[j];
        if(midpoint==origin)continue;
        auto candidate=evaluate(target,std::move(midpoint),initial_B);
        auto basis=matrix_free_basis(target,candidate.q,initial_B,rank,probes);
        double score=-candidate.U;for(double x:basis->diagonal)score+=std::log(x);
        for(double x:basis->multipliers)score+=std::log(x);++out.reference_candidates;
        if(std::isfinite(score)&&score>best){best=score;selected=std::move(candidate);out.basis=std::move(basis);
          side=direction;out.selected_checkpoint=checkpoints.size()+2*refinement+(direction>0);}
      }catch(const NumericalError&){ }
      if(side<0)right=origin;else if(side>0)left=origin;
      else for(std::size_t j=0;j<d;++j){left[j]=.5*origin[j]+.5*left[j];right[j]=.5*origin[j]+.5*right[j];}
    }
    current=std::move(selected);
    out.gradient=current.g;for(std::size_t j=0;j<d;++j)out.gradient[j]/=initial_B[j];
    out.B=out.basis->marginal_scales();out.calibrated=true;
    const Vec scaled=out.basis->apply(out.gradient,true);
    out.scaled_gradient=std::sqrt(inner(scaled,scaled));out.localized=out.scaled_gradient<=.1;
  }
  out.gradient=current.g;
  for(std::size_t j=0;j<d;++j)out.gradient[j]/=initial_B[j];
  out.q=std::move(current.q);return out;
}
} // namespace weftmc
