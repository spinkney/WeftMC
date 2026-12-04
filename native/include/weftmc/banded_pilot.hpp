#pragma once
// Opt-in banded-precision pilot geometry and the automatic diagonal / low-rank / banded
// choice. Used only before discarded warmup transitions; no retained-kernel arithmetic
// lives here. See docs/manual.md, "Banded pilot geometry".
#include "variational_pilot.hpp"
#include <iomanip>
#include <optional>
#include <sstream>

namespace weftmc {

struct BandedPilotReport {
  std::size_t bandwidth=0,border=0,probes=0,failed_probes=0,diagonal_fallbacks=0;
  double shrinkage=0;          // interior off-diagonal shrinkage a in (1-a)*T_off + diag(T)
  double coupling_shrinkage=0; // border coupling shrinkage: C -> (1-beta) C
  double border_shrinkage=0;   // border-block off-diagonal shrinkage (only after beta=1)
  double max_asymmetry=0;      // max |T_ij - T_ji| / sqrt(T_ii T_jj) over the two colour estimates
  std::string summary()const {
    std::ostringstream out;out<<std::setprecision(6)<<"bandwidth="<<bandwidth<<"; border="<<border<<"; hvp_probes="<<probes
      <<"; failed_probes="<<failed_probes<<"; diagonal_fallbacks="<<diagonal_fallbacks<<"; shrinkage="<<shrinkage
      <<"; coupling_shrinkage="<<coupling_shrinkage<<"; border_shrinkage="<<border_shrinkage<<"; max_asymmetry="<<max_asymmetry;
    return out.str();
  }
};

namespace pilot_detail {
// Cholesky of a symmetric band stored like BandedBasis::band (sym[i*(b+1)+k] = M(i,i-k)).
// Returns false when the band is not numerically positive definite.
inline bool banded_cholesky(const Vec& sym,std::size_t n,std::size_t b,Vec& L) {
  const std::size_t w=b+1;require(sym.size()==n*w,"banded Cholesky storage mismatch");L.assign(n*w,0);
  for(std::size_t i=0;i<n;++i){
    const std::size_t first=i>b?i-b:0;
    for(std::size_t k=std::min(b,i)+1;k-->0;){       // columns j=i-k in increasing order
      const std::size_t j=i-k;long double v=sym[i*w+k];
      for(std::size_t p=first;p<j;++p)v-=static_cast<long double>(L[i*w+(i-p)])*L[j*w+(j-p)];
      if(k==0){if(!(v>0)||!std::isfinite(static_cast<double>(v)))return false;L[i*w]=std::sqrt(static_cast<double>(v));}
      else L[i*w+k]=static_cast<double>(v/L[j*w]);
    }
  }
  for(double x:L)if(!std::isfinite(x))return false;
  return true;
}

// Build B0 from symmetric curvature estimates in pilot units, Ht = D H D (D = units):
//   tband[i*(b+1)+k] = Ht(K+i,K+i-k) for the interior, A[m*K+l] = Ht(m,l) for the border,
//   C[m*n+i] = Ht(m,K+i) for border/interior coupling.
// Positive definiteness: nonpositive or nonfinite diagonals become the unit reference
// (their off-diagonals are dropped); interior off-diagonals are shrunk in correlation
// coordinates until the banded Cholesky succeeds (a=1 is the diagonal fallback); the border
// coupling is then shrunk until the Schur complement A - W W^T is positive definite.
inline std::shared_ptr<const BandedBasis> banded_factor(Vec tband,Vec A,Vec C,const Vec& units,
    std::size_t b,std::size_t K,BandedPilotReport& report) {
  const std::size_t d=units.size();require(K<d,"banded pilot border must leave an interior");
  const std::size_t n=d-K,w=b+1;
  require(b>=1&&n>b&&tband.size()==n*w&&A.size()==K*K&&C.size()==K*n,"banded pilot estimate shapes");
  for(double u:units)require(std::isfinite(u)&&u>0,"banded pilot units must be positive");
  report.bandwidth=b;report.border=K;
  for(double& x:tband)if(!std::isfinite(x))x=0;
  for(double& x:A)if(!std::isfinite(x))x=0;
  for(double& x:C)if(!std::isfinite(x))x=0;
  for(std::size_t i=0;i<n;++i)if(!(tband[i*w]>0)){
    tband[i*w]=1;++report.diagonal_fallbacks;
    for(std::size_t k=1;k<=b;++k){if(k<=i)tband[i*w+k]=0;if(i+k<n)tband[(i+k)*w+k]=0;}
    for(std::size_t m=0;m<K;++m)C[m*n+i]=0;
  }
  for(std::size_t m=0;m<K;++m)if(!(A[m*K+m]>0)){
    A[m*K+m]=1;++report.diagonal_fallbacks;
    for(std::size_t l=0;l<K;++l)if(l!=m)A[m*K+l]=A[l*K+m]=0;
    for(std::size_t i=0;i<n;++i)C[m*n+i]=0;
  }
  static constexpr double grid[]={0,1e-3,1e-2,.05,.1,.2,.5,1};
  Vec L;bool factored=false;
  for(double alpha:grid){
    Vec trial=tband;for(std::size_t i=0;i<n;++i)for(std::size_t k=1;k<=std::min(b,i);++k)trial[i*w+k]*=1-alpha;
    if(banded_cholesky(trial,n,b,L)){report.shrinkage=alpha;factored=true;break;}
  }
  require(factored,"banded pilot diagonal fallback failed"); // alpha=1 leaves a positive diagonal
  Vec W(K*n,0),LS;bool border_ok=K==0;
  for(std::size_t step=0;step<sizeof(grid)/sizeof(grid[0])&&!border_ok;++step){
    const double beta=grid[step];
    for(std::size_t m=0;m<K;++m){ // W(m,:) = L_T^{-1} ((1-beta) C(m,:))
      for(std::size_t i=0;i<n;++i){long double s=(1-beta)*C[m*n+i];
        for(std::size_t k=1;k<=std::min(b,i);++k)s-=static_cast<long double>(L[i*w+k])*W[m*n+i-k];
        W[m*n+i]=static_cast<double>(s/L[i*w]);}
    }
    Vec S=A;
    for(std::size_t m=0;m<K;++m)for(std::size_t l=0;l<K;++l){long double s=0;
      for(std::size_t i=0;i<n;++i)s+=static_cast<long double>(W[m*n+i])*W[l*n+i];S[m*K+l]-=static_cast<double>(s);}
    if(cholesky(S,K,LS)){report.coupling_shrinkage=beta;border_ok=true;}
  }
  if(!border_ok){ // beta=1 leaves W=0 and S=A: shrink the border block itself
    std::fill(W.begin(),W.end(),0.);report.coupling_shrinkage=1;
    for(double alpha:grid){Vec S=A;for(std::size_t m=0;m<K;++m)for(std::size_t l=0;l<K;++l)if(l!=m)S[m*K+l]*=1-alpha;
      if(cholesky(S,K,LS)){report.border_shrinkage=alpha;border_ok=true;break;}}
  }
  require(border_ok,"banded pilot border fallback failed");
  // Physical factor: P' = D'^{-1} Ht' D'^{-1} => L = D'^{-1} Lt (row scaling in factor order).
  for(std::size_t i=0;i<n;++i)for(std::size_t k=0;k<w;++k)L[i*w+k]/=units[K+i];
  for(std::size_t m=0;m<K;++m){for(std::size_t i=0;i<n;++i)W[m*n+i]/=units[m];for(std::size_t l=0;l<K;++l)LS[m*K+l]/=units[m];}
  for(std::size_t i=0;i<b&&i<n;++i)for(std::size_t k=i+1;k<w;++k)L[i*w+k]=0;
  return std::make_shared<BandedBasis>(K,b,std::move(L),std::move(W),std::move(LS));
}

// Recover the band (and border columns) of the Hessian at q from 2b+1 colouring HVPs and
// K unit HVPs, in pilot units. Colouring probes are zero on the border, so the interior
// band is not contaminated by border columns. Each HVP is a central difference of two
// gradients of `target` (all counted by the caller's counting target).
inline std::shared_ptr<const BandedBasis> banded_basis(const Target& target,const Vec& q,const Vec& units,
    std::size_t bandwidth,std::size_t K,BandedPilotReport& report) {
  const std::size_t d=q.size();
  require(units.size()==d&&K<d,"banded pilot dimension mismatch");
  const std::size_t n=d-K;require(n>=2,"banded pilot needs at least two interior coordinates");
  const std::size_t b=std::min<std::size_t>(std::max<std::size_t>(bandwidth,1),n-1),w=b+1,colours=2*b+1;
  report.bandwidth=b;report.border=K;
  std::vector<Vec> Y(colours),Ycol(K);Vec v(d),Hv;
  for(std::size_t c=0;c<colours;++c){
    std::fill(v.begin(),v.end(),0.);for(std::size_t i=c;i<n;i+=colours)v[K+i]=1;
    ++report.probes;if(!hessian_product(target,q,units,v,Hv)){++report.failed_probes;throw NumericalError("banded pilot colouring probe failed");}
    Y[c]=Hv;
  }
  for(std::size_t m=0;m<K;++m){
    std::fill(v.begin(),v.end(),0.);v[m]=1;
    ++report.probes;if(!hessian_product(target,q,units,v,Hv)){++report.failed_probes;throw NumericalError("banded pilot border probe failed");}
    Ycol[m]=Hv;
  }
  Vec tband(n*w,0),A(K*K,0),C(K*n,0);
  for(std::size_t i=0;i<n;++i)for(std::size_t k=0;k<=std::min(b,i);++k){
    const std::size_t j=i-k;const double from_row=Y[j%colours][K+i],from_column=Y[i%colours][K+j];
    tband[i*w+k]=k==0?from_row:.5*from_row+.5*from_column;
    if(k>0){const double scale=std::sqrt(std::abs(Y[i%colours][K+i]*Y[j%colours][K+j]));
      if(scale>0&&std::isfinite(scale))report.max_asymmetry=std::max(report.max_asymmetry,std::abs(from_row-from_column)/scale);}
  }
  for(std::size_t m=0;m<K;++m){
    for(std::size_t l=0;l<K;++l)A[m*K+l]=.5*Ycol[m][l]+.5*Ycol[l][m];
    for(std::size_t i=0;i<n;++i)C[m*n+i]=Ycol[m][K+i];
  }
  return banded_factor(std::move(tband),std::move(A),std::move(C),units,b,K,report);
}
} // namespace pilot_detail

// The manual's residual-force statistic at one point: ||B0^T(g-g_c) - B0^{-1}(q-c)||^2/d,
// i.e. ||g_z-b-z||^2/d with z=B0^{-1}(q-c), g_z=B0^T g and b=B0^T g_c. Zero for every q when
// B0 B0^T is the inverse Hessian of a Gaussian target.
inline double residual_force_squared(const Preconditioner& B0,const Vec& q,const Vec& g,const Vec& center,const Vec& center_gradient) {
  const std::size_t d=q.size();require(g.size()==d&&center.size()==d&&center_gradient.size()==d,"residual force dimension mismatch");
  Vec dq(d),dg(d);for(std::size_t j=0;j<d;++j){dq[j]=q[j]-center[j];dg[j]=g[j]-center_gradient[j];}
  const Vec gz=B0.apply(dg,true),z=B0.apply(dq,false,true);
  long double s=0;for(std::size_t j=0;j<d;++j){const long double r=static_cast<long double>(gz[j])-z[j];s+=r*r;}
  return static_cast<double>(s/static_cast<long double>(d));
}

struct PilotGeometryChoice {
  std::string choice="low-rank",reason;
  double diagonal=std::numeric_limits<double>::infinity(),low_rank=std::numeric_limits<double>::infinity(),
         banded=std::numeric_limits<double>::infinity();
  std::size_t points=0,valid=0;
  std::string summary()const {
    std::ostringstream out;out<<std::setprecision(8)<<"choice="<<choice<<"; score_diag="<<diagonal<<"; score_lowrank="<<low_rank
      <<"; score_banded="<<banded<<"; holdout_points="<<points<<"; valid_points="<<valid<<"; reason="<<reason;
    return out.str();
  }
};

// Automatic diagonal / low-rank / banded choice. Held-out points q_i = c + B_Q e_i come from
// the selected variational family Q with a dedicated fixed-seed stream (no chain randomness
// is consumed); each costs one target gradient. The diagonal candidate is D of the low-rank
// basis. argmin of the mean residual force wins; exact ties prefer diagonal, then low-rank.
inline PilotGeometryChoice choose_pilot_geometry(const Target& target,const Vec& center,const Vec& center_gradient,
    const LowRankBasis& family,const std::shared_ptr<const LowRankBasis>& low_rank,
    const std::shared_ptr<const BandedBasis>& banded,std::size_t points=32,std::uint64_t seed=0x2545f4914f6cdd1dULL) {
  const std::size_t d=center.size();PilotGeometryChoice out;out.points=points;
  require(points>=2&&low_rank&&low_rank->diagonal.size()==d&&family.diagonal.size()==d,"invalid geometry choice inputs");
  const Preconditioner diagonal_frame(d,Vec(d,1),std::make_shared<LowRankBasis>(low_rank->diagonal,std::vector<Vec>{},Vec{}));
  const Preconditioner low_rank_frame(d,Vec(d,1),low_rank);
  std::optional<Preconditioner> banded_frame;if(banded)banded_frame.emplace(d,Vec(d,1),nullptr,banded);
  RNG random(seed);long double diagonal=0,low=0,band=0;
  for(std::size_t k=0;k<points;++k){
    Vec e(d);for(double& x:e)x=random.normal();
    Vec q=family.apply(std::move(e));for(std::size_t j=0;j<d;++j)q[j]+=center[j];
    double U;Vec g;
    try{target.evaluate(q,U,g);finite(U,"held-out potential");finite(g,"held-out gradient");}
    catch(const NumericalError&){continue;}
    ++out.valid;
    diagonal+=residual_force_squared(diagonal_frame,q,g,center,center_gradient);
    low+=residual_force_squared(low_rank_frame,q,g,center,center_gradient);
    if(banded_frame)band+=residual_force_squared(*banded_frame,q,g,center,center_gradient);
  }
  if(2*out.valid<points){out.choice="low-rank";out.reason="too_few_valid_points_keep_low_rank";return out;}
  out.diagonal=static_cast<double>(diagonal/out.valid);out.low_rank=static_cast<double>(low/out.valid);
  if(banded_frame)out.banded=static_cast<double>(band/out.valid);
  double best=out.diagonal;out.choice="diag";
  if(out.low_rank<best){best=out.low_rank;out.choice="low-rank";}
  if(out.banded<best){best=out.banded;out.choice="banded";}
  out.reason=banded_frame?"argmin_heldout_residual_force":"argmin_heldout_residual_force_banded_unavailable";
  return out;
}
} // namespace weftmc
