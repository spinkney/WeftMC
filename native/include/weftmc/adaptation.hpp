#pragma once
#include "core.hpp"
#include "warmup_pilot.hpp"
#include "variational_pilot.hpp"
#include "banded_pilot.hpp"
#include <iomanip>
#include <sstream>

namespace weftmc {

enum class Adaptation { none, step_size, diagonal, diagonal_fisher, pilot_only };
inline Adaptation parse_adaptation(const std::string& name) {
  if(name=="none")return Adaptation::none;
  if(name=="step-size")return Adaptation::step_size;
  if(name=="diag")return Adaptation::diagonal;
  if(name=="diag-fisher")return Adaptation::diagonal_fisher;
  if(name=="pilot-only")return Adaptation::pilot_only;
  throw std::invalid_argument("adaptation must be none, step-size, diag, diag-fisher, or pilot-only");
}

// Step-guard reference frequency (round 2 follow-up). max = v1 (largest whitened frequency); uturn = the step
// at which the expected endpoint U-turn statistic of the minimum tree wraps (see uturn_wrap_step).
enum class GuardReference{max,uturn};

struct AdaptationOptions {
  Adaptation method=Adaptation::none;
  double target=.9,min_step=1e-6,max_step=100;
  double t0=10,dual_gamma=.05,kappa=.75;
  double regularization=5,metric_blend=.5;
  bool local_pilot=true;
  bool variational_initialization=false;
  bool pilot_frame=false,geometry_diagnostics=false;
  std::size_t pilot_iterations=300;
  std::size_t pilot_rank=16,pilot_probes=8;
  std::size_t pilot_paths=2,pilot_refinements=400;
  bool matrix_free_pilot=false;
  // Opt-in banded-precision pilot geometry (variational pilot, pilot frame only). banded_pilot
  // uses it directly; select_pilot chooses diagonal, low-rank or banded by held-out residual force.
  bool banded_pilot=false,select_pilot=false;
  std::size_t pilot_bandwidth=1,pilot_border=0,pilot_select_points=32;
  std::size_t probe_steps=40,probe_draws=3;
  // Opt-in, discarded warmup only. Each recovery adds a geometry window and
  // an equally long validation window; the readiness threshold stays fixed.
  std::size_t recovery_windows=0,recovery_window=100;
  // Round-2 warmup track. Every field defaults to the base-r1 behaviour; each is a separate switch.
  // step_guard: h <= (2/omega_ref) sin(phase*2*pi/(2(min_size-1))), omega_ref = largest whitened
  //   frequency sqrt(lambda_max(B^T H(c) B)) at the pilot centre c (Lanczos, <= guard_krylov HVPs).
  bool step_guard=false;double guard_phase=.9;std::size_t guard_krylov=16;
  // guard_reference=uturn: bound = h_wrap sin(phase pi/N)/sin(pi/N), N = min_size-1, h_wrap the first return to
  //   >= 0 of S(h) = h sum_i U_{N-1}(1 - h^2 lambda_i/2) after its first negative excursion (no wrap: no bound).
  GuardReference guard_reference=GuardReference::max;
  bool root_cache=false;        // reuse the root U/gradient across warmup transitions and probe trees (exact)
  bool lean_brackets=false;     // initial bracket at the guard; no bracket/restart where B did not change
  bool pilot_first_valid=false; // variational pilot: later paths only as fallbacks
  bool refusal_flag=false;      // failed readiness: freeze current geometry, stabilise h, flag the chain
  bool allow_transient_metric=false; // diagonal metric without off-diagonal basis: adapt scales during drift windows
  void validate()const {
    require(std::isfinite(guard_phase)&&guard_phase>0&&guard_phase<=1,"step-guard phase must lie in (0,1] turns");
    require(guard_krylov>=1&&guard_krylov<=64,"step-guard Krylov steps must lie in [1,64]");
    require(!step_guard||method!=Adaptation::none,"--step-guard requires warmup adaptation");
    require(!refusal_flag||method==Adaptation::diagonal||method==Adaptation::diagonal_fisher||method==Adaptation::pilot_only,
            "--refusal-action freeze-flag requires geometry adaptation or pilot-only");
    require(!pilot_first_valid||(local_pilot&&variational_initialization),"--pilot-first-valid requires --geometry-pilot variational");
    require(std::isfinite(target)&&target>0&&target<1,"fidelity target must lie in (0,1)");
    require(std::isfinite(min_step)&&std::isfinite(max_step)&&min_step>0&&max_step>min_step,"invalid step-size bounds");
    require(std::isfinite(t0)&&t0>=0&&std::isfinite(dual_gamma)&&dual_gamma>0&&std::isfinite(kappa)&&kappa>.5&&kappa<=1,"invalid dual averaging parameters");
    require(std::isfinite(regularization)&&regularization>0,"metric regularization must be positive");
    require(std::isfinite(metric_blend)&&metric_blend>0&&metric_blend<=1,"metric blend must lie in (0,1]");
    require(probe_steps>=2&&probe_steps<=64&&probe_draws>=1&&probe_draws<=16,"invalid probe budget");
    require(recovery_windows<=8&&recovery_window>=20&&recovery_window<=10000,"invalid warmup recovery budget");
    require(!recovery_windows||(method==Adaptation::diagonal||method==Adaptation::diagonal_fisher||method==Adaptation::pilot_only),
            "warmup recovery requires geometry adaptation or pilot-only");
    require(pilot_iterations>=1&&pilot_iterations<=10000,"invalid localization pilot budget");
    require(pilot_rank<=128&&pilot_probes>=1&&pilot_probes<=64,"invalid matrix-free pilot budget");
    require(pilot_paths>0&&pilot_paths<=8&&pilot_refinements<=2000,"invalid variational pilot budget");
    require(!(pilot_frame||geometry_diagnostics)||(local_pilot&&(method==Adaptation::diagonal||method==Adaptation::diagonal_fisher||method==Adaptation::pilot_only)),
            "pilot frame/diagnostics require local-pilot geometry adaptation or pilot-only");
    require(method!=Adaptation::pilot_only||(pilot_frame&&local_pilot),
            "pilot-only requires --geometry-frame pilot and --geometry-pilot local");
    require(!(banded_pilot&&select_pilot),"choose banded or select pilot geometry, not both");
    require(!(banded_pilot||select_pilot)||(variational_initialization&&local_pilot&&pilot_frame&&
            (method==Adaptation::diagonal||method==Adaptation::diagonal_fisher||method==Adaptation::pilot_only)),
            "banded/select pilot geometry requires --geometry-pilot variational, --geometry-frame pilot and geometry adaptation");
    require(pilot_bandwidth>=1&&pilot_bandwidth<=16&&pilot_border<=64&&pilot_select_points>=8&&pilot_select_points<=1024,
            "invalid banded pilot budget");
  }
};

class GroupedDiagonalMoments {
  std::size_t count_=0;
  Vec mean_,m2_;
public:
  std::size_t count()const{return count_;}
  const Vec& mean()const{return mean_;}
  void add(const DiagonalMoments& tree) {
    require(!tree.mean.empty()&&tree.mean.size()==tree.variance.size(),"invalid grouped moments");
    finite(tree.mean,"group mean");finite(tree.variance,"group variance");
    for(double variance:tree.variance)require(variance>=0,"negative group variance");
    if(!count_){
      // The first group contributes only its within-tree variance. Computing
      // delta^2 * 0 can overflow even when both supplied moments are finite.
      mean_=tree.mean;m2_=tree.variance;++count_;return;
    }
    require(mean_.size()==tree.mean.size(),"grouped moment dimension changed");
    for(std::size_t j=0;j<mean_.size();++j){
      const long double delta=static_cast<long double>(tree.mean[j])-mean_[j];
      m2_[j]=static_cast<double>(m2_[j]+static_cast<long double>(tree.variance[j])+delta*delta*count_/(count_+1));
      mean_[j]=static_cast<double>(mean_[j]+delta/(count_+1));
    }
    finite(mean_,"accumulated mean");finite(m2_,"accumulated variance");++count_;
  }
  Vec variance()const {require(count_>0,"empty grouped moments");Vec v=m2_;for(double&x:v)x/=count_;return v;}
  void reset(){count_=0;mean_.clear();m2_.clear();}
};

// A necessary warmup readiness check, not a stationarity certificate. Compare
// halves in local reference/within-tree units, so sustained drift cannot inflate
// its own denominator through the between-transition variance being tested.
class GeometryWindow {
  GroupedDiagonalMoments first_,second_,within_;
public:
  GroupedDiagonalMoments positions,gradients;
  void add(const TreeMoments& tree,bool second_half) {
    positions.add(tree.position);gradients.add(tree.gradient);
    (second_half?second_:first_).add(tree.position);
    within_.add({tree.position.variance,Vec(tree.position.mean.size(),0)});
  }
  double drift(const Vec& reference_B,std::size_t expected)const {
    if(positions.count()<std::max<std::size_t>(2,(expected+1)/2)||!first_.count()||!second_.count())
      return std::numeric_limits<double>::infinity();
    const Vec gv=gradients.variance();double score=0;
    for(std::size_t j=0;j<reference_B.size();++j){
      const double within=std::sqrt(within_.mean()[j]);
      if(!(within>0))return std::numeric_limits<double>::infinity();
      const double position_scale=std::hypot(reference_B[j],within);
      const double gradient_scale=std::hypot(1/reference_B[j],std::sqrt(gv[j]));
      score=std::max(score,std::abs(first_.mean()[j]-second_.mean()[j])/position_scale);
      score=std::max(score,std::abs(gradients.mean()[j])/gradient_scale);
    }
    return score;
  }
  bool sufficient(std::size_t expected)const {
    return positions.count()>=std::max<std::size_t>(2,(expected+1)/2)&&first_.count()&&second_.count();
  }
  void reset(){positions.reset();gradients.reset();first_.reset();second_.reset();within_.reset();}
};

// Window endpoints are completed-transition counts, never tree/leaf counts.
struct WarmupSchedule {
  std::size_t initial=0,geometry_end=0,total=0;
  std::vector<std::size_t> boundaries;
  WarmupSchedule(std::size_t n,bool phased):total(n) {
    // Short step-size-only warmups keep their historical single phase. Longer
    // adaptive warmups use deterministic reassessment points and leave the
    // final 15% free of bracket probes for stabilization before freezing.
    if(!phased||n<20){initial=n;geometry_end=n;return;}
    initial=std::max<std::size_t>(1,n/10);
    geometry_end=n-std::max<std::size_t>(1,3*n/20);
    std::size_t cursor=initial,width=std::min<std::size_t>(50,geometry_end-cursor);
    while(cursor<geometry_end){
      std::size_t remaining=geometry_end-cursor;
      std::size_t take=remaining<3*width?remaining:width;
      cursor+=take;boundaries.push_back(cursor);width*=2;
    }
  }
  bool collect(std::size_t iteration)const{return iteration>initial&&iteration<=geometry_end;}
  bool boundary(std::size_t iteration)const{return std::find(boundaries.begin(),boundaries.end(),iteration)!=boundaries.end();}
};

class FidelityDualAveraging {
  AdaptationOptions config_;
  double mu_=0,error_=0,average_=0,current_=0,lower_=0,upper_=0;
  std::size_t count_=0;
public:
  explicit FidelityDualAveraging(AdaptationOptions config):config_(config){config_.validate();}
  void reset(double h,double upper) {
    lower_=std::log(config_.min_step);upper_=std::log(std::min(config_.max_step,upper));
    require(upper_>=lower_,"empty adaptation step bracket");
    current_=average_=std::clamp(std::log(h),lower_,upper_);
    mu_=current_+std::log(10.);error_=0;count_=0;
  }
  double update(double score) {
    require(std::isfinite(score)&&score>=0&&score<=1,"invalid fidelity observation");
    ++count_;const double eta=1./(count_+config_.t0);
    error_=(1-eta)*error_+eta*(config_.target-score);
    double next=std::clamp(mu_-std::sqrt(static_cast<double>(count_))*error_/config_.dual_gamma,lower_,upper_);
    // Bound each increase/decrease; a fidelity target is not a stability proof.
    current_=std::clamp(next,std::max(lower_,current_-std::log(2.)),std::min(upper_,current_+std::log(2.)));
    double weight=std::pow(static_cast<double>(count_),-config_.kappa);
    average_=(1-weight)*average_+weight*current_;
    return std::exp(current_);
  }
  double smoothed()const{return std::exp(average_);}
};

inline Vec adapted_diagonal(const GroupedDiagonalMoments& q,const GroupedDiagonalMoments& g,
                            const Vec& reference_B,const Vec& old_B,const AdaptationOptions& config) {
  Vec c=q.variance(),gradient;
  require(c.size()==reference_B.size()&&c.size()==old_B.size(),"metric adaptation dimension mismatch");
  if(config.method==Adaptation::diagonal_fisher){require(g.count()==q.count(),"position/gradient window mismatch");gradient=g.variance();}
  const double lambda=config.regularization/(q.count()+config.regularization);
  Vec B(c.size());
  for(std::size_t j=0;j<B.size();++j){
    const long double p0=static_cast<long double>(reference_B[j])*reference_B[j];
    const long double C=(1-lambda)*c[j]+lambda*p0;
    long double logP=std::log(C);
    if(config.method==Adaptation::diagonal_fisher){const long double G=(1-lambda)*gradient[j]+lambda/p0;logP=.5L*(logP-std::log(G));}
    const double blend=config.allow_transient_metric?std::max(config.metric_blend,.85):config.metric_blend;
    B[j]=static_cast<double>(std::exp((1-blend)*std::log(old_B[j])+.5L*blend*logP));
    require(std::isfinite(B[j])&&B[j]>0,"nonfinite adapted metric");
  }
  return B;
}

// Counts attempted evaluations, including failed bracket probes. Output-only
// transforms and the CLI's initial validity check are outside this counter.
class CountingTarget:public Target {
  const Target& target_;
public:
  mutable std::uint64_t evaluations=0;
  explicit CountingTarget(const Target& target):target_(target){}
  std::size_t dimension()const override{return target_.dimension();}
  std::uint64_t cache_revision()const override{return target_.cache_revision();}
  void evaluate(const Vec&q,double&U,Vec&g)const override{++evaluations;target_.evaluate(q,U,g);}
};

struct AdaptationEvent {
  std::size_t iteration=0;
  std::string kind,detail;
  double step_size=0,score=0;
  Vec B;
  std::uint64_t gradient_evaluations=0;
  Vec center{},precision_L{},pilot_b{};
};
// Declared randomized-hmc duration rule (Bou-Rabee, Definition 2.1 with the uniform law on
// [0,2/sqrt(m)]): T = 1/sqrt(m_hat), where m_hat = 1/lambda_max of the sample covariance
// of whitened positions z=B^{-1}q, i.e. T = sqrt(lambda_max(cov z)). For a Gaussian the
// smallest precision eigenvalue in the whitened frame is exactly 1/lambda_max(cov z).
// Deterministic power iteration on the centred draws; no RNG is consumed.
inline double whitened_duration_rule(const std::vector<Vec>& draws){
  require(draws.size()>=20,"randomized-hmc duration rule needs at least 20 stabilization-window draws");
  const std::size_t n=draws.size(),d=draws.front().size();
  Vec mean(d,0);for(const auto& z:draws){require(z.size()==d,"whitened draw dimension changed");for(std::size_t j=0;j<d;++j)mean[j]+=z[j]/n;}
  Vec v(d);for(std::size_t j=0;j<d;++j)v[j]=1+double(j)/(10.*d);
  double lambda=0;
  for(int iteration=0;iteration<5000;++iteration){
    Vec w(d,0);
    for(const auto& z:draws){double s=0;for(std::size_t j=0;j<d;++j)s+=(z[j]-mean[j])*v[j];for(std::size_t j=0;j<d;++j)w[j]+=s*(z[j]-mean[j]);}
    for(double& x:w)x/=static_cast<double>(n-1);
    const double next=dot(v,w)/dot(v,v),norm=std::sqrt(dot(w,w));
    require(std::isfinite(next)&&std::isfinite(norm)&&norm>0,"degenerate whitened warmup covariance");
    for(std::size_t j=0;j<d;++j)v[j]=w[j]/norm;
    const bool converged=iteration>10&&std::abs(next-lambda)<=1e-14*next;lambda=next;
    if(converged)break;
  }
  require(std::isfinite(lambda)&&lambda>0,"invalid whitened covariance eigenvalue");
  return std::sqrt(lambda);
}

// Step guard (opt-in). Largest eigenvalue of A = B^T H(c) B, H the Hessian of U at the pilot centre c,
// by Lanczos with full reorthogonalisation on central-difference Hessian-vector products
// (pilot_detail::hessian_product with unit scaling: 2 gradients each). k = min(d, K) steps, i.e. the full
// spectrum when d <= K and otherwise the largest Ritz value (a lower bound on lambda_max). The start
// vector is deterministic, so no random stream is consumed.
struct WhitenedSpectrum {double lambda_max=0;std::size_t steps=0;bool valid=false;std::string failure;};
inline WhitenedSpectrum whitened_lambda_max(const Target& target,const Vec& center,const Preconditioner& B,std::size_t K) {
  WhitenedSpectrum out;const std::size_t d=center.size(),k=std::min(d,K);
  require(d>0&&target.dimension()==d,"step-guard centre dimension mismatch");
  const Vec ones(d,1.);std::vector<Vec> V;Vec alpha,beta;
  Vec v(d);for(std::size_t j=0;j<d;++j)v[j]=1+double(j)/(10.*d);
  {const double norm=std::sqrt(dot(v,v));for(double& x:v)x/=norm;}
  for(std::size_t i=0;i<k;++i){
    Vec Hu;
    if(!pilot_detail::hessian_product(target,center,ones,B.apply(v),Hu)){out.failure="central-difference Hessian product failed";break;}
    Vec w=B.apply(Hu,true);const double a=dot(v,w);
    if(!std::isfinite(a)){out.failure="nonfinite Rayleigh quotient";break;}
    alpha.push_back(a);V.push_back(v);out.steps=i+1;
    for(int pass=0;pass<2;++pass)for(const auto& x:V){const double s=dot(w,x);for(std::size_t j=0;j<d;++j)w[j]-=s*x[j];}
    const double b=std::sqrt(dot(w,w));double scale=0;for(double x:alpha)scale=std::max(scale,std::abs(x));
    if(i+1==k||!std::isfinite(b)||!(b>1e-10*std::max(scale,1e-300)))break;
    beta.push_back(b);for(std::size_t j=0;j<d;++j)v[j]=w[j]/b;
  }
  const std::size_t m=alpha.size();
  if(!m){if(out.failure.empty())out.failure="no Lanczos step";return out;}
  Vec T(m*m,0),values,vectors;
  for(std::size_t i=0;i<m;++i){T[i*m+i]=alpha[i];if(i+1<m)T[i*m+i+1]=T[(i+1)*m+i]=beta[i];}
  pilot_detail::symmetric_eigen(std::move(T),m,values,vectors);
  out.lambda_max=*std::max_element(values.begin(),values.end());
  out.valid=std::isfinite(out.lambda_max)&&out.lambda_max>0;
  if(!out.valid&&out.failure.empty())out.failure="no positive whitened curvature";
  return out;
}
// h <= (2/omega) sin(phase*2*pi/(2(n_min-1))): the minimum tree (n_min states, n_min-1 leapfrog steps)
// advances a harmonic mode of whitened frequency omega by at most `phase` of a full turn.
inline double step_guard_bound(double omega,double phase_turns,std::size_t min_size) {
  require(std::isfinite(omega)&&omega>0&&min_size>=2,"invalid step-guard frequency or minimum tree size");
  const double pi=std::acos(-1.);
  return 2/omega*std::sin(phase_turns*2*pi/(2*double(min_size-1)));
}

// ---- step guard v2: "uturn" reference ----------------------------------------------------------------------
// The endpoint method tests (z_last - z_first).p_first >= 0 and (z_last - z_first).p_last >= 0 in the whitened
// frame (core.hpp local_good). For a Gaussian with whitened eigenvalues lambda_i and a stationary root, the
// leapfrog expectation of either statistic for an n-state tree (N = n-1 steps) is, to leading order,
//   S(h) = sum_i sin(N theta_i)/(omega_i cos(theta_i/2)) = h sum_i U_{N-1}(1 - h^2 lambda_i/2),
// theta_i = 2 asin(h omega_i/2), U the Chebyshev polynomial of the second kind (exact identity; lambda = 0 gives
// N h, lambda < 0 grows like sinh). The minimum tree "wraps" when S, after going negative, is >= 0 again.
inline std::uint64_t guard_probe_hash(std::uint64_t x){
  x+=0x9E3779B97F4A7C15ULL;std::uint64_t z=x;
  z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL;z=(z^(z>>27))*0x94D049BB133111EBULL;return z^(z>>31);
}
// Deterministic Rademacher probe (top bit of splitmix64(j)); consumes no chain randomness.
inline Vec guard_rademacher_probe(std::size_t d){
  Vec u(d);for(std::size_t j=0;j<d;++j)u[j]=(guard_probe_hash(j)>>63)?-1.:1.;return u;
}
inline double chebyshev_second_kind(std::size_t n,double x){
  double u0=1,u1=2*x;if(n==0)return u0;
  for(std::size_t i=1;i<n;++i){const double u2=2*x*u1-u0;u0=u1;u1=u2;}
  return u1;
}
// Spectral measure of A = B^T H(c) B used by the uturn reference: exact eigenvalues with unit weights when
// d <= dense_limit (d Hessian products on unit vectors), otherwise K-step Lanczos Ritz values with Gauss
// weights d*tau_k from the Rademacher probe (exact for the degree-(N-1) polynomial S when 2K-1 >= N-1).
struct UturnSpectrum {Vec lambda,weight;double lambda_max=0;std::size_t steps=0;bool dense=false,valid=false;std::string failure;};
constexpr std::size_t uturn_dense_limit=128;
inline UturnSpectrum uturn_spectrum(const Target& target,const Vec& center,const Preconditioner& B,std::size_t K,
                                    std::size_t dense_limit=uturn_dense_limit) {
  UturnSpectrum out;const std::size_t d=center.size();
  require(d>0&&target.dimension()==d,"step-guard centre dimension mismatch");
  const Vec ones(d,1.);
  if(d<=dense_limit){
    out.dense=true;Vec A(d*d,0);
    for(std::size_t j=0;j<d;++j){
      Vec e(d,0);e[j]=1;Vec Hu;
      if(!pilot_detail::hessian_product(target,center,ones,B.apply(e),Hu)){out.failure="central-difference Hessian product failed";return out;}
      const Vec col=B.apply(Hu,true);
      for(std::size_t i=0;i<d;++i){if(!std::isfinite(col[i])){out.failure="nonfinite whitened Hessian entry";return out;}A[i*d+j]=col[i];}
      out.steps=j+1;
    }
    for(std::size_t i=0;i<d;++i)for(std::size_t j=i+1;j<d;++j){const double m=.5*(A[i*d+j]+A[j*d+i]);A[i*d+j]=A[j*d+i]=m;}
    Vec values,vectors;pilot_detail::symmetric_eigen(std::move(A),d,values,vectors);
    out.lambda=values;out.weight.assign(d,1.);
  }else{
    const std::size_t k=std::min(d,K);std::vector<Vec> V;Vec alpha,beta;
    Vec v=guard_rademacher_probe(d);{const double norm=std::sqrt(dot(v,v));for(double& x:v)x/=norm;}
    for(std::size_t i=0;i<k;++i){
      Vec Hu;
      if(!pilot_detail::hessian_product(target,center,ones,B.apply(v),Hu)){out.failure="central-difference Hessian product failed";break;}
      Vec w=B.apply(Hu,true);const double a=dot(v,w);
      if(!std::isfinite(a)){out.failure="nonfinite Rayleigh quotient";break;}
      alpha.push_back(a);V.push_back(v);out.steps=i+1;
      for(int pass=0;pass<2;++pass)for(const auto& x:V){const double s=dot(w,x);for(std::size_t j=0;j<d;++j)w[j]-=s*x[j];}
      const double b=std::sqrt(dot(w,w));double scale=0;for(double x:alpha)scale=std::max(scale,std::abs(x));
      if(i+1==k||!std::isfinite(b)||!(b>1e-10*std::max(scale,1e-300)))break;
      beta.push_back(b);for(std::size_t j=0;j<d;++j)v[j]=w[j]/b;
    }
    const std::size_t m=alpha.size();
    if(!m){if(out.failure.empty())out.failure="no Lanczos step";return out;}
    Vec T(m*m,0),values,vectors;
    for(std::size_t i=0;i<m;++i){T[i*m+i]=alpha[i];if(i+1<m)T[i*m+i+1]=T[(i+1)*m+i]=beta[i];}
    pilot_detail::symmetric_eigen(std::move(T),m,values,vectors);
    out.lambda=values;out.weight.resize(m);
    for(std::size_t j=0;j<m;++j)out.weight[j]=double(d)*vectors[j]*vectors[j];  // first row of V: component 0 of Ritz vector j
  }
  out.lambda_max=*std::max_element(out.lambda.begin(),out.lambda.end());
  out.valid=std::isfinite(out.lambda_max);
  for(double x:out.lambda)if(!std::isfinite(x))out.valid=false;
  if(!out.valid&&out.failure.empty())out.failure="nonfinite whitened spectrum";
  return out;
}
inline double uturn_statistic(const Vec& lambda,const Vec& weight,double h,std::size_t min_size){
  const std::size_t N=min_size-1;double s=0;
  for(std::size_t i=0;i<lambda.size();++i)s+=weight[i]*chebyshev_second_kind(N-1,1-h*h*lambda[i]/2);
  return h*s;
}
struct UturnWrap {bool wraps=false;double h_negative=std::numeric_limits<double>::quiet_NaN();
  double h_wrap=std::numeric_limits<double>::infinity(),h_stability=std::numeric_limits<double>::infinity();};
// Scan 0 < h < 2/sqrt(lambda_max) on a 4096-point grid, refine each sign change by 60 bisections.
inline UturnWrap uturn_wrap_step(const Vec& lambda,const Vec& weight,double lambda_max,std::size_t min_size,std::size_t grid=4096){
  require(min_size>=3&&lambda.size()==weight.size()&&!lambda.empty(),"invalid uturn reference input");
  UturnWrap out;if(!(lambda_max>0))return out;
  out.h_stability=2/std::sqrt(lambda_max);
  auto S=[&](double h){return uturn_statistic(lambda,weight,h,min_size);};
  auto refine=[&](double a,double b,bool want_negative){
    for(int it=0;it<60;++it){const double m=.5*(a+b);if((S(m)<0)==want_negative)b=m;else a=m;}
    return b;};
  double previous=0;bool negative=false;
  for(std::size_t g=1;g<=grid;++g){
    const double h=out.h_stability*(double(g)/double(grid))*(1-1e-12);const double value=S(h);
    if(!negative&&value<0){negative=true;out.h_negative=refine(previous,h,true);}
    else if(negative&&value>=0){out.wraps=true;out.h_wrap=refine(previous,h,false);return out;}
    previous=h;
  }
  return out;
}
// Equivalent single mode: a single frequency omega wraps at h = (2/omega) sin(pi/N); its v1 bound is
// (2/omega) sin(phase pi/N), so the uturn bound is h_wrap sin(phase pi/N)/sin(pi/N).
inline double uturn_step_bound(double h_wrap,double phase_turns,std::size_t min_size){
  require(std::isfinite(h_wrap)&&h_wrap>0&&min_size>=3,"invalid uturn wrap step or minimum tree size");
  const double pi=std::acos(-1.),N=double(min_size-1);
  return h_wrap*std::sin(phase_turns*pi/N)/std::sin(pi/N);
}

struct AdaptiveResult {
  Result transition;
  // Root handed to the actual sampler transition after every initialization,
  // validation and bracketing action.  This is intentionally captured before
  // Sampler::draw can move it so handoff tests do not infer initialization
  // from the selected state.
  Vec transition_root;
  double step_size=0;
  double jittered_step_size=0; // Actual h of a jittered retained transition; 0 otherwise.
  std::uint64_t probe_gradients=0;
  bool adapting=false,metric_updated=false,rejected=false;
};

class WarmupSampler {
  CountingTarget target_;
  Options options_;
  Features features_;
  AdaptationOptions config_;
  WarmupSchedule schedule_;
  FidelityDualAveraging dual_;
  GeometryWindow window_;
  Vec reference_B_,scales_,basis_;
  std::shared_ptr<const MomentFrame> moment_frame_;
  RNG probe_rng_;
  // Dedicated, state-independent stream for retained-transition step jitter. It is never
  // consulted when step_jitter==0, so the main chain RNG and all output are unchanged.
  RNG jitter_rng_;
  // randomized-hmc: warm up with endpoint trees, switch to Algorithm 2.1 at freeze.
  bool randomized_final_=false,duration_auto_=false;std::vector<Vec> duration_draws_;
  std::unique_ptr<Sampler> sampler_;
  std::size_t iteration_=0;
  bool initialized_=false,finished_=false,failed_=false;
  std::size_t window_start_=0,window_end_=0,metric_updates_=0;
  std::vector<AdaptationEvent> events_;
  State last_selected_;bool has_last_=false;
  std::uint64_t rejections_=0;
  std::size_t recovery_attempts_=0,window_numerical_failures_=0,window_rejections_=0;
  // Round-2 warmup-track state; inert unless the corresponding option is set.
  Vec guard_center_;double guard_=std::numeric_limits<double>::infinity(),guard_omega_=0;
  bool guard_wraps_=false,guard_dense_=false;double guard_h_wrap_=std::numeric_limits<double>::infinity(),guard_lambda_max_=0;
  std::size_t guard_updates_=0,final_buffer_=0;
  bool flagged_=false,override_pending_=false;std::string flag_detail_;
  // Effective upper step bound: --max-step-size, tightened by the step guard when it is active.
  double max_step()const{return std::min(config_.max_step,guard_);}
  // Recompute the guard for the current B (after the pilot and after each accepted metric update).
  void update_guard(const char* when){
    if(!config_.step_guard)return;
    if(config_.guard_reference==GuardReference::uturn){update_guard_uturn(when);return;}
    const auto before=target_.evaluations;
    WhitenedSpectrum spectrum;std::string failure;
    try{
      Preconditioner B(target_.dimension(),options_.B,options_.basis);
      spectrum=whitened_lambda_max(target_,guard_center_,B,config_.guard_krylov);
      failure=spectrum.failure;
    }catch(const NumericalError& error){failure=error.what();spectrum.valid=false;}
    const auto used=target_.evaluations-before;
    std::ostringstream detail;detail<<std::setprecision(10)<<"when="<<when<<"; krylov_steps="<<spectrum.steps
      <<"; phase_turns="<<config_.guard_phase<<"; n_min="<<options_.min_size;
    if(spectrum.valid){
      guard_omega_=std::sqrt(spectrum.lambda_max);
      guard_=std::max(config_.min_step,step_guard_bound(guard_omega_,config_.guard_phase,options_.min_size));
      ++guard_updates_;
      detail<<"; lambda_max="<<spectrum.lambda_max<<"; omega_max="<<guard_omega_<<"; bound="<<guard_;
      if(!failure.empty())detail<<"; partial="<<failure;
      events_.push_back({iteration_,"step_guard",detail.str(),guard_,guard_omega_,{},used});
    }else{
      // Keep any earlier bound; a missing estimate never loosens a previous guard.
      detail<<"; failure="<<failure<<"; bound_kept="<<guard_;
      events_.push_back({iteration_,"step_guard_unavailable",detail.str(),guard_,0,{},used});
    }
  }
  // guard_reference=uturn: same scope and cadence as v1; only the reference changes. No wrap => no bound.
  void update_guard_uturn(const char* when){
    const auto before=target_.evaluations;
    UturnSpectrum spectrum;std::string failure;
    try{
      // Same factor as the integrator, including a banded pilot basis when one is in use.
      Preconditioner B(target_.dimension(),options_.B,options_.basis,options_.banded);
      spectrum=uturn_spectrum(target_,guard_center_,B,config_.guard_krylov);
      failure=spectrum.failure;
    }catch(const NumericalError& error){failure=error.what();spectrum.valid=false;}
    const auto used=target_.evaluations-before;
    std::ostringstream detail;detail<<std::setprecision(10)<<"when="<<when<<"; reference=uturn; spectrum="
      <<(spectrum.dense?"dense":"lanczos")<<"; products="<<spectrum.steps<<"; phase_turns="<<config_.guard_phase<<"; n_min="<<options_.min_size;
    if(spectrum.valid){
      const UturnWrap wrap=uturn_wrap_step(spectrum.lambda,spectrum.weight,spectrum.lambda_max,options_.min_size);
      const double pi=std::acos(-1.);
      guard_omega_=wrap.wraps?2*std::sin(pi/double(options_.min_size-1))/wrap.h_wrap:0;
      guard_=wrap.wraps?std::max(config_.min_step,uturn_step_bound(wrap.h_wrap,config_.guard_phase,options_.min_size))
                       :std::numeric_limits<double>::infinity();
      guard_wraps_=wrap.wraps;guard_h_wrap_=wrap.h_wrap;guard_lambda_max_=spectrum.lambda_max;guard_dense_=spectrum.dense;
      ++guard_updates_;
      detail<<"; lambda_max="<<spectrum.lambda_max<<"; h_stability="<<wrap.h_stability<<"; h_first_negative="<<wrap.h_negative
            <<"; wraps="<<wrap.wraps<<"; h_wrap="<<wrap.h_wrap<<"; omega_equivalent="<<guard_omega_<<"; bound="<<guard_;
      if(!failure.empty())detail<<"; partial="<<failure;
      events_.push_back({iteration_,"step_guard",detail.str(),guard_,guard_omega_,{},used});
    }else{
      detail<<"; failure="<<failure<<"; bound_kept="<<guard_;
      events_.push_back({iteration_,"step_guard_unavailable",detail.str(),guard_,0,{},used});
    }
  }
  // --refusal-action freeze-flag: B stays as it is (the last accepted window's geometry, or the pilot
  // geometry when no window was accepted); the step-size controller restarts from a bracket at the current
  // position and runs one final-buffer-length window with B fixed; the run then freezes with a flag.
  void override_readiness(const Vec& q,const std::string& reason,double drift){
    flagged_=true;override_pending_=true;
    const std::size_t width=std::max<std::size_t>(1,final_buffer_);
    schedule_.total=iteration_+width;
    window_.reset();window_start_=iteration_;window_end_=schedule_.total;
    window_numerical_failures_=window_rejections_=0;duration_draws_.clear();
    options_.step_size=std::min(dual_.smoothed(),max_step());
    flag_detail_="readiness_override; reason="+reason+"; geometry="+(metric_updates_?"last_accepted_window":"pilot")+
      "; metric_updates="+std::to_string(metric_updates_)+"; drift="+std::to_string(drift)+
      "; stabilization_transitions="+std::to_string(width)+"; new_warmup_end="+std::to_string(schedule_.total);
    events_.push_back({iteration_,"readiness_override",flag_detail_,options_.step_size,drift,options_.B,0});
    bracket(q,false);
  }

  std::string readiness_reason(double drift)const {
    if(window_rejections_||window_numerical_failures_>window_.positions.count())return "numerical_failure";
    if(!window_.sufficient(window_end_-window_start_))return "insufficient_transitions";
    if(!std::isfinite(drift))return "inadequate_geometry";
    if(drift>4)return "persistent_drift";
    if(adapts_geometry()&&!metric_updates_)return "no_stable_geometry_window";
    return "ready";
  }
  void recover(const Vec& q,const std::string& reason,double drift){
    ++recovery_attempts_;
    const auto width=config_.recovery_window;
    schedule_.geometry_end=iteration_+width;schedule_.boundaries.push_back(schedule_.geometry_end);
    schedule_.total=iteration_+2*width;
    window_.reset();window_start_=iteration_;window_end_=schedule_.geometry_end;
    window_numerical_failures_=window_rejections_=0;duration_draws_.clear();
    options_.step_size=std::min(dual_.smoothed(),max_step());
    if(reason=="numerical_failure")options_.step_size=std::max(config_.min_step,.5*options_.step_size);
    events_.push_back({iteration_,"recovery",reason+"; attempt="+std::to_string(recovery_attempts_)+
      "; maximum_attempts="+std::to_string(config_.recovery_windows)+"; extra_transitions="+std::to_string(2*width)+
      "; new_warmup_end="+std::to_string(schedule_.total),options_.step_size,drift,options_.B,0});
    bracket(q,false);
  }

  // Opt-in banded / automatic pilot geometry after the variational pilot. Curvature comes from
  // the same expected energy E_Q[U(q+e)] the low-rank pilot uses, at the variational mean. All
  // target evaluations go through target_, so they are charged to the pilot ledger; no chain
  // randomness is consumed.
  void banded_geometry(WarmupPilot& pilot,const LowRankBasis& family){
    const auto before=target_.evaluations;BandedPilotReport report;std::shared_ptr<const BandedBasis> banded;std::string failure="none";
    try{
      variational_detail::ExpectedEnergy expected(target_,family);
      banded=pilot_detail::banded_basis(expected,pilot.center,family.marginal_scales(),config_.pilot_bandwidth,config_.pilot_border,report);
    }catch(const NumericalError& error){failure=error.what();}
    events_.push_back({0,"banded_pilot",report.summary()+"; status="+(banded?"ok":"failed")+"; failure="+failure,
                       options_.step_size,report.shrinkage,{},target_.evaluations-before});
    std::string choice=banded?"banded":"low-rank";
    if(config_.select_pilot){
      const auto choice_before=target_.evaluations;
      const auto selected=choose_pilot_geometry(target_,pilot.center,pilot.gradient,family,pilot.basis,banded,config_.pilot_select_points);
      choice=selected.choice;
      events_.push_back({0,"geometry_choice",selected.summary(),options_.step_size,0,{},target_.evaluations-choice_before});
    }else if(!banded)
      events_.push_back({0,"geometry_choice","choice=low-rank; reason=banded_pilot_failed_fallback",options_.step_size,0,{},0});
    if(choice=="banded"){
      pilot.banded=std::move(banded);pilot.basis.reset();pilot.B=pilot.banded->marginal_scales();
      const Vec scaled=pilot.banded->apply(pilot.gradient,true);pilot.scaled_gradient=std::sqrt(dot(scaled,scaled));
    }else if(choice=="diag"){
      pilot.basis=std::make_shared<LowRankBasis>(pilot.basis->diagonal,std::vector<Vec>{},Vec{});pilot.B=pilot.basis->marginal_scales();
      const Vec scaled=pilot.basis->apply(pilot.gradient,true);pilot.scaled_gradient=std::sqrt(dot(scaled,scaled));
    }
  }
  void rebuild(){
    sampler_=std::make_unique<Sampler>(target_,options_,features_,moment_frame_,
      config_.pilot_frame&&bool(moment_frame_),config_.geometry_diagnostics&&bool(moment_frame_));
    // U and the gradient depend on q only, not on h or B, so the previous selection stays valid.
    if(config_.root_cache&&has_last_)sampler_->seed_cache(last_selected_);
    if(options_.max_depth!=sampler_->options().max_depth){
      options_.max_depth=sampler_->options().max_depth;
      events_.push_back({iteration_,"memory_depth","effective max_depth="+std::to_string(options_.max_depth),options_.step_size,0,{},0});
    }
  }
  void compose_metric(){
    options_.B=scales_;
    if(!basis_.empty()){
      options_.B=basis_;const auto d=scales_.size();
      for(std::size_t i=0;i<d;++i)for(std::size_t j=0;j<d;++j)options_.B[i*d+j]*=scales_[j];
    }
  }
  // A rejected warmup transition keeps q, with zero fidelity and no tree moments.
  Result rejected(const Vec& q,std::uint64_t attempted) {
    Result r;
    if(has_last_&&last_selected_.q==q)r.selected=last_selected_;
    else{r.selected.q=q;target_.evaluate(q,r.selected.U,r.selected.grad);++attempted;}
    r.diagnostics.energy_fidelity=0;r.diagnostics.all_energy_fidelity=0;
    r.diagnostics.gradient_evaluations=attempted;
    r.diagnostics.conditional_variance.assign(features_.weights.size(),std::numeric_limits<double>::quiet_NaN());
    if(config_.geometry_diagnostics){
      Vec missing(q.size(),std::numeric_limits<double>::quiet_NaN());
      r.moments.stein=missing;r.moments.residual_force_squared=missing[0];
      r.moments.pilot_position={missing,missing};r.moments.pilot_gradient={missing,missing};
    }
    return r;
  }
  // The initialization bracket is required; scheduled reassessment failures
  // keep the current step and let the remaining warmup continue.
  bool bracket(const Vec& q,bool required=true) {
    WEFTMC_OVH_PHASE(warmup_probe);
    double h=std::clamp(options_.step_size,config_.min_step,max_step());
    double high_fidelity=0,finite_upper=0,last_h=0,last_score=0;
    int direction=0;bool crossed=false;
    RNG common=probe_rng_;
    // --warmup-root-cache: every probe tree starts from q, so one evaluation of U and its gradient at q
    // serves them all (charged to the first candidate). The probe trees themselves are unchanged.
    State root_state;bool have_root=false;auto root_before=target_.evaluations;
    if(config_.root_cache){
      if(has_last_&&last_selected_.q==q){root_state=last_selected_;have_root=true;}
      else try{
        root_state.q=q;target_.evaluate(q,root_state.U,root_state.grad);
        finite(root_state.U,"probe root potential");finite(root_state.grad,"probe root gradient");
        have_root=root_state.grad.size()==q.size();
        if(have_root){last_selected_=root_state;has_last_=true;}
      }catch(const NumericalError&){have_root=false;}
    }
    for(std::size_t attempt=0;attempt<config_.probe_steps;++attempt){
      Options trial=options_;trial.step_size=h;Sampler probe(target_,trial,features_);
      RNG random=common;double score=0;std::string failure;
      auto before=attempt==0?root_before:target_.evaluations;
      try{
        for(std::size_t k=0;k<config_.probe_draws;++k){
          if(have_root)probe.seed_cache(root_state);
          auto r=probe.draw(q,random);score+=fidelity_observation(r.diagnostics)/config_.probe_draws;
          if(r.diagnostics.numerical_failures&&fidelity_observation(r.diagnostics)<config_.target)
            failure=r.diagnostics.first_failure;
        }
      }catch(const std::runtime_error& error){failure=error.what();score=0;}
      if(attempt==0)probe_rng_=random;
      events_.push_back({iteration_,"bracket",failure,h,score,{},target_.evaluations-before});
      if(last_h&&failure.empty()&&((h>last_h&&score>last_score+.05)||(h<last_h&&score<last_score-.05)))
        events_.push_back({iteration_,"nonmonotone","fidelity changed against the expected step-size direction",h,score,{},0});
      if(failure.empty())finite_upper=std::max(finite_upper,h);
      bool good=failure.empty()&&score>=config_.target;
      if(good)high_fidelity=h;
      if(!direction)direction=good?1:-1;
      else if((direction>0&&!good)||(direction<0&&good)){crossed=true;break;}
      double next=std::clamp(h*(direction>0?2.:.5),config_.min_step,max_step());
      if(next==h)break;
      last_h=h;last_score=score;h=next;
    }
    if(high_fidelity<=0){
      require(!required,"warmup could not find a finite high-fidelity step; lower --min-step-size or improve initialization");
      events_.push_back({iteration_,"bracket_failed","no finite high-fidelity step; keeping current step size",options_.step_size,0,{},0});
      options_.step_size=std::min(options_.step_size,max_step());
      dual_.reset(options_.step_size,max_step());rebuild();return false;
    }
    // Use max_step() as the dual-averaging ceiling so step size can grow smoothly
    // (+log(2) per transition max) after leaving a stiff initial transient.
    double upper=max_step();
    if(!crossed)events_.push_back({iteration_,"bracket_limit","target crossing not observed within bounds/probe budget",high_fidelity,0,{},0});
    options_.step_size=high_fidelity;dual_.reset(high_fidelity,upper);rebuild();
    return true;
  }
public:
  WarmupSampler(const Target& target,Options options,Features features,AdaptationOptions config,
                std::size_t warmup,std::uint64_t probe_seed=73129,std::uint64_t jitter_seed=0x6a09e667f3bcc909ULL)
    :target_(target),options_(std::move(options)),features_(std::move(features)),config_(config),
     schedule_(warmup,config.method!=Adaptation::none),
     dual_(config),probe_rng_(probe_seed),jitter_rng_(jitter_seed) {
    config_.validate();
    require(std::isfinite(options_.step_jitter)&&options_.step_jitter>=0&&options_.step_jitter<1,"step jitter must lie in [0,1)");
    if(options_.method==Method::randomized_hmc&&config_.method!=Adaptation::none){
      require(zero_constant_rates(options_.rates),"randomized-hmc (Algorithm 2.1) requires constant gamma=0");
      require(std::isfinite(options_.duration_mean)&&options_.duration_mean>=0,"invalid randomized-hmc duration");
      randomized_final_=true;duration_auto_=!(options_.duration_mean>0);options_.method=Method::endpoint;
    }
    if(config_.method!=Adaptation::none){
      require(warmup>0,"adaptation requires warmup > 0");
      require(options_.step_size>=config_.min_step&&options_.step_size<=config_.max_step,"initial step size outside adaptation bounds");
    }
    if(geometry_schedule()){
      require(warmup>=20,"diagonal adaptation needs at least 20 warmup transitions");
      if(options_.B.empty())options_.B.assign(target.dimension(),1);
      require(options_.B.size()==target.dimension(),"diagonal adaptation requires a diagonal initial B");
      reference_B_=scales_=options_.B;
    }
    final_buffer_=schedule_.total-schedule_.geometry_end;
    rebuild();
  }
  bool adapts_geometry()const{return config_.method==Adaptation::diagonal||config_.method==Adaptation::diagonal_fisher;}
  bool geometry_schedule()const{return adapts_geometry()||config_.method==Adaptation::pilot_only;}
  bool frozen()const{return config_.method==Adaptation::none||finished_;}
  const Options& options()const{return options_;}
  const Features& features()const{return features_;}
  const std::vector<AdaptationEvent>& events()const{return events_;}
  const WarmupSchedule& schedule()const{return schedule_;}
  std::uint64_t evaluations()const{return target_.evaluations;}
  std::uint64_t rejections()const{return rejections_;}
  std::size_t recovery_attempts()const{return recovery_attempts_;}
  bool flagged()const{return flagged_;}
  const std::string& flag_detail()const{return flag_detail_;}
  double step_guard()const{return guard_;}
  double guard_omega()const{return guard_omega_;}
  bool guard_wraps()const{return guard_wraps_;}
  double guard_h_wrap()const{return guard_h_wrap_;}
  double guard_lambda_max()const{return guard_lambda_max_;}
  bool guard_dense()const{return guard_dense_;}
  std::size_t guard_updates()const{return guard_updates_;}

  AdaptiveResult draw(const Vec& q,RNG& random) {
    WEFTMC_OVH(adaptation);
    require(!failed_,"warmup previously failed; construct a new warmup sampler");
    const auto before=target_.evaluations;
    AdaptiveResult out;out.adapting=!frozen();
    Vec root=q;
    if(out.adapting&&!initialized_){
      profiling::Scope initialization_phase(profiling::Phase::initialization);
      if(geometry_schedule()){
        window_start_=schedule_.initial;window_end_=schedule_.boundaries.front();
        if(config_.local_pilot){WEFTMC_OVH_PHASE(pilot_phase);WEFTMC_OVH(pilot);
          const auto pilot_before=target_.evaluations;
          WarmupPilot pilot;
          if(config_.variational_initialization){
            auto vp=variational_pilot(target_,q,reference_B_,random,config_.pilot_iterations,8,8,
              config_.pilot_refinements,config_.pilot_paths,8000,config_.pilot_rank,config_.pilot_probes,config_.pilot_first_valid);
            pilot.q=std::move(vp.start);pilot.center=std::move(vp.mean);pilot.gradient=std::move(vp.gradient);
            pilot.basis=std::move(vp.geometry);pilot.B=pilot.basis->marginal_scales();pilot.calibrated=true;
            pilot.iterations=vp.iterations;pilot.selected_checkpoint=vp.selected_iteration;pilot.reference_candidates=vp.candidates;
            pilot.scaled_gradient=std::sqrt(dot(pilot.basis->apply(pilot.gradient,true),pilot.basis->apply(pilot.gradient,true)));
            events_.push_back({0,"variational_evidence","train="+std::to_string(vp.training.mean)+
              "; train_mcse="+std::to_string(vp.training.mcse)+"; holdout_mcse="+std::to_string(vp.holdout.mcse)+
              "; invalid_candidates="+std::to_string(vp.invalid_candidates)+"; refinements="+std::to_string(vp.refinement_iterations)+
              "; paths="+std::to_string(vp.paths)+"; failed_paths="+std::to_string(vp.failed_paths)+
              "; selected_path="+std::to_string(vp.selected_path)+"; fit_evaluations="+std::to_string(vp.fit_evaluations)+
              "; curvature_start="+std::to_string(vp.curvature_start)+"; selected_path_budget_exhausted="+
              std::to_string(vp.fitting_budget_exhausted),options_.step_size,vp.holdout.mean,{},0});
            if(config_.banded_pilot||config_.select_pilot)banded_geometry(pilot,*vp.basis);
          }else pilot=warmup_pilot(target_,q,reference_B_,config_.pilot_iterations,
            config_.pilot_rank,config_.pilot_probes,config_.matrix_free_pilot);
          events_.push_back({0,"pilot",std::string(config_.variational_initialization?"variational limited-memory inverse secants; ":"gradient-central-difference; ")+
            (pilot.banded?"banded precision; ":pilot.dense_curvature?"dense Hessian; ":"matrix-free diagonal + low-rank; ")+
            "iterations="+std::to_string(pilot.iterations)+(config_.variational_initialization?"; variational mean; no stationarity claim":
              (pilot.localized?"; localized":"; finite fallback; localization unconfirmed"))+
            "; checkpoint="+std::to_string(pilot.selected_checkpoint)+"; reference_candidates="+std::to_string(pilot.reference_candidates),
            options_.step_size,pilot.scaled_gradient,pilot.B,target_.evaluations-pilot_before});
          require(pilot.calibrated,"pilot did not supply a finite reference");
          if(config_.pilot_frame||config_.geometry_diagnostics){
            const Vec& center=pilot.center.empty()?pilot.q:pilot.center;
            if(pilot.banded){
              moment_frame_=std::make_shared<MomentFrame>(center,Vec(q.size(),1),pilot.gradient,nullptr,pilot.banded);
              AdaptationEvent event{0,"pilot_geometry","B0=L^{-T}; banded precision P=L L^T; bandwidth="+std::to_string(pilot.banded->bandwidth)+
                "; border="+std::to_string(pilot.banded->border),options_.step_size,0,{},0};
              event.center=center;event.pilot_b=moment_frame_->b;events_.push_back(std::move(event));
            }else{
            moment_frame_=std::make_shared<MomentFrame>(center,pilot.basis?Vec(q.size(),1):pilot.full_B,pilot.gradient,pilot.basis);
            AdaptationEvent event{0,"pilot_geometry",pilot.basis?
              "B0=D(I+Q diag(beta-1) Q^T); rank="+std::to_string(pilot.basis->directions.size()):
              "H0=L L^T; B0=L^{-T}; row-major",options_.step_size,0,pilot.full_B,0};
            event.center=center;event.precision_L=pilot.precision_L;event.pilot_b=moment_frame_->b;events_.push_back(std::move(event));
            }
          }
          if(config_.step_guard)guard_center_=pilot.center.empty()?pilot.q:pilot.center;
          root=std::move(pilot.q);reference_B_=scales_=std::move(pilot.B);
          if(config_.pilot_frame){basis_=std::move(pilot.full_B);options_.basis=std::move(pilot.basis);options_.banded=std::move(pilot.banded);
            reference_B_.assign(root.size(),1);scales_=reference_B_;}
          compose_metric();rebuild();
        }
      }
      if(config_.step_guard){
        if(guard_center_.empty())guard_center_=root;
        update_guard("pilot");
        // --lean-brackets: with a guard, the initial bracket starts at the guard, not at --step-size.
        if(config_.lean_brackets&&std::isfinite(guard_))options_.step_size=std::clamp(guard_,config_.min_step,max_step());
      }
      bracket(root);initialized_=true;
    }
    out.step_size=options_.step_size;
    out.transition_root=root;
    // Numerical map failures are completed by reversible momentum reflections
    // inside the integrator, including after freeze. Other runtime failures in
    // a warmup transition keep q and contribute zero fidelity; retained
    // programming/configuration failures still propagate.
    const auto transition_before=target_.evaluations;
    if(!out.adapting&&options_.step_jitter>0){
      // h = h0*(1-A*u): a state-independent mixture of pi-invariant kernels.
      out.jittered_step_size=options_.step_size*(1-options_.step_jitter*jitter_rng_.uniform());
      sampler_->set_step_size(out.jittered_step_size);
    }
    try{
      out.transition=sampler_->draw(root,random,config_.geometry_diagnostics||
        (out.adapting&&geometry_schedule()&&iteration_+1>schedule_.initial));
      last_selected_=out.transition.selected;has_last_=true;
    }catch(const std::runtime_error& error){
      if(!out.adapting)throw;
      out.transition=rejected(root,target_.evaluations-transition_before);out.rejected=true;++rejections_;
      events_.push_back({iteration_+1,"rejected",error.what(),options_.step_size,0,{},out.transition.diagnostics.gradient_evaluations});
    }
    ++iteration_;
    if(out.adapting){
      const auto& r=out.transition;
      window_numerical_failures_+=r.diagnostics.numerical_failures;
      window_rejections_+=out.rejected;
      options_.step_size=dual_.update(fidelity_observation(r.diagnostics));
      // B is fixed after the last geometry boundary; whiten with the sampler that made r.
      if(randomized_final_&&duration_auto_&&!out.rejected&&iteration_>schedule_.geometry_end)
        duration_draws_.push_back(sampler_->integrator().whiten(r.selected.q));
      if(!out.rejected&&geometry_schedule()&&iteration_>schedule_.initial){
        {WEFTMC_OVH(moments);window_.add(r.moments,iteration_>window_start_+(window_end_-window_start_)/2);}
      }
      const bool lean=config_.lean_brackets;
      if(geometry_schedule()&&schedule_.boundary(iteration_)){
        const Vec& drift_ref=(config_.allow_transient_metric&&adapts_geometry())?scales_:reference_B_;
        const double drift=window_.drift(drift_ref,window_end_-window_start_);
        bool changed=false;
        const bool transient_ok=config_.allow_transient_metric&&iteration_<schedule_.geometry_end&&
                                window_.sufficient(window_end_-window_start_);
        if(!adapts_geometry()){
          if(!lean)options_.step_size=std::min(dual_.smoothed(),max_step());
          events_.push_back({iteration_,"metric_fixed","pilot-only; S=I; trees="+std::to_string(window_.positions.count()),options_.step_size,drift,options_.B,0});
        }else if(drift<=4||transient_ok){
          Vec next=adapted_diagonal(window_.positions,window_.gradients,reference_B_,scales_,config_);
          double expansion=1;
          // B_old^{-1} B_new = S_old^{-1} S_new in the fixed pilot basis.
          for(std::size_t j=0;j<next.size();++j)expansion=std::max(expansion,next[j]/scales_[j]);
          options_.step_size=std::clamp(dual_.smoothed()/expansion,config_.min_step,max_step());
          scales_=std::move(next);compose_metric();out.metric_updated=true;++metric_updates_;changed=true;
          events_.push_back({iteration_,"metric","trees="+std::to_string(window_.positions.count()),options_.step_size,drift,options_.B,0});
          if(config_.step_guard){
            guard_center_=window_.positions.mean();
            update_guard("metric");
            options_.step_size=std::min(options_.step_size,max_step());
          }
        }else{
          events_.push_back({iteration_,"metric_skipped","window drift or insufficient successful trees",options_.step_size,drift,options_.B,0});
          if(!lean)options_.step_size=std::min(dual_.smoothed(),max_step());
        }
        window_.reset();window_start_=iteration_;window_end_=schedule_.total;
        window_numerical_failures_=window_rejections_=0;
        for(auto end:schedule_.boundaries)if(end>iteration_){window_end_=end;break;}
        // --lean-brackets: only a changed B needs a new bracket and a controller restart.
        if(changed||!lean)bracket(r.selected.q,false);
      }else if(config_.method==Adaptation::step_size&&schedule_.boundary(iteration_)){
        if(config_.step_guard){guard_center_=r.selected.q;update_guard("boundary");}
        if(!lean){options_.step_size=std::min(dual_.smoothed(),max_step());bracket(r.selected.q,false);}
      }else if(iteration_==schedule_.initial&&geometry_schedule()){
        window_numerical_failures_=window_rejections_=0;
        if(!lean){options_.step_size=std::min(dual_.smoothed(),max_step());bracket(r.selected.q,false);}
      }else if(iteration_==schedule_.initial&&config_.method==Adaptation::step_size&&!schedule_.boundaries.empty()){
        if(!lean){options_.step_size=std::min(dual_.smoothed(),max_step());bracket(r.selected.q,false);}
      }
      if(iteration_==schedule_.total){
        bool recovered=false;
        if(geometry_schedule()&&!override_pending_){
          const Vec& drift_ref=(config_.allow_transient_metric&&adapts_geometry())?scales_:reference_B_;
          const double drift=window_.drift(drift_ref,window_end_-window_start_);
          const std::string reason=readiness_reason(drift);
          events_.push_back({iteration_,"readiness",reason+"; numerical_failures="+std::to_string(window_numerical_failures_)+
            "; rejected_transitions="+std::to_string(window_rejections_),options_.step_size,drift,options_.B,0});
          // Preserve the existing default readiness rule. Opting into recovery
          // also requires a final window free of numerical failures.
          if((adapts_geometry()&&!metric_updates_)||!(drift<=4)||(config_.recovery_windows&&reason!="ready")){
            if(recovery_attempts_<config_.recovery_windows){recover(r.selected.q,reason,drift);recovered=true;}
            else if(config_.refusal_flag){override_readiness(r.selected.q,reason,drift);recovered=true;}
            else{
              events_.push_back({iteration_,"recovery_exhausted",reason,options_.step_size,drift,options_.B,0});
              failed_=true;throw std::runtime_error("warmup has not settled; refusing to freeze geometry or begin retained sampling; reason="+
                reason+"; recovery budget exhausted; use longer warmup or improve initialization/scaling");
            }
          }
        }
        if(!recovered){
          options_.step_size=std::min(dual_.smoothed(),max_step());
          if(randomized_final_){
            options_.method=Method::randomized_hmc;
            if(duration_auto_){
              options_.duration_mean=whitened_duration_rule(duration_draws_);
              events_.push_back({iteration_,"duration_rule","T=sqrt(lambda_max(cov(B^-1 q))); draws="+std::to_string(duration_draws_.size())+
                "; law=Uniform(0,2T); J=floor(tau/h)+Bernoulli(1/2)",options_.step_size,options_.duration_mean,{},0});
            }
          }
          options_.allow_memory_depth_reduction=false;
          finished_=true;
          events_.push_back({iteration_,"frozen",flagged_?"flagged: "+flag_detail_:std::string(),options_.step_size,0,options_.B,0});
        }
      }
      rebuild();
    }
    out.probe_gradients=target_.evaluations-before-out.transition.diagnostics.gradient_evaluations;
    return out;
  }
};
} // namespace weftmc
