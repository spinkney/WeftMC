// Included inside Sampler. The explicit backend remains the trace reference.
// Each live block contains endpoint states, all-state construction statistics,
// and one proper-ancestor-corrected candidate summary. Complete both balanced
// siblings before consulting continuation, exactly as in the explicit backend.
struct StreamingNode {
  Sampler* owner;
  Leaf first,last;
  Node construction;
  TreeSummary candidates;
  long double root_generation=-std::numeric_limits<long double>::infinity();
  std::ptrdiff_t first_offset=0,last_offset=0;
  explicit StreamingNode(Sampler* sampler):owner(sampler){owner->streaming_live_.push_back(this);}
  StreamingNode(const StreamingNode&)=delete;
  StreamingNode& operator=(const StreamingNode&)=delete;
  ~StreamingNode(){auto& live=owner->streaming_live_;live.erase(std::find(live.begin(),live.end(),this));}
  static std::size_t leaf_bytes(const Leaf& leaf){return sizeof(double)*(leaf.state.q.capacity()+leaf.state.p.capacity()+leaf.state.grad.capacity()+leaf.z.capacity()+leaf.features.capacity());}
  std::size_t storage_bytes()const{return sizeof(*this)+leaf_bytes(first)+leaf_bytes(last)+
    sizeof(double)*(construction.mean.capacity()+construction.variance.capacity())+candidates.storage_bytes()-sizeof(TreeSummary);}
};
std::vector<StreamingNode*> streaming_live_;
std::size_t streaming_peak_=0;
bool streaming_collect_=false;
void streaming_note_workspace(){
  std::size_t bytes=streaming_live_.capacity()*sizeof(StreamingNode*);
  for(const auto* node:streaming_live_)bytes+=node->storage_bytes();
  streaming_peak_=std::max(streaming_peak_,bytes);
}
// A deliberately conservative allocation bound includes live endpoints,
// centered summaries, selected/cache states, transforms, feature/exploration
// temporaries, integration work and the one-slot tape. Geometry is added apart.
static long double streaming_workspace_bound(std::size_t d,std::size_t f,std::size_t depth){
  return (depth+4.L)*(12288.L+sizeof(double)*(48.L*d+12.L*f))+
    sizeof(double)*(64.L*d+16.L*f)+8192.L;
}
using StreamingPtr=std::unique_ptr<StreamingNode>;
StreamingPtr streaming_leaf(State state,std::ptrdiff_t offset){
  profiling::Scope timing(profiling::Phase::tree_summaries);
  auto node=std::make_unique<StreamingNode>(this);auto& n=node->construction;
  node->first_offset=node->last_offset=offset;
  node->first.z=integrator_.whiten(state.q);node->first.features=features_.evaluate(state.q);
  node->first.state=std::move(state);node->last=node->first;
  const auto& point=node->first.state;
  n.logmass=-point.energy();n.min_energy=n.max_energy=point.energy();
  n.mean=node->first.features;n.variance.assign(n.mean.size(),0);
  node->candidates=TreeSummary::leaf(point,streaming_collect_?point.q:Vec{0},streaming_collect_?point.grad:Vec{0},
    static_cast<std::size_t>(static_cast<std::ptrdiff_t>(integrator_.capacity())+offset));
  node->candidates.features=CenteredDiagonalSummary::point(node->first.features);
  try{
    Vec z,gz;
    if(streaming_collect_&&(whiten_moments_||stein_diagnostic_))moment_frame_->transform(point,z,gz);
    if(streaming_collect_&&whiten_moments_){node->candidates.position=CenteredDiagonalSummary::point(z);node->candidates.gradient=CenteredDiagonalSummary::point(gz);}
    if(streaming_collect_&&stein_diagnostic_){
      if(!whiten_moments_){node->candidates.pilot_position=CenteredDiagonalSummary::point(z);node->candidates.pilot_gradient=CenteredDiagonalSummary::point(gz);}
      const auto residuals=moment_frame_->exploration_features.evaluate(z,gz);
      const auto d=integrator_.dimension();auto& expectation=node->candidates.expectations;
      expectation.resize(d+residuals.size()+1);long double norm=0;
      for(std::size_t j=0;j<d;++j){
        expectation[j]=static_cast<long double>(z[j])*gz[j];
        const long double residual=static_cast<long double>(gz[j])-moment_frame_->b[j]-z[j];norm+=residual*residual;
      }
      for(std::size_t j=0;j<residuals.size();++j)expectation[d+j]=residuals[j];
      expectation.back()=norm/d;
    }
  }catch(const NumericalError& error){node->candidates.moment_failure=diagnostic_message(error.what());}
  if(offset==0)node->root_generation=0;
  streaming_note_workspace();return node;
}
StreamingPtr streaming_join(StreamingPtr left,StreamingPtr right,RNG& selection){
  profiling::Scope timing(profiling::Phase::tree_summaries);
  auto out=std::make_unique<StreamingNode>(this);
  const auto& l=left->construction;const auto& r=right->construction;auto& n=out->construction;
  out->first=left->first;out->last=right->last;
  out->first_offset=left->first_offset;out->last_offset=right->last_offset;
  n.size=l.size+r.size;n.logmass=logadd(l.logmass,r.logmass);
  n.min_energy=std::min(l.min_energy,r.min_energy);n.max_energy=std::max(l.max_energy,r.max_energy);
  const double el=l.min_energy-n.min_energy,er=r.min_energy-n.min_energy;
  n.relative_mass=logadd(l.relative_mass-el,r.relative_mass-er);
  n.relative_squared_mass=logadd(l.relative_squared_mass-2*el,r.relative_squared_mass-2*er);
  const double a=std::exp(l.relative_mass-el-n.relative_mass),b=std::exp(r.relative_mass-er-n.relative_mass);
  double max_growth=1;n.mean.resize(l.mean.size());n.variance.resize(l.mean.size());
  for(std::size_t j=0;j<n.mean.size();++j){
    const double delta=r.mean[j]-l.mean[j],pooled=a*l.variance[j]+b*r.variance[j];
    n.mean[j]=a*l.mean[j]+b*r.mean[j];n.variance[j]=pooled+a*b*delta*delta;
    if(options_.method==Method::soft_information&&features_.weights[j]>0)
      max_growth=std::max(max_growth,pooled>0?std::min(n.variance[j]/pooled,1e4):(n.variance[j]>0?1e4:1));
  }
  double edge_gain=0;
  if(options_.method==Method::soft_information||stein_diagnostic_){
    n.curvature=l.curvature;n.curvature.merge(r.curvature);
    const auto& first=left->last.state;const auto& last=right->first.state;
    Vec displacement=last.q,change=last.grad;
    for(std::size_t j=0;j<displacement.size();++j){displacement[j]-=first.q[j];change[j]-=first.grad[j];}
    displacement=integrator_.whiten(displacement);change=integrator_.whiten_gradient(change);
    const double ss=dot(displacement,displacement);
    if(ss>1e-24&&std::isfinite(ss)){
      edge_gain=std::sqrt(dot(change,change)/ss);const double rayleigh=dot(displacement,change)/ss;
      if(std::isfinite(rayleigh)&&std::isfinite(edge_gain))
        n.curvature.merge({1,rayleigh,rayleigh,edge_gain,options_.step_size*std::sqrt(std::max(0.,rayleigh))});
    }
  }
  if(options_.method==Method::soft_information){
    n.growth=max_growth;
    double penalty=std::max(0.,std::log(double(n.size))+n.relative_squared_mass-2*n.relative_mass);
    n.curvature_resolution=std::max({l.curvature_resolution,r.curvature_resolution,options_.step_size*std::sqrt(edge_gain)});
    if(n.curvature_resolution>2)penalty+=options_.power*std::log(n.curvature_resolution/2);
    if(n.size>=options_.min_size){
      const double ratio=std::min(n.growth/options_.threshold,1e4);
      const double t=ratio==0?-std::numeric_limits<double>::infinity():options_.power*std::log(ratio)-penalty;
      const double sigmoid=t>=0?1/(1+std::exp(-t)):std::exp(t)/(1+std::exp(t));
      n.probability=options_.probability_floor+(1-2*options_.probability_floor)*sigmoid;
    }
  }else{
    n.good=l.good&&r.good&&n.max_energy-n.min_energy<=options_.max_energy_span;
    if(n.good&&n.size>=options_.min_size){
      Vec delta=out->last.z;for(std::size_t j=0;j<delta.size();++j)delta[j]-=out->first.z[j];
      n.good=dot(delta,out->first.state.p)>=0&&dot(delta,out->last.state.p)>=0;
    }
  }
  // The newly joined block is terminal for now. Multiply EACH CHILD by its
  // own factor, preserving every proper ancestor and omitting this parent.
  auto factor=[&](const StreamingNode& child){
    if(child.construction.size==1)return 0.L;
    return options_.method==Method::soft_information?static_cast<long double>(std::log(child.construction.probability)):
      (child.construction.good?0.L:-std::numeric_limits<long double>::infinity());
  };
  const long double lf=factor(*left),rf=factor(*right);
  left->candidates.multiply_log_factor(lf);right->candidates.multiply_log_factor(rf);
  out->root_generation=std::isfinite(left->root_generation)?left->root_generation+lf:right->root_generation+rf;
  out->candidates=TreeSummary::join(left->candidates,right->candidates,selection.uniform());
  finite(n.variance,"feature variance");streaming_note_workspace();return out;
}
StreamingPtr streaming_complete(const State& boundary,std::ptrdiff_t offset,std::size_t depth,int direction,RNG& selection){
  if(depth==0){
    auto step=lazy_bath_?integrator_.step_slot(boundary,lazy_bath_->slot(integrator_.input_slot(boundary,direction)),direction):
      integrator_.step(boundary,*bath_,direction);
    gradients_+=step.gradient_evaluations;
    if(step.reflected){if(!numerical_failures_){first_failure_=std::move(step.failure);first_failed_position_=std::move(step.failed_position);}++numerical_failures_;}
    return streaming_leaf(std::move(step.state),offset+direction);
  }
  auto first=streaming_complete(boundary,offset,depth-1,direction,selection);
  const auto& endpoint=direction>0?first->last.state:first->first.state;
  const auto endoffset=direction>0?first->last_offset:first->first_offset;
  auto second=streaming_complete(endpoint,endoffset,depth-1,direction,selection);
  return direction>0?streaming_join(std::move(first),std::move(second),selection):streaming_join(std::move(second),std::move(first),selection);
}
Result transition_streaming(State root,const Vec* bath,LazyGaussianTape* lazy_bath,const Controls& control,bool collect_moments,std::size_t root_gradients){
  // A separate bottom-up categorical coupling. Its independent selection
  // stream cannot affect direction/stopping/noise. Explicit-tape comparisons
  // compare the candidate law; full traces belong to the explicit backend.
  RNG selection(static_cast<std::uint64_t>(std::ldexp(control.select_uniform,52)));
  bath_=bath;lazy_bath_=lazy_bath;gradients_=root_gradients;streaming_collect_=collect_moments;
  numerical_failures_=0;first_failure_.clear();first_failed_position_.clear();streaming_peak_=0;
  const double root_energy=root.energy();auto tree=streaming_leaf(std::move(root),0);std::size_t depth=0;
  for(std::size_t level=0;level<options_.max_depth;++level){
    const int direction=control.directions[level];require(direction==1||direction==-1,"directions must be +/-1");
    const auto& boundary=direction>0?tree->last.state:tree->first.state;
    const auto offset=direction>0?tree->last_offset:tree->first_offset;
    auto sibling=streaming_complete(boundary,offset,level,direction,selection);
    tree=direction>0?streaming_join(std::move(tree),std::move(sibling),selection):streaming_join(std::move(sibling),std::move(tree),selection);
    depth=level+1;if(depth==options_.max_depth)break;
    if(options_.method==Method::soft_information){const double u=control.stopping_uniforms[level];require(u>=0&&u<1,"stopping uniform must be in [0,1)");if(u>=tree->construction.probability)break;}
    else if(!tree->construction.good)break;
  }
  profiling::Scope timing(profiling::Phase::diagnostics);
  const auto& n=tree->construction;const auto& candidates=tree->candidates;
  require(!candidates.empty(),"empty streaming candidate support");
  require(std::isfinite(tree->root_generation),"original root lost from streaming conditional support");
  Result out;out.selected=candidates.representative;auto& dg=out.diagnostics;
  dg.depth=depth;dg.built_states=n.size;dg.eligible_states=candidates.support;dg.gradient_evaluations=gradients_;
  dg.numerical_failures=numerical_failures_;dg.first_failure=first_failure_;dg.first_failed_position=std::move(first_failed_position_);
  dg.selected_offset=static_cast<std::ptrdiff_t>(candidates.representative_index)-static_cast<std::ptrdiff_t>(integrator_.capacity());
  dg.selected_root=dg.selected_offset==0;dg.hit_max_depth=depth==options_.max_depth;
  dg.energy_span=n.max_energy-n.min_energy;dg.weight_ess=dg.transition_weight_ess=candidates.weight_ess();
  dg.root_probability=dg.tree_root_probability=candidates.probability(root_energy,tree->root_generation);
  dg.log_survival_span=options_.method==Method::soft_information?static_cast<double>(candidates.maximum_generation-candidates.minimum_generation):0;
  dg.log_generation_mass=candidates.log_mass(0);dg.log_energy_mass=candidates.log_mass(1);dg.log_squared_energy_mass=candidates.log_mass(2);
  const long double log_fidelity=candidates.log_fidelity();
  const long double log_all_fidelity=std::min(0.L,2*static_cast<long double>(n.relative_mass)-std::log(static_cast<long double>(n.size))-n.relative_squared_mass);
  dg.energy_fidelity=static_cast<double>(std::exp(log_fidelity));dg.all_energy_fidelity=static_cast<double>(std::exp(log_all_fidelity));
  dg.energy_bits=static_cast<double>(-log_fidelity/std::log(2.L));dg.all_energy_bits=static_cast<double>(-log_all_fidelity/std::log(2.L));
  dg.tree_entropy_bits=dg.candidate_entropy_bits=candidates.entropy_bits();dg.energy_kl_bits=candidates.energy_kl_bits();
  dg.conditional_variance=candidates.features.moments().variance;
  if(stein_diagnostic_){dg.curvature_edges=n.curvature.edges;dg.curvature_min=n.curvature.minimum;dg.curvature_max=n.curvature.maximum;
    dg.curvature_gain_max=n.curvature.gain;dg.curvature_resolution_max=n.curvature.resolution;}
  if(collect_moments){
    if(!candidates.moment_failure.empty())throw NumericalError(candidates.moment_failure);
    out.moments.position=candidates.position.moments();out.moments.gradient=candidates.gradient.moments();
    if(stein_diagnostic_){
      const auto d=integrator_.dimension();const auto& e=candidates.expectations;
      out.moments.stein.assign(e.begin(),e.begin()+d);out.moments.exploration.assign(e.begin()+d,e.end()-1);out.moments.residual_force_squared=e.back();
      out.moments.pilot_position=whiten_moments_?out.moments.position:candidates.pilot_position.moments();
      out.moments.pilot_gradient=whiten_moments_?out.moments.gradient:candidates.pilot_gradient.moments();
      finite(out.moments.stein,"tree position-gradient diagnostic");finite(out.moments.exploration,"tree exploration diagnostic");finite(out.moments.residual_force_squared,"tree residual force diagnostic");
    }
  }
  dg.frontier_bytes=streaming_peak_;dg.reservoir_bytes=lazy_bath?lazy_bath->storage_bytes():(bath?bath->capacity()*sizeof(double):0);
  // frontier_bytes records live block allocations. workspace_bytes includes a
  // conservative fixed allowance for transient vectors, cache, returned data,
  // and geometry; external caller-owned explicit tapes are charged as well.
  const auto d=integrator_.dimension(),f=features_.weights.size();
  dg.workspace_bytes=dg.frontier_bytes+dg.reservoir_bytes+static_cast<std::size_t>(sizeof(double)*(64.L*d+16.L*f))+execution_geometry_bytes()+
    first_failure_.capacity()+dg.first_failure.capacity()+dg.first_failed_position.capacity()*sizeof(double);
  profiling::record_workspace(dg.workspace_bytes);
  if(lazy_bath){dg.reservoir_slots=lazy_bath->generated_slots();dg.reservoir_normals=lazy_bath->generated_normals();}
  bath_=nullptr;lazy_bath_=nullptr;return out;
}
