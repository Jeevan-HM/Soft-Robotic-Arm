"""Prepare native slide evidence from the frozen random-reference audit."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'rl_tracking/runs/random-references-2026-10-27'
s=json.loads((RUN/'summary.json').read_text())
r=json.loads((RUN/'results.json').read_text())
policy=ROOT/'rl_tracking/runs/tip-cem-seed7/policy.json'
assert hashlib.sha256(policy.read_bytes()).hexdigest()==s['frozen_policy_sha256']==r['frozen_policy_sha256']
assert s['no_new_test_training_or_selection'] and s['unique_paths']==24 and s['scenarios']==48 and s['episodes']==192
assert len(r['results'])==192
for key,c in s['controllers'].items():
    assert c['episodes']==48 and c['completed_episodes']==48 and c['faults']==0
    assert c['bound_violations']==c['slew_violations']==0
names={'learned':'Learned policy','initial':'Initial preview policy','pid':'Cartesian PID','neutral':'Neutral hold'}
colors={'learned':'#8C1D40','initial':'#FFC627','pid':'#747474','neutral':'#191919'}
family_keys=['random_multisine','irregular_waypoints']
plot_series=[]
for k in ['pid','initial','learned','neutral']:
    plot_series.append({'name':names[k],'values':[s['by_family'][f]['controllers'][k]['mean_trial_rmse_mm'] for f in family_keys]+[s['controllers'][k]['mean_trial_rmse_mm']],'color':colors[k]})
case='irregular_waypoints-01-randomized'
assert case in s['illustrative_scenarios_fixed_before_evaluation']
traces={k:np.load(RUN/'traces'/f'{case}-{k}.npz')['trace'] for k in ['learned','pid']}
t=traces['learned'];idx=np.unique(np.r_[np.arange(0,len(t),5),len(t)-1])
assert t.shape==(3000,20)
for k,v in traces.items():
    assert np.allclose(v[:,0],t[:,0]) and np.allclose(v[:,1:4],t[:,1:4])
    assert np.allclose(v[:,7],np.linalg.norm(v[:,1:4]-v[:,4:7],axis=1))
metrics={k:float(np.sqrt(np.mean(v[:,7]**2))) for k,v in traces.items()}
def fmt(x):return f'{x:.3f}'
c=s['controllers'];a=c['learned'];p=c['pid']
table=[['Metric across 48 scenarios','Learned','PID'],['Mean trial 3D RMSE',fmt(a['mean_trial_rmse_mm'])+' mm',fmt(p['mean_trial_rmse_mm'])+' mm'],['Pooled 3D RMSE',fmt(a['pooled_rmse_mm'])+' mm',fmt(p['pooled_rmse_mm'])+' mm'],['Pooled steady RMSE, t ≥ 3 s',fmt(a['pooled_steady_rmse_mm'])+' mm',fmt(p['pooled_steady_rmse_mm'])+' mm'],['Pooled 95th percentile error',fmt(a['pooled_p95_error_mm'])+' mm',fmt(p['pooled_p95_error_mm'])+' mm'],['Worst instantaneous error',fmt(a['worst_sample_error_mm'])+' mm',fmt(p['worst_sample_error_mm'])+' mm'],['Samples below 0.5 mm',f"{100*a['pooled_fraction_below_0_5mm']:.2f}%",f"{100*p['pooled_fraction_below_0_5mm']:.2f}%"],['Mean command RMS from neutral',fmt(a['mean_command_rms_deviation_from_neutral_psi'])+' psi',fmt(p['mean_command_rms_deviation_from_neutral_psi'])+' psi'],['Complete / faults / limit violations','48 / 0 / 0','48 / 0 / 0']]
out={
 'status':'verified',
 'protocol':[
  '24 fresh random paths, each with nominal and randomized dynamics: 48 matched 30 s scenarios, 192 episodes across four frozen controllers.',
  '12 random multisine paths use five components per axis at 0.025–0.20 Hz. 12 irregular waypoint paths use smooth quintic interpolation.',
  'Half start at zero and half at a random offset. One fixed scale per path enforces the local x/y/z bounds before all controller trials.',
  'Reuse the trained policy and PID gains unchanged. New references never influence training, tuning or checkpoint selection.',
  'Mass/stiffness vary ±10%, pneumatic lag/delay ±15%, S1 precharge 1.8–2.2 psi and pressure noise 0.001–0.004 psi.'
 ],
 'protocolNotes':'All scenario paths, per-path rescaling factors and exact continuous interpolation bounds were established before any controller evaluation. New reference seed base 2026102700, domain seed base 2027102700. Full metrics include startup. Ideal simulator tip position/velocity enter both learned and PID controllers. The random multisine waveform generator differs from training in component count and frequency draws. Nominal/randomized scenarios share their underlying path, so 48 scenarios correspond to 24 unique paths.',
 'results':{'title':'Fresh random-reference results','categories':['Random multisine','Irregular waypoints','All scenarios'],'series':plot_series,'caption':'Learned mean trial RMSE: 0.163 mm, 72.7% below PID and 9.1% below initial.\nLearned beats PID in 48/48 scenarios and initial in 45/48. All 192 episodes complete without faults.','notes':'Reductions use arithmetic mean of scenario RMSE, not mean of per-scenario relative changes. Three scenarios favor the initial preview parameters. The full controller includes identified mapping, preview and feedback. Only the learned/initial comparison isolates CEM parameter tuning.'},
 'quantitativeTable':table,
 'quantitativeCaption':f"Worst learned trial RMSE {a['worst_trial_rmse_mm']:.3f} mm. Offset starts explain the largest transient. Pressure RMS is command effort, not energy.",
 'trace':{'title':'One random waypoint reference','time_s':t[idx,0].tolist(),'series':[{'name':'Learned error','values':traces['learned'][idx,7].tolist(),'color':colors['learned']},{'name':'PID error','values':traces['pid'][idx,7].tolist(),'color':colors['pid']}],'yAxisTitle':'3D tip error (mm)','caption':f"Fixed case {case}. Full 3D RMSE: learned {metrics['learned']:.3f} mm, PID {metrics['pid']:.3f} mm.\nXY path shows two coordinates. Error norm includes x, y and z. Startup remains in the score.",'notes':'This illustrative scenario was fixed before outcomes. Native plots use every fifth 100 Hz sample plus the final sample. Metrics use every full-resolution sample. The irregular waypoint trajectory starts at a nonzero reference offset while the plant starts at its settled home. XY projection does not display z, which remains part of all 3D metrics.','xy':[{'name':'Reference','xValues':t[idx,1].tolist(),'values':t[idx,2].tolist(),'color':'#191919'},{'name':'Learned','xValues':traces['learned'][idx,4].tolist(),'values':traces['learned'][idx,5].tolist(),'color':colors['learned']},{'name':'PID','xValues':traces['pid'][idx,4].tolist(),'values':traces['pid'][idx,5].tolist(),'color':colors['pid']}]},
 'evidencePaths':[str(RUN/'results.json'),str(RUN/'summary.json'),str(RUN/'protocol.json'),str(RUN/'traces'/f'{case}-learned.npz'),str(RUN/'traces'/f'{case}-pid.npz')]
}
(Path(__file__).parent/'random-slide-data.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({'verified':True,'cases':s['scenarios'],'trace_case':case,'trace_rmse_mm':metrics}))
