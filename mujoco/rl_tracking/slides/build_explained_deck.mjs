import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';

const ROOT='/Users/g1/Developer/simulation/mujoco';
const DIR=path.join(ROOT,'rl_tracking/slides');
const SKILL='/Users/g1/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11618/skills/presentations';
const SOURCE='/Users/g1/Downloads/RAS556 Project Updates.pptx';
const BUILD=path.join(DIR,'build-explained');
const OUT=path.join(DIR,'output/RAS556_Controller_Design_and_Random_Test_v2.pptx');
const PY='/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
process.env.RUNTIME_NODE_MODULES??='/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const {finalizePresentation,makeNativeBulletParagraphs,applyPresentationChartFont}=await import(pathToFileURL(path.join(SKILL,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(BUILD,{recursive:true});
const old=JSON.parse(await fs.readFile(path.join(DIR,'slide-data.json'),'utf8'));
const policy=JSON.parse(await fs.readFile(path.join(ROOT,'rl_tracking/runs/tip-cem-seed7/policy.json'),'utf8'));
const train=JSON.parse(await fs.readFile(path.join(ROOT,'rl_tracking/runs/tip-cem-seed7/training.json'),'utf8'));
const randomPath=process.argv[2]??path.join(DIR,'random-slide-data.json');
const previewOnly=process.argv.includes('--preview');
const random=JSON.parse(await fs.readFile(randomPath,'utf8'));
if(random.status!=='verified'&&!previewOnly)throw new Error('Random evidence must be verified before finalization');
const p=await PresentationFile.importPptx(await FileBlob.load(SOURCE));
const original=await p.inspect({select:'$.slides[*]',include:['id','index','title','elements.id','elements.kind','elements.text','elements.position','elements.style']});
await fs.writeFile(path.join(BUILD,'source-inspection.ndjson'),original.ndjson);
if(process.argv.includes('--source-preview')){
  const src=await p.export({format:'webp',montage:{columns:2,slideWidth:480},scale:1});
  await fs.writeFile(path.join(BUILD,'source-montage.webp'),new Uint8Array(await src.arrayBuffer()));
  console.log('Source montage rendered');process.exit(0);
}
const originalSlides=[...p.slides.items];
const cover=originalSlides[0];
const base=originalSlides[7];
const closing=originalSlides[13];
const content=Array.from({length:16},()=>base.duplicate());
const slides=[cover,...content,closing];
const all=await p.inspect({select:'$.slides[*]',include:['id','index']});
const slideIds=new Map(p.slides.items.map((s,i)=>[s.id,all.records[i].id]));
p.slides.keep(slides.map(s=>slideIds.get(s.id)));p.slides.reorder(slides.map(s=>slideIds.get(s.id)));
const C={ink:'#191919',maroon:'#8C1D40',gold:'#FFC627',gray:'#747474',light:'#E8E8E8'};
function find(slide,needle){const shape=slide.shapes.items.find(s=>s.text?.toString().includes(needle));if(!shape)throw Error(`No text ${needle}`);return shape;}
function text(slide,name,value,x,y,w,h,size=24,bold=false,color=C.ink){const q=slide.shapes.add({geometry:'textbox',name,position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});q.text=value;q.text.style={typeface:'Arial',fontSize:size,bold,color,autoFit:'none',insets:0};return q;}
function start(index,title){const s=slides[index];find(s,'Slide title').text=title;const b=find(s,'Key point');b.delete();return s;}
function note(s,value,evidence=[]){s.speakerNotes.text=[value,...evidence.map(x=>`Evidence: ${x}`)].join('\n');}
function bullets(s,items,y=115,h=344,size=24){const q=text(s,'body','',35.52,y,888.94,h,size);q.text=makeNativeBulletParagraphs(items,{marginLeftPoints:22.5,hangingPoints:20.25,spaceAfterPoints:11});return q;}
function table(s,values,widths,y=115,height=344,size=21){const t=s.tables.add({rows:values.length,columns:values[0].length,left:35.52,top:y,width:888.94,height,columnWidths:widths,values});t.borders.assign({fill:'#D7D7D7',width:0.7,style:'solid'});t.cells.block({row:0,column:0,rowCount:values.length,columnCount:values[0].length}).assign({margins:{top:2,bottom:2,left:8,right:8}});for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){const q=t.getCell(r,c);q.fill=r===0?C.gold:'#FFFFFF';q.text.style={typeface:'Arial',fontSize:size,bold:r===0,color:C.ink,autoFit:'none'};}return t;}
function box(s,name,value,x,y,w,h,fill='#FFFFFF',size=18){const b=s.shapes.add({geometry:'rect',name,position:{left:x,top:y,width:w,height:h},fill,line:{fill:C.ink,width:1.4}});b.text=value;b.text.style={typeface:'Arial',fontSize:size,bold:false,color:C.ink,alignment:'center',verticalAlignment:'middle',autoFit:'none',insets:7};return b;}
function arrow(s,a,b,from='right',to='left',color=C.ink){return s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{fill:color,width:1.8},tail:{type:'triangle',width:'med',length:'med'}});}
function segment(s,x1,y1,x2,y2,arrowEnd=false,color=C.ink){return s.shapes.add({geometry:'connector',kind:'straight',position:{left:Math.min(x1,x2),top:Math.min(y1,y2),width:Math.abs(x2-x1),height:Math.abs(y2-y1),horizontalFlip:x2<x1,verticalFlip:y2<y1},line:{fill:color,width:1.8},...(arrowEnd?{tail:{type:'triangle',width:'med',length:'med'}}:{})});}
function route(s,pts,color=C.ink){for(let i=0;i<pts.length-1;i++)segment(s,...pts[i],...pts[i+1],i===pts.length-2,color);}
const f=x=>Number(x.toFixed(6));
const axisText={fontSize:16,fill:C.ink};
function bar(s,data,y=109,h=327){const c=s.charts.add('bar',{position:{left:35.52,top:y,width:888.94,height:h},categories:data.categories,series:data.series.map(x=>({name:x.name,values:x.values.map(f),fill:x.color??C.maroon,valuesFormatCode:'0.000'})),barOptions:{direction:'column',grouping:'clustered',gapWidth:75},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{fontSize:17,fill:C.ink}},xAxis:{visible:true,textStyle:axisText,line:{fill:C.gray,width:1},majorGridlines:null},yAxis:{visible:true,title:{text:data.yAxisTitle??'Mean trial 3D RMSE (mm)',textStyle:{fontSize:18,fill:C.ink}},min:0,numberFormatCode:'0.0',textStyle:axisText,majorGridlines:{fill:C.light,width:1}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.00',textStyle:{fontSize:14,fill:C.ink}},chartFill:'none',chartLine:{fill:'none',width:0},plotAreaFill:'none',plotAreaLine:{fill:'none',width:0}});applyPresentationChartFont(c,{fontFamily:'Arial'});return c;}
function scatter(s,data,y=110,h=322,left=35.52,width=888.94){const all=data.series.flatMap(q=>q.values),min=Math.min(...all),max=Math.max(...all),pad=Math.max(.05,(max-min)*.08);const c=s.charts.add('scatter',{position:{left,top:y,width,height:h},series:data.series.map((q,i)=>({name:q.name,xValues:data.time_s.map(f),values:q.values.map(f),line:{fill:q.color??[C.ink,C.maroon,C.gray][i],width:2},marker:{symbol:'none'},valuesFormatCode:'0.000',xValuesFormatCode:'0.00'})),scatterOptions:{style:'line',varyColors:false},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{fontSize:17,fill:C.ink}},xAxis:{visible:true,title:{text:'Time (s)',textStyle:{fontSize:18,fill:C.ink}},min:0,max:Math.max(...data.time_s),numberFormatCode:'0',textStyle:axisText,line:{fill:C.gray,width:1},majorGridlines:null},yAxis:{visible:true,title:{text:data.yAxisTitle??'3D tip error (mm)',textStyle:{fontSize:18,fill:C.ink}},min:Math.max(0,Math.floor((min-pad)*10)/10),max:Math.ceil((max+pad)*10)/10,numberFormatCode:'0.0',textStyle:axisText,majorGridlines:{fill:C.light,width:1}},chartFill:'none',chartLine:{fill:'none',width:0},plotAreaFill:'none',plotAreaLine:{fill:'none',width:0}});applyPresentationChartFont(c,{fontFamily:'Arial'});return c;}
function xy(s,series){const xv=series.flatMap(q=>q.xValues),yv=series.flatMap(q=>q.values);const xmin=Math.floor((Math.min(...xv)-.1)*2)/2,xmax=Math.ceil((Math.max(...xv)+.1)*2)/2,ymin=Math.floor((Math.min(...yv)-.1)*2)/2,ymax=Math.ceil((Math.max(...yv)+.1)*2)/2;const c=s.charts.add('scatter',{position:{left:35.52,top:110,width:430,height:321},series:series.map(q=>({name:q.name,xValues:q.xValues.map(f),values:q.values.map(f),line:{fill:q.color,width:2},marker:{symbol:'none'},valuesFormatCode:'0.000',xValuesFormatCode:'0.000'})),scatterOptions:{style:'line',varyColors:false},hasLegend:true,legend:{position:'bottom',overlay:false,textStyle:{fontSize:16,fill:C.ink}},xAxis:{visible:true,title:{text:'Tip x offset (mm)',textStyle:{fontSize:18,fill:C.ink}},min:xmin,max:xmax,crossesAt:xmin,numberFormatCode:'0.0',tickLabelPosition:'low',textStyle:axisText,line:{fill:C.gray,width:1},majorGridlines:null},yAxis:{visible:true,title:{text:'Tip y offset (mm)',textStyle:{fontSize:18,fill:C.ink}},min:ymin,max:ymax,crossesAt:ymin,numberFormatCode:'0.0',tickLabelPosition:'low',textStyle:axisText,majorGridlines:{fill:C.light,width:1}},chartFill:'none',chartLine:{fill:'none',width:0},plotAreaFill:'none',plotAreaLine:{fill:'none',width:0}});applyPresentationChartFont(c,{fontFamily:'Arial'});return c;}
const E=[path.join(ROOT,'rl_tracking/tip_policy.py'),path.join(ROOT,'rl_tracking/tip_experiment.py'),path.join(ROOT,'rl_tracking/runs/tip-cem-seed7/policy.json')];

find(cover,'Presentation or project').text='Tip-position tracking\nController design and tests';
find(cover,'RAS556').text='RAS556 Course Project Update';
find(cover,'Presenter name(s)').text='October 29, 2026';
note(cover,'Simulation study of the calibrated pneumatic soft arm. This update explains the structured controller, CEM policy search and PID baseline, then reports frozen and new random-reference evaluation.',E);

let s=start(1,'Tracking task and simulation');
bullets(s,['Control the 3D tip position relative to the settled home at 100 Hz.','S1 stays sealed. S2–S4 receive three pressure setpoints.','The calibrated plant includes 0.5 s transport delay and a 0.6 s pneumatic time constant.','Local reference envelope: x ±1.5 mm, y ±2.5 mm, z ±0.6 mm.','The simulation supplies ideal tip position and velocity. Pressure measurements include noise.']);
note(s,'The policy computes offsets from the measured settled tip at episode reset. Tracking uses simulation tip state without added motion-sensor noise. Domain randomization changes mass, stiffness, pneumatic lag/delay, sealed precharge and pressure noise.',E);

s=start(2,'Control architecture');
text(s,'subtitle','Runtime loop, sampled every 0.01 s',35.52,108,888,29,22);
const xs=[35.52,180.52,347.52,483.52,633.52,777.52],ws=[127,149,118,132,126,147];
const blocks=[
  box(s,'reference','Reference\nr(t), future\nr, v, a',xs[0],174,ws[0],98,'#FFFFFF'),
  box(s,'policy','Structured policy\npreview + feedback\n+ integral',xs[1],174,ws[1],98,'#FFF5D1'),
  box(s,'allocation','Pressure map\np₀ + J⁻¹q',xs[2],174,ws[2],98),
  box(s,'projection','Command limits\n+ fill / vent\nslew',xs[3],174,ws[3],98),
  box(s,'safety','Safety override\nfault latches\nneutral',xs[4],174,ws[4],98,'#FFF5D1'),
  box(s,'plant','MuJoCo plant\ndelay + pneumatics\n+ soft arm',xs[5],174,ws[5],98)
];for(let i=0;i<blocks.length-1;i++)arrow(s,blocks[i],blocks[i+1]);
text(s,'q-label','q (m)',337,142,100,24,17);
text(s,'applied-label','Applied pressure setpoints',658,142,267,24,17);
route(s,[[904,272],[904,318],[696,318],[696,272]],C.gray);
text(s,'protection-feedback','Active pressures + bend angles',475,323,275,24,17,false,C.gray);
route(s,[[768,223],[768,371],[292,371],[292,272]],C.maroon);
text(s,'previous-applied','Previous applied setpoints (one-step memory) for anti-windup',306,377,520,25,17,false,C.maroon);
route(s,[[852,272],[852,430],[215,430],[215,272]],C.ink);
text(s,'tip-feedback','Tip position and velocity feedback',345,436,460,25,18);
text(s,'runtime-caption','q is a virtual Cartesian displacement command. Resulting-state checks can latch a fault after a step.',35.52,479,888,31,18);
note(s,'Signal routing matches tip_policy.py and env.py. Reference generator exposes five future position/velocity/acceleration samples. The learned horizon interpolates those samples. Policy uses tip position/velocity, current reference, integral state and previous applied pressure setpoints. J inverse maps displacement in metres into pressure changes in psi. Pressure and angle measurements feed independent protection. Before a plant step safety may replace projected setpoints with neutral. The resulting state is checked again and can latch/terminate; this cannot undo the command already applied in that step. The previous applied command is a setpoint, not measured chamber pressure.',[...E,path.join(ROOT,'rl_tracking/vendor/course_project/env.py')]);

s=start(3,'Pressure allocation and protection');
text(s,'map','pcommand = p₀ + J⁻¹ q',35.52,116,888,43,30,true);
bullets(s,['A fixed local 3 × 3 Jacobian J maps small pressure changes to tip displacement.','Identification: ±0.5 psi steps around p₀ = [4.5, 1.8, 4.5] psi, one active channel at a time.','Command ceilings for S2–S4: [7.637, 8.067, 7.474] psi. Measured-pressure ceiling: 9 psi.','Normal slew limits: 6 psi/s fill and 8 psi/s vent.','Independent pressure/angle checks latch neutral fallback on a fault.'],181,302,23);
note(s,'The identified Jacobian has columns in m/psi. Identification settles neutral then each perturbation for 1,000 control samples. Symmetric perturbations span 1 psi. Bounds invert the calibrated regulator gain and bias. Safety fallback is a simulation protection mechanism, not a proven hardware shutdown. The Jacobian is local, and its inverse alone does not establish global reachability.',E);

s=start(4,'Structured RL control law');
text(s,'rl-law','q = G rₕ + τᵥ vₕ + τₐ aₕ + kₚ e + kᵢ I − τd v',35.52,117,888,55,28,true);
text(s,'definitions','e = r(t) − x(t)     I = bounded integral of e     pcommand = p₀ + J⁻¹q',35.52,181,888,42,22);
bullets(s,['G scales the future position independently along x, y and z.','Future velocity and acceleration anticipate the slow pneumatic response.','Current error and accumulated error correct tracking bias. Measured tip velocity adds damping.','The learned horizon h = 0.590 s interpolates five supplied preview samples from 0.05 to 1.2 s.','Conditional integration uses previous applied setpoints to reduce windup. I clips to ±0.006 m·s per axis.'],241,276,22);
note(s,'Exact implemented law uses future position/velocity/acceleration interpolated at h across [0.05, 0.2, 0.5, 0.8, 1.2] seconds. q has units metres, a virtual displacement demand rather than force. G and kp are dimensionless, τv and τd use seconds, τa uses seconds squared, ki uses inverse seconds. Conditional integration compares prior q to J(previous applied setpoint − p0), suppressing components that would push farther into an unmet demand. The policy receives no waveform identity, absolute time, MuJoCo generalized state or hidden randomized plant parameter.',E);

s=start(5,'Nine parameters learned by CEM');
const values=[['Parameter','Initial','Learned','Role'],['gx','1.000','1.004','Future x position scale'],['gy','1.000','0.995','Future y position scale'],['gz','1.000','1.036','Future z position scale'],['τᵥ (s)','0.900','0.900','Future velocity feedforward'],['τₐ (s²)','0.120','0.0704','Future acceleration feedforward'],['kₚ','0.300','0.294','Current position error feedback'],['kᵢ (s⁻¹)','0.0500','0.0487','Integral error feedback'],['τd (s)','0.0500','0.0595','Tip velocity damping'],['h (s)','0.600','0.590','Reference preview horizon']];
table(s,values,[170,115,115,488.94],113,350,20);
text(s,'parameter-note','CEM tunes nine scalars in a fixed control structure. The policy has no neural network.',35.52,480,888,32,18);
note(s,'Values round for readability. Exact nine-vector: '+JSON.stringify(policy.parameters)+'. Initial controller already includes identification, preview and feedback. Report learning benefit separately from the complete controller advantage over PID.',E);

s=start(6,'Offline CEM policy search');
text(s,'training-intro','Episode return evaluates each complete 20 s simulation',35.52,110,888,35,23);
const a=box(s,'distribution','Parameter\ndistribution\n(mean, spread)',35.52,173,145,107,'#FFF5D1',20);
const b=box(s,'candidates','16 candidate\nparameter vectors\nwithin bounds',215.52,173,168,107,'#FFFFFF',20);
const c=box(s,'rollouts','6 randomized\nepisodes per\ncandidate',418.52,173,168,107,'#FFFFFF',20);
const d=box(s,'ranking','Episode cost\nRank candidates\nKeep best 4',621.52,173,145,107,'#FFFFFF',20);
const e=box(s,'update','Update mean\nand spread\nfrom elites',801.52,173,123,107,'#FFF5D1',19);
arrow(s,a,b);arrow(s,b,c);arrow(s,c,d);arrow(s,d,e);
route(s,[[862,280],[862,324],[106,324],[106,280]],C.maroon);
text(s,'generation-loop','Repeat for 10 generations',341,332,350,28,21,false,C.maroon);
const val=box(s,'validation','Separate validation seeds select checkpoint',253,392,459,53,'#FFFFFF',21);
const frozen=box(s,'frozen','Frozen JSON policy',755,392,170,53,'#FFF5D1',21);
arrow(s,val,frozen);
route(s,[[694,280],[694,369],[482,369],[482,392]],C.gray);
text(s,'train-count','10 × 16 × 6 × 20 s × 100 Hz = 1,920,000 training transitions',35.52,478,888,33,22);
note(s,'CEM is complete-episode policy search. Each generation samples a bounded Gaussian population, explicitly includes current mean and best policy, scores all 16 candidates on the same six training cases, retains the four elites, and mixes old and elite statistics with weights 0.25 and 0.75. Spread floors preserve exploration. Validation compares the generation winner, updated mean and previous best on six fixed separate cases. The final held-out and new random tests never choose the checkpoint. This is a structured, derivative-free RL policy search implementation rather than PPO, SAC or a neural network. General method reference: Mannor, Rubinstein and Gat (2003), The Cross Entropy Method for Fast Policy Search, ICML. https://cdn.aaai.org/ICML/2003/ICML03-068.pdf . This finite nine-parameter experiment makes no optimality or convergence claim. The selected parameter vector first appeared at generation 4 and remained best through generation 10.',E);

s=start(7,'Training task and objective');
text(s,'cost','Cost = mean ‖e‖² + 0.002 mean ‖Δp‖²\n             + 1000 × missing fraction + 1000 × faults',35.52,116,888,85,26,true);
bullets(s,['Minimize Cartesian tip error in mm² and discourage command changes.','Train on sine, multisine and constant references with varied phases and amplitudes. Base frequencies: 0.03–0.12 Hz.','Randomize mass and stiffness by ±10%, pneumatic lag/delay by ±15%, S1 precharge from 1.8–2.2 psi.','Pressure noise ranges from 0.001–0.004 psi. Six new training cases enter each generation.','One training seed. Separate validation selects the checkpoint and PID gains.'],222,268,22);
note(s,'The optimization cost is computed from all complete-episode tip-error samples, including startup. Positive cost is minimized, equivalently negative return is maximized. Squared command increments use psi². Incomplete horizons and faults incur explicit large penalties. Training uses 10 generations of six 20 s cases per candidate. Validation uses six 24 s cases with separate reference and domain seeds. Exact source and settings are snapshotted in the training run.',E);

s=start(8,'Cartesian PID baseline');
text(s,'pid-law','qPID = Kₚ e + Kᵢ I + Kd (vreference − vtip)',35.52,116,888,52,28,true);
text(s,'pid-gains','Validation-selected gains: Kₚ = 1.5, Kᵢ = 0.5 s⁻¹, Kd = 0.5 s',35.52,181,888,36,23);
bullets(s,['Proportional feedback responds to the current tip-position error.','Integral feedback reduces persistent bias. The integral clips to ±0.006 m·s per axis.','Derivative feedback follows the current reference velocity and damps motion.','PID uses the same J⁻¹ pressure map, neutral setpoints, bounds, slew limits and protection as RL.','PID receives no future preview. Its integrator uses clipping without conditional anti-windup.'],243,252,22);
note(s,'CartesianPID in tip_experiment.py computes position error and clipped integral, then maps kp*error + ki*integral + kd*(reference velocity − measured velocity) through the same inverse Jacobian and adds NEUTRAL. The derivative term uses supplied current target velocity rather than numerical differentiation of error. A 12-choice gain grid evaluates on validation only. Therefore RL/PID compares the entire architecture, including preview, while learned/initial isolates parameter learning.',E);

s=start(9,'Frozen held-out tracking results');
bar(s,old.results);
text(s,'frozen-caption','42 scenarios × 30 s. Mean trial RMSE: learned 0.229 mm, PID 0.687 mm.\n66.7% lower than PID. Learning adds 3.2% over the initial preview policy.',35.52,449,888,64,20);
note(s,'Seven reference families, each with six scenarios: three nominal and three randomized. Nominal/randomized pairs share reference paths. Five test families were absent from training: complex, chirp, waypoints, quintic and ellipse. Scenarios are not 42 independent trajectories and do not define a confidence estimate. Native chart data use complete-episode 3D Euclidean RMSE averaged across scenarios of each family. No test metric selected the policy.',[path.join(ROOT,'rl_tracking/runs/tip-held-out/results.json'),...E]);

s=start(10,'Quantitative held-out audit');
table(s,[['Metric','Learned policy'],['Mean trial 3D RMSE','0.229 mm'],['Worst trial 3D RMSE','0.511 mm'],['Worst instantaneous 3D error','2.819 mm'],['Worst steady RMSE, t ≥ 3 s','0.264 mm'],['Complete 30 s episodes','42 / 42'],['Faults and command / slew violations','0 and 0'],['Maximum measured active segment pressure','7.275 psi'],['Maximum out-of-plane bend','0.669°']],[575,313.94],113,350,22);
text(s,'audit-caption','Full-episode metrics include startup. Mean scenario RMSE averages the 42 individual RMSE values.',35.52,480,888,32,18);
note(s,'Values from the frozen results report. Worst instantaneous error is the largest sample norm across every learned test trace. Steady RMSE starts at t ≥ 3 s. Pressure and angle are observed maxima, not certification margins.',[path.join(ROOT,'rl_tracking/runs/tip-held-out/results.json'),path.join(ROOT,'rl_tracking/runs/tip-held-out/report.md')]);

s=start(11,'Held-out error distribution');
table(s,[['Metric across all samples','Learned','PID'],['Pooled 3D RMSE','0.279 mm','0.753 mm'],['Pooled steady RMSE, t ≥ 3 s','0.105 mm','0.728 mm'],['95th percentile 3D error','0.262 mm','1.344 mm'],['99th percentile 3D error','1.532 mm','1.684 mm'],['x / y / z axis RMSE (mm)','0.150 / 0.227 / 0.058','0.391 / 0.629 / 0.132'],['Samples below 0.5 mm','97.42%','43.72%'],['Samples below 1.0 mm','98.19%','80.85%']],[410,239.47,239.47],113,342,21);
text(s,'pooled-caption','Pooled RMSE = √mean(‖e‖²) over all samples. Mean trial RMSE averages per-trial square roots.',35.52,477,888,36,18);
note(s,'Additional metrics recomputed from every frozen NPZ trace. Learned pooled RMSE 0.278534 mm, axis RMSE [0.149928, 0.227354, 0.058415] mm, steady pooled RMSE 0.105442 mm, P95 0.261747 mm, P99 1.531824 mm. 97.4222% below 0.5 mm and 98.1857% below 1 mm. PID pooled RMSE 0.752527 mm, steady pooled RMSE 0.727790 mm, P95 1.344285 mm. These distribution metrics include the same startup samples as full-episode metrics unless explicitly steady. Pooled RMSE differs from the mean of the 42 per-trial RMSE values.',[path.join(ROOT,'rl_tracking/runs/tip-held-out/results.json'),path.join(ROOT,'rl_tracking/docs/controller_design.md')]);

s=start(12,'New random-reference evaluation');
bullets(s,random.protocol??['Independent references and domain seeds remain separate from training and checkpoint selection.','Frozen policy and PID gains remain unchanged.','Matched controller trials use the same reference and domain for each case.','Report full-horizon 3D RMSE, error distribution, completion and protection results.']);
note(s,random.protocolNotes??'Pending random evaluation evidence. Final deck cannot be exported while pending.',random.evidencePaths??[]);

s=start(13,random.results?.title??'Random-reference tracking results');
if(random.results)bar(s,random.results);else text(s,'pending','Random-test results pending',35.52,180,888,80,30);
text(s,'random-caption',random.results?.caption??'No provisional measurements in final output.',35.52,450,888,62,20);
note(s,random.results?.notes??'',random.evidencePaths??[]);

s=start(14,'Random-reference quantitative audit');
if(random.quantitativeTable)table(s,random.quantitativeTable,[470,209.47,209.47],113,346,21);
text(s,'random-quant-caption',random.quantitativeCaption??'Pending quantitative evidence.',35.52,478,888,44,18);
note(s,'Full 30 s metrics include startup. Pooled metrics use every sample from 48 learned or PID scenarios. Command effort is RMS pressure setpoint deviation from neutral, averaged across trials. It is not physical energy.',random.evidencePaths??[]);

s=start(15,random.trace?.title??'One independent random reference');
if(random.trace){xy(s,random.trace.xy);scatter(s,random.trace,110,321,490,434.46);}else text(s,'pending','Random-reference trace pending',35.52,180,888,80,30);
text(s,'random-trace-caption',random.trace?.caption??'Pending final trace.',35.52,449,888,64,19);
note(s,random.trace?.notes??'',random.evidencePaths??[]);

s=start(16,'What the results establish');
bullets(s,['The complete preview controller improves tracking over tuned PID in the tested simulation envelope.','CEM contributes a smaller additional gain over the already strong initial policy.','A fixed local Jacobian and future reference samples support smooth, feasible trajectories near home.','Finite tests cannot guarantee every reference, discontinuous target or unreachable motion.','Hardware transfer still needs motion-sensor validation and calibration work. Physical replay discrepancy remains separate from simulation tracking error.']);
note(s,'The calibrated twin previously reported physical command-replay discrepancy of approximately 3.34 mm lateral and 1.17 mm axial. Those are model-calibration errors, not controller tracking error. No hardware command or validation occurred. One training seed does not establish training variability. Random stress results must be described with their tested domain and bandwidth.',[path.join(ROOT,'README.md'),...E,...(random.evidencePaths??[])]);

find(closing,'Thank you').text='Thank you';
const close=find(closing,'Questions or discussion');close.text='Questions and discussion\n\nTip-position tracking\nController structure, learning and evidence';close.text.style={typeface:'Arial',fontSize:24,color:C.ink,bold:false,autoFit:'none'};
note(closing,'All quantitative claims refer to matched simulation tests. See source evidence in each slide note.',E);

const inspect=await p.inspect({select:'$.slides[*]',include:['id','index','title','elements.id','elements.kind','elements.text','elements.position','elements.style','notes.text']});
await fs.writeFile(path.join(BUILD,'final-inspection.ndjson'),inspect.ndjson);
for(let i=0;i<slides.length;i++){const im=await p.export({slide:slides[i],format:'png',scale:1});await fs.writeFile(path.join(BUILD,`slide-${i+1}.png`),new Uint8Array(await im.arrayBuffer()));const layout=await slides[i].export({format:'layout'});await fs.writeFile(path.join(BUILD,`slide-${i+1}.layout.json`),await layout.text());}
const montage=await p.export({format:'webp',montage:{columns:3,slideWidth:480},scale:1});await fs.writeFile(path.join(BUILD,'montage.webp'),new Uint8Array(await montage.arrayBuffer()));
const candidate=path.join(BUILD,'candidate.pptx');await(await PresentationFile.exportPptx(p)).save(candidate);
if(previewOnly){console.log(JSON.stringify({preview:BUILD,slides:slides.length}));process.exit(0);}
const sha=crypto.createHash('sha256').update(await fs.readFile(SOURCE)).digest('hex');
const result=await finalizePresentation({workspaceDir:ROOT,candidatePath:candidate,finalPath:OUT,pythonExecutable:PY,integrityValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(SKILL,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','9144000,5143500','--validate-bullet-geometry','--validate-heading-fit',...[6,11,12,15].flatMap(n=>['--require-native-table-slide',String(n)])],explicitTotalSlideCount:18,requiredNativeTableOwnerSlides:[6,11,12,15],requiredNativeChartOwnerSlides:[10,14,16],materializeLiteralChartWorkbooks:true,fontPolicy:{basis:'reference',families:['Arial'],referencePath:SOURCE,referenceSha256:sha},verifyArtifactToolImport:true,receiptPath:path.join(BUILD,'validation-v2.json')});
console.log(JSON.stringify({finalPath:OUT,result}));
