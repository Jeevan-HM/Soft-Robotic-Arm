import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import { pathToFileURL } from 'node:url';
import { FileBlob, PresentationFile } from '@oai/artifact-tool';

const WORKSPACE = '/Users/g1/Developer/simulation/mujoco';
const SLIDES_DIR = path.join(WORKSPACE, 'rl_tracking/slides');
const SKILL_DIR = '/Users/g1/.codex/plugins/cache/openai-primary-runtime/presentations/26.1020.11618/skills/presentations';
const RUNTIME_PYTHON = '/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
process.env.RUNTIME_NODE_MODULES ??= '/Users/g1/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/node_modules';
const SOURCE = '/Users/g1/Downloads/RAS556 Project Updates.pptx';
const BUILD = path.join(SLIDES_DIR, 'build');
const OUTPUT = path.join(SLIDES_DIR, 'output');
const { finalizePresentation, makeNativeBulletParagraphs, applyPresentationChartFont } =
  await import(pathToFileURL(path.join(SKILL_DIR, 'container_tools/artifact_tool_utils.mjs')).href);

const inputPath = process.argv[2] ?? path.join(SLIDES_DIR, 'slide-data.json');
const data = JSON.parse(await fs.readFile(inputPath, 'utf8'));
const renderOnly=process.argv.includes('--render-only');
if (data.status !== 'verified' && !renderOnly) throw new Error('Final deck requires status=verified and measured evidence.');
const filename = data.outputFilename ?? 'RAS556_RL_Controller_Update.pptx';
if (!/^[^/\\]+\.pptx$/.test(filename)) throw new Error('Use a plain PPTX output filename.');

for (const key of ['overview', 'methodLeft', 'methodRight', 'simulation', 'limits']) {
  if (!Array.isArray(data[key]) || !data[key].length) throw new Error(`Missing ${key}`);
}
const results = data.results;
if (!results?.categories?.length || !results.series?.length) throw new Error('Missing final evaluation chart.');
for (const s of results.series) {
  if (s.values.length !== results.categories.length || s.values.some(v => !Number.isFinite(v))) {
    throw new Error(`Invalid results series ${s.name}`);
  }
}
const trace = data.trace;
if (!trace?.time_s?.length || !trace.series?.length) throw new Error('Missing frozen trajectory trace.');
for (const s of trace.series) {
  if (s.values.length !== trace.time_s.length || s.values.some(v => !Number.isFinite(v))) {
    throw new Error(`Invalid trace series ${s.name}`);
  }
}
if (trace.time_s.length<2 || trace.time_s.some((v,i) => !Number.isFinite(v) || (i>0 && v<=trace.time_s[i-1]))) throw new Error('Trace time must increase strictly.');
function niceStep(span,targetTicks){
  const scale=10**Math.floor(Math.log10(span/targetTicks));
  return [1,2,5,10].find(n=>n*scale>=span/targetTicks)*scale;
}
const traceMin=Math.min(...trace.series.flatMap(s=>s.values));
const traceMax=Math.max(...trace.series.flatMap(s=>s.values));
const traceRange=Math.max(traceMax-traceMin,0.1);
const yStep=niceStep(traceRange,5);
const traceBottom=Math.floor((traceMin-0.05*traceRange)/yStep)*yStep;
const traceTop=Math.ceil((traceMax+0.05*traceRange)/yStep)*yStep;
const timeRange=Math.max(...trace.time_s)-Math.min(...trace.time_s);
const timeStep=niceStep(timeRange,6);
await fs.mkdir(BUILD, { recursive: true });
await fs.mkdir(OUTPUT, { recursive: true });

const pres = await PresentationFile.importPptx(await FileBlob.load(SOURCE));
const before = await pres.inspect({select:'$.slides[*]',include:['id','index','layout','title','elements.id','elements.kind','elements.text','elements.position','elements.style']});
await fs.writeFile(path.join(BUILD, 'source-inspection.ndjson'), before.ndjson);
const records = before.records;
const chosenIndices = [0, 1, 8, 3, 4, 7, 5, 13];
const chosen = chosenIndices.map(i => records[i]);
pres.slides.keep(chosen.map(s => s.id));
pres.slides.reorder(chosen.map(s => s.id));
const slides = chosen.map(s => pres.resolve(s.id));

function shape(record, needle) {
  const item = record.elements.find(e => e.kind === 'textbox' && e.text.includes(needle));
  if (!item) throw new Error(`Missing template textbox ${needle}`);
  return pres.resolve(item.id);
}
function replace(record, needle, text) {
  const target = shape(record, needle);
  target.text = text;
  return target;
}
function bulletText(record, needle, items, opts = {}) {
  const target = shape(record, needle);
  target.text = makeNativeBulletParagraphs(items, {marginLeftPoints:22.5,hangingPoints:20.25,spaceAfterPoints:8});
  target.text.style = {typeface:'Arial',fontSize:24,color:'#191919',autoFit:'none',bold:false, ...opts};
  return target;
}
function addText(slide, name, text, position, fontSize = 18, bold = false) {
  const target = slide.shapes.add({geometry:'textbox',name,position,fill:'none',line:{fill:'none',width:0}});
  target.text = text;
  target.text.style = {typeface:'Arial',fontSize,color:'#191919',bold,autoFit:'none',insets:0};
  return target;
}
// Excel charts retain up to 15 significant digits. Six decimals in mm are
// far finer than the displayed 0.001 mm metrics and avoid nonportable caches.
const chartNumber=value=>Number(value.toFixed(6));
function notes(slide, content, paths = []) {
  slide.speakerNotes.text = [content, ...paths.map(p=>`Evidence: ${p}`)].filter(Boolean).join('\n');
}
function remove(record, needle) {
  const item=record.elements.find(e=>e.kind==='textbox'&&e.text.includes(needle));
  if(!item) throw new Error(`Missing template textbox ${needle}`);
  pres.delete(item.id);
}
const evidencePaths = data.evidencePaths ?? [];

replace(chosen[0], 'Presentation or project', data.title ?? 'Tip-position tracking\nfor a soft robot');
replace(chosen[0], 'RAS556', 'RAS556 Course Project Update');
replace(chosen[0], 'Presenter name(s)', [data.presenter, data.presentationDate ?? 'October 29, 2026'].filter(Boolean).join('\n'));
notes(slides[0], data.coverNotes ?? 'Simulation study of reference tracking with held-out trajectories.', evidencePaths);

replace(chosen[1], 'Project overview', 'Project overview');
bulletText(chosen[1], 'What is your topic', data.overview);
notes(slides[1], data.overviewNotes, evidencePaths);

replace(chosen[2], 'Slide title', 'Controller design');
replace(chosen[2], 'Slide subtitle', data.methodSubtitle ?? 'Policy search with feedback and reference preview');
const left = shape(chosen[2], 'Use this two-column');
left.text = data.methodLeft.join('\n\n');
left.text.style = {typeface:'Arial',fontSize:24,color:'#191919',bold:false,autoFit:'none'};
const right = shape(chosen[2], 'Keep text concise');
right.text = data.methodRight.join('\n\n');
right.text.style = {typeface:'Arial',fontSize:24,color:'#191919',bold:false,autoFit:'none'};
notes(slides[2], data.methodNotes, evidencePaths);

replace(chosen[3], 'Simulation platform', 'Simulation platform');
bulletText(chosen[3], 'Have you run', data.simulation);
notes(slides[3], data.simulationNotes, evidencePaths);

replace(chosen[4], 'Current results', results.title ?? 'Evaluation results');
remove(chosen[4], 'If you have got');
const axisText = {fontSize:16,fill:'#191919'};
const axisTitle = text => ({text,textStyle:{fontSize:18,fill:'#191919'}});
const chart = slides[4].charts.add('bar', {
  position:{left:35.52,top:108,width:888.94,height:334},
  categories:results.categories,
  series:results.series.map((s,i)=>({name:s.name,values:s.values.map(chartNumber),fill:s.color??(/learned/i.test(s.name)?'#8C1D40':/pid/i.test(s.name)?'#747474':/initial/i.test(s.name)?'#FFC627':'#191919'),valuesFormatCode:'0.00'})),
  barOptions:{direction:'column',grouping:'clustered',gapWidth:90},
  hasLegend:true,
  legend:{position:'bottom',overlay:false,textStyle:{fontSize:17,fill:'#191919'}},
  xAxis:{visible:true,textStyle:axisText,line:{fill:'#747474',width:1},majorGridlines:null},
    yAxis:{visible:true,title:axisTitle(results.yAxisTitle??'Tip RMSE (mm)'),min:0,numberFormatCode:'0.0',textStyle:axisText,majorGridlines:{fill:'#E8E8E8',width:1}},
  dataLabels:{showValue:true,position:'outEnd',numberFormatCode:'0.00',textStyle:{fontSize:14,fill:'#191919'}},
  chartFill:'none',chartLine:{fill:'none',width:0},plotAreaFill:'none',plotAreaLine:{fill:'none',width:0},
});
applyPresentationChartFont(chart,{fontFamily:'Arial'});
addText(slides[4], 'evaluation-caption', results.caption, {left:35.52,top:456,width:888.94,height:56},18);
notes(slides[4], `${results.notes}\nEditable chart values round to six decimal places in mm for Excel portability. Reported metrics retain source precision.`, evidencePaths);

replace(chosen[5], 'Slide title', trace.title ?? 'Unseen trajectory tracking');
remove(chosen[5], 'Key point');
const traceChart = slides[5].charts.add('scatter', {
  position:{left:35.52,top:108,width:888.94,height:334},
  series:trace.series.map((s,i)=>({name:s.name,xValues:trace.time_s.map(chartNumber),values:s.values.map(chartNumber),line:{fill:s.color??['#191919','#8C1D40','#747474'][i],width:i===0?2:2.5},marker:{symbol:'none'},valuesFormatCode:'0.00',xValuesFormatCode:'0.0'})),
  scatterOptions:{style:'line',varyColors:false},
  hasLegend:true,
  legend:{position:'bottom',overlay:false,textStyle:{fontSize:17,fill:'#191919'}},
  xAxis:{visible:true,title:axisTitle('Time (s)'),min:Math.min(0,chartNumber(Math.min(...trace.time_s))),max:chartNumber(Math.max(...trace.time_s)),majorUnit:timeStep,numberFormatCode:timeStep>=1?'0':'0.0',tickLabelPosition:'low',textStyle:axisText,majorGridlines:null,line:{fill:'#747474',width:1}},
  yAxis:{visible:true,title:axisTitle(trace.yAxisTitle??'Tip position error (mm)'),min:traceBottom,max:traceTop,majorUnit:yStep,crossesAt:traceBottom,numberFormatCode:'0.0',textStyle:axisText,majorGridlines:{fill:'#E8E8E8',width:1}},
  chartFill:'none',chartLine:{fill:'none',width:0},plotAreaFill:'none',plotAreaLine:{fill:'none',width:0},
});
applyPresentationChartFont(traceChart,{fontFamily:'Arial'});
addText(slides[5], 'trace-caption', trace.caption, {left:35.52,top:456,width:888.94,height:56},18);
notes(slides[5], `${trace.notes}\nEditable chart values round to six decimal places in seconds and mm for Excel portability. Reported metrics use all full-precision source samples.`, evidencePaths);

replace(chosen[6], 'Conclusion and future', 'Limits and next steps');
bulletText(chosen[6], 'Summarize what', data.limits);
notes(slides[6], data.limitNotes, evidencePaths);

replace(chosen[7], 'Thank you', 'Thank you');
const close=replace(chosen[7], 'Questions or discussion', data.closing??'Questions and discussion\n\nReference tracking in MuJoCo');
close.text.style={typeface:'Arial',fontSize:24,color:'#191919',bold:false,autoFit:'none'};
notes(slides[7], data.closingNotes, evidencePaths);

const inspection = await pres.inspect({select:'$.slides[*]',include:['id','index','layout','title','elements.id','elements.kind','elements.text','elements.position','elements.style','notes.text']});
await fs.writeFile(path.join(BUILD,'final-inspection.ndjson'),inspection.ndjson);
for(let i=0;i<slides.length;i++){
  const preview=await pres.export({slide:slides[i],format:'png',scale:1});
  await fs.writeFile(path.join(BUILD,`slide-${i+1}.png`),new Uint8Array(await preview.arrayBuffer()));
  const layout=await slides[i].export({format:'layout'});
  await fs.writeFile(path.join(BUILD,`slide-${i+1}.layout.json`),await layout.text());
}
const montage=await pres.export({format:'webp',montage:{columns:2,slideWidth:480},scale:1});
await fs.writeFile(path.join(BUILD,'montage.webp'),new Uint8Array(await montage.arrayBuffer()));
const candidatePath=path.join(BUILD,'candidate.pptx');
await (await PresentationFile.exportPptx(pres)).save(candidatePath);
if(renderOnly){
  console.log(JSON.stringify({previewDirectory:BUILD,finalized:false}));
  process.exit(0);
}
const referenceSha256=crypto.createHash('sha256').update(await fs.readFile(SOURCE)).digest('hex');
const finalPath=path.join(OUTPUT,filename);
const result=await finalizePresentation({
  workspaceDir:WORKSPACE,candidatePath,finalPath,pythonExecutable:RUNTIME_PYTHON,
  integrityValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(SKILL_DIR,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','9144000,5143500','--validate-bullet-geometry','--validate-heading-fit'],
  explicitTotalSlideCount:8,
  requiredNativeTableOwnerSlides:[],requiredNativeChartOwnerSlides:[5,6],
  materializeLiteralChartWorkbooks:true,
  fontPolicy:{basis:'reference',families:['Arial'],referencePath:SOURCE,referenceSha256},
  verifyArtifactToolImport:true,
  receiptPath:path.join(BUILD,`${filename}.validation.json`),
});
console.log(JSON.stringify({finalPath,result}));
