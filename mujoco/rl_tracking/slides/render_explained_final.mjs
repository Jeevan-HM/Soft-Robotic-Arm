import fs from 'node:fs/promises';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';
const root='/Users/g1/Developer/simulation/mujoco/rl_tracking/slides';
const p=await PresentationFile.importPptx(await FileBlob.load(`${root}/output/RAS556_Controller_Design_and_Random_Test_v2.pptx`));
if(p.slides.items.length!==18)throw new Error('Expected 18 final slides');
for(let i=0;i<p.slides.items.length;i++){
 const img=await p.export({slide:p.slides.items[i],format:'png',scale:1});
 await fs.writeFile(`${root}/build-explained/final-slide-${i+1}.png`,new Uint8Array(await img.arrayBuffer()));
}
const m=await p.export({format:'webp',montage:{columns:3,slideWidth:480},scale:1});
await fs.writeFile(`${root}/build-explained/final-montage.webp`,new Uint8Array(await m.arrayBuffer()));
console.log('Exact final PPTX reimported and all 18 slides rendered');
