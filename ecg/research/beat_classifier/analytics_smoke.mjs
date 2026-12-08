// Local script/DOM-contract test. This does not claim browser visual QA.
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
const html=fs.readFileSync(process.argv[2],'utf8');
const elements=new Map();let drawingCommands=0;
const context=new Proxy({}, {get:(target,key)=>target[key]??(()=>{drawingCommands++}),set:(t,k,v)=>(t[k]=v,true)});
function element(id){if(!elements.has(id)) elements.set(id,{id,textContent:'',_html:'',value:id==='window'?'10':'0',checked:false,clientWidth:1100,
  get innerHTML(){return this._html},set innerHTML(v){this._html=v;if(id==='record'){const m=v.match(/<option>(.*?)<\/option>/);if(m)this.value=m[1]}},
  addEventListener(){},getContext(){return context},setPointerCapture(){},click(){}});return elements.get(id)}
for(const match of html.matchAll(/<script type="application\/json" id="([^"]+)">([\s\S]*?)<\/script>/g))element(match[1]).textContent=match[2];
const script=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].at(-1)?.[1];assert.ok(script);
const sandbox={document:{getElementById:element,createElement:()=>({click(){}})},window:{devicePixelRatio:1,addEventListener(){}},
  console,atob:x=>Buffer.from(x,'base64').toString('binary'),setTimeout,Blob,URL};
vm.createContext(sandbox);new vm.Script(script,{filename:'analytics-report.js'}).runInContext(sandbox,{timeout:30000});
const info=JSON.parse(element('info').textContent);
if(info.record_ids.length){
 assert.ok(element('metrics').innerHTML.includes('Recall'));
 assert.ok(element('matrix').innerHTML.includes('True / predicted'));
 element('record').value=info.record_ids.includes('222')?'222':info.record_ids.at(-1);element('record').onchange();
 element('false').onclick();element('next').onclick();element('prev').onclick();
 element('normalized').checked=true;element('normalized').onchange();
 assert.ok(element('matrix').innerHTML.includes('%'));
 if(JSON.parse(element('record-'+element('record').value).textContent).waveform)assert.ok(drawingCommands>0);
}else{assert.ok(element('viewer-note').textContent.includes('aggregate-only'));}
console.log(JSON.stringify({file:process.argv[2],records:info.record_ids.length,drawing_commands:drawingCommands,
 tests:['script execution','record switching','false-V navigation','segment navigation','matrix normalization'],visual_browser_verified:false}));
