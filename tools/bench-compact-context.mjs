// Reproduce the quick-fit comparison: node tools/bench-compact-context.mjs [repetitions, default 3].
// Browser JS + committed SIMD WASM/half weights, 1 CPU worker, 1 ensemble member, i16 fitted state.
// Synthetic data is generated locally. The same independent held-out split is used by both arms.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import * as app from "../docs/app.js";
import { handle } from "../docs/worker.js";
const dir=new URL("../docs/",import.meta.url);
const read=p=>readFileSync(new URL(p,dir));
const wasm=read("pkg/tabicl_anywhere_wasm_bg.wasm");
const manifest=JSON.parse(read("weights/classifier-v2-half.json"));
const weights=new Blob(manifest.parts.map(p=>read("weights/"+p.file)));
let id=0;
async function ask(op,args={}) {
  const r=await handle({id:++id,op,...args},wasm);
  if (!r.ok) throw new Error(r.error);
  return r.result;
}
const engine={ready:async()=>[{}],first:async()=>({}),call:(_rec,op,args)=>ask(op,args)};
await ask("load",{kind:"classifier",blob:weights});
const rng=seed=>()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32);
const fixtures=[
  {name:"seedling",names:["light","water","soil","temp","outcome"],draw:app.seedling},
  {name:"minority-alert",names:["x","y","z","w","alert"],draw:r=>{
    const x=r(), y=r(), z=r(), w=r(), noise=(r()-.5)*.22;
    return [x,y,z,w,x+.65*y+.30*z*w+noise>1.42?"yes":"no"];
  }},
];
const trials=Number(process.argv[2] ?? 3);
assert(Number.isInteger(trials)&&trials>=1&&trials<=15);
function metrics(labels,probs,truth) {
  const k=labels.length, y=truth.map(v=>labels.indexOf(v));
  assert(y.every(i=>i>=0)); let correct=0, loss=0;
  for(let i=0;i<y.length;i++){
    let winner=0;
    for(let j=1;j<k;j++) if(probs[k*i+j]>probs[k*i+winner]) winner=j;
    correct+=winner===y[i]; loss-=Math.log(Math.max(1e-15,probs[k*i+y[i]]));
  }
  const auc=labels.map((_,j)=>{
    const pos=[], neg=[];
    for(let i=0;i<y.length;i++) (y[i]===j?pos:neg).push(probs[i*k+j]);
    assert(pos.length && neg.length,"each label must occur in the same held-out set");
    let sum=0;for(const p of pos)for(const n of neg) sum+=p>n?1:p===n?.5:0;
    return sum/(pos.length*neg.length);
  });
  return {accuracy:correct/y.length,macroAUC:auc.reduce((s,a)=>s+a)/k,logLoss:loss/y.length};
}
console.log(JSON.stringify({runtime:process.version,arch:process.arch,platform:process.platform,weightBytes:weights.size,iterations:trials}));
const median=arr=>{const a=arr.toSorted((x,y)=>x-y);return (a[Math.floor((a.length-1)/2)]+a[Math.floor(a.length/2)])/2};
for(const f of fixtures){
  const make=(seed,n)=>{const r=rng(seed);return Array.from({length:n},()=>f.draw(r));};
  const train=make(121346,384), held=make(876545,128);
  const csv=(h,rows)=>[h,...rows].map(x=>x.join(",")).join("\n");
  const text=csv(f.names,train), target=f.names.at(-1), predText=csv(f.names.slice(0,-1),held.map(r=>r.slice(0,-1)));
  const stats={};
  const once=async(contextLimit)=>{
    const store=app.memoryStore(), t=performance.now();
    const table=await ask("table",{text,target,regression:false,estimators:1,contextLimit});
    const {entry}=await app.fitModel(engine,store,{kind:"classifier",weightsBlob:weights,table,name:f.name,target,kv:"i16",workers:1});
    const fitMs=performance.now()-t, p=performance.now();
    const {x}=await ask("features",{schema:entry.schema,text:predText});
    const {proba}=await app.predictModel(engine,store,{model:entry,weightsBlob:weights,x,rows:held.length,workers:1});
    return {fitMs,predictMs:performance.now()-p,bytes:entry.bytes,...metrics(entry.labels,proba,held.map(r=>r.at(-1)))};
  };
  // Warm each arm then alternate order. Does not include fetching/compiling/loading common weights.
  await once(0);await once(128);
  for(let i=0;i<trials;i++) for(const limit of (i%2?[128,0]:[0,128])){
    const out=await once(limit); const key=limit||"full";(stats[key]??=[]).push(out);
  }
  for(const [key,runs] of Object.entries(stats)) {
    const {bytes,accuracy,macroAUC,logLoss}=runs[0];
    for (const r of runs) assert.deepEqual([r.bytes,r.accuracy,r.macroAUC,r.logLoss],[bytes,accuracy,macroAUC,logLoss]);
    console.log(JSON.stringify({fixture:f.name,context:key,training:train.length,heldOut:held.length,fitMedianMs:median(runs.map(r=>r.fitMs)),predictMedianMs:median(runs.map(r=>r.predictMs)),bytes,accuracy,macroAUC,logLoss}));
  }
}
