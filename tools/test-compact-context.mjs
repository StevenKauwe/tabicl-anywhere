// These tests also exercise the real browser worker/WASM that GitHub Pages serves.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { COMPACT_ROWS, compactClassCsv, parseCsv, csvCell } from "../docs/csv.js";
import { handle } from "../docs/worker.js";

const path = f => new URL("../" + f, import.meta.url);
const wasm = readFileSync(path("docs/pkg/tabicl_anywhere_wasm_bg.wasm"));
const ask = async (op, args) => {
  const r = await handle({id:1, op, ...args}, wasm);
  if (!r.ok) throw new Error(r.error);
  return r.result;
};
for (const f of ["app.js","worker.js","csv.js","page.html"])
  assert.deepEqual(readFileSync(path("site/"+f)), readFileSync(path("docs/"+f)), "sync source and Pages: " + f);
const rows = Array.from({length:395}, (_,i)=>[String(i), i%3===0?'a,"b"\nnext':'na', i<303?"A":i<392?"B":"C"]);
const encode = r=>r.map(csvCell).join(",");
const csv = 'id,note,target\r\n'+rows.map(encode).join("\r\n")+"\r\n";
const selected = compactClassCsv(csv,"target");
assert.equal(selected.sourceRows,395);
assert.deepEqual(selected,compactClassCsv(csv,"target"),"repeatable without state");
const subset = parseCsv(selected.text).slice(1);
assert.equal(subset.length,COMPACT_ROWS);
const ids=subset.map(r=>Number(r[0]));
assert.equal(new Set(ids).size,128); assert.deepEqual(ids,ids.toSorted((a,b)=>a-b));
assert(ids.some(i=>i>250&&i<303),"not just the first rows");
for(const r of subset) assert.deepEqual(r,rows[Number(r[0])],"handles commas, quotes and newlines");
const counts=["A","B","C"].map(k=>subset.filter(r=>r[2]===k).length);
assert.deepEqual(counts.toSorted((a,b)=>a-b),[3,62,63]);
const small='x,y\r\n1,"a"\r\n\r\n2,b\r\n';
assert.equal(compactClassCsv(small,'y').text,small);
assert.throws(()=>compactClassCsv(csv+"1,na,?\n","target"),/missing values/);
assert.throws(()=>compactClassCsv(csv+"x,extra\n","target"),/wrong number/);
assert.throws(()=>compactClassCsv(csv,"typo"),/missing target/);
assert.throws(()=>compactClassCsv("x,y\n"+Array.from({length:129},(_,i)=>i+","+i).join("\n"),"y"),/more classes/);
const args={text:csv,target:"target",regression:false,estimators:4};
const full=await ask("table",args), off=await ask("table",{...args,contextLimit:0}), limited=await ask("table",{...args,contextLimit:128});
assert.deepEqual(off,full,"default worker path stays full");
assert.equal(full.rows,395); assert.equal(limited.rows,128); assert.equal(limited.sourceRows,395);
assert.deepEqual(limited.labels,full.labels);
for(const k of ["x","y","members","schema"]) assert.deepEqual(limited[k],(await ask("table",{...args,text:selected.text}))[k],"exactly the selected rows: "+k);
// A lone text cell in an otherwise number-looking field must not yield a numeric schema that rejects it.
const omitted = rows.findIndex((_,i)=>!ids.includes(i));
const mixed = [encode(["id","mixed","target"]), ...rows.map((r,i)=>encode([r[0], i===omitted?"late code":"2",r[2]]))].join("\n");
await assert.rejects(ask("table",{...args,text:mixed,contextLimit:128}),/omitted the text examples in "mixed"/);
await assert.rejects(ask("table",{...args,regression:true,contextLimit:128}),/only available for classification/);
await assert.rejects(ask("table",{...args,contextLimit:1}),/only available/);
assert.deepEqual(await ask("table",{...args,text:small,target:"y",contextLimit:128}), await ask("table",{...args,text:small,target:"y"}));
console.log("PASS: deterministic class quotas, rare classes, no replacement, quoting, validation and deployed WASM table/default/regression paths.");
