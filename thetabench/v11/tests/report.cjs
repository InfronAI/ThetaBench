const fs=require("node:fs"),assert=require("node:assert/strict");
const {mount,simulate}=require("../web/app.js");
const html=fs.readFileSync(process.argv[2]||"docs/explore.html","utf8");
assert(!/<script src|fetch\(|\.safetensors|key\.json|\{\{DATA|\/results\//.test(html));
const data=JSON.parse(html.split('<script id="payload" type="application/json">')[1].split("</script>")[0]);
class Element{
 constructor(){this.classList={toggle:()=>{}};this.children=[];this.value="";this.dataset={};this.textContent="";}
 set innerHTML(text){
   assert(!/undefined|NaN|Infinity/.test(text),text);
   this.html=text;this.children=Array.from(text.matchAll(/<button/g),()=>new Element());
 }
 get innerHTML(){return this.html;}
 querySelectorAll(){return this.children;}
}
const ids=Object.fromEntries(Array.from(html.matchAll(/ id="(\w+)"/g),m=>[m[1],new Element()]));
const tabs=Array.from(html.matchAll(/data-page="(\w+)"/g),m=>{const e=new Element();e.dataset.page=m[1];return e;});
mount({getElementById:k=>ids[k],querySelectorAll:()=>tabs},data);
assert.equal(tabs.length,5);
for(const tab of tabs){tab.onclick();assert.equal(tabs.filter(t=>!ids[t.dataset.page].hidden).length,1);}
for(const [k,choices] of Object.entries({
  reference:Object.keys(data.formal.contrasts),
  arch:["all","mlp","cnn","resnet","transformer"],
  round:["0","1"],
  mode:Object.keys(data.formal.tools)
})){
 for(const value of choices){
  ids[k].value=value;ids[k].onchange();
  if(k==="reference"){
    assert.equal(ids.plot.children.length,24);
    ids.plot.children.forEach((b,i)=>{b.onclick();assert(ids.seedinfo.innerHTML.includes("Model "+(i+1)+" "));});
  }
 }
}
let paths=0,logs=0;
data.tasks.forEach((tree,i)=>{
 ids.episode.value=String(i);ids.episode.onchange();
 for(const [k,v] of Object.entries(tree.ends)){
  const codes=k.slice(1).split("").map(Number);
  for(const q of [false,true]){
   const requests=codes.flatMap((a,j)=>q&&j<=1?[2,a]:[a]);
   const z=simulate(tree,requests);
   assert(z.done);assert.deepEqual(z.end,v);paths++;
  }
 }
 for(const [policy,episodes] of Object.entries(data.logs)){
  ids.agent.value=policy;ids.agent.onchange();assert(simulate(tree,episodes[i]).done);logs++;
 }
 ids.moves.children[2].onclick();assert(ids.readings.innerHTML.includes("step pressure"));
 ids.moves.children[1].onclick();ids.moves.children[6].onclick();assert(ids.ending.innerHTML.includes("2480"));
 ids.back.onclick();ids.moves.children[7].onclick();assert(ids.ending.innerHTML.includes("2272"));ids.reset.onclick();
 assert.equal(ids.history.textContent,"No action yet");
});
assert.equal(paths,11688);assert.equal(logs,168);
console.log("Verified v1.1 UI:",paths,"manual paths,",logs,"agent histories, 240 seed comparisons and moment telemetry views");
