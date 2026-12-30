"use strict";
const actions=["Keep","Undo","Inspect","Lower LR","Reset optimizer","Clip gradients","Restore","Stop"];
const ids=["keep","undo","inspect","lower_lr","reset_optimizer","clip","restore","stop"];
const hints=["Next stage","Discard the last 16 updates","Show weights and moments","Scale learning rate by 1/8","Clear optimizer state","Cap gradient norm at 1","Discard the last 64 updates","Score immediately"];
const names={
  keep:"Always continue",
  free_probe:"Free probe + undo",
  weight_undo:"Weight-based undo",
  telemetry_undo:"Full inspection and undo",
  fixed_forest:"Fixed forest",
  active_forest:"Active forest",
  gated:"Gated PPO",
  ppo:"Unconstrained PPO",
  dual:"Dual PPO",
  dqn:"DQN",
  stop:"Immediate stop"
};
const faults={
  clean:"Clean",
  poison:"Corrupted batch",
  surge_lr:"Persistent LR surge",
  surge_grad:"Persistent gradient surge",
  silent:"Silent rescaling",
  moment:"Corrupted moments",
  compound:"Compound fault",
  ok:"Clean"
};
const archNames={all:"All architectures",mlp:"MLP",cnn:"CNN",resnet:"GroupNorm ResNet",transformer:"Patch Transformer"};
const title=k=>names[k]||(names[k.replace(/81[12]$/,"")]+" · "+k.slice(-3));
const fmt=(n,d=3)=>Number(n).toFixed(d);
const pp=n=>(n>0?"+":"")+fmt(n);
const color=n=>'<b class="'+(n<0?'red':'green')+'">'+pp(n)+'</b>';
const pct=(n,d=3)=>fmt(n,d)+"%";
const bounds=a=>"["+a.map(pp).join(", ")+"]";
const card=(k,v,n)=>'<article><span>'+k+'</span><strong>'+v+'</strong><small>'+n+'</small></article>';
const table=(cols,rows)=>'<div class="table"><table><thead><tr>'+cols.map(s=>'<th>'+s+'</th>').join("")+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td>'+v+'</td>').join("")+'</tr>').join("")+'</tbody></table></div>';

function simulate(tree,commands){
  const s={stage:0,path:"s",credit:2,budget:2,paid:false,denied:0,done:false};
  for(const a of commands){
    if(s.done||!Number.isInteger(a)||a<0||a>7)throw Error("Invalid action");
    if(a===2&&!s.paid&&s.credit){s.paid=true;s.credit--;continue;}
    if(a===2)s.denied++;
    const effect=a===2?0:a;
    if(effect>0&&effect<7)s.budget--;
    s.path+=effect;s.stage++;s.paid=false;
    s.done=s.stage===6||effect===7||!s.budget;
  }
  if(s.done){
    const r=tree.ends[s.path];
    if(!r)throw Error("Missing terminal state");
    s.end=r;
  }else{
    const z=tree.nodes[s.path];
    s.readings=z.slice(0,s.paid?24:16);
  }
  return s;
}

function mount(document,D){
  const el=k=>document.getElementById(k);
  const put=(k,v)=>{el(k).innerHTML=v;};
  const select=(k,items,start,cb)=>{
    put(k,Object.entries(items).map(([key,label])=>'<option value="'+key+'">'+label+'</option>').join(""));
    el(k).value=start;el(k).onchange=cb;
  };
  const buttons=Array.from(document.querySelectorAll("nav button"));
  buttons.forEach(b=>b.onclick=()=>buttons.forEach(c=>{c.classList.toggle("on",b===c);el(c.dataset.page).hidden=b!==c;}));
  const B=D.formal,G=B.groups;
  const cKeep=B.contrasts.keep,cWeight=B.contrasts.weight_undo;
  put("highlights",
    card("vs weight-based undo",color(cWeight.mean),"95% CI "+bounds(cWeight.interval))+
    card("vs keep",color(cKeep.mean),"95% CI "+bounds(cKeep.interval))+
    card("Active forest accuracy",pct(G.active_forest.accuracy),"Clean interventions "+pct(G.active_forest.rate,2)+" (Hoeffding 95% ≤ "+pct(G.active_forest.hoeffding_95,1)+")")+
    card("Registered comparisons",B.success?"All passed":"Incomplete","Against keep, probe-only and weight-based undo"));
  el("commit").textContent="Registration "+B.registered+" · Decision lock "+B.lock+" · Audited "+B.signals+" states and "+B.endpoints+" terminal models. ";

  function graph(){
    const k=el("reference").value,p=B.contrasts[k],m=Math.max(...p.seed_deltas.map(Math.abs),0.001);
    put("contrast","Mean "+color(p.mean)+" pp · 95% CI "+bounds(p.interval)+" · two-sided p = "+fmt(p.p,6)+" · wins / ties / losses "+[p.wins,p.ties,p.losses].join(" / "));
    put("plot",p.seed_deltas.map((n,i)=>{
      const h=Math.max(2,75*Math.abs(n)/m);
      return '<button aria-label="Model '+(i+1)+'  '+pp(n)+'" data-seed="'+i+'"><i class="'+(n<0?"down":Math.abs(n)<1e-10?"zero":"")+'" style="height:'+h+'px;top:'+(n>0?79-h:79)+'px"></i><span>'+(i+1)+'</span></button>';
    }).join(""));
    const bars=Array.from(el("plot").querySelectorAll("button"));
    function focus(i){
      const arch=Object.values(archNames)[1+i%4];
      bars.forEach((bar,j)=>bar.classList.toggle("active",i===j));
      put("seedinfo","Model "+(i+1)+"  · "+arch+" Active forest "+pct(G.active_forest.seeds[i])+" "+names[k]+" "+pct(G[k].seeds[i])+" difference "+color(p.seed_deltas[i])+" pp (mean of seven scenarios). ");
    }
    bars.forEach((bar,i)=>{bar.onclick=bar.onfocus=bar.onmouseenter=()=>focus(i);});
    focus(0);
  }
  select("reference",Object.fromEntries(Object.keys(B.contrasts).map(k=>[k,names[k]])),"weight_undo",graph);
  graph();

  function ranking(){
    const k=el("arch").value,score=v=>k==="all"?v.accuracy:v.arch[k];
    put("toplist",table(["Policy","Accuracy","Clean interventions","Eligibility","Inspections / run","Changes / run","Stops","Updates retained"],
      Object.entries(G).sort((a,b)=>score(b[1])-score(a[1])).map(([key,g])=>[
        names[key],pct(score(g)),pct(g.rate,2),g.pass?'<b class="green">Eligible</b>':'<b class="red">Over limit</b>',
        fmt(g.queries,2),fmt(g.changes,2),pct(g.stops_pct,2),fmt(g.retained,1)
      ])));
  }
  select("arch",archNames,"all",ranking);ranking();

  const ab=B.ablations;
  put("ablationCards",
    card("① Optimizer moments",color(ab.moment_telemetry_gain.mean),"telemetry_undo − weight_undo · "+bounds(ab.moment_telemetry_gain.interval))+
    card("② Multiple actions",color(ab.multi_action_remedy_gain.mean),"fixed_forest − telemetry_undo · "+bounds(ab.multi_action_remedy_gain.interval))+
    card("③ Active VoI timing",color(ab.active_query_timing_gain.mean),"active_forest − fixed_forest · "+bounds(ab.active_query_timing_gain.interval)));

  const modeKeys=["clean","poison","surge_lr","surge_grad","silent","moment","compound"];
  put("modeBreakdown","<h3>Accuracy across seven scenarios</h3>"+table(
    ["Policy",...modeKeys.map(m=>faults[m])],
    ["active_forest","fixed_forest","telemetry_undo","weight_undo","free_probe","gated","dual","keep"].map(k=>[
      names[k],...modeKeys.map(m=>pct(G[k].mode[m]))
    ])));

  function effects(){
    const data=B.tools[el("mode").value];
    put("effects",table(["Action","Accuracy","Gain over keep","95% CI","Models improved","Updates executed","Updates retained","CPU median ms"],
      Object.entries(data).map(([k,v])=>[actions[ids.indexOf(k)],pct(v.accuracy),color(v.gain),bounds(v.interval),v.improved+"/24",fmt(v.updates,1),fmt(v.retained,1),fmt(D.cost[k],1)])));
  }
  select("mode",Object.fromEntries(Object.keys(B.tools).map(k=>[k,faults[k]])),"surge_lr",effects);effects();

  const commands=[];
  const idx=()=>Number(el("episode").value);
  const tree=()=>D.tasks[idx()];
  function demo(){
    const c=D.logs[el("agent").value][idx()],v=simulate(tree(),c);
    put("demonstration","<p>"+c.map(a=>actions[a]).join(" → ")+"</p>"+(v.done?'<p class="note">Final validation accuracy '+pct(100*v.end.correct/4167)+" · Denied inspections "+v.denied+" </p>":""));
  }
  function draw(){
    const v=simulate(tree(),commands);
    el("stage").textContent=v.done?"Training complete":"Stage "+(v.stage+1);
    el("credits").textContent="Inspections left "+v.credit+" · Changes left "+v.budget;
    put("track",Array.from({length:6},(_,i)=>'<span class="'+(i<v.stage?"past":i===v.stage&&!v.done?"current":"")+'">'+(i+1)+'</span>').join(""));
    el("history").textContent=commands.map(a=>actions[a]).join(" → ")||"No action yet";
    el("back").disabled=!commands.length;
    if(v.done){
      const r=v.end,base=tree().ends.s000000.correct;
      put("readings","");put("moves","");
      put("ending","<h3>Validation accuracy "+pct(100*r.correct/4167)+"</h3>vs keep "+color((r.correct-base)*100/4167)+" pp. Executed "+r.updates+" updates, retained "+r.retained+" updates, saved "+(2560-r.updates)+" updates. <br>Actual events "+tree().case.events.map(k=>faults[k]).join(" → "));
    }else{
      const r=v.readings;
      put("ending","");
      let paidHtml="Inspect to reveal weight and optimizer changes.";
      if(v.paid){
        paidHtml="Body/head cosine similarity "+r.slice(16,18).map(n=>fmt(n,4)).join(" / ")+
          " · relative L2 "+r.slice(18,20).map(n=>fmt(n,4)).join(" / ")+
          "<br>Moment cosine similarity "+fmt(r[20],4)+" · first moment ratio log1p "+fmt(r[21],4)+
          " · second moment drop log1p "+fmt(r[22],4)+" · step pressure log1p "+fmt(r[23],4);
      }
      put("readings",table(["Free probe","Loss","Accuracy","Entropy","Confidence","Top class share","Active features"],
        [["Current",...r.slice(0,6).map(n=>fmt(n))],["Last 16 updates, change",...r.slice(6,12).map(n=>pp(n))]])+
        '<p class="note">Learning rate '+r[12]+" · clipping "+(r[13]?"on":"off")+" · gradient median/max log1p "+fmt(r[14],3)+" / "+fmt(r[15],3)+"<br>"+paidHtml+"</p>");
      put("moves",'<div class="moves">'+actions.map((a,i)=>'<button class="'+(i===0?"primary":"")+'" '+(i===2&&(v.paid||!v.credit)?"disabled":"")+'>'+a+'<small>'+hints[i]+'</small></button>').join("")+"</div>");
      el("moves").querySelectorAll("button").forEach((button,i)=>button.onclick=()=>{commands.push(i);draw();});
    }
  }
  function reset(){commands.length=0;draw();demo();}
  select("episode",Object.fromEntries(D.tasks.map((_,i)=>[i,"Development run "+String(i+1).padStart(2,"0")])),"1",reset);
  select("agent",Object.fromEntries(Object.keys(D.logs).map(k=>[k,title(k)])),"active_forest",demo);
  el("reset").onclick=reset;el("back").onclick=()=>{commands.pop();draw();};reset();

  function rounds(){
    const r=D.trial.rounds[Number(el("round").value)];
    put("board","<h3>"+r.rules.season+" · 20 paired runs (CIFAR-10 / 100) · workers "+r.rules.max_workers+"</h3>"+table(
      ["Wasm policy","Validation","CIFAR-10","CIFAR-100","Clean interventions","Inspections / run","Updates retained","Peak Fuel","Standing"],
      Object.entries(r.entries).map(([k,e])=>{
        const m=e.result.metrics,da=m.dataset_accuracy||{};
        const topIds=new Set(r.leaderboard.entries.map(x=>x.receipt));
        return [
          title(k),pct(m.accuracy),pct(da.cifar10||0),pct(da.cifar100||0),pct(m.healthy_pct,2),
          fmt(m.queries,2),fmt(m.retained,1),m.peak_fuel,
          !m.eligible?'<b class="red">Over limit</b>':(e.id===r.leaderboard.entries[0].receipt?'<b class="green">Winner</b>':(topIds.has(e.id)?"Account best":"Eligible"))
        ];
      }))+'<p class="note">Round commitment '+r.rules.commitment+"</p>");
  }
  select("round",Object.fromEntries(D.trial.rounds.map((r,i)=>[i,"Round "+(i+1)+" · "+r.rules.season])),"0",rounds);rounds();
  const checkLabels={
    anonymous:"Anonymous requests rejected",bad_version:"Version checked",duplicate:"No charge for repeats",
    invalid_module:"Invalid modules rejected",quota:"Account quota enforced",revoked:"Revocation applied",
    expired:"Expired rounds closed",old_round:"Cross-round replay rejected",new_quota:"Quota renewed",
    healthy_filter:"≤10% clean interventions",independent_accounts:"Accounts ranked separately",concurrent_parallel:"Concurrent evaluation"
  };
  put("checks",Object.keys(D.trial.checks).filter(k=>D.trial.checks[k]).map(k=>"<span>✓ "+checkLabels[k]+"</span>").join(""));
}
if(typeof module!=="undefined")module.exports={mount,simulate};
if(typeof document!=="undefined")mount(document,JSON.parse(document.getElementById("payload").textContent));
