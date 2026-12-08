"""Animated player for multi-delivery trips with live 5-agent ensemble voting breakdown."""

import json


def multi_animation_html(model, stage, run):
    pickup = run.get("pickup") or {}
    trace = {
        "start": list(run["start"]),
        "points": [list(cell) for cell in run["trail"]],
        "moves": run["moves"],
        "hotspots": run["hotspots"].nonzero(),
        "destinations": [list(cell) for cell in run["dests"]],
        "initial_orders": run["n_initial"],
        "new_order_step": run["new_order_step"],
        "pickup_path": [list(cell) for cell in pickup.get("path", [])],
        "restaurants": [list(cell) for cell in pickup.get("restaurants", [])],
        "pickup_steps": pickup.get("steps", 0),
        "pickup_minutes": round(pickup.get("minutes", 0.0), 1),
        "pickup_reward": round(pickup.get("reward", 0.0), 2),
        "delivered": bool(run["info"].get("delivered", False)),
    }
    rows, cols = trace["hotspots"]
    trace["hotspots"] = [[int(r), int(c)] for r, c in zip(rows, cols)]
    payload = json.dumps({"model": model, "stage": stage, "trace": trace},
                         separators=(",", ":")).replace("</", "<\\/")
    return r'''<!doctype html><html><head><meta charset="utf-8"><style>
      *{box-sizing:border-box}
      body{font-family:Inter,system-ui,-apple-system,sans-serif;color:#111827;margin:0;background:#fff;padding:12px}
      .wrap{display:grid;grid-template-columns:minmax(270px,360px) minmax(260px,1fr);gap:18px;align-items:start}
      svg{display:block;width:100%;max-width:360px;height:auto;border:1.5px solid #cbd5e1;border-radius:12px;background:#f8fafc;box-shadow:0 2px 6px rgba(15,23,42,.06)}
      .toolbar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:10px 0 8px}
      button{border:1px solid #cbd5e1;border-radius:8px;background:#fff;padding:6px 11px;color:#111827;font-size:13px;font-weight:600;cursor:pointer}
      button.primary{background:#ea580c;color:#fff;border-color:#ea580c}
      button.speed{padding:5px 8px;font-size:12px;color:#475569}
      button:disabled{opacity:.4}
      .legend{font-size:11.5px;color:#64748b;display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}
      .card{border:1px solid #e5e7eb;border-radius:12px;padding:13px 14px;margin-bottom:10px;background:#fff}
      .eyebrow{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#6b7280;margin-bottom:4px}
      .title{font-size:16px;font-weight:800;color:#111827}
      .sub{font-size:12.5px;color:#4b5563;margin-top:4px;line-height:1.4}
      .why-box{background:#eff6ff;border:1px solid #bfdbfe;border-radius:9px;padding:8px 10px;margin:8px 0;font-size:13px;color:#1e3a8a;font-weight:600}
      .ens-box{margin-top:8px;padding-top:8px;border-top:1px solid #f1f5f9}
      .ens-head{display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px}
      .ens-lbl{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.05em;color:#475569}
      .ens-badge{font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;background:#dcfce7;color:#15803d}
      .ens-badge.split{background:#fef3c7;color:#92400e}
      .votes{display:grid;grid-template-columns:repeat(5,1fr);gap:5px;margin-bottom:8px}
      .vchip{text-align:center;border-radius:8px;padding:5px 3px;border:1.5px solid #e2e8f0;background:#f8fafc}
      .vchip.agree{border-color:#86efac;background:#f0fdf4}
      .vchip .vn{font-size:10px;color:#64748b;font-weight:600}
      .vchip .vd{font-size:14px;font-weight:800;color:#111827;margin-top:1px}
      .vchip.agree .vd{color:#15803d}
      .q-row{display:grid;grid-template-columns:56px 1fr 48px;gap:6px;align-items:center;margin:3px 0;font-size:11.5px}
      .q-dir{font-weight:700;color:#334155}.q-dir.chosen{color:#2563eb}
      .q-track{height:7px;background:#f1f5f9;border-radius:99px;overflow:hidden}
      .q-fill{height:100%;background:#94a3b8;border-radius:99px;transition:width .2s}
      .q-fill.chosen{background:#2563eb}
      .q-val{font-variant-numeric:tabular-nums;color:#475569;text-align:right;font-weight:600}
      .metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:8px}
      .metric{background:#f8fafc;border:1px solid #e5e7eb;border-radius:9px;padding:8px 10px}
      .metric .m-lbl{font-size:11px;color:#6b7280;font-weight:600}
      .metric .m-val{font-size:15px;font-weight:800;color:#111827;margin-top:2px}
      .good{color:#15803d!important}.bad{color:#b91c1c!important}
      .bar{height:7px;border-radius:5px;background:#e5e7eb;overflow:hidden;margin-top:8px}
      .fill{height:100%;background:#ea580c;transition:width .22s ease}
      #rider-g{transition:transform .22s ease}
      @media(max-width:640px){.wrap{grid-template-columns:1fr}svg{max-width:320px}}
    </style></head><body><div class="wrap">
      <div>
        <svg id="grid" viewBox="0 0 400 400" aria-label="Animated multi-stop route"></svg>
        <div class="toolbar">
          <button id="play" class="primary">▶ Play</button>
          <button id="step" title="Next move">⏭</button>
          <button id="reset" title="Reset">↺</button>
          <button id="speed" class="speed" title="Change speed">1×</button>
        </div>
        <div class="legend"><span>🟢 Start/Pickup</span><span>🔵 Customer</span><span>🟠 Mid-trip order</span><span>🔴 Jam</span></div>
      </div>
      <div>
        <div class="card">
          <div class="eyebrow">Current move</div>
          <div class="title" id="action">Ready to start</div>
          <div class="why-box" id="feedback">Press Play or Step to watch the RL agent serve all customers.</div>
          <div id="ens-panel" class="ens-box" style="display:none">
            <div class="ens-head">
              <span class="ens-lbl">🤝 5-Agent Ensemble Vote</span>
              <span class="ens-badge" id="ens-badge">5/5 agree</span>
            </div>
            <div class="votes" id="ens-votes"></div>
            <div id="ens-qbars"></div>
          </div>
          <div class="sub" id="reward"></div>
        </div>
        <div class="card">
          <div class="eyebrow" id="model"></div>
          <div class="title" id="result">Ready</div>
          <div class="sub" id="stage"></div>
          <div class="bar"><div id="progress" class="fill"></div></div>
          <div class="metrics">
            <div class="metric"><div class="m-lbl">Total moves</div><div class="m-val" id="steps">0 / 0</div></div>
            <div class="metric"><div class="m-lbl">Simulated time</div><div class="m-val" id="minutes">0.0 min</div></div>
            <div class="metric"><div class="m-lbl">Orders delivered</div><div class="m-val" id="orders">0 / 0</div></div>
            <div class="metric"><div class="m-lbl">Cumulative score</div><div class="m-val" id="total">0.0</div></div>
          </div>
        </div>
      </div>
    </div><script>
      const data=__DATA__, trace=data.trace, $=id=>document.getElementById(id), ns='http://www.w3.org/2000/svg';
      const svg=$('grid'), hot=new Set(trace.hotspots.map(p=>p.join(',')));
      const ARROWS=['↑','↓','←','→'], DIRS=['↑ Up','↓ Down','← Left','→ Right'];
      let frame=0, timer=null, stepMs=360;
      function el(tag,attrs,p){let x=document.createElementNS(ns,tag);for(let [k,v] of Object.entries(attrs))x.setAttribute(k,v);(p||svg).appendChild(x);return x}
      function xy(p){return (p[1]*40+20)+','+(p[0]*40+20)}
      for(let r=0;r<10;r++)for(let c=0;c<10;c++){
        let h=hot.has(r+','+c);
        el('rect',{x:c*40,y:r*40,width:40,height:40,fill:h?'#fee2e2':'#fff',stroke:'#e2e8f0'});
        if(h){
          el('rect',{x:c*40+3,y:r*40+3,width:34,height:34,rx:6,fill:'#fecaca',opacity:0.7});
          el('text',{x:c*40+20,y:r*40+24,'text-anchor':'middle',fill:'#dc2626','font-size':10,'font-weight':800}).textContent='JAM';
        }
      }
      if(trace.pickup_path.length>1)el('polyline',{points:trace.pickup_path.map(xy).join(' '),fill:'none',stroke:'#15803d','stroke-width':4,'stroke-dasharray':'7 5'});
      function marker(p,color,label){
        let dot=el('circle',{cx:p[1]*40+20,cy:p[0]*40+20,r:14,fill:color,stroke:'#fff','stroke-width':2.5});
        let txt=el('text',{x:p[1]*40+20,y:p[0]*40+24,'text-anchor':'middle',fill:'#fff','font-size':11,'font-weight':800});
        txt.textContent=label;return [dot,txt];
      }
      trace.restaurants.forEach((p,i)=>marker(p,'#15803d',String.fromCharCode(65+i)));
      if(!trace.restaurants.length)marker(trace.start,'#15803d','R');
      const customers=trace.destinations.map((p,i)=>marker(p,i>=trace.initial_orders?'#ea580c':'#1d4ed8',String(i+1)));
      const line=el('polyline',{points:'',fill:'none',stroke:'#2563eb','stroke-width':5,'stroke-linecap':'round','stroke-linejoin':'round',opacity:0.88});
      const riderG=el('g',{id:'rider-g'});
      el('circle',{cx:0,cy:0,r:12,fill:'#ea580c',stroke:'#fff','stroke-width':3},riderG);
      el('text',{x:0,y:4,'text-anchor':'middle',fill:'#fff','font-size':11},riderG).textContent='🛵';

      function renderEnsemble(move){
        const panel=$('ens-panel');
        const ens=move&&move.ensemble;
        if(!ens){panel.style.display='none';return}
        panel.style.display='';
        const votes=ens.votes, chosen=ens.chosen, meanZ=ens.mean_z;
        const agree=votes.filter(v=>v===chosen).length;
        const badge=$('ens-badge');
        badge.textContent=agree+'/'+votes.length+' agree → '+DIRS[chosen];
        badge.className='ens-badge'+(agree<votes.length?' split':'');
        $('ens-votes').innerHTML=votes.map((v,i)=>
          `<div class="vchip ${v===chosen?'agree':''}"><div class="vn">Seed ${i}</div><div class="vd">${ARROWS[v]}</div></div>`
        ).join('');
        const lo=Math.min(...meanZ), hi=Math.max(...meanZ), span=Math.max(0.01,hi-lo);
        $('ens-qbars').innerHTML=meanZ.map((z,i)=>{
          const pct=Math.max(10,Math.round(((z-lo)/span)*88+12));
          const isW=i===chosen;
          return `<div class="q-row"><div class="q-dir ${isW?'chosen':''}">${DIRS[i]}</div>`
                +`<div class="q-track"><div class="q-fill ${isW?'chosen':''}" style="width:${pct}%"></div></div>`
                +`<div class="q-val">${z>=0?'+':''}${z.toFixed(2)}</div></div>`;
        }).join('');
      }

      function stop(){if(timer){clearInterval(timer);timer=null}$('play').textContent='▶ Play'}
      function draw(){
        const p=trace.points[Math.min(frame,trace.points.length-1)], move=trace.moves[frame-1], nextMove=trace.moves[frame];
        line.setAttribute('points',trace.points.slice(0,frame+1).map(xy).join(' '));
        riderG.setAttribute('transform',`translate(${p[1]*40+20},${p[0]*40+20})`);
        customers.forEach(([dot,txt],i)=>{
          let visible=i<trace.initial_orders||frame>=trace.new_order_step;
          dot.style.display=txt.style.display=visible?'':'none';
        });
        $('model').textContent=data.model;
        $('stage').textContent=data.stage.label+' · '+data.stage.episode.toLocaleString()+' practice trips';
        $('progress').style.width=(100*frame/Math.max(1,trace.moves.length))+'%';
        $('action').textContent=move?('Move '+frame+': '+move.action):'Ready to deliver';
        $('feedback').textContent=move?move.feedback:'Press Play or Step to watch the multi-stop RL agent route.';
        renderEnsemble(move||nextMove);
        $('reward').textContent=move?('Step reward: '+(move.reward>=0?'+':'')+move.reward):'';
        let delivered=move?move.delivered_count:0, orders=move?move.order_count:trace.initial_orders;
        const doneNow=frame===trace.moves.length;
        $('result').textContent=doneNow?(trace.delivered?'✅ All delivered!':'❌ Not all delivered'):'🛵 Delivering…';
        $('result').className='title '+(doneNow?(trace.delivered?'good':'bad'):'');
        $('orders').textContent=delivered+' / '+orders;
        $('steps').textContent=(trace.pickup_steps+frame)+' / '+(trace.pickup_steps+trace.moves.length);
        $('minutes').textContent=(move?move.minutes:trace.pickup_minutes).toFixed(1)+' min';
        $('total').textContent=(move?move.total:trace.pickup_reward).toFixed(1);
        $('step').disabled=frame>=trace.moves.length;
      }
      const SPEEDS=[{label:'1×',ms:360},{label:'2×',ms:140},{label:'0.5×',ms:720}];
      let speedIdx=0;
      $('speed').onclick=()=>{
        speedIdx=(speedIdx+1)%SPEEDS.length;
        stepMs=SPEEDS[speedIdx].ms;
        $('speed').textContent=SPEEDS[speedIdx].label;
        if(timer){stop();startPlay()}
      };
      function startPlay(){
        if(frame>=trace.moves.length)frame=0;
        draw();
        $('play').textContent='❚❚ Pause';
        timer=setInterval(()=>{frame++;draw();if(frame>=trace.moves.length)stop()},stepMs);
      }
      $('step').onclick=()=>{stop();if(frame<trace.moves.length){frame++;draw()}};
      $('reset').onclick=()=>{stop();frame=0;draw()};
      $('play').onclick=()=>{if(timer){stop();return}startPlay()};
      draw();
    </script></body></html>'''.replace("__DATA__", payload)
