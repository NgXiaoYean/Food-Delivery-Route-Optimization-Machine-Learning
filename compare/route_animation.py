"""Warehouse-style animated grid players with live AI Brain arrows, Q-value bars, and side-by-side racing.

The caller supplies genuine traces from ``compare.learning_view.replay``.
"""

import json


def animation_html(model, stage, trace):
    """Single-grid live player with AI Brain policy arrows, live 4-action Q-value bars, and speed controls."""
    data = json.dumps({"model": model, "stage": stage, "trace": trace},
                      separators=(",", ":")).replace("</", "<\\/")
    return r'''<!doctype html><html><head><meta charset="utf-8"><style>
      *{box-sizing:border-box}
      body{font-family:Inter,system-ui,-apple-system,sans-serif;color:#111827;margin:0;background:#fff;padding:12px}
      .wrap{display:grid;grid-template-columns:minmax(270px,360px) minmax(240px,1fr);gap:18px;align-items:start}
      svg{display:block;width:100%;max-width:360px;height:auto;border:1.5px solid #cbd5e1;border-radius:12px;background:#f8fafc;box-shadow:0 2px 6px rgba(15,23,42,.06)}
      .toolbar{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:10px 0 8px}
      button{border:1px solid #cbd5e1;border-radius:8px;background:#fff;padding:6px 11px;color:#111827;font-size:13px;font-weight:600;cursor:pointer;transition:all .15s}
      button:hover:not(:disabled){background:#f8fafc;border-color:#94a3b8}
      button.primary{background:#ea580c;color:#fff;border-color:#ea580c}
      button.primary:hover{background:#c2410c}
      button.speed{padding:5px 8px;font-size:12px;color:#475569}
      button.speed.active{background:#111827;color:#fff;border-color:#111827}
      button:disabled{opacity:.4;cursor:default}
      .brain-toggle{display:inline-flex;align-items:center;gap:5px;font-size:12.5px;color:#374151;font-weight:600;margin-left:auto;cursor:pointer;user-select:none}
      .legend{font-size:11.5px;color:#64748b;display:flex;flex-wrap:wrap;gap:8px;margin-top:4px}
      .card{border:1px solid #e5e7eb;border-radius:12px;padding:13px 14px;margin-bottom:10px;background:#fff}
      .eyebrow{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.06em;color:#6b7280;margin-bottom:4px}
      .title{font-size:16px;font-weight:800;color:#111827}
      .sub{font-size:12.5px;color:#4b5563;margin-top:3px;line-height:1.4}
      .why-box{background:#eff6ff;border:1px solid #bfdbfe;border-radius:9px;padding:8px 10px;margin:8px 0 10px;font-size:13px;color:#1e3a8a;font-weight:600;line-height:1.4}
      .why-box.jam{background:#fef2f2;border-color:#fecaca;color:#991b1b}
      .why-box.done{background:#f0fdf4;border-color:#bbf7d0;color:#166534}
      .q-row{display:grid;grid-template-columns:64px 1fr 56px;align-items:center;gap:8px;margin:6px 0;font-size:12.5px}
      .q-dir{font-weight:700;color:#374151;display:flex;align-items:center;gap:4px}
      .q-dir.chosen{color:#2563eb}
      .q-track{height:10px;background:#f1f5f9;border-radius:99px;overflow:hidden;position:relative}
      .q-fill{height:100%;border-radius:99px;background:#94a3b8;transition:width .22s ease}
      .q-fill.chosen{background:#2563eb}
      .q-fill.jam{background:#f97316}
      .q-val{text-align:right;font-variant-numeric:tabular-nums;font-weight:600;color:#374151;font-size:12px}
      .tag{font-size:10px;font-weight:700;padding:1px 5px;border-radius:99px;margin-left:3px}
      .tag.jam{background:#fee2e2;color:#b91c1c}
      .tag.wall{background:#e2e8f0;color:#475569}
      .tag.cust{background:#dcfce7;color:#15803d}
      .metrics{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:8px}
      .metric{background:#f8fafc;border:1px solid #e5e7eb;border-radius:9px;padding:8px 10px}
      .metric .m-lbl{font-size:11px;color:#6b7280;font-weight:600}
      .metric .m-val{font-size:15px;font-weight:800;color:#111827;margin-top:2px}
      .good{color:#15803d!important}.bad{color:#b91c1c!important}
      .bar{height:7px;border-radius:5px;background:#e5e7eb;overflow:hidden;margin-top:8px}
      .fill{height:100%;background:#ea580c;transition:width .22s ease}
      #rider-group{transition:transform .22s ease}
      @media(max-width:640px){.wrap{grid-template-columns:1fr}svg{max-width:320px}}
    </style></head><body><div class="wrap">
      <div>
        <svg id="grid" viewBox="0 0 400 400" aria-label="Animated delivery route"></svg>
        <div class="toolbar">
          <button id="play" class="primary">▶ Play</button>
          <button id="step">Step</button>
          <button id="reset">Reset</button>
          <button class="speed" data-ms="720">0.5×</button>
          <button class="speed active" data-ms="360">1×</button>
          <button class="speed" data-ms="140">2×</button>
        </div>
        <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px">
          <div class="legend"><span>🟢 Start</span><span>🔵 Customer</span><span>🔴 Jam (2× slow)</span><span>🛵 Rider</span></div>
          <label class="brain-toggle" id="arrows-wrap"><input type="checkbox" id="show-arrows" checked> 🧠 AI arrows</label>
        </div>
      </div>
      <div>
        <div class="card">
          <div class="eyebrow">AI Brain · Live decision</div>
          <div class="title" id="action">Ready to start</div>
          <div class="why-box" id="why">Press Play or Step to watch how the AI steers around traffic jams.</div>
          <div id="q-bars"></div>
          <div class="sub" id="reward"></div>
        </div>
        <div class="card">
          <div class="eyebrow" id="model"></div>
          <div class="title" id="result">Ready</div>
          <div class="sub" id="stage"></div>
          <div class="bar"><div id="progress" class="fill"></div></div>
          <div class="metrics">
            <div class="metric"><div class="m-lbl">Moves</div><div class="m-val" id="steps">0 / 0</div></div>
            <div class="metric"><div class="m-lbl">Simulated time</div><div class="m-val" id="minutes">0.0 min</div></div>
            <div class="metric"><div class="m-lbl">Traffic jams hit</div><div class="m-val" id="jams">0</div></div>
            <div class="metric"><div class="m-lbl">Cumulative score</div><div class="m-val" id="total">0.0</div></div>
          </div>
        </div>
      </div>
    </div><script>
      const data=__DATA__, trace=data.trace, $=id=>document.getElementById(id), ns='http://www.w3.org/2000/svg';
      const svg=$('grid'), hot=new Set(trace.hotspots.map(p=>p.join(',')));
      const ARROWS=['↑','↓','←','→'], DIRS=['↑ Up','↓ Down','← Left','→ Right'];
      let frame=0, timer=null, stepMs=360;
      function el(tag,attrs,parent){let x=document.createElementNS(ns,tag);for(let [k,v] of Object.entries(attrs))x.setAttribute(k,v);(parent||svg).appendChild(x);return x}

      // Draw 10x10 city/warehouse grid
      for(let r=0;r<10;r++)for(let c=0;c<10;c++){
        let h=hot.has(r+','+c);
        el('rect',{x:c*40,y:r*40,width:40,height:40,fill:h?'#fee2e2':'#ffffff',stroke:'#e2e8f0','stroke-width':1});
        if(h){
          el('rect',{x:c*40+3,y:r*40+3,width:34,height:34,rx:6,fill:'#fecaca',opacity:0.7});
          el('text',{x:c*40+20,y:r*40+15,'text-anchor':'middle',fill:'#dc2626','font-size':10,'font-weight':800}).textContent='JAM';
        }
      }

      // Layer for AI Brain policy arrows (every cell shows preferred turn)
      const arrowLayer=el('g',{id:'arrow-layer'});
      if(trace.policy_field){
        for(let r=0;r<10;r++)for(let c=0;c<10;c++){
          let a=trace.policy_field[r][c];
          if(a>=0 && a<4){
            let h=hot.has(r+','+c);
            let t=el('text',{x:c*40+20,y:r*40+(h?31:25),'text-anchor':'middle',fill:h?'#991b1b':'#94a3b8','font-size':14,'font-weight':700,opacity:0.75},arrowLayer);
            t.textContent=ARROWS[a];
          }
        }
      } else {
        $('arrows-wrap').style.display='none';
      }

      const line=el('polyline',{points:'',fill:'none',stroke:'#2563eb','stroke-width':5,'stroke-linecap':'round','stroke-linejoin':'round',opacity:0.88});
      function pin(p,color,txt){
        el('circle',{cx:p[1]*40+20,cy:p[0]*40+20,r:14,fill:color,stroke:'#fff','stroke-width':2.5});
        el('text',{x:p[1]*40+20,y:p[0]*40+24,'text-anchor':'middle',fill:'#fff','font-size':11,'font-weight':800}).textContent=txt;
      }
      pin(trace.start,'#15803d','R');
      pin(trace.dest,'#1d4ed8','C');

      const riderG=el('g',{id:'rider-group'});
      el('circle',{cx:0,cy:0,r:13,fill:'#ea580c',stroke:'#fff','stroke-width':3},riderG);
      el('text',{x:0,y:4,'text-anchor':'middle',fill:'#fff','font-size':12},riderG).textContent='🛵';

      function stop(){if(timer){clearInterval(timer);timer=null}$('play').textContent='▶ Play'}
      function renderQ(move){
        const box=$('q-bars');
        if(!move || !move.q_values){box.innerHTML='';return}
        const qs=move.q_values, tags=move.neighbors||[];
        const lo=Math.min(...qs), hi=Math.max(...qs), span=Math.max(0.01, hi-lo);
        let html='';
        for(let i=0;i<4;i++){
          const chosen=i===move.action_idx;
          const pct=Math.max(10, Math.round(((qs[i]-lo)/span)*90+10));
          const t=tags[i];
          const badge=t==='jam'?'<span class="tag jam">Jam</span>':t==='wall'?'<span class="tag wall">Edge</span>':t==='customer'?'<span class="tag cust">Goal</span>':'';
          const fillCls=chosen?'chosen':(t==='jam'?'jam':'');
          html+=`<div class="q-row"><div class="q-dir ${chosen?'chosen':''}">${DIRS[i]}</div>`
               +`<div class="q-track"><div class="q-fill ${fillCls}" style="width:${pct}%"></div></div>`
               +`<div class="q-val">${qs[i].toFixed(1)}${badge}</div></div>`;
        }
        box.innerHTML=html;
      }

      function draw(){
        const p=trace.points[Math.min(frame,trace.points.length-1)];
        const move=trace.moves[frame-1];
        const nextMove=trace.moves[frame];
        line.setAttribute('points',trace.points.slice(0,frame+1).map(q=>(q[1]*40+20)+','+(q[0]*40+20)).join(' '));
        riderG.setAttribute('transform',`translate(${p[1]*40+20},${p[0]*40+20})`);
        $('model').textContent=data.model;
        $('stage').textContent=data.stage.label+' · '+data.stage.episode.toLocaleString()+' practice trips';
        $('progress').style.width=(100*frame/Math.max(1,trace.moves.length))+'%';
        $('action').textContent=move?('Move '+frame+': '+move.action):'Ready at Restaurant (R)';
        const why=$('why');
        why.textContent=move?(move.why||move.feedback):'Press Play or Step to watch how the AI navigates to the customer (C).';
        why.className='why-box'+(frame===trace.moves.length&&trace.delivered?' done':(move&&move.hit_jam?' jam':''));
        renderQ(move||nextMove);
        $('reward').textContent=move?('Step reward: '+(move.reward>=0?'+':'')+move.reward):'Each bar shows the AI score for turning Up, Down, Left, or Right.';
        const doneNow=frame===trace.moves.length;
        $('result').textContent=doneNow?(trace.delivered?'✅ Delivered!':'❌ Did not arrive'):'🛵 Delivering…';
        $('result').className='title '+(doneNow?(trace.delivered?'good':'bad'):'');
        $('steps').textContent=frame+' / '+trace.steps;
        $('minutes').textContent=(move?move.minutes.toFixed(1):'0.0')+' min';
        $('jams').textContent=move?move.jams_so_far:0;
        $('total').textContent=move?move.total.toFixed(1):'0.0';
        $('step').disabled=frame>=trace.moves.length;
      }

      $('show-arrows').onchange=e=>{arrowLayer.style.display=e.target.checked?'':'none'};
      document.querySelectorAll('button.speed').forEach(btn=>{
        btn.onclick=()=>{
          document.querySelectorAll('button.speed').forEach(b=>b.classList.remove('active'));
          btn.classList.add('active');
          stepMs=Number(btn.dataset.ms);
          if(timer){stop();startPlay()}
        };
      });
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
    </script></body></html>'''.replace("__DATA__", data)


def race_animation_html(left_title, left_sub, left_trace, right_title, right_sub, right_trace):
    """Side-by-side synchronized live race on the exact same traffic map (e.g. Untrained vs Trained)."""
    payload = json.dumps({
        "left": {"title": left_title, "sub": left_sub, "trace": left_trace},
        "right": {"title": right_title, "sub": right_sub, "trace": right_trace},
    }, separators=(",", ":")).replace("</", "<\\/")
    return r'''<!doctype html><html><head><meta charset="utf-8"><style>
      *{box-sizing:border-box}
      body{font-family:Inter,system-ui,-apple-system,sans-serif;color:#111827;margin:0;background:#fff;padding:12px}
      .top-bar{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px;padding:10px 12px;background:#f8fafc;border:1px solid #e5e7eb;border-radius:12px}
      button{border:1px solid #cbd5e1;border-radius:8px;background:#fff;padding:6px 12px;color:#111827;font-size:13px;font-weight:600;cursor:pointer}
      button.primary{background:#ea580c;color:#fff;border-color:#ea580c}
      button.speed{padding:5px 8px;font-size:12px;color:#475569}
      button.speed.active{background:#111827;color:#fff;border-color:#111827}
      button:disabled{opacity:.4}
      .brain-toggle{display:inline-flex;align-items:center;gap:5px;font-size:12.5px;color:#374151;font-weight:600;margin-left:auto;cursor:pointer}
      .race-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}
      .lane{border:1px solid #e5e7eb;border-radius:14px;padding:12px;background:#fff}
      .lane.winner{border-color:#86efac;background:#f0fdf4}
      .lane-head{display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:8px}
      .lane-title{font-size:15px;font-weight:800;color:#111827}
      .lane-sub{font-size:12px;color:#6b7280}
      .badge{font-size:11.5px;font-weight:700;padding:3px 9px;border-radius:99px;background:#e2e8f0;color:#334155;white-space:nowrap}
      .badge.good{background:#dcfce7;color:#15803d}
      .badge.bad{background:#fee2e2;color:#b91c1c}
      svg{display:block;width:100%;max-width:340px;margin:0 auto;height:auto;border:1.5px solid #cbd5e1;border-radius:10px;background:#fff}
      .stats{display:grid;grid-template-columns:repeat(3,1fr);gap:6px;margin-top:9px;text-align:center}
      .st{background:#f8fafc;border:1px solid #e5e7eb;border-radius:8px;padding:6px}
      .st .l{font-size:10.5px;color:#6b7280;font-weight:600}
      .st .v{font-size:14px;font-weight:800;color:#111827;margin-top:1px}
      .rider-g{transition:transform .22s ease}
      @media(max-width:680px){.race-grid{grid-template-columns:1fr}}
    </style></head><body>
      <div class="top-bar">
        <button id="play" class="primary">▶ Start Race</button>
        <button id="step">Step</button>
        <button id="reset">Reset</button>
        <button class="speed" data-ms="680">0.5×</button>
        <button class="speed active" data-ms="320">1×</button>
        <button class="speed" data-ms="120">2×</button>
        <label class="brain-toggle"><input type="checkbox" id="show-arrows" checked> 🧠 Show AI Brain arrows</label>
      </div>
      <div class="race-grid">
        <div class="lane" id="lane-left">
          <div class="lane-head"><div><div class="lane-title" id="t-left"></div><div class="lane-sub" id="s-left"></div></div><span class="badge" id="b-left">Ready</span></div>
          <svg id="svg-left" viewBox="0 0 400 400"></svg>
          <div class="stats">
            <div class="st"><div class="l">Moves</div><div class="v" id="mv-left">0</div></div>
            <div class="st"><div class="l">Time</div><div class="v" id="tm-left">0.0 min</div></div>
            <div class="st"><div class="l">Jams hit</div><div class="v" id="jm-left">0</div></div>
          </div>
        </div>
        <div class="lane" id="lane-right">
          <div class="lane-head"><div><div class="lane-title" id="t-right"></div><div class="lane-sub" id="s-right"></div></div><span class="badge" id="b-right">Ready</span></div>
          <svg id="svg-right" viewBox="0 0 400 400"></svg>
          <div class="stats">
            <div class="st"><div class="l">Moves</div><div class="v" id="mv-right">0</div></div>
            <div class="st"><div class="l">Time</div><div class="v" id="tm-right">0.0 min</div></div>
            <div class="st"><div class="l">Jams hit</div><div class="v" id="jm-right">0</div></div>
          </div>
        </div>
      </div>
    <script>
      const data=__DATA__, $=id=>document.getElementById(id), ns='http://www.w3.org/2000/svg';
      const ARROWS=['↑','↓','←','→'];
      const maxFrames=Math.max(data.left.trace.moves.length, data.right.trace.moves.length);
      let frame=0, timer=null, stepMs=320;
      const arrowLayers=[];

      function buildBoard(side, lineColor, riderColor){
        const cfg=data[side], tr=cfg.trace, svg=$('svg-'+side);
        $('t-'+side).textContent=cfg.title;
        $('s-'+side).textContent=cfg.sub;
        const hot=new Set(tr.hotspots.map(p=>p.join(',')));
        function el(tag,attrs,p){let x=document.createElementNS(ns,tag);for(let [k,v] of Object.entries(attrs))x.setAttribute(k,v);(p||svg).appendChild(x);return x}
        for(let r=0;r<10;r++)for(let c=0;c<10;c++){
          let h=hot.has(r+','+c);
          el('rect',{x:c*40,y:r*40,width:40,height:40,fill:h?'#fee2e2':'#fff',stroke:'#e2e8f0'});
          if(h){
            el('rect',{x:c*40+3,y:r*40+3,width:34,height:34,rx:6,fill:'#fecaca',opacity:0.7});
            el('text',{x:c*40+20,y:r*40+15,'text-anchor':'middle',fill:'#dc2626','font-size':10,'font-weight':800}).textContent='JAM';
          }
        }
        const aLayer=el('g',{});
        arrowLayers.push(aLayer);
        if(tr.policy_field){
          for(let r=0;r<10;r++)for(let c=0;c<10;c++){
            let a=tr.policy_field[r][c];
            if(a>=0&&a<4){
              let h=hot.has(r+','+c);
              el('text',{x:c*40+20,y:r*40+(h?31:25),'text-anchor':'middle',fill:h?'#991b1b':'#94a3b8','font-size':14,'font-weight':700,opacity:0.75},aLayer).textContent=ARROWS[a];
            }
          }
        }
        const line=el('polyline',{points:'',fill:'none',stroke:lineColor,'stroke-width':5,'stroke-linecap':'round','stroke-linejoin':'round',opacity:0.88});
        function pin(p,color,txt){
          el('circle',{cx:p[1]*40+20,cy:p[0]*40+20,r:13,fill:color,stroke:'#fff','stroke-width':2.5});
          el('text',{x:p[1]*40+20,y:p[0]*40+24,'text-anchor':'middle',fill:'#fff','font-size':11,'font-weight':800}).textContent=txt;
        }
        pin(tr.start,'#15803d','R'); pin(tr.dest,'#1d4ed8','C');
        const rider=el('g',{class:'rider-g'});
        el('circle',{cx:0,cy:0,r:12,fill:riderColor,stroke:'#fff','stroke-width':3},rider);
        el('text',{x:0,y:4,'text-anchor':'middle',fill:'#fff','font-size':11},rider).textContent='🛵';
        return {tr, line, rider};
      }

      const L=buildBoard('left','#9333ea','#9333ea');
      const R=buildBoard('right','#2563eb','#ea580c');

      function updateSide(side, obj){
        const tr=obj.tr, f=Math.min(frame, tr.moves.length);
        const p=tr.points[Math.min(f, tr.points.length-1)];
        const mv=tr.moves[f-1];
        obj.line.setAttribute('points', tr.points.slice(0, f+1).map(q=>(q[1]*40+20)+','+(q[0]*40+20)).join(' '));
        obj.rider.setAttribute('transform', `translate(${p[1]*40+20},${p[0]*40+20})`);
        $('mv-'+side).textContent=f;
        $('tm-'+side).textContent=(mv?mv.minutes.toFixed(1):'0.0')+' min';
        $('jm-'+side).textContent=mv?mv.jams_so_far:0;
        const done=f>=tr.moves.length && frame>0;
        const badge=$('b-'+side), lane=$('lane-'+side);
        if(done && tr.delivered){
          badge.textContent='🏁 Finished!'; badge.className='badge good'; lane.className='lane winner';
        } else if(done && !tr.delivered){
          badge.textContent='❌ Timed out'; badge.className='badge bad'; lane.className='lane';
        } else if(frame>0){
          badge.textContent='🛵 Moving…'; badge.className='badge'; lane.className='lane';
        } else {
          badge.textContent='Ready'; badge.className='badge'; lane.className='lane';
        }
      }

      function draw(){
        updateSide('left', L);
        updateSide('right', R);
        $('step').disabled=frame>=maxFrames;
      }
      function stop(){if(timer){clearInterval(timer);timer=null}$('play').textContent='▶ Start Race'}
      function startPlay(){
        if(frame>=maxFrames)frame=0;
        draw();
        $('play').textContent='❚❚ Pause';
        timer=setInterval(()=>{frame++;draw();if(frame>=maxFrames)stop()},stepMs);
      }
      $('show-arrows').onchange=e=>arrowLayers.forEach(g=>g.style.display=e.target.checked?'':'none');
      document.querySelectorAll('button.speed').forEach(btn=>{
        btn.onclick=()=>{
          document.querySelectorAll('button.speed').forEach(b=>b.classList.remove('active'));
          btn.classList.add('active');
          stepMs=Number(btn.dataset.ms);
          if(timer){stop();startPlay()}
        };
      });
      $('step').onclick=()=>{stop();if(frame<maxFrames){frame++;draw()}};
      $('reset').onclick=()=>{stop();frame=0;draw()};
      $('play').onclick=()=>{if(timer){stop();return}startPlay()};
      draw();
    </script></body></html>'''.replace("__DATA__", payload)
