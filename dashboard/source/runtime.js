// Loads the CSV data, runs the calculations and draws the charts of page.html
(function(){
 const RAW=window.__RAW; const ds={},calcs={},draws={},onD=[]; let params={rate_pp:5,infl_pp:10,passed_pct:70};
 for(const k in RAW){ds[k]=d3.csvParse(RAW[k]).map(r=>{for(const c in r)if(r[c]==='')r[c]=null;return r});}
 const get=id=>{if(ds[id])return{status:'ok',data:ds[id]};const c=calcs[id];if(!c)return{status:'missing',data:[]};
  const inp=c.inputs.map(i=>get(i).data);return{status:'ok',data:c.fn(...inp)}};
 const run=n=>{document.querySelectorAll('[data-draw="'+n+'"]').forEach(el=>{if(el.closest('[hidden]'))return;const f=draws[n];try{if(typeof f==='function')f(el);else{if(!el.__m){el.replaceChildren();el.__m={v:f.mount?f.mount(el):undefined}};f.update&&f.update(el,el.__m.v)}}catch(e){console.error('DRAW '+n+': '+e.message)}})};
 const all=()=>{onD.forEach(f=>f());Object.keys(draws).forEach(run)};
 window.dash={data:get,calc:(id,o)=>{calcs[id]=o},draw:(n,f)=>{if(f){draws[n]=f}else run(n)},onData:f=>onD.push(f),colors:['var(--s1)','var(--s2)','var(--s3)'],params:()=>params,setParams:p=>{Object.assign(params,p);all()},setLink:()=>{},refresh(){}};
 window.__all=all;window.__go=()=>{all();new MutationObserver(ms=>{if(ms.some(m=>m.attributeName==='hidden'&&!m.target.hidden))all()}).observe(document.body,{attributes:true,subtree:true,attributeFilter:['hidden']});let w=innerWidth;addEventListener('resize',()=>{if(innerWidth!==w){w=innerWidth;all()}})};
})();
