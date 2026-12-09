/* LIFT/OS 4.5 - broadband spectral modelling sonifier.
   Inspired by deterministic + stochastic spectral modeling synthesis (Serra/Smith).
   The residual is measured, not a generic added hiss. Its spectral envelope is
   scaled with pitch and synthesized continuously using a time-varying FIR.
   This is a statistical sonification, not exact recovery of unmeasured vibration.
   No captured waveform grains are played in the multiplied modes. */
const TAU=2*Math.PI,GRID=.5,TABLE=4096,FIR=25,M=32,INTERP=16,PHASES=128;
const cosTable=new Float32Array(TABLE+1);
for(let i=0;i<=TABLE;i++)cosTable[i]=Math.cos(TAU*i/TABLE);
const clamp=(v,l,h)=>Math.min(h,Math.max(l,v)),wrap=v=>v-TAU*Math.round(v/TAU);
const osc=p=>{const x=p*TABLE,i=Math.floor(x);return cosTable[i]+(cosTable[i+1]-cosTable[i])*(x-i);};
const sinc=x=>Math.abs(x)<1e-9?1:Math.sin(Math.PI*x)/(Math.PI*x);
const interpolator=Array.from({length:PHASES},(_,p)=>{
 const f=p/PHASES,a=new Float32Array(INTERP);let sum=0;
 for(let j=0;j<INTERP;j++){const x=j-(INTERP/2-1)+f,w=.5+.5*Math.cos(Math.PI*x/(INTERP/2));a[j]=.92*sinc(.92*x)*Math.max(0,w);sum+=a[j];}
 for(let j=0;j<INTERP;j++)a[j]/=sum;return a;
});
function noiseState(seed){const h=new Float64Array(FIR);h[(FIR-1)/2]=1;return {seed:seed|0,h,target:h.slice(),white:new Float64Array(FIR),out:new Float64Array(32),wp:0,op:0,fast:0,rms:0,amp:0,lastMean:0,initialized:false,model:null,coherent:[],tonePower:0,resPower:0};}
function random(n){let x=n.seed;x^=x<<13;x^=x>>>17;x^=x<<5;n.seed=x|0;return ((x>>>0)/4294967296-.5)*Math.sqrt(12);}
function fitTone(x,w,t,f){
 const n=x.length,c=new Float64Array(n),s=new Float64Array(n);let sw=0,cm=0,sm=0;
 for(let i=0;i<n;i++){const p=TAU*f*t[i];c[i]=Math.cos(p);s[i]=Math.sin(p);sw+=w[i];cm+=w[i]*c[i];sm+=w[i]*s[i];}
 cm/=sw;sm/=sw;let cc=0,ss=0,cs=0,xc=0,xs=0,energy=0;
 for(let i=0;i<n;i++){c[i]-=cm;s[i]-=sm;const a=w[i];cc+=a*c[i]*c[i];ss+=a*s[i]*s[i];cs+=a*c[i]*s[i];xc+=a*x[i]*c[i];xs+=a*x[i]*s[i];energy+=a*x[i]*x[i];}
 const d=cc*ss-cs*cs;if(d<1e-10||energy<1e-12)return null;
 const a=(xc*ss-xs*cs)/d,b=(xs*cc-xc*cs)/d;let residual=0;
 for(let i=0;i<n;i++){const e=x[i]-a*c[i]-b*s[i];residual+=w[i]*e*e;}
 return {f,a,b,cm,sm,c,s,fraction:clamp((energy-residual)/energy,0,1),amp:Math.hypot(a,b),phase:Math.atan2(-b,a)/TAU};
}
// Derive a normalized linear-phase shaping FIR from the measured residual.
// The source's actual residual RMS controls amplitude independently.
function residualFIR(x,w,t,fs){
 const power=new Float64Array(M/2+1);let norm=0;
 for(let i=0;i<x.length;i++)norm+=w[i]*w[i];
 for(let b=0;b<power.length;b++){const omega=TAU*b*fs/M;let re=0,im=0;for(let i=0;i<x.length;i++){const q=x[i]*w[i],p=omega*t[i];re+=q*Math.cos(p);im-=q*Math.sin(p);}power[b]=(re*re+im*im)/Math.max(1e-12,norm);}
 const mag=power.map((v,b)=>Math.sqrt(.5*v+.25*power[Math.max(0,b-1)]+.25*power[Math.min(power.length-1,b+1)]));
 const h=new Float64Array(FIR),half=(FIR-1)/2;let energy=0;
 for(let i=0;i<FIR;i++){const j=i-half;let sum=mag[0]+mag[M/2]*Math.cos(Math.PI*j);for(let b=1;b<M/2;b++)sum+=2*mag[b]*Math.cos(TAU*b*j/M);h[i]=sum/M*(.5+.5*Math.cos(Math.PI*j/(half+1)));energy+=h[i]*h[i];}
 if(energy<1e-18){h.fill(0);h[half]=1;}else{const z=Math.sqrt(energy);for(let i=0;i<FIR;i++)h[i]/=z;}return h;
}
class LiftGyroTexture extends AudioWorkletProcessor{
 constructor(){super();this.cap=256;this.rows=new Array(this.cap);this.count=0;this.last=-Infinity;this.arrival=-Infinity;this.active=true;this.mult=16;this.axis='all';this.scale=10;this.window=24;this.mode='hybrid';this.recon='hq';this.period=1000/60;this.hop=0;this.previous=null;this.analyzed=-Infinity;this.tracks=[[],[],[]];this.noise=[noiseState(123456789),noiseState(362436069),noiseState(521288629)];this.noisePhase=0;this.fs=60;this.span=0;this.reportAt=0;this.clipped=0;this.port.onmessage=e=>this.message(e.data);}
 clear(){this.count=0;this.last=-Infinity;this.arrival=-Infinity;this.period=1000/60;this.hop=0;this.previous=null;this.analyzed=-Infinity;this.tracks=[[],[],[]];this.noise=[noiseState(123456789),noiseState(362436069),noiseState(521288629)];this.noisePhase=0;this.fs=60;this.span=0;}
 get(i){return this.rows[i%this.cap];}
 message(m){
  if(!m)return;if(m.type==='stop'){this.active=false;return;}if(m.type==='clear'){this.clear();return;}
  if(m.type==='config'){const win=[16,24,32,48,64].includes(+m.window)?+m.window:24;
   if(win!==this.window){this.window=win;this.previous=null;this.hop=99;}
   const mult=clamp(+m.mult||1,1,128);if(this.mult===1&&mult>1)this.hop=99;this.mult=mult;
   this.axis=['all','0','1','2'].includes(m.axis)?m.axis:'all';this.scale=clamp(+m.scale||10,1,250);this.mode=['hybrid','residual','tones'].includes(m.model)?m.model:'hybrid';this.recon=m.recon==='nn'?'nn':'hq';return;}
  if(m.type!=='samples')return;
  let received=false;
  for(const r of m.rows||[]){if(!r||r.length!==4||!r.every(Number.isFinite)||r[0]<=this.last)continue;
   if(this.count&&r[0]-this.last>350)this.clear();
   const dt=this.count?clamp((r[0]-this.last)/1000,.003,.2):1/60;
   if(this.count){const d=r[0]-this.last;if(d>=3&&d<=100)this.period+=.1*(d-this.period);}
   for(let k=0;k<3;k++)this.observe(this.noise[k],r[0],r[k+1],dt);
   this.rows[this.count%this.cap]=r.slice();this.count++;this.last=r[0];this.arrival=currentFrame;this.hop++;received=true;
  }
  if(received&&this.mult>1&&this.hop>=2&&this.count>=12){this.hop=0;this.analyze();}
 }
 observe(q,t,value,dt){
  if(!q.initialized){q.lastMean=value;q.initialized=true;}
  q.lastMean+=(value-q.lastMean)*(1-Math.exp(-dt/.35));
  let predicted=q.lastMean;
  if(q.model&&t-q.model.t<250){
   predicted=q.model.mean;const time=(t-q.model.t)/1000;
   for(const a of q.model.tones){const p=TAU*a.f*time;predicted+=a.a*(Math.cos(p)-a.cm)+a.b*(Math.sin(p)-a.sm);}
  }
  const e=value-predicted,e2=e*e,k=1-Math.exp(-dt/(e2>q.fast?.018:.095));
  q.fast+=k*(e2-q.fast);
 }
 analyze(){
  const n=Math.min(this.count,this.window),data=Array.from({length:n},(_,i)=>this.get(this.count-n+i)),end=data[n-1][0],span=(end-data[0][0])/1000;if(span<.065)return;
  const fs=(n-1)/span,bins=Math.min(100,Math.floor(fs*.475/GRID));if(bins<3||fs<5||fs>250)return;
  this.fs=fs;this.span=span;const tau=new Float64Array(n),w=new Float64Array(n),mean=[0,0,0];let sw=0;
  for(let i=0;i<n;i++){const t=(data[i][0]-end)/1000;tau[i]=t;const weight=.5-.5*Math.cos(TAU*clamp((t+span)/span,0,1));w[i]=weight;sw+=weight;for(let k=0;k<3;k++)mean[k]+=weight*data[i][k+1];}
  if(sw<1)return;for(let k=0;k<3;k++)mean[k]/=sw;
  const rr=[new Float64Array(bins+1),new Float64Array(bins+1),new Float64Array(bins+1)],ii=rr.map(()=>new Float64Array(bins+1));
  for(let b=1;b<=bins;b++){const om=TAU*b*GRID;for(let i=0;i<n;i++){const co=Math.cos(om*tau[i])*w[i],si=-Math.sin(om*tau[i])*w[i];for(let k=0;k<3;k++){const x=data[i][k+1]-mean[k];rr[k][b]+=x*co;ii[k][b]+=x*si;}}}
  const mag=rr.map((r,k)=>r.map((v,b)=>2*Math.hypot(v,ii[k][b])/sw)),phase=rr.map((r,k)=>r.map((v,b)=>Math.atan2(ii[k][b],v)));
  const prev=this.previous,hop=prev?(end-prev.t)/1000:0,df=1/span;
  for(let k=0;k<3;k++){
   const q=this.noise[k],a=mag[k],ph=phase[k],max=Math.max(...a),threshold=Math.max(1e-6,max*.07),peaks=[];
   for(let b=1;b<=bins;b++){if(a[b]<threshold||a[b]<a[b-1]||(b<bins&&a[b]<=a[b+1]))continue;let off=0;
    if(b>1&&b<bins){const l=Math.log(Math.max(1e-12,a[b-1])),c=Math.log(Math.max(1e-12,a[b])),r=Math.log(Math.max(1e-12,a[b+1])),den=l-2*c+r;if(Math.abs(den)>1e-9)off=clamp(.5*(l-r)/den,-.5,.5);}
    const est=(b+off)*GRID;let f=est,phaseOK=false;
    if(prev&&hop>.008&&hop<.15&&b<prev.mag[k].length&&prev.mag[k][b]>threshold*.8){const fp=b*GRID+wrap(ph[b]-prev.phase[k][b]-TAU*b*GRID*hop)/(TAU*hop);if(fp>0&&fp<fs*.49&&Math.abs(fp-est)<Math.max(.65,df*.28)){f=.92*fp+.08*est;phaseOK=true;}}
    if(f>=Math.max(.7,.65/span))peaks.push({f,amp:a[b],phaseOK});
   }
   peaks.sort((u,v)=>v.amp-u.amp);
   const residual=Float64Array.from(data,r=>r[k+1]-mean[k]);let inputPower=0;for(let i=0;i<n;i++)inputPower+=w[i]*residual[i]*residual[i];inputPower/=sw;
   const selected=[],evidence=[],matched=new Set();
   for(const p of peaks){
    if(selected.length>=6||evidence.length>=12)break;
    if(selected.some(o=>Math.abs(o.f-p.f)<Math.max(.8,df*.55)))continue;
    const fit=fitTone(residual,w,tau,p.f);if(!fit)continue;
    const absolute=fit.amp*fit.amp*.5/Math.max(inputPower,1e-12);
    let old=null,dist=Math.max(.55,df*.20);
    for(const c of q.coherent){const d=Math.abs(c.f-p.f);if(!matched.has(c)&&d<dist){dist=d;old=c;}}
    if(old)matched.add(old);
    const streak=(old&&p.phaseOK?old.streak:0)+1;evidence.push({f:p.f,streak});
    // A strong predictable component can start immediately; weaker ones need
    // repeated phase-consistent observations. Most noise peaks are left in residual.
    const strong=fit.fraction>.83&&absolute>.55;
    const stable=streak>=4&&p.phaseOK&&fit.fraction>.34&&absolute>.12;
    if(!strong&&!stable)continue;
    const confidence=strong?1:clamp((fit.fraction-.23)/.45,.35,1);
    fit.a*=confidence;fit.b*=confidence;fit.amp*=confidence;
    for(let i=0;i<n;i++)residual[i]-=fit.a*fit.c[i]+fit.b*fit.s[i];
    selected.push(fit);
   }
   q.coherent=evidence;
   let power=0;for(let i=0;i<n;i++)power+=w[i]*residual[i]*residual[i];power/=sw;
   q.rms=Math.sqrt(Math.max(0,power));q.resPower=power;q.tonePower=Math.max(0,inputPower-power);
   q.target=residualFIR(residual,w,tau,fs);
   q.model={t:end,mean:mean[k],tones:selected.map(({f,a,b,cm,sm})=>({f,a,b,cm,sm}))};
   // Reduce residual envelope when a new coherent model explains nearly everything.
   if(inputPower>1e-9&&power/inputPower<.015)q.fast=Math.min(q.fast,Math.max(power*3,1e-10));
   this.match(k,selected,Math.max(.65,df*.35));
  }
  this.previous={t:end,mag,phase};this.analyzed=end;
 }
 match(k,peaks,tolerance){
  const tracks=this.tracks[k],used=new Set();for(const tr of tracks)tr.targetAmp=0;
  for(const p of peaks){let tr=null,d=tolerance;for(const a of tracks){if(used.has(a))continue;const diff=Math.abs(a.targetF-p.f);if(diff<d){d=diff;tr=a;}}
   if(!tr){if(tracks.length>=14)continue;tr={f:p.f,targetF:p.f,amp:0,targetAmp:0,phase:((p.phase*this.mult)%1+1)%1};tracks.push(tr);}
   used.add(tr);tr.targetF=p.f;tr.targetAmp=p.amp;
  }
 }
 nearest(t){let a=Math.max(0,this.count-this.cap),b=this.count-1;while(a<b){const m=(a+b)>>1;if(this.get(m)[0]<t)a=m+1;else b=m;}const lo=Math.max(0,this.count-this.cap);if(a>lo&&Math.abs(this.get(a-1)[0]-t)<=Math.abs(this.get(a)[0]-t))a--;return this.get(a);}
 tickNoise(q,rate){
  // Continuous independent excitation. FIR coefficients move slowly between measured envelopes.
  q.white[q.wp]=random(q);let y=0,energy=0;const step=1-Math.exp(-1/(rate*.035));
  for(let j=0;j<FIR;j++){q.h[j]+=(q.target[j]-q.h[j])*step;energy+=q.h[j]*q.h[j];y+=q.h[j]*q.white[(q.wp-j+FIR)%FIR];}
  q.wp=(q.wp+1)%FIR;q.op=(q.op+1)&31;q.out[q.op]=y/Math.sqrt(Math.max(.08,energy));
 }
 readNoise(q,phase){if(this.recon==='nn')return q.out[q.op];const c=interpolator[Math.min(PHASES-1,Math.floor(phase*PHASES))];let v=0;for(let j=0;j<INTERP;j++)v+=c[j]*q.out[(q.op-j+32)&31];return v;}
 process(inputs,outputs){
  const out=outputs[0];if(!out||!out.length)return this.active;
  const rate=sampleRate,n=out[0].length,gain=.22/this.scale,age=(currentFrame-this.arrival)*1000/rate,live=this.active&&this.count>=2&&age<250;
  const sourceRate=this.analyzed>-Infinity?this.fs:1000/this.period,noiseRate=clamp(sourceRate*this.mult,12,rate*.48),ratio=noiseRate/rate;
  if(live&&this.mult>1&&this.hop>=2&&this.count>=12){this.hop=0;this.analyze();}
  const mode=live?(this.mult===1?'DIRECT':this.analyzed>-Infinity?'LIVE TEXTURE':'ANALYZING'):(this.count?'SIGNAL LOST':'WAITING');
  const attack=1-Math.exp(-1/(rate*.009)),release=1-Math.exp(-1/(rate*.035)),freqStep=1-Math.exp(-1/(rate*.012));
  // RMS targets are measured from residual samples, with a fast envelope following impacts.
  const targets=this.noise.map(q=>live?Math.sqrt(Math.max(0,.78*q.fast+.22*q.rms*q.rms)):0);
  for(let j=0;j<n;j++){
   let x=0,y=0,z=0;
   if(live&&this.mult===1){const target=this.last+age+j*1000/rate-Math.max(35,this.period*2.2);if(target>=this.get(Math.max(0,this.count-this.cap))[0]&&target<=this.last+this.period){const r=this.nearest(target);x=r[1];y=r[2];z=r[3];}}
   else if(this.mult>1){
    this.noisePhase+=ratio;if(this.noisePhase>=1){this.noisePhase-=1;for(const q of this.noise)this.tickNoise(q,noiseRate);}
    for(let k=0;k<3;k++){
     let tone=0;const q=this.noise[k];q.amp+=(targets[k]-q.amp)*(targets[k]>q.amp?attack:release);
     for(const tr of this.tracks[k]){const target=live?tr.targetAmp:0;tr.amp+=(target-tr.amp)*(target>tr.amp?attack:release);tr.f+=(tr.targetF-tr.f)*freqStep;const hz=tr.f*this.mult;if(hz<rate*.46){if(tr.amp>1e-8)tone+=tr.amp*osc(tr.phase);tr.phase+=hz/rate;tr.phase-=Math.floor(tr.phase);}}
     const noise=this.readNoise(q,this.noisePhase)*q.amp;
     const v=this.mode==='tones'?tone:this.mode==='residual'?noise:tone+noise;
     if(k===0)x=v;else if(k===1)y=v;else z=v;
    }
   }
   let L=this.axis==='all'?x*.67+y*.33:this.axis==='0'?x:this.axis==='1'?y:z,R=this.axis==='all'?z*.67+y*.33:L;
   if(!this.active||!live&&age>390)L=R=0;
   L*=gain;R*=gain;if(Math.abs(L)>1||Math.abs(R)>1)this.clipped++;
   out[0][j]=clamp(L,-1,1);if(out[1])out[1][j]=clamp(R,-1,1);
  }
  for(let k=0;k<3;k++)this.tracks[k]=this.tracks[k].filter(t=>t.targetAmp>0||t.amp>1e-6);
  if(currentFrame>=this.reportAt){this.reportAt=currentFrame+rate/4;const tone=this.noise.reduce((s,q)=>s+q.tonePower,0),noise=this.noise.reduce((s,q)=>s+q.resPower,0);this.port.postMessage({type:'status',mode,analysisMs:this.span*1000,fs:this.fs,noisePct:tone+noise>1e-10?Math.round(100*noise/(tone+noise)):0,tracks:this.tracks.reduce((s,a)=>s+a.length,0),clipped:this.clipped});this.clipped=0;}
  return this.active;
 }
}
registerProcessor('lift-gyro-texture-v1',LiftGyroTexture);
