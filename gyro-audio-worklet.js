/* LIFT/OS 4.4: causal, phase-tracked spectral pitch multiplication.
 * The analysis follows recent RAW gyroscope measurements at their timestamps.
 * The synthesis runs continuously at the audio sample rate with independent
 * oscillator phases. No grain replay, buffer looping, or time compression.
 * x1 bypass is delayed nearest-neighbor monitoring; x>1 is a sinusoidal model.
 */
const TAU=2*Math.PI, GRID=.5, MAXBIN=100, TABLE=4096;
const cosine=new Float32Array(TABLE+1);
for(let i=0;i<=TABLE;i++)cosine[i]=Math.cos(TAU*i/TABLE);
function wrap(a){return a-TAU*Math.round(a/TAU);}
function clamp(x,a,b){return Math.max(a,Math.min(b,x));}
function oscillator(phase){const z=phase*TABLE,i=Math.floor(z);return cosine[i]+(cosine[i+1]-cosine[i])*(z-i);}
class LiftGyroPhase extends AudioWorkletProcessor {
 constructor(){
  super();this.cap=256;this.rows=new Array(this.cap);this.count=0;this.last=-Infinity;this.arrival=-Infinity;this.active=true;
  this.mult=16;this.axis='all';this.scale=10;this.window=24;this.period=1000/60;this.hop=0;this.analyzed=-Infinity;this.previous=null;
  this.tracks=[[],[],[]];this.direct=0;this.reportAt=0;this.clipped=0;this.fs=0;this.span=0;this.lastFreq=[0,0,0];
  this.port.onmessage=e=>this.message(e.data);
 }
 clear(){this.count=0;this.last=-Infinity;this.arrival=-Infinity;this.period=1000/60;this.hop=0;this.analyzed=-Infinity;this.previous=null;this.tracks=[[],[],[]];this.direct=0;this.fs=0;this.span=0;this.lastFreq=[0,0,0];}
 message(m){
  if(!m)return;if(m.type==='stop'){this.active=false;return;}if(m.type==='clear'){this.clear();return;}
  if(m.type==='config'){
   const win=[16,24,32,64].includes(+m.window)?+m.window:24, mult=clamp(+m.mult||1,1,128);
   if(win!==this.window){this.window=win;this.previous=null;this.hop=99;}
   if(mult!==this.mult&&this.mult===1)this.hop=99;
   this.mult=mult;this.axis=['all','0','1','2'].includes(m.axis)?m.axis:'all';this.scale=clamp(+m.scale||10,1,250);return;
  }
  if(m.type==='samples'){
   let received=false;for(const r of m.rows||[]){
    if(!r||r.length!==4||!r.every(Number.isFinite)||r[0]<=this.last)continue;
    if(this.count&&r[0]-this.last>350)this.clear();
    if(this.count){const d=r[0]-this.last;if(d>=3&&d<=100)this.period+=.08*(d-this.period);}
    this.rows[this.count%this.cap]=r.slice();this.count++;this.last=r[0];this.arrival=currentFrame;this.hop++;received=true;
   }
   // Analyze after every two fresh sensor readings; seeding history performs only one analysis.
   if(received&&this.mult>1&&this.hop>=2&&this.count>=Math.min(12,this.window)){this.hop=0;this.analyze();}
  }
 }
 get(i){return this.rows[i%this.cap];}
 analyze(){
  const n=Math.min(this.count,this.window),data=Array.from({length:n},(_,i)=>this.get(this.count-n+i));
  const end=data[n-1][0],span=(end-data[0][0])/1000;if(span<.065)return;
  const fs=(n-1)/span,bins=Math.min(MAXBIN,Math.floor(fs*.475/GRID));if(bins<3)return;
  this.fs=fs;this.span=span;
  const weights=new Float64Array(n),tau=new Float64Array(n),mean=[0,0,0];let total=0;
  // Causal Hann analysis: no future data, no interpolation of irregular sensor samples.
  for(let i=0;i<n;i++){const t=(data[i][0]-end)/1000;tau[i]=t;const p=clamp((t+span)/span,0,1);const w=.5-.5*Math.cos(TAU*p);weights[i]=w;total+=w;for(let k=0;k<3;k++)mean[k]+=w*data[i][k+1];}
  if(total<1)return;for(let k=0;k<3;k++)mean[k]/=total;
  const rr=[new Float64Array(bins+1),new Float64Array(bins+1),new Float64Array(bins+1)],ii=rr.map(()=>new Float64Array(bins+1));
  for(let b=1;b<=bins;b++){const omega=TAU*b*GRID;for(let i=0;i<n;i++){
    const co=Math.cos(omega*tau[i])*weights[i],si=-Math.sin(omega*tau[i])*weights[i];
    for(let k=0;k<3;k++){const x=data[i][k+1]-mean[k];rr[k][b]+=x*co;ii[k][b]+=x*si;}
  }}
  const mag=rr.map((r,k)=>r.map((v,b)=>2*Math.hypot(v,ii[k][b])/total)),ph=rr.map((r,k)=>r.map((v,b)=>Math.atan2(ii[k][b],v)));
  const prev=this.previous,hop=prev?(end-prev.t)/1000:0,df=1/span;
  for(let k=0;k<3;k++){
   const a=mag[k],p=ph[k],peak=Math.max(...a),threshold=Math.max(1e-5,peak*.035),peaks=[];
   // Track genuine local maxima instead of emitting every leakage bin as a separate tone.
   for(let b=1;b<=bins;b++){
    if(a[b]<threshold||a[b]<a[b-1]||(b<bins&&a[b]<=a[b+1]))continue;
    if(b===1&&a[b]<.00001)continue;
    let off=0;if(b>1&&b<bins){const l=Math.log(Math.max(1e-12,a[b-1])),c=Math.log(Math.max(1e-12,a[b])),r=Math.log(Math.max(1e-12,a[b+1])),den=l-2*c+r;if(Math.abs(den)>1e-9)off=clamp(.5*(l-r)/den,-.5,.5);}
    const estimate=(b+off)*GRID;let f=estimate;
    // Phase-vocoder instantaneous frequency at a fixed physical-frequency bin.
    if(prev&&hop>.008&&hop<.15&&b<prev.mag[k].length&&prev.mag[k][b]>threshold*.7){
      const phaseF=b*GRID+wrap(p[b]-prev.ph[k][b]-TAU*b*GRID*hop)/(TAU*hop);
      if(phaseF>0&&phaseF<fs*.49&&Math.abs(phaseF-estimate)<Math.max(.65,df*.35))f=.88*phaseF+.12*estimate;
    }
    peaks.push({f:clamp(f,.3,fs*.49),amp:a[b],phase:p[b]/TAU});
   }
   peaks.sort((x,y)=>y.amp-x.amp);
   const selected=[];for(const q of peaks){if(selected.every(x=>Math.abs(x.f-q.f)>Math.max(.55,df*.38)))selected.push(q);if(selected.length>=10)break;}
   this.lastFreq[k]=selected[0]?.f||0;
   this.match(k,selected,Math.max(.85,df*.45));
  }
  this.previous={t:end,mag,ph};this.analyzed=end;
 }
 match(k,peaks,tolerance){
  const tracks=this.tracks[k],used=new Set();
  for(const tr of tracks)tr.targetAmp=0;
  for(const p of peaks){
   let match=null,d=tolerance;for(const tr of tracks){if(used.has(tr))continue;const diff=Math.abs(tr.targetF-p.f);if(diff<d){d=diff;match=tr;}}
   if(!match){if(tracks.length>=16)continue;match={f:p.f,targetF:p.f,amp:0,targetAmp:0,phase:((p.phase*this.mult)%1+1)%1};tracks.push(match);}
   used.add(match);match.targetF=p.f;match.targetAmp=p.amp;
  }
 }
 nearest(t){let a=Math.max(0,this.count-this.cap),b=this.count-1;while(a<b){const m=(a+b)>>1;if(this.get(m)[0]<t)a=m+1;else b=m;}const lo=Math.max(0,this.count-this.cap);if(a>lo&&Math.abs(this.get(a-1)[0]-t)<=Math.abs(this.get(a)[0]-t))a--;return this.get(a);}
 process(inputs,outputs){
  const out=outputs[0];if(!out||!out.length)return this.active;const n=out[0].length,gain=.22/this.scale,rate=sampleRate;
  const age=(currentFrame-this.arrival)*1000/rate,live=this.active&&this.count>=2&&age<250;
  let mode=live?(this.mult===1?'DIRECT':this.analyzed>-Infinity?'PHASE':'ANALYZING'):(this.count?'SIGNAL LOST':'WAITING');
  const aa=1-Math.exp(-1/(rate*.012)),ar=1-Math.exp(-1/(rate*.026)),ff=1-Math.exp(-1/(rate*.012));
  if(live&&this.mult>1&&this.hop>=2&&this.count>=Math.min(12,this.window)){this.hop=0;this.analyze();}
  for(let j=0;j<n;j++){
   let x=0,y=0,z=0;
   if(live&&this.mult===1){
    // Small timestamp-based jitter buffer; nearest-neighbor only.
    const target=this.last+age+j*1000/rate-Math.max(35,this.period*2.2);
    if(target>=this.get(Math.max(0,this.count-this.cap))[0]&&target<=this.last+this.period){const row=this.nearest(target);x=row[1];y=row[2];z=row[3];}
   }else if(this.mult>1){
    for(let k=0;k<3;k++){let sum=0;for(const tr of this.tracks[k]){
      const target=live&&this.analyzed>-Infinity?tr.targetAmp:0;
      tr.amp+=(target-tr.amp)*(target>tr.amp?aa:ar);tr.f+=(tr.targetF-tr.f)*ff;
      const hz=tr.f*this.mult;
      if(tr.amp>1e-8&&hz<rate*.46){sum+=tr.amp*oscillator(tr.phase);tr.phase+=hz/rate;tr.phase-=Math.floor(tr.phase);}
     }
     if(k===0)x=sum;else if(k===1)y=sum;else z=sum;
    }
   }
   let L=this.axis==='all'?x*.67+y*.33:this.axis==='0'?x:this.axis==='1'?y:z;
   let R=this.axis==='all'?z*.67+y*.33:L;
   if(!this.active||!live&&age>390)L=R=0;
   L*=gain;R*=gain;if(Math.abs(L)>1||Math.abs(R)>1)this.clipped++;
   out[0][j]=clamp(L,-1,1);if(out[1])out[1][j]=clamp(R,-1,1);
  }
  // Recycle tracks only after their release; never reset phases at analysis boundaries.
  for(let k=0;k<3;k++)this.tracks[k]=this.tracks[k].filter(t=>t.targetAmp>0||t.amp>1e-6);
  if(currentFrame>=this.reportAt){this.reportAt=currentFrame+rate/4;this.port.postMessage({type:'status',mode,analysisMs:this.span*1000,fs:this.fs,tracks:this.tracks.reduce((a,b)=>a+b.length,0),peaks:this.lastFreq.slice(),clipped:this.clipped});this.clipped=0;}
  return this.active;
 }
}
registerProcessor('lift-gyro-phase-v2',LiftGyroPhase);
