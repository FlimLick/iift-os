/* LIFT/OS real-time gyro sonification. No sample interpolation or audio resynthesis.
   x1 is delayed direct monitoring. x>1 scans recent sensor data with moving grains.
   A faster read head necessarily revisits history to maintain continuous output. */
class LiftGyroStream extends AudioWorkletProcessor {
 constructor(){super();this.cap=4096;this.ts=new Float64Array(this.cap);this.x=new Float32Array(this.cap);this.y=new Float32Array(this.cap);this.z=new Float32Array(this.cap);this.count=0;this.arrival=-1e9;this.last=-Infinity;this.active=true;this.mult=16;this.axis='all';this.scale=10;this.history=1000;this.seam=3;this.head=null;this.tail=null;this.next=0;this.direct=0;this.reportAt=0;this.clipped=0;this.port.onmessage=e=>this.message(e.data);}
 clear(){this.count=0;this.arrival=-1e9;this.last=-Infinity;this.head=null;this.tail=null;this.next=0;this.direct=0;}
 message(m){if(!m)return;
  if(m.type==='stop'){this.active=false;return;}
  if(m.type==='clear'){this.clear();return;}
  if(m.type==='config'){const mult=Math.min(128,Math.max(1,+m.mult||1)),history=Math.min(4000,Math.max(250,+m.history||1000)),seam=m.seam===0?0:3;
   if(mult!==this.mult||history!==this.history||seam!==this.seam){this.head=null;this.tail=null;this.next=0;this.direct=0;}
   this.mult=mult;this.history=history;this.seam=seam;this.axis=['all','0','1','2'].includes(m.axis)?m.axis:'all';this.scale=Math.max(1,Math.min(250,+m.scale||10));return;}
  if(m.type==='samples'){for(const r of m.rows||[]){if(!r||r.length!==4||!r.every(Number.isFinite)||r[0]<=this.last)continue;if(this.count&&r[0]-this.last>350)this.clear();const i=this.count%this.cap;this.ts[i]=r[0];this.x[i]=r[1];this.y[i]=r[2];this.z[i]=r[3];this.count++;this.last=r[0];this.arrival=currentFrame;}}
 }
 oldest(){return Math.max(0,this.count-this.cap);}
 stamp(i){return this.ts[i%this.cap];}
 nearest(t,guess){const lo=this.oldest(),hi=this.count-1;if(hi<=lo)return lo;let a=lo,b=hi;
  if(Number.isFinite(guess)&&guess>=lo&&guess<=hi&&this.stamp(guess)<=t){a=guess;}
  while(a<b){const mid=Math.floor((a+b)/2);if(this.stamp(mid)<t)a=mid+1;else b=mid;}
  if(a>lo&&Math.abs(this.stamp(a-1)-t)<=Math.abs(this.stamp(a)-t))a--;return a;
 }
 makeGrain(frame){const available=this.last-this.stamp(this.oldest());if(available<Math.min(180,this.mult*12))return null;
  const span=Math.min(available,Math.max(this.history,this.mult*24),this.mult*140),length=Math.max(1,Math.floor(span/this.mult*sampleRate/1000)),fade=Math.min(Math.round(sampleRate*this.seam/1000),Math.floor(length/4));
  const t=this.last-(length-1)*this.mult*1000/sampleRate;
  return {start:t,frame,length,fade,cursor:this.nearest(t),end:frame+length};
 }
 sampleHead(g,frame){g.cursor=this.nearest(g.start+(frame-g.frame)*this.mult*1000/sampleRate,g.cursor);return g.cursor%this.cap;}
 channel(i,c){if(this.axis==='all')return c===0?this.x[i]*.67+this.y[i]*.33:this.z[i]*.67+this.y[i]*.33;return this.axis==='0'?this.x[i]:this.axis==='1'?this.y[i]:this.z[i];}
 process(inputs,outputs){const out=outputs[0];if(!out||!out.length)return this.active;const n=out[0].length;const gain=.22/this.scale;let mode='WAITING',lastGrain=0;
  for(let j=0;j<n;j++){const frame=currentFrame+j,age=(frame-this.arrival)*1000/sampleRate;let a=-1,b=-1,mix=1;
   if(this.active&&this.count>=2&&age<300){
    if(this.mult===1){const target=this.last+age-75;if(target>=this.stamp(this.oldest())&&target<=this.last+30){this.direct=this.nearest(target,this.direct);a=this.direct%this.cap;mode='DIRECT';}}
    else {
     if(!this.head||frame>=this.next){const g=this.makeGrain(frame);if(g){this.tail=this.head&&frame<this.head.end?this.head:null;this.head=g;this.next=frame+Math.max(1,g.length-g.fade);}}
     if(this.head&&frame<this.head.end){a=this.sampleHead(this.head,frame);mode='LIVE';lastGrain=this.head.length*1000/sampleRate;if(this.tail&&frame<this.tail.end&&this.head.fade>0){b=this.sampleHead(this.tail,frame);mix=Math.min(1,(frame-this.head.frame)/this.head.fade);}else this.tail=null;}
    }
   }else {this.head=null;this.tail=null;this.next=0;if(this.count>=2)mode='SIGNAL LOST';}
   for(let c=0;c<out.length;c++){let val=a<0?0:this.channel(a,c);if(b>=0)val=val*mix+this.channel(b,c)*(1-mix);val*=gain;if(Math.abs(val)>1)this.clipped++;out[c][j]=Math.max(-1,Math.min(1,val));}
  }
  if(currentFrame>=this.reportAt){this.reportAt=currentFrame+sampleRate/4;this.port.postMessage({type:'status',mode,grain:lastGrain,clipped:this.clipped});this.clipped=0;}
  return this.active;
 }
}
registerProcessor('lift-gyro-stream-v1',LiftGyroStream);
