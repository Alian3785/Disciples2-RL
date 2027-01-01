'use strict';
const data=window.FRONTIER, S=data.stats, U=data.units;
const $=id=>document.getElementById(id);
const all=s=>Array.from(document.querySelectorAll(s));
const icons={
 expand:'M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5',
 bag:'M5 8h14l2 12H3zM9 8V5a3 3 0 016 0v3M5 12h14M11 12v3h2v-3',
 bottle:'M9 3h6m-5 0v6l-5 8q-2 4 3 4h8q5 0 3-4l-5-8V3M8 13h8',
 shop:'M4 10v11h16V10M2 9l3-6h14l3 6q-3 5-7 0-3 5-6 0-4 5-7 0m7 12v-6h6v6',
 map:'M2 5l7-3 6 3 7-3v17l-7 3-6-3-7 3ZM9 2v17M15 5v17',
 brain:'M12 4 7 2 3 5v4l-2 3 2 4v3l5 3 4-2 4 2 5-3v-4l2-3-2-4V5l-4-3-5 2v16M3 9h4l2 3m12-4h-4l-1 3M5 18l3-3m11 2-3-3',
 chart:'M3 3v18h18M6 15l5-6 4 3 6-8',
 help:'M22 12a10 10 0 1 1-20 0 10 10 0 1 1 20 0M9 9a3 3 0 1 1 5 2.2Q12 12 12 14m0 3v.2',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0M12 1v3m0 16v3M1 12h3m16 0h3M4 4l2 2m12 12 2 2M4 20l2-2M18 6l2-2',
 coin:'M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 7l4 5-4 5-4-5Z',
 steps:'M5 12C3 8 4 2 7 2s3 6 3 9Zm1 3 4-1v3q-3 2-4-2Zm8 0c-1-4-1-9 2-10 4 0 5 6 3 11Zm0 3 4 1c-1 4-5 4-4-1Z',
 swords:'m3 2 5 2 10 12-2 2L4 8ZM14 20l6-6m-2 4 4 4m-1-20-5 2-3 4m8-6-2 6-3 3M4 14l6 6M2 22l7-8',
 trail:'M6 19a2 2 0 1 1-4 0 2 2 0 0 1 4 0M22 5a2 2 0 1 1-4 0 2 2 0 1 1 4 0M7 19h8q7 0 5-5m-2-2h-4m-3 0H7M4 11Q1 5 7 5m3 0h4',
 grid:'M3 3h18v18H3zM3 9h18M3 15h18M9 3v18m6-18v18',
 check:'m4 12 5 5L20 6',
 chev:'m6 9 6 6 6-6',
 next:'M5 5v14l11-7zM19 5v14',
 prev:'M19 5v14L8 12zM5 5v14',
 start:'M19 5v14l-7-7zM11 5v14l-7-7zM2 5v14',
 fast:'M4 5v14l7-7zM12 5v14l7-7zM22 5v14',
 play:'M6 3v18l15-9z',
 pause:'M6 4h3v16H6zM15 4h3v16h-3z',
 x:'M5 5l14 14M19 5 5 19',
 build:'M2 21h20M4 21V4h3v4h3V4h4v4h3V4h3v17m-11 0v-5a3 3 0 0 1 6 0v5',
 level:'m4 17 8-7 8 7M4 10l8-7 8 7m-8 0v12',
 replay:'M4 12a8 8 0 1 0 2-5L4 9m-1-5v6h6',
 star:'M12 2l2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5Z',
 shield:'M12 2 3 6v6q0 6 9 10 9-4 9-10V6Z'
};
const ico=k=>'<svg class="ic" aria-hidden="true" viewBox="0 0 24 24" fill="'+(['play','pause'].includes(k)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="'+icons[k]+'"/></svg>';
all('[data-i]').forEach(x=>x.outerHTML=ico(x.dataset.i));
const num=(n,d=0)=>Number(n).toLocaleString('ru-RU',{maximumFractionDigits:d,minimumFractionDigits:d});
const pct=(x,d=2)=>num(100*x,d)+'%';
const prop=x=>x>0.99995?'>99,99%':x<.00005?'<0,01%':pct(x);
const reward=n=>(n>0?'+':'')+(n/256).toLocaleString('ru-RU',{maximumFractionDigits:8});
const score=n=>(n/256).toLocaleString('ru-RU',{maximumFractionDigits:4});

const option=(i,t)=>'<option value="'+i+'">'+t+'</option>';
const clamp=(x,low,high)=>Math.max(low,Math.min(x,high));
const roman=Array.from({length:100},(_,n)=>('X'.repeat(n/10)+['','I','II','III','IV','V','VI','VII','VIII','IX'][n%10]).replace('XXXXX','L').replace('XXXX','XL'));
const sides=['слева','центр','справа'];
const ranks=['Передний ряд','Задний ряд'];
const pos=j=>ranks[+(j>=3)]+' · '+sides[j%3];
const loc=j=>['слева','в центре','справа'][j%3];
const has=(mask,id)=>!!(mask&(1<<id));
const compact=pairs=>'<div class="compact">'+pairs.map(([label,val])=>'<div><span>'+label+'</span><b>'+val+'</b></div>').join('')+'</div>';
const table=(head,rows)=>'<div class="scroll"><table><thead><tr>'+head.map(t=>'<th>'+t+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(t=>'<td>'+t+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';
const potion=['Лечение · 50 HP','Лечение · 100 HP','Лечение · 200 HP','Воскрешение','Неуязвимость','Точность','Сила','Скорость','Проворство','Доблесть','Железная кожа','Защита','Кора','Меткость','Прыть','Могущество','Всевышний','Удача','Ртуть','Титан','Оберег огня','Оберег воды','Оберег земли','Оберег воздуха'];
const compass=['северо-запад','север','северо-восток','запад','восток','юго-запад','юг','юго-восток'];
const columns=['Передний слева','Передний центр','Передний справа','Задний слева','Задний центр','Задний справа'];
const art={...[0,0,0,0,0,0,0,0,1,2,3,31,4,5,48,6,49,50,51,16,52,53,24,39,40,54,55,56,57,58,8,59,60,61,62,9,11,37,81,81,33,33,4,88,88,29,80,80,17,25,29,29,36,37,33,88,17,83,37,24,84,84,85,14,14,36,36,86,86,86,12,84,12,18,38,35,89,84,85,30,30,85,70,87,24,51,61,52,83,63,62,55,92,92,4,19,19,42,43,92,91,44,91,91,91,31,76,41,41,41,91,42,93,93,44,91,26,63,90,63,62,55,80,29,88,74,83,82,37,81,38,36,86,85,30,88,35,30,92,42,43,44,44,92,27,27,76,17,9,9,9,70,65,69,66,64,65,66,66,34,10,28,14,15,32,23,20,21,22,7,94,95,83,13,35,44,54,78,78,77,77,76,13],236:92,237:54,238:30,239:87,240:73,241:81,242:93,243:14,244:19,245:19,246:18,247:79,248:19,263:76,264:64,265:67,266:68,267:74,268:65,269:66,270:66,271:66,272:68,273:65,274:65,275:65,276:83,277:65,278:65,279:65,280:74,281:68,282:74,283:74,284:70,285:70,286:69,287:69,288:67,289:71,290:71,291:26,292:26,293:26,294:26,295:72,296:72,297:73,298:93,299:65,300:68,301:75,302:8,303:65,304:83};
const artClass=['','extra','foes','legions','forest','north'];
const idBase=id=>U[id]?.base??id;
const unit=id=>idBase(id)===10?'Тёмный паладин':(U[id]?.name||'—').replace('Ogre','Огр').replace('Spirit of Fenrir','Дух Фенрира').replace('Гоблин лучник','Гоблин-лучник').replace('Гном воин','Гном-воин').replace('Темный','Тёмный').replace('Скелет воин','Скелет-воин').replace('Скелет призрак','Скелет-призрак');
function face(id,extra='',child=''){
 const index=art[idBase(id)]??0;
 return '<span class="por art'+id+' '+artClass[Math.floor(index/16)]+' '+extra+'" aria-hidden="true" style="--x:'+(index%4*100/3)+'%;--y:'+Math.floor(index%16/4)*100/3+'%">'+child+'</span>';
}
const mainID=g=>data.groups[g].reduce((a,b)=>U[a[0]].hp>=U[b[0]].hp?a:b)[0];
const groupList=g=>data.groups[g].map(([id])=>unit(id)).join(' · ');
const building=(a,b)=>data.buildings[b]?.name||'Здание';
const form=(a,b)=>data.buildings[b]?.unit;
const bp=e=>building(e.a,e.b);
Object.assign(art,{
 183:46,184:9,188:28,189:10,191:15,192:8,193:23,194:20,195:21,196:22,197:7,
 199:81,200:33,201:13,202:78,203:78,204:77,205:76,206:9,207:5,208:37,
 209:36,210:33,211:14,212:14,213:35,215:55,218:92,221:43,222:44,225:41,
 227:80,228:83,229:17,230:38,231:88,249:92,256:75,259:18,305:76,306:65,307:68,308:64,309:65,310:69,311:75,312:76,313:73,314:72,315:73,316:67,317:68,318:30,319:61,320:16,321:51,322:24,323:91,324:42});
const B=data.board,wide=(mask,k)=>!!(mask&(1n<<BigInt(k)));
const tally=arr=>arr.reduce((v,n)=>v+n,0);
const indices=(filter)=>E.flatMap((e,j)=>filter(e,j)?[j]:[]);
const atType=k=>indices(e=>e.k===k);
const allies=e=>e.ids,titleAt=(e,j)=>unit(e.ids[j]), leader=e=>e.leader??e.ids.findIndex(x=>idBase(x)===1);
let i=0,mode='army',page='replay',timer=null,rate=1,act=0,mapOnly=false,trail=1,logMode='story',chartMode=0;
const cap=e=>e.maxmp;
const markup={
 merc:'<path d="M1 25 15 3l14 22H1" stroke="#432e19" fill="#bf8447" stroke-width="2"/><path d="m8 25 7-17 7 17" fill="#40291c" stroke="#ffda87"/><path stroke="#fff1cd" stroke-width="2" d="M11 1l14 22M19 1 5 23"/>',
 ruin:'<path fill="#cdad85" stroke="#241c15" stroke-width="1.5" d="M3 25V8L10 3V14L17 11V4L24 9V25ZM12 25V19Q14 13 17 19V25"/>',
 chest:'<path fill="#ad6436" stroke="#291c10" stroke-width="2" d="M3 9Q3 4 9 4H21Q27 4 27 9V23H3Z"/><path d="M4 13H26M8 5V22M22 5V22" stroke="#ffe19c" stroke-width="2.3"/><rect x="12" y="11" width="6" height="6" rx="1" fill="#ffda77" stroke="#653315"/>',
 trader:'<path fill="#955434" stroke="#321d15" d="M4 8H26V25H4Z"/><path fill="#ffdb8d" d="M4 3H26L30 12H0Z"/><path fill="#973332" d="M6 3H11L9 12H2ZM18 3H23L26 12H19Z"/><path d="M7 16h16v6H7" fill="#392014"/><path d="M4 21H26" stroke="#fdd098" stroke-width="2"/>',
 trainer:'<path d="M4 5L22 23M26 5L8 23" stroke="#322219" stroke-width="6"/><path d="M4 5L22 23M26 5L8 23" stroke="#fff1d2" stroke-width="3"/><path d="M5 16L13 24M17 24L25 16" stroke="#dc973a" stroke-width="3"/>',
 castle:'<path d="M2 25V8L7 3L12 8V13H18V8L23 3L28 8V25Z" fill="#be9c65" stroke="#271e16" stroke-width="1.5"/><path d="M9 25V7L15 0L21 7V25" fill="#ead39b" stroke="#32231c"/><path d="M9 8L15 0L21 8M2 9L7 3L12 9M18 9L23 3L28 9" fill="#8a3830"/><path d="M12 25V18Q15 12 18 18V25M5 13h3v6H5M22 13h3v6H22" fill="#372520"/>'
};

const xy=([r,c])=>[c*32+16,r*32+16];
function poly(a,b){
 let h='';
 for(let t=a;t<=b;t++)if(t===a||route[t]!==route[t-1])h+=(t===a?'M':'L')+route[t];
 return h;
}
function tipFor(el,html){
 const show=()=>{
  const tip=$('tip'),t=$('board').getBoundingClientRect(),r=el.getBoundingClientRect();
  tip.innerHTML=html();tip.hidden=false;
  tip.style.left=clamp(r.left-t.left+r.width/2-tip.offsetWidth/2,4,t.width-tip.offsetWidth-5)+'px';
  tip.style.top=clamp(r.top-t.top>tip.offsetHeight+12?r.top-t.top-tip.offsetHeight-9:r.bottom-t.top+8,4,t.height-tip.offsetHeight-4)+'px';
 };
 el.onmouseenter=el.onfocus=show;
 el.onmouseleave=el.onblur=()=>$('tip').hidden=true;
}
function structure(p,type,title,t,extra=''){
 const svg='<svg aria-hidden="true" viewBox="0 0 30 28">'+markup[type]+'</svg>';
 return '<button class="site '+type+' '+extra+'" aria-label="'+title+'" data-tip="'+title+'" data-time="'+(Number.isInteger(t)?t:-1)+'" style="'+locationStyle(p)+'">'+svg+'</button>';
}
function gauge(n,cap,col){
 return '<div class="bar" style="--col:'+col+'"><span style="width:'+100*clamp(n/cap,0,1)+'%"></span></div>';
}

function displayBattle(e){
 const p=prev(i), f=e.f, g=e.g;
 const slotMap=Array(6).fill(null), cover=Array(6).fill(false);
 // Place living summons first. Defeated units cannot cover a later summon.
 [true,false].forEach(alive=>f.id.forEach((id,j)=>{
  const slot=f.slot[j], wide=U[id].size===2;
  if(id&&!!f.life[j]===alive&&slotMap[slot]===null&&!cover[slot]&&(!wide||slotMap[slot+3]===null)){
   slotMap[slot]=j;
   if(wide)cover[slot+3]=true;
  }
 }));
 const doubled=slotMap.slice(0,3).some(j=>j!==null)&&slotMap.slice(3).some(j=>j!==null);
 function fighter(j,ours,short=false){
  if(ours&&j>=3&&U[e.ids[j-3]].size===2)return '<div class="vacant wideRear">'+unit(e.ids[j-3])+' · оба ряда</div>';
  if(j===null||ours&&!e.ids[j])return '<div class="vacant" aria-label="Свободно"><span></span></div>';
  const id=ours?f.forms[j]:f.id[j],h=ours?e.hp[j]:f.life[j], u=ours?{...U[id],hp:e.maxhp[j]}:U[id];
  const old=e.k===24||!p.f||p.battle!==e.battle?h:ours?p.hp[j]:p.f.id[j]===id?p.f.life[j]:h;
  const active=e.ai?e.actor===(ours?j:j+6):(e.a===j&&(ours?[11,13,14,26,32,34].includes(e.k):[12,20,21,22,25,27,28,33].includes(e.k)))||(ours&&e.k===30&&j===leader(e));
  const stone=!ours&&h&&has(f.stone,j);
  const state=e.ai&&ours&&e.ai.boost[0][e.ai.slots[0].findIndex((s,k)=>s===j&&e.ai.ids[0][k])]?'+ урон':ours?has(f.escaped,j)?'Вышел':has(f.flight,j)?'Отход':has(f.defend,j)?'Защита':has(f.para,j)?'Паралич':has(f.dot,j)?'Урон':has(e.buffs[j],0)?'+50 брони':'':stone?'Камень':e.k===25&&active?'Пропуск':has(f.guard,j)?'Защита':has(f.imp,j)?'Бес':has(f.poison,j)?'Урон':has(f.called,j)?'Призван':'';
  const change=old-h;
  let tag=change&&e.k!==9&&e.k!==8?'<b class="hit '+(change<0?'heal':'')+'">'+(change>0?'−':'+')+Math.abs(change)+'</b>':'';
  if(state&&h)tag+='<b class="condition">'+state+'</b>';
  const big= u.size===2;
  const place=ours?(big?'Оба ряда · '+sides[j%3]:pos(j)):big?'Оба ряда · '+sides[f.slot[j]%3]:pos(f.slot[j]);
  const fullName=unit(id);
  const name=short?fullName.replace(/^Тёмный эльф (.+)$/i,(_,n)=>n.charAt(0).toUpperCase()+n.slice(1)).replace(/^Нейтральный /i,''):fullName;
  const style='warrior '+(active?'now ':'')+(!h||ours&&has(f.escaped,j)?'dead ':'')+(stone?'stone ':'')+(short?'short ':'')+(big?'bigunit':'');
  const detail=ours?'data-unit="'+j+'"':'data-enemy="'+j+'"';
  const stateLabel=state&&h?' · '+state:'';
  return '<button class="'+style+'" '+detail+' aria-label="'+fullName+' · '+place+' · '+h+' из '+u.hp+' HP'+stateLabel+'" title="'+place+' · '+fullName+stateLabel+'">'+
     '<div class="imagebox">'+face(id)+tag+'</div><p>'+name+'</p>'+
     gauge(h,u.hp,ours?'var(--hp)':'#dd7864')+'<small>'+h+' / '+u.hp+' HP</small></button>';
 }
 const row=(title,kind,content)=>{
  const logo=kind==='enemy'?'swords':kind==='front'?'shield':'star';
  return '<div class="battle-line '+kind+'" role="group" aria-label="'+title+'"><div class="rank-label">'+ico(logo)+title+'</div><div class="bteam">'+content+'</div></div>';
 };
 const foes=doubled?[0,1,2].map(n=>{
  const big=cover[n+3];
  return '<div class="stack '+(big?'two':'')+'">'+(big?fighter(slotMap[n],false):fighter(slotMap[n+3],false,true)+fighter(slotMap[n],false,true))+'</div>';
 }).join(''):[0,1,2].map(n=>fighter(slotMap[n]??slotMap[n+3],false)).join('');
 const enemyLabel=doubled?'Враги · тыл сверху, фронт снизу':slotMap.slice(0,3).every(j=>j===null)?'Противник · задний ряд':'Противник';
 const top='Бой '+e.num+' из '+starts.length+(e.round?' · Раунд '+e.round:'');
 $('battle').innerHTML='<div class="row"><div><div class="kicker">'+(e.battlePrefix||(e.defending===8?'Вэйрэст · ':''))+top+'</div><h2>'+ (e.battleName||groupName(g))+'</h2></div><button id="leaveFight">'+ico('map')+'Карта</button></div>'+
     row(enemyLabel,'enemy',foes)+row(ranks[0],'front',[0,1,2].map(j=>fighter(j,true)).join(''))+
     row(ranks[1],'rear',[3,4,5].map(j=>fighter(j,true)).join(''));
 $('leaveFight').onclick=()=>{mapOnly=true;stop();render()};
}
function meter(label,value,max,col){
 return '<div class="meter" style="--col:'+col+'"><span>'+label+'</span>'+gauge(value,max,col)+'<span>'+value+' / '+max+'</span></div>';
}


const buffLabels=mask=>potion.slice(4).filter((_,j)=>has(mask,j));
const fullPos=(e,j)=>U[e.ids[j]].size===2?'Оба ряда · '+sides[j%3]:pos(j);
const held=(e,n)=>e.hands.filter(x=>x===n+1).length;
function placement(e,j){
 const cells=e.ids.map((n,k)=>'<i class="'+(k===j||U[e.ids[j]].size===2&&k===j+3?'here':!n?'free':'other')+'"></i>').join('');
 return '<span class="place"><span>'+fullPos(e,j)+'</span><span aria-hidden="true" class="mini-ranks">'+cells+'</span></span>';
}
function hands(e){
 return '<div class="hands">'+e.hands.map((v,j)=>'<div class="hand '+(v?'filled':'')+'">'+ico('bottle')+'<span><small>'+(j?'Правая':'Левая')+'<span> рука</span></small><b>'+(v?(v<=4?potion[v-1]:data.tools[v-5]?.name)||'Предмет':'Свободна')+'</b></span></div>').join('')+'</div>';
}
function army(){
 const e=E[i], size=e.ids.filter(Boolean).length;
 return '<div class="team-wrap n'+size+'">'+recruitment(e)+'<div class="squad n'+size+'" style="--count:'+size+'">'+e.ids.map((id,j)=>{
  if(!id)return '';
  const u=U[allies(e)[j]], awake=e.hp[j]>0;
  const avatar=face(allies(e)[j],'','<span class="lvl">'+u.level+'</span>');
  const active=e.ai?e.actor===j:[8,11,14].includes(e.k)&&e.a===j||[3,4,19,30].includes(e.k)&&e.b===j;
  const statuses=e.buffs[j]?'<span class="effect-label" title="'+buffLabels(e.buffs[j]).join(' · ')+'">'+(e.buffs[j]&65?ico('shield'):'')+(has(e.buffs[j],1)?ico('star'):'')+(e.buffs[j]&60?ico('swords'):'')+'</span>':'';
  return '<button class="fighter '+(j>=3?'rear ':'')+(awake?'':'fallen ')+(active?'current':'')+'" data-unit="'+j+'" title="'+fullPos(e,j)+' · '+unit(id)+' · '+buffLabels(e.buffs[j]).join(', ')+'">'+avatar+
  '<div class="person"><div class="row"><span class="fname">'+unit(allies(e)[j])+statuses+'</span>'+placement(e,j)+'</div>'+meter('HP',e.hp[j],e.maxhp[j],'var(--hp)')+(e.ai?'<small>'+ability(u)+' · '+u.accuracy+'%</small>':meter('XP',e.xp[j],u.threshold,'var(--xp)'))+'</div></button>';
 }).join('')+'</div>'+(e.ai||e.summon||e.defending>=0&&e.f?'':hands(e))+(size===1&&!e.ai&&!e.summon&&leader(e)>=0&&hires.length&&i<hires[0]?'<div class="waiting"><div><strong>Доступны в столице</strong><div class="hire-faces">'+(data.hirePreview||[0,1,2,4]).map(n=>'<button data-roster aria-label="'+unit(data.hire[n])+' · условия найма" title="'+unit(data.hire[n])+' · '+data.hireCost[n]+' золота">'+face(data.hire[n])+'</button>').join('')+'</div></div><button class="mini" data-time="'+hires[0]+'">К первому найму</button></div>':'')+'</div>';
}
function listRow(t,label,meta,icon){
 return '<button data-time="'+t+'" class="'+(t===i?'on':t<i?'done':'')+'">'+ico(icon)+'<span class="stamp">'+E[t].day+' д.</span><span>'+label+'<small>'+meta+'</small></span></button>';
}
function inventory(){
 const e=E[i];
 if(data.mission&&typeof campaignInventory==='function')return campaignInventory(e);
 return hands(e)+'<div class="baglist">'+e.gear.map((v,j)=>v?'<button class="artifact" data-gear="'+v+'">'+ico('star')+'<span>'+['Артефакт','Артефакт','Знамя','Книга','Сапоги'][j]+' · '+data.gear[v].name+'</span></button>':'').join('')+'<div class="bagrow"><span>Зелья</span><small>В сумке и руках</small><b>Всего</b></div>'+potion.map((name,j)=>'<button data-item="'+j+'"><i class="flask b'+j+'">'+ico('bottle')+'</i><span>'+name+'</span><small></small><b>'+e.inv[j]+'</b></button>').join('')+'</div>';
}
function itemDetails(j){
 if(data.mission&&typeof potionHistory==='function')return potionHistory(j);
 const rows=E.flatMap((e,t)=>t&&prev(t).inv[j]!==e.inv[j]?[listRow(t,e.title||story[t].title,prev(t).inv[j]+' → '+e.inv[j],'bottle')]:[]);
 popup('<h2>'+potion[j]+'</h2><p>Количество · '+E[i].inv[j]+'</p><div class="info-list">'+rows.join('')+'</div>');
}
let stamp='';
function viewHistory(force=false){
 const h=$('history'), e=E[i];
 if(data.mission&&i!==viewHistory.frame){stamp='';viewHistory.frame=i}
 if(mode==='log'&&data.views){
  stamp='';
  showTimeline(h,force);
  all('[data-panel]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.panel===mode)));
  return;
 }
 const signature=[mode,e.ai?i:'',e.summon,e.map?.bar,e.spells,e.wins,e.day,e.k===9||e.k===16?e.k:0,logMode,e.ids,e.hp,e.xp,e.buffs,e.inv,e.defending,e.gear,e.gold,e.hands,e.f?.forms,e.k===11?e.a:-1].join('/');
 if(force||signature!==stamp||mode==='log'&&segments[logMode].includes(i)){
  const top=h.scrollTop;
  h.innerHTML=mode==='army'?army()+(data.views?fieldInfo(e):''):mode==='log'?eventLog():mode==='bag'?inventory():construction();
  stamp=signature;
  h.scrollTop=force?0:top;
  if(mode==='log'&&(timer||force||segments[logMode].includes(i))){
   const current=h.querySelector('[data-current="true"]');
   if(current)h.scrollTop+=current.getBoundingClientRect().top-h.getBoundingClientRect().top-54;
  }
 }
 all('[data-panel]').forEach(el=>el.setAttribute('aria-pressed',String(el.dataset.panel===mode)));
}
function render(){
 displayMap();viewHistory();displayEvent();
 $('seek').value=i;$('seek').setAttribute('aria-valuetext','Событие '+(i+1)+' из '+E.length+'. '+story[i].title);
 $('markers').style.setProperty('--progress',i/last*100+'%');
 Array.from($('markers').children).forEach((el,b)=>el.classList.toggle('done',starts[b]<=i));
 $('counter').textContent=(i+1)+' / '+E.length;
 $('back').disabled=$('first').disabled=!i;$('forth').disabled=i===last;
 $('nextfight').disabled=!starts.some(t=>t>i);
 playLabel();
}
function popup(html){
 stop();$('dinner').innerHTML=html;if(!$('dialog').open)$('dialog').showModal();$('dialog').scrollTop=0;
}

const elements={weapon:'оружие',death:'смерть',earth:'земля',water:'вода',fire:'огонь',air:'воздух',mind:'разум',poison:'яд',life:'жизнь'};
function ability(u,p=u.damage){
 const desc=({17:'Призыв',20:'Копирование',22:'Превращение в беса',3:'Паралич',9:'Окаменение',7:'Паралич',8:'Усиление',24:'Защита союзника'})[u.spell];
 return (desc||((u.role===3?'Лечение':u.role===2?'Массовый урон':u.role===1?'Дальний урон':'Ближний урон')+' '+p+(u.twice?' × 2':'')))+(elements[u.element]?' · '+elements[u.element]:'');
}
function details(j){
 const e=E[i],k=e.ids[j],u=U[k];
 popup('<h2>'+unit(k)+' · '+roman[u.level]+'</h2>'+face(k)+compact([['Здоровье',e.hp[j]+' / '+e.maxhp[j]],...(e.ai?[]:[['Опыт',e.xp[j]+' / '+u.threshold]]),['Базовая атака',ability(u)],['Точность',u.accuracy+'%'],['Броня бойца',u.armor],['Инициатива',u.initiative],['Позиция',fullPos(e,j)]])+(idBase(k)===1?'<p>'+data.skills.filter((s,j)=>has(e.skills,j)).join(' · ')+'</p>':''));
}
function enemyDetails(j){
 const e=E[i],k=e.f.id[j],u=U[k];
 popup('<h2>'+unit(k)+' · '+roman[u.level]+'</h2>'+face(k)+compact([['Здоровье',e.f.life[j]+' / '+u.hp],['Базовая атака',ability(u)],['Точность',u.accuracy+'%'],['Броня',u.armor],['Инициатива',u.initiative]]));
}
function treeInfo(){popup('<h2>Постройки Легионов</h2>'+compact(data.buildings.filter((o,n)=>data.allowed===undefined||has(data.allowed,n)).map(o=>[o.name,o.gold+' зол.'])))}
function playLabel(){
 const pair=timer?['pause','Пауза']:i===last?['replay','Сначала']:['play','Смотреть'];
 $('play').innerHTML=ico(pair[0])+pair[1];$('play').setAttribute('aria-label',pair[1]);
}
function stop(){
 clearTimeout(timer);timer=null;playLabel();
}

function move(t,manual=true){
 if(manual)stop();
 if(t<0||t>last||!Number.isInteger(t))return;
 if(E[i].battle!==E[t].battle)mapOnly=false;
 i=t;render();if(i===last)stop();
}
function jump(t,scroll=false){
 if(!Number.isInteger(t)||!E[t])return;
 if($('dialog').open)$('dialog').close();
 if($('replay').classList.contains('expanded'))expandMap(false);
 if(page!=='replay')setPage('replay');
 mapOnly=false;move(t);
 if(matchMedia('(max-width:930px)').matches)$('replay').scrollIntoView({block:'start'});
 else if(scroll||$('replay').getBoundingClientRect().top<0)window.scrollTo(0,0);
}
function jumpBattle(no){if(starts[no]!==undefined)jump(starts[no])}
function nextBattle(direction=1){
 const dest=direction>0?starts.find(t=>t>i):starts.findLast(t=>t<i);
 if(dest!==undefined)jump(dest);else if(direction<0)jump(0);
}
function play(){
 if(timer){stop();return}
 if(i===last)move(0);
 tick();
}
function expandMap(open){
 stop();
 $('replay').classList.toggle('expanded',open);
 document.body.classList.toggle('mapOpen',open);
 $('expand').setAttribute('aria-label',open?'Свернуть карту':'Увеличить карту');
 $('expand').title=open?'Свернуть карту':'Увеличить карту';
 $('expand').innerHTML=ico(open?'x':'expand');
 if(open){mapOnly=true;$('expand').focus()}
 else mapOnly=false;
 render();
}
function setPage(name,initial=false){
 if(!['replay','agent','training','codex'].includes(name))name='replay';
 if($('replay').classList.contains('expanded'))expandMap(false);
 stop();
 if(page==='replay'&&name==='agent')act=Math.max(0,E[i].step-1);
 page=name;
 for(const p of ['replay','agent','training','codex'])$(p).hidden=p!==page;
 all('nav a').forEach(el=>{
  if(el.dataset.page===page)el.setAttribute('aria-current','page');
  else el.removeAttribute('aria-current');
 });
 if(page==='agent')explain();else if(page==='training')drawChart();else if(page==='codex')showGroups();else render();
 if(!initial&&location.hash!=='#'+page)history.pushState(null,'','#'+page);
 if(!initial)window.scrollTo(0,0);
}
function openAction(n){
 if(page!=='agent')setPage('agent');
 act=clamp(n,0,A.length-1);explain();
}
function readHash(){
 const name=location.hash.slice(1);
 if(Object.hasOwn(chapters,name)){setPage('replay',true);jump(chapters[name]);return}
 if(/^frame-\d+$/.test(name)){setPage('replay',true);jump(+name.split('-')[1]-1);return}
 if(/^day-\d+$/.test(name)){setPage('replay',true);jump(E.findLastIndex(e=>e.day===+name.split('-')[1]));return}
 if(/^battle-\d+$/.test(name)){setPage('replay',true);jumpBattle(+name.split('-')[1]-1);return}
 if(/^agent-\d+$/.test(name)){setPage('agent',true);openAction(+name.split('-')[1]-1);return}
 if(name==='breakdown'){setPage('replay',true);$('breakdown').scrollIntoView();return}
 setPage(name||'replay',true);
}
