const coords=cell=>[Math.floor(cell/74),cell%74];
const same=(c,p)=>74*p[0]+p[1]===c;
$('bossJump').innerHTML=face(319)+'К осаде';
for(const m of data.maps){for(const k of ['left','opened','orders'])m[k]=BigInt(m[k])}
const E=data.events.map(([k,a,b,day,cell,mp,maxmp,step,wins,duke,guard,other,focus,party,fort,stock,scene,defending,group,raw,title,spells,tries,successes,walks,repeat,dist,nearest,loot,rods])=>{
 let f=null;
 if(raw){
  const [id,slot,life,stone,imp,poison,guard,forms,defend,escaped,para,called,flight,active,dot,changed,weak,weakFoe,bonus,broken,wards]=raw;
  f={id,slot,life,stone,imp,poison,guard,forms,defend,escaped,para,called,flight,active,dot,changed,weak,weakFoe,bonus,broken,wards};
 }
 return {k,a,b,day,cell,mp,maxmp,step,wins,duke,guard,other,focus,party,fort,stock,scene,defending,group,f,title,spells,tries,successes,walks,repeat,dist,nearest,loot,rods,xy:coords(cell),map:data.maps[scene],...data.teams[focus],...data.stocks[stock]};
});
const A=data.actions.map(([s,chosen,points,event,sub,combat,actual,party,options,context])=>{
 const [bank,input,baseOdds]=data.states[s];
 return {s,chosen,points,event,sub,combat,bank,input,odds:actual||baseOdds,party,options:context===2?null:options,defense:context===2?options:null,q:s-data.phases[bank]};
});
const groupName=g=>g===174?'Король гномов V':g===189?'Король гномов VII':g===188?'Рыцарь на пегасе XII':g===177?'Белый дракон':g===178?'Защитник Веры':g===175?'Сэр Аллемон':g===176?'Гамтик':unit(mainID(g));
const last=E.length-1, prev=t=>E[Math.max(t-1,0)], starts=atType(9),ends=atType(61),builds=indices(e=>[1,36,47,48].includes(e.k)),levels=atType(8),hires=atType(4),loots=atType(6);
const encounters=data.groups.map((p,g)=>starts.flatMap((t,n)=>E[t].a===g?[n]:[]));
const chestTime=data.items.map((p,n)=>loots.find(t=>E[t].a===n));
const defeated=new Set(atType(16).map(t=>E[t].a)),unvisited=encounters.filter(x=>!x.length).length, leftBehind=data.groups.length-defeated.size;
const locationLabel=e=>same(e.cell,data.home)?'Вэйрэст':'Клетка '+e.xy.join(', ');
let b=-1,round=0,running=0;
E.forEach((e,t)=>{
 if(e.k===9){b++;round=0}
 if(e.k===10)round=e.a+1;
 e.battle=e.f?b:-1;e.num=b+1;e.g=e.f?E[starts[b]].a:-1;e.round=e.f?round:0;
 if(e.step&&A[e.step-1].event===t)running+=A[e.step-1].points;e.total=running;
});
const segments={story:indices(e=>[0,1,4,6,8,9,16,17,31,37,41,53,55,59,65].includes(e.k)),battles:starts,level:indices(e=>[8,4,53,55].includes(e.k)),items:indices(e=>[3,6,19,29,30,31,44,49].includes(e.k))};
const chapters={first95:E.findLastIndex(e=>e.day===95),dragon:starts.find(t=>E[t].a===177),siege:starts.find(t=>E[t].defending===8),final:last,
 double:starts.find(t=>E[t].day===186&&E[t].defending===8),record:indices((e,t)=>e.duke>prev(t).duke).at(-1)};
const M={start:chapters.double??chapters.siege??starts.at(-1)??last};
const locationStyle=p=>'left:'+((p[1]+.5)/74*100)+'%;top:'+((p[0]+.5)/74*100)+'%';
const route=E.map(e=>xy(e.xy).join(' '));
function initMap(){
 $('obstacles').setAttribute('d',data.blocks.map(([r,c])=>'M'+32*c+' '+32*r+'h32v32h-32Z').join(''));
 $('camps').innerHTML=data.places.map((p,g)=>'<button data-camp="'+g+'" aria-label="'+groupName(g)+'" style="'+locationStyle(p)+'"></button>').join('');
 all('[data-camp]').forEach((el,g)=>{
  const ids=encounters[g];
  tipFor(el,()=>'<strong>'+groupName(g)+'</strong>'+groupList(g)+(ids.length?'<br>Бои · '+ids.map(n=>n+1).join(', '):'<br>Без боя'));
  el.onclick=()=>ids.length===1?jumpBattle(ids[0]):groupInfo(g);
 });
 $('sites').innerHTML=data.items.map((p,k)=>structure(p,'chest','Тайник № '+(k+1),chestTime[k])).join('')+
  structure(B.home,'castle','Вэйрэст · столица Легионов',0,'origin')+structure(B.hostile,'castle',B.stronghold,E.findIndex(e=>same(e.cell,B.hostile)),'empire')+
  B.towns.map((p,k)=>structure(p,'castle',B.names[k],E.findIndex(e=>e.k===41&&e.a===k),'town')).join('')+
  B.sites.map(([[y,x],name],j)=>structure([y+1,x+1],['trader','trader','trader','trader','merc','trainer'][j]||'ruin',name,E.findIndex(e=>Math.max(Math.abs(e.xy[0]-y-1),Math.abs(e.xy[1]-x-1))<3))).join('');
 all('.site').forEach(el=>{
  const tt=+el.dataset.time;
  tipFor(el,()=>'<strong>'+el.dataset.tip+'</strong>'+(tt<0?'За поход не посещено':'День '+E[tt].day));
  if(tt<0){el.removeAttribute('data-time');el.onclick=()=>popup('<h2>'+el.dataset.tip+'</h2><p>За поход не посещено.</p>')}
 });
 $('seek').max=last;
 $('jump').innerHTML=option(-1,'Выбрать бой')+starts.map((s,b)=>option(b,(b+1)+'. '+(E[s].defending===8?'Осада · ':'')+groupName(E[s].a)+' · день '+E[s].day)).join('');
 $('actionJump').innerHTML=A.map((a,j)=>option(j,'№ '+(j+1)+' · День '+E[a.event].day+' · '+label(a))).join('');
 $('markers').innerHTML=starts.map(s=>'<span class="'+(E[s].defending===8?'special':'')+'" style="left:'+100*s/last+'%"></span>').join('');
}
const camps=()=>all('[data-camp]');
let lastDraw='-';
function displayMap(){
 const e=E[i],b=e.battle,active=b>=0&&!mapOnly;
 $('tip').hidden=true;$('battle').hidden=!active;$('board').inert=active;
 const upcoming=starts.findIndex(t=>t>i);
 const key=[e.cell,trail,e.scene,upcoming,active].join('/');
 if(!active&&lastDraw!==key){
  const next=upcoming===-1?last:starts[Math.min(upcoming+6,starts.length-1)];
  const past=upcoming===-1?starts[starts.length-4]:starts[Math.max(upcoming-4,0)];
  $('future').setAttribute('d',trail?poly(i,trail===2?last:next):'');
  const path=trail?poly(trail===2||upcoming<4&&upcoming!==-1?0:past||0,i):'';
  $('road').setAttribute('d',path);$('shadow').setAttribute('d',path);
  $('duke').style.cssText=locationStyle(e.xy);
  camps().forEach((el,g)=>{
   const ids=encounters[g],n=ids.find(k=>i<ends[k]),m=B.movers.indexOf(g),live=wide(e.map.left,g);
   if(m>=0)el.style.cssText=locationStyle(coords(e.map.mob[m]));
   const done=!live&&ids.some(k=>i>=ends[k]&&E[ends[k]].b===1);
   el.hidden=!live&&!done;
   const boss=[177,178,175,176].includes(g);
   const cls='camp '+(done?'cleared':n===undefined?'skipped':boss?'boss large':U[mainID(g)].size===2?'large':ids.length?'mid':'')+(!done&&n===upcoming&&n!=null?' nearby':'');
   if(el.className===cls&&el.dataset.n===String(n))return;
   el.className=cls;el.dataset.n=String(n);
   el.innerHTML=done?ico('check'):n===undefined?'<span></span>':cls.includes('large')?face(mainID(g))+'<b>'+(n+1)+'</b>':String(n+1);
  });
  all('.chest').forEach((el,j)=>el.classList.toggle('taken',wide(e.map.opened,j)));
 }
 lastDraw=key;if(active)displayBattle(e);
 $('jump').value=b;$('day').textContent='День '+e.day;$('gold').textContent=num(e.gold);
 $('mp').innerHTML=e.mp+'<small> / '+cap(e)+'</small>';$('wins').textContent=e.wins;
}
function recruitment(e){
 const used=e.ids.reduce((n,id)=>n+(id&&idBase(id)!==1?U[id].size:0),0);
 const siege=e.defending>=0&&e.f,cap=siege?6:e.capacity;
 return '<div class="recruits"><div class="row"><span class="kicker">'+(siege?B.names[e.defending]+' · гарнизон':'Лидерство')+' · '+used+' / '+cap+'</span><button class="goldlink" data-roster>'+(siege?'Отряд Герцога':'Гарнизон Вэйрэста')+'</button></div><div class="rank-holes">'+Array.from({length:siege?6:5},(_,j)=>'<span class="'+(j<used?'used':j<cap?'free':'locked')+'"></span>').join('')+'</div></div>';
}

function eventLog(){
 const marked=segments[logMode];
 const cursor=marked.findLast(t=>t<=i);
 const nav='<div class="logtabs">'+[['story','Основное'],['battles','Бои'],['level','Рост'],['items','Предметы']].map(([key,title])=>'<button data-log="'+key+'" class="mini" aria-pressed="'+(key===logMode)+'">'+title+'</button>').join('')+'</div>';
 return nav+'<div class="info-list">'+marked.map(t=>{
   const e=E[t], s=story[t];
   let title=s.title, detail=s.topic;
   if(e.k===9){
    title='Бой '+e.num+' · '+title;
    detail=E[ends[e.num-1]].b===0?'Отступление':groupList(e.a);
   }else if(e.k===8||e.k===4)detail=e.k===4?locationLabel(e):pos(e.a);
   else if([3,18,19,29,30,31].includes(e.k))detail=s.detail;
   else if(e.k===1)detail='Открыто · '+form(e.a,e.b);
   return listRow(t,title,detail,s.icon).replace('data-time','data-current="'+(cursor===t)+'" data-time');
 }).join('')+'</div>';
}
function construction(){
 return '<div class="info-list"><p class="info-legend">Постройки и улучшения · '+builds.filter(t=>t<=i).length+' из '+builds.length+'</p>'+builds.map(t=>listRow(t,E[t].title,(t<=i?'Построено':'Впереди')+' · '+(prev(t).gold-E[t].gold)+' зол.',t<=i?'check':'build')).join('')+'<button data-tree>'+ico('build')+'Все здания</button></div>';
}
function displayEvent(){
 const s=story[i], e=E[i], back=e.battle>=0&&mapOnly;
 const label=back?'К бою':i===0?'Решение агента':e.step&&A[e.step-1].event===i?'Разбор шага':'К решению';
 $('event').innerHTML='<div class="row"><span class="kicker">'+s.topic+'</span><button class="goldlink" id="inspect">'+ico(back?'swords':'brain')+label+'</button></div><h2>'+s.title+'</h2><p>'+s.detail+'</p>';
 $('inspect').onclick=()=>{
  if(back){mapOnly=false;render();return}
  openAction(Math.max(0,e.step-1));
 };
}
function hireInfo(){
 const e=E[i],away=e.defending>=0&&e.f,team=data.teams[away?e.party:e.fort];
 popup('<h2>'+(away?'Отряд Герцога':'Гарнизон Вэйрэста')+' · день '+e.day+'</h2>'+team.ids.map((k,j)=>k?'<div class="codex-unit">'+face(k)+'<span><b>'+unit(k)+' · '+roman[U[k].level]+'</b><small>'+pos(j)+' · '+team.hp[j]+' / '+team.maxhp[j]+' HP</small></span></div>':'').join('')+'<h3>Наём в столице</h3>'+compact(data.hire.map((k,n)=>[unit(k),data.hireCost[n]+' зол.'])));
}
function tick(){
 if(i===last){stop();return}
 const ms=({0:350,1:1150,2:490,3:680,4:1300,6:890,7:360,8:1200,9:1250,10:300,11:540,12:760,14:720,15:135,16:1050,18:490,19:890,20:920,24:90,25:930,29:720,30:1370,31:1010,35:320})[E[i].k]||350;
 timer=setTimeout(()=>{move(i+1,false);if(timer)tick()},ms/rate);
 playLabel();
}
function showHelp(){popup('<h2>Управление</h2><p>Пробел запускает или останавливает повтор. Стрелки вправо и влево листают события, вверх и вниз переключают бои. Home возвращает к старту, End показывает итог.</p><p>Числа обозначают номера боёв, ромбы отмечают пропущенные отряды. Нажмите на портрет, чтобы увидеть характеристики. В осаде защитники занимают место отряда Герцога. Кнопка справа от лидерства показывает второй отряд.</p><p>Цель Легионов — удержать Вэйрэст, взять Шорнхельм, уничтожить Аллемона и Гамтика. Лимиты этого похода по дням и решениям — '+data.days+' и '+data.limit.toLocaleString('ru-RU')+' соответственно.</p>')}
function siegeTable(){
 const defenses=starts.flatMap((t,n)=>E[t].defending===8?[{t,n}]:[]);
 const day95=chapters.first95;
 const through=defenses.filter(({t})=>E[t].day<=95);
 const notes=day95<0?'':('<p class="lead">К концу 95-го дня гарнизон отбил '+through.filter(({n})=>E[ends[n]].b===1).length+' из '+through.length+' атак на столицу. Победы Герцога за это время · '+E[day95].duke+'.</p>');
 return '<div class="row siegeTitle"><h2>Осады Вэйрэста</h2>'+(day95>=0?'<button class="goldlink" data-time="'+day95+'">К 95-му дню</button>':'')+'</div>'+notes+
 table(['День','Бой','Кто атаковал','Ашкаэль, HP','Исход'],defenses.map(({t,n})=>{
  const e=E[t],z=E[ends[n]],after=data.teams[z.fort];
  return [e.day,'<button class="goldlink" data-time="'+t+'">'+ico('play')+' № '+(n+1)+'</button>',
   '<button class="goldlink squad-link" data-formation="'+e.a+'">'+groupName(e.a)+'</button><br>'+data.groups[e.a].map(([u])=>unit(u)+' '+roman[U[u].level]).join(' · '),
   e.hp[4]+' → '+after.hp[4],z.b===1?'Отбито':z.b===-2?'Лимит':'Потеря'];
 }));
}
function highlights(){
 const moments=[[hires[0],8,'Первый наём','Пополнение отряда'],[chapters.siege,319,'Первая осада','Защита Вэйрэста'],[chapters.dragon,194,'Белый дракон','Два Владыки рун'],[M.start,319,'Оборона столицы','Гарнизон в бою'],[chapters.record,1,'Последняя победа','Отряд Герцога']].filter(v=>v[0]!=null);
 const z=E[last];
 $('understats').textContent='Карта 74 × 74 · Боёв '+starts.length+' · Дней '+z.day;
 $('underlink').textContent='Обучение · '+(data.training.at(-1)[0]<60?Math.round(data.training.at(-1)[0])+' с':num(data.training.at(-1)[0]/60,1)+' мин')+' · Эпизод № '+data.episode;
 $('highlights').innerHTML='<div class="row"><h2>Ключевые моменты</h2><button class="goldlink" data-time="'+last+'">Итог похода</button></div><div class="chapters">'+moments.sort((a,b)=>a[0]-b[0]).map(([t,id,title,desc])=>'<button data-time="'+t+'">'+(id>0?face(id):'<span class="episode-icon">'+ico(id?'bag':'bottle')+'</span>')+'<span><small>День '+E[t].day+'</small><b>'+title+'</b><span>'+desc+'</span></span></button>').join('')+'</div>';
 $('breakdown').innerHTML='<div class="row"><h2>Итог похода</h2><button class="goldlink" data-time="'+last+'">К последнему дню</button></div>'+compact([['Герцог',z.duke],['Гарнизон',z.guard],['Заклинания и призывы',z.other],['Шаги по карте',num(z.walks)],['Повторные посещения',num(z.repeat)],['Минимум шагов до Шорнхельма',z.nearest],['Тайники',z.loot],['Установлено жезлов',z.rods],['Заклинания',z.spells],['Успехи вора',z.successes+' из '+z.tries]])+siegeTable();
}
const factions={empire:'Империя',legions:'Легионы Проклятых',mountain_clans:'Горные кланы',undead_hordes:'Орды Нежити',elves:'Союз эльфов',neutral:'Нейтралы'};
const factionOf=g=>factions[U[data.groups[g][0][0]].faction]||'Нейтралы';
const battleOf=g=>starts.findIndex(t=>E[t].a===g);
const shape=g=>data.groups[g].length+' '+(data.groups[g].length===1?'боец':data.groups[g].length>4?'бойцов':'бойца');
function groupInfo(g){
 const fights=starts.map((s,b)=>[s,b]).filter(([s])=>E[s].a===g);
 const fort=0;
 const line=([k,j])=>{const u=U[k];
 return '<div class="codex-unit">'+face(k)+'<span><b>'+unit(k)+' · '+roman[u.level]+'</b><small>'+(u.size===2?'Оба ряда · '+sides[j%3]:pos(j))+' · '+u.hp+' HP · Броня '+Math.min(90,u.armor+fort)+'</small><small>'+ability(u)+' · Инициатива '+u.initiative+'</small>'+(u.immune.length?'<small>Иммунитет · '+u.immune.map(v=>elements[v]||v).join(', ')+'</small>':'')+'</span></div>';};
 const troops=data.groups[g].slice().sort((a,b)=>a[1]-b[1]).map(line).join('');
 popup('<div class="kicker">'+factionOf(g)+' · '+shape(g)+'</div><h2>'+groupName(g)+'</h2>'+(fights.length?'':'<p>В этой партии боя с этим отрядом не было.</p>')+troops+'<div class="info-list" style="margin-top:16px">'+fights.map(([s,b])=>listRow(s,'Смотреть бой № '+(b+1),E[ends[b]].b?'Победа':'Отступление','play')).join('')+'</div>');
}
function showGroups(){
 if($('groupGrid'))return;
 const host=$('codex');
 host.innerHTML='<div class="kicker">Справочник карты · Дикие горы</div><h1>Все '+data.groups.length+' отрядов</h1><p class="lead">Включены отряды из событий. Один состав может появиться несколько раз. Карточка открывает список его боёв.</p><div class="codex-search"><input type="search" id="searchGroups" autocomplete="off" placeholder="Поиск по отряду или бойцу" aria-label="Поиск по отряду или бойцу"><select id="fraction" aria-label="Фракция">'+['Все фракции',...Object.values(factions)].map((s,k)=>option(k,s)).join('')+'</select><select id="orderGroups" aria-label="Порядок и маршрут"><option value="turn">По ходу похода</option><option value="unvisited">Без боя</option><option value="siege">Осады столицы</option><option value="size">По численности</option></select></div><div class="under"><span id="found" aria-live="polite"></span><button class="goldlink" data-roster>Состав гарнизона</button></div><div id="groupGrid"></div>';
 const normalized=v=>v.toLowerCase().replaceAll('ё','е').replace(/[^а-яa-z0-9]/g,'');
 const filter=()=>{
  const needle=normalized($('searchGroups').value),side=+$('fraction').value,order=$('orderGroups').value;
  const matches=data.groups.map((_,g)=>g).filter(g=>(order!=='siege'||encounters[g].some(n=>E[starts[n]].defending===8))&&(!['skipped','withdrawn'].includes(order)||!defeated.has(g))&&(order!=='withdrawn'||battleOf(g)>=0)&&(order!=='unvisited'||battleOf(g)<0)&&(!side||factionOf(g)===Object.values(factions)[side-1])&&normalized(groupName(g)+' '+groupList(g)+' '+factionOf(g)).includes(needle));
  matches.sort((g,h)=>(order==='size'?data.groups[h].length-data.groups[g].length:order==='power'?data.strength[h]-data.strength[g]:0)||(battleOf(g)<0)-(battleOf(h)<0)||battleOf(g)-battleOf(h));
  $('found').textContent='Отрядов · '+matches.length+' из 190'+(order==='power'?' · оценка по характеристикам, не по частоте поражений':'');
  $('groupGrid').innerHTML=matches.map(g=>{
   const ids=data.groups[g].map(z=>z[0]),b=battleOf(g);
   return '<button class="pane groupcard" data-formation="'+g+'"><div class="row"><small>'+factionOf(g)+'</small><small>'+(b<0?'◇ Без боя':defeated.has(g)?'Бой '+(b+1):'↩ Отступление')+'</small></div><h3>'+groupName(g)+'</h3><div class="lineup">'+ids.map(k=>face(k)).join('')+'</div><p>'+groupList(g)+'</p><div class="row"><span>'+shape(g)+(b<0?' · Нет боя':' · День '+E[starts[b]].day)+'</span>'+ico('swords')+'</div></button>';
  }).join('')||'<p class="lead">Подходящих отрядов нет. Попробуйте другое имя или выберите все фракции.</p>';
 };
 $('fraction').onchange=$('orderGroups').onchange=$('searchGroups').oninput=filter;filter();
}
function leafLabel(a,n){
 if(a.s>=108416)return data.skills[6*(a.chosen-1)+n]||'Умение';
 return data.spells[data.spellGroups[a.chosen-1]?.[1]?.[n]]||'Заклинание';
}
function label(a,n=a.chosen){
 const s=a.s,p=prev(a.event);
 if(s<3328)return n===8?'Закончить день':'Шаг · '+compass[n];
 if(s<3584)return n===0?'Отказаться':n===5?B.stronghold:B.names[n-1];
 if(s<4096)return B.names[n];
 if(s<5120)return n===0?'Пропустить':n===1?'Нанять Баронессу':'Установить жезл № '+(n-1);
 if(s<6144)return ['Пропустить','Отправить вора','Применить заклинание'][n];
 if(s<14336)return data.goals[n];
 if(s<16384||s>=46720&&s<61056)return n<6?'Атака · '+(p.f?.id[n]?unit(p.f.id[n]):columns[n]):['Защищаться','Ждать','Отступить'][n-6];
 if(s<18432)return ['Завершить','Нанять в гарнизон','Лечить гарнизон','Оставить бойца','Забрать бойца','Переставить бойцов','Другое поселение'][n];
 if(s<20480)return n===0?'Отменить':((s-18432>>6)&7)===1?unit(data.hire[n-1]):columns[n-1];
 if(s<22528)return n?'Вариант '+n:'Отменить';
 if(s<31744)return ['Продолжить поход',...potion.slice(0,4),'Храм','Усилить бойца','Услуги поселения','Переставить бойцов'][n];
 if(s<36672)return columns[n]||'Выбор позиции';
 if(s<37504)return s>=37440?['Лечение','Воскрешение'][n]:unit(data.hire[n]);
 if(s<39680)return 'Выбор зелья · '+(n+1);
 if(s<39936)return ['Отложить','Храм','Башня магии'][n];
 if(s<41088)return n?'Улучшить':'Отложить';
 if(s<46208)return n?'Ветвь строительства '+n:'Отложить постройку';
 if(s<46464)return n<6?columns[n]:'Копировать противника';
 if(s<46720)return 'Позиция '+(n+1);
 if(s<61568)return n?potion[n-1]:'Оставить как есть';
 if(s<64768)return ['Обычный ход','Левая рука','Правая рука'][n];
 if(s>=108416)return ['Пропустить','Экипировка','Командование','Бой','Защита'][n];
 if(s>=77440)return ['Не колдовать','Урон','Ослабление','Призыв','Усиление','Защита','Лечение','Движение'][n];
 if(s>=76288)return n?data.spells[data.spellLevels[a.bank-45]?.[n-1]]||'Заклинание '+n:'Отложить';
 if(s>=76032)return n?'Заклинания уровня '+n:'Отложить изучение';
 return 'Вариант '+(n+1);
}
function describe(e,t){
 const p=prev(t),a=A[e.step-1];
 let title=e.title||({24:a?label(a):'',29:'Предмет в руке',33:'Действие противника',50:'Путь · '+data.goals[e.a],51:'Событие сценария'})[e.k]||'Действие отряда';
 let detail=e.f?groupList(e.g):locationLabel(e)+' · до Шорнхельма '+e.dist+' шагов';
 if(e.k===0){title='Поход начинается в столице';detail='В отряде Герцога Одержимый и Сектант. Ашкаэль защищает Вэйрэст. Цель похода — Шорнхельм, Аллемон и Гамтик.'}
 if(e.k===9){
  title=(e.defending===8?'Осада Вэйрэста · ':'')+groupName(e.a);
  detail=groupList(e.a);
 }
 if(e.k===61&&e.b===1&&(!t||prev(t).other<e.other))title='Бой выигран';
 if(e.k===24&&a?.sub)title=label(a)+' · '+leafLabel(a,a.sub[1]);
 if(e.k===2)detail='Шаг на '+compass[e.a]+' · клетка '+e.xy.join(', ')+' · до Шорнхельма '+e.dist;
 if(e.k===16||e.k===61)detail='Герцог · '+e.duke+'  /  Гарнизон · '+e.guard+'  /  Всего · '+e.wins;
 if(e.k===17)detail='Победы Герцога · '+e.duke+'. Победы гарнизона · '+e.guard+'. '+(S.wins?'Цели сценария выполнены.':'Цели сценария не выполнены.');
 if(e.k===29)detail=(e.a?'Правая':'Левая')+' рука · '+(potion[e.b-1]||data.tools[e.b-5]?.name||'Свободна');
 if(e.k===19)detail=potion[e.a+4]+' · '+titleAt(e,e.b);
 if(e.k===3)detail=titleAt(e,e.b)+' · '+p.hp[e.b]+' → '+e.hp[e.b]+' HP';
 if(e.k===24)detail='Решение № '+num(e.step)+' · вероятность выбора '+prop(a.odds[a.chosen]);
 if(e.f&&p.f&&e.k!==9){
  const delta=(ids,h,old)=>ids.flatMap((id,j)=>id&&h[j]!==old[j]?[unit(id)+' '+old[j]+' → '+h[j]+' HP']:[]);
  const changes=[...delta(e.ids,e.hp,p.hp),...delta(e.f.id,e.f.life,p.f.life)];
  if(changes.length)detail=changes.join(' · ');
 }
 return {title,detail,topic:(e.f?'Бой '+e.num+' из '+starts.length:e.defending>=0?'Оборона':'Легионы Проклятых')+' · день '+e.day,icon:e.f?'swords':e.k===1?'build':'map'};
}
const story=E.map(describe);
function defenseInfo(a){
 if(!a.defense)return '';
 const [enemy,roles,order]=a.defense,site=order>>>16&255,g=(order&255)-1,eta=order>>>8&255;
 const info=[['Гарнизон',data.cities[site]||'Вэйрэст'],['Здоровье гарнизона',prop((a.party>>>8&255)/255)]];
 if(site===8)info.push(['Здоровье Ашкаэля',prop((a.party&255)/255)]);
 if(g<0)info.push(['Угроза','Нет наступающих отрядов']);
 else info.push(['Ближайшая атака',groupName(g)],['До подхода, ходов',eta],
                ['Здоровье врага',prop((enemy>>>8&255)/255)],['Сила отряда',num((enemy&255)/4,1)],
                ...['Ближний бой','Дальний бой','По площади','Поддержка'].map((name,i)=>[name,(roles>>>(8*i)&255)/42]));
 return compact(info);
}
function explain(){
 const a=A[act],e=E[a.event],o=story[a.event];
 $('actionJump').value=act;$('actPrev').disabled=act===0;$('actNext').disabled=act===A.length-1;
 const vector=a.input.map((x,j)=>'<span><small>'+j+'</small>'+num(x,3)+'</span>').join('');
 const secondary=a.sub?'<h3 class="subchoice">Уточняющий выбор</h3>'+Object.entries(a.sub[2]||data.states[a.sub[0]][2]).sort((a,b)=>b[1]-a[1]).map(([j,v])=>'<div class="action-prob '+(a.sub[1]===+j?'active':'')+'"><div class="row"><span>'+(a.sub[1]===+j?ico('check')+' ':'')+leafLabel(a,+j)+'</span><b>'+prop(v)+'</b></div>'+gauge(v,1,a.sub[1]===+j?'var(--gold)':'#83aea1')+'</div>').join(''):'';
 const options=j=>{
  if(!a.options)return '';
  const packed=a.options[j],steps=packed&255,strength=packed>>>16&255;
  if(!steps&&!strength)return '';
  return '<small>Путь в клетках — '+(steps===255?'недоступен':steps)+(strength?' · Сила преграды — '+strength:'')+'</small>';
 };
 const route=a.options?compact([['Уровни живых бойцов с учётом размера',a.party&255],['Здоровье отряда',prop((a.party>>>8&255)/255)],['До Шорнхельма',a.party>>>16&255],['Ближайшая достигнутая дистанция',a.party>>>24]]):defenseInfo(a);
 const rows=Object.entries(a.odds).sort((a,b)=>b[1]-a[1]).map(([j,v])=>'<div class="action-prob '+(a.chosen===+j?'active':'')+'"><div class="row"><span>'+(a.chosen===+j?ico('check')+' ':'')+label(a,+j)+options(j)+'</span><b>'+prop(v)+'</b></div>'+gauge(v,1,a.chosen===+j?'var(--gold)':'#83aea1')+'</div>').join('');
 $('explain').innerHTML='<div class="trio"><div class="pane"><div class="kicker">Наблюдение · № '+a.s+'</div><h2>'+(a.combat?'Бой':'Карта')+'</h2>'+compact([['День',e.day],['Клетка',e.xy.join(', ')],[data.guided?'Раздел':'Сеть',a.bank+1],['Выбор',data.mode==='sampled'?'По вероятностям':data.mode==='evolved'?'Бот':'Максимум']])+route+'<details><summary>Базовые признаки состояния</summary><div class="vector">'+vector+'</div></details></div><div class="pane"><div class="kicker">Действие · '+a.chosen+'</div><h2>'+label(a)+'</h2>'+rows+secondary+'</div><div class="pane"><div class="kicker">Награда за решение</div><div class="rew '+(a.points<0?'negative':'')+'">'+reward(a.points)+'</div><p>Накоплено за поход <strong>'+score(e.total)+'</strong>.</p></div></div><div class="pane notes"><h3>Что произошло в игре</h3><p><strong>'+o.title+'.</strong> '+o.detail+'</p></div>';
}
function guide(){$('agentlinks').innerHTML=starts.filter(t=>E[t].a===177||E[t].a===178||t===M.start).map(t=>'<button data-act="'+Math.max(0,E[t].step-1)+'">'+story[t].title+'</button>').join('')}
const metrics=['День','Герцог','Гарнизон','Всего побед','Город, %','Уровень','Потери столицы, %'];
if(data.guided) {
 metrics[1]='Полевые победы';
 metrics.push('Победы в сценарии, %');
}
function training(){
 $('training').innerHTML='<div class="kicker">Дикие горы · Легионы · CUDA March</div><h1>Ход обучения</h1><p class="lead">Средние показатели проверочных партий до записи этого похода. По горизонтали показано время обучения в минутах.</p><div id="series">'+metrics.map((name,j)=>data.training.some(t=>t[j+1]==null)?'':'<button data-series="'+j+'">'+name+'</button>').join('')+'</div><div class="pane" id="wildChart"></div>';
}
function drawChart(){
 if(!$('wildChart'))return;
 const rows=data.training,k=chartMode+1,max=Math.max(...rows.map(p=>p[k]),1),last=rows.at(-1),x=p=>50+1010*p[0]/last[0],y=v=>250-220*v/max;
 all('[data-series]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.series===chartMode));
 $('wildChart').innerHTML='<h2>'+metrics[chartMode]+' · '+num(last[k],3)+'</h2><svg viewBox="0 0 1100 290" style="width:100%;font-size:15px;fill:var(--muted)">'+[0,.25,.5,.75,1].map(f=>'<text x="0" y="'+y(max*f)+'">'+num(max*f,1)+'</text><path d="M50 '+y(max*f)+'h1010" stroke="#34443d"/><text x="'+(50+1010*f)+'" y="278">'+num(last[0]*f/60)+'</text>').join('')+'<polyline stroke="#f0c37f" stroke-width="3" fill="none" points="'+rows.map(p=>x(p)+','+y(p[k])).join(' ')+'"/></svg>';
}
