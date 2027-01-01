// S100. Map coordinates are 1-based inside the engine's padded 50×50 grid.
const coords=cell=>[Math.floor(cell/50),cell%50];
const same=(c,p)=>50*p[0]+p[1]===c;
const where=p=>'('+p[1]+', '+p[0]+')';
const locationStyle=p=>'left:'+((p[1]-.5)/48*100)+'%;top:'+((p[0]-.5)/48*100)+'%';
const vmask=BigInt(B.clan), isClan=g=>wide(vmask,g);
const mineral={gold:'Золотой рудник',infernal:'Адская мана',death:'Мана смерти',runes:'Мана рун',life:'Мана жизни',elves:'Мана эльфов'};
const mine=j=>mineral[B.mines[j].kind]+' '+where(B.mines[j].position);
const targetName=c=>c>=2500?B.labels[c-2500]:where(coords(c));
const groupName=g=>B.special[g]||unit(mainID(g));
const goals=['Завершить день','Идти к Гимнеру','Атаковать отряд','К тайнику','К чужому городу','К своему поселению','Посетить лавку','Исследовать руины','Шаг или разведка'];
const ownedPos=(g,e)=>B.movers.includes(g)?coords(e.map.mob[B.movers.indexOf(g)]):data.places[g];
const roster=(g,e)=>{
 const j=B.movers.indexOf(g);
 if(j>=0&&j<4&&e.map.armies[j].some(Boolean))return e.map.armies[j].filter(Boolean);
 return data.groups[g].map(z=>z[0]);
};
const groupText=(g,e)=>roster(g,e).map(v=>unit(v)).join(' · ');
const leaderId=(g,e)=>g===B.gymner?data.groups[g].find(([k])=>idBase(k)===79)[0]:roster(g,e)[0];
const listNames=ids=>ids.filter(Boolean).map(k=>unit(k)).join(' · ');
const hpDiff=(a,b)=>a-b>0?'−'+(a-b):a-b<0?'+'+(b-a):'0';
const sideLabel=e=>e.defending>0?'Гарнизон · '+B.names[e.defending-1]:e.defending===0?'Гарнизон столицы':e.summon?'Призыв':'Герцог';
const inBattle=e=>e.ai?'Кланы':sideLabel(e);
const townName=e=>B.names.find((_,n)=>same(e.cell,B.towns[n]));
const locationLabel=e=>same(e.cell,B.home)?B.capital:(townName(e)||'Клетка '+where(e.xy));
for(const m of data.maps)for(const k of ['left','seen','opened','known'])m[k]=BigInt(m[k]);
const E=data.events.map(raw=>{
 const e={...raw,...data.teams[raw.focus],...data.stocks[raw.stock],xy:coords(raw.cell),map:data.maps[raw.scene]};
 if(e.ai){
  const c=e.ai,arrange=values=>{
   const out=Array(6).fill(0);
   c.ids[0].forEach((id,j)=>{if(id)out[c.slots[0][j]]=values[j]});
   return out;
  };
  e.ids=arrange(c.ids[0]);e.hp=arrange(c.hp[0]);e.maxhp=e.ids.map(k=>U[k].hp);
  e.buffs=Array(6).fill(0);e.xp=e.buffs;e.skills=0;e.hands=[0,0];e.defending=-1;
  e.f={id:c.ids[1],slot:c.slots[1],life:c.hp[1],forms:e.ids};
  e.actor=c.who<0?-1:c.who>=6?c.who:c.slots[0][c.who];
 }
 return e;
});
const A=data.actions.map(([s,chosen,points,event,sub,combat,odds,party,options,target])=>{
 const [bank,input]=data.states[s];
 return {s,chosen,points,event,sub,combat,bank,input,odds,party,options,target};
});
const last=E.length-1, prev=t=>E[Math.max(t-1,0)];
const starts=indices(e=>e.k===9||e.k===91), player=atType(9), auto=atType(91);
const builds=indices(e=>[1,36,47,48].includes(e.k)), hires=atType(4), loots=atType(6), dayStarts=indices(e=>[0,7].includes(e.k));
const choices=atType(24), flags=indices(e=>e.ai?.deviation), sightings=indices((e,t)=>wide(e.map.seen,B.gymner)&&(!t||!wide(prev(t).map.seen,B.gymner)));
const quest=choices.find(t=>E[t].a>=6144&&E[t].a<14336&&E[t].b===1);
const bosses=player.filter(t=>E[t].a===B.gymner);
const M={start:bosses.find(t=>!E[t].summon)??bosses[0]??last};
const chapters={start:0,final:last,sight:sightings[0]??last,quest:quest??M.start,clans:auto[0]??last,
 boss:M.start,flank:flags[0]??last,baroness:atType(80)[0]??last,ritual:indices(e=>e.k===51&&e.a===12)[0]??last};
const route=E.map(e=>xy([e.xy[0]-1,e.xy[1]-1]).join(' '));
let battle=-1,round=0,running=0;
E.forEach((e,t)=>{
 if(e.k===9||e.k===91){battle++;round=0}
 if(e.k===10)round=e.a+1;
 e.battle=e.f?battle:-1;e.num=battle+1;e.g=e.f?e.group:-1;e.round=e.ai?e.ai.turn:e.f?round:0;
 if(e.k===24)running+=A[e.step-1].points;
 e.total=running;
 if(e.f){
  e.battleName=e.ai?(e.ai.bird?'Рух':groupName(e.a))+' · '+groupName(e.b):groupName(e.g);
  e.battlePrefix=e.ai?'Кланы · ':sideLabel(e)+' · ';
 }
});
const ends=starts.map((s,n)=>{
 const limit=starts[n+1]??E.length;
 for(let t=s;t<limit;t++)if(E[t].k===(E[s].ai?74:61))return t;
 return limit-1;
});
const encounters=data.groups.map((_,g)=>starts.flatMap((s,n)=>E[s].g===g||E[s].ai&&E[s].a===g?[n]:[]));
const segments={
 story:indices(e=>[0,1,4,6,8,9,16,17,31,37,38,41,51,55,80,82,85,87,88].includes(e.k)),
 battles:starts, level:indices(e=>[4,8,37,48,55,56,87,88].includes(e.k)),
 items:indices(e=>[3,6,19,29,30,31,44,49,58].includes(e.k)),
 orders:choices, clans:indices(e=>e.clan&&![92,93].includes(e.k)), all:E.map((_,t)=>t)
};
const template=['Оставить гарнизон','Одержимый','Одержимый и Сектант','Сектант','Сектант и Чёрт','Одержимый и Чёрт'];
const subLabel=(a,n)=>a.s>=77504?data.skills[6*(a.chosen-1)+n]:data.spells[data.spellGroups[a.chosen-1][1][n]];
const spellCategory=['Не колдовать','Урон','Ослабление','Призыв'];
const skillsCategory=['Отложить','Экипировка','Командование','Бой','Защита'];
function label(a,n=a.chosen){
 const s=a.s, e=E[a.event];
 if(s<4096)return n===8?(s&1024?'Выбрать направление разведки':'Закончить день'):'Шаг · '+compass[n];
 if(s<4352)return n?'Нанять Баронессу':'Отложить наём Баронессы';
 if(s<4608)return ['Отменить атаку','Ближайший нейтрал','Ближайший отряд Кланов','Гонец',B.stronghold,'Снять вражеский жезл'][n];
 if(s<4864)return n?B.labels[n+3]:'Отказаться от визита';
 if(s<5120)return 'Разведка · '+(n===8?'ближайшая граница':compass[n]);
 if(s<5632)return n?'Нанять в гарнизон · '+unit(data.hire[n-1])+' · '+data.hireCost[n-1]+' зол.':'Пропустить наём';
 if(s<6144){
  if(!n)return 'Оставить бойцов в городе';
  const k=data.teams[e.townGuard]?.ids[n-1];
  return 'В отряд Герцога · '+(k?unit(k)+' · ':'')+loc(n-1);
 }
 if(s<14336)return goals[n];
 if(s<16384||s>=46720&&s<61056){
  if(n>=6)return ['Защищаться','Ждать','Отступить'][n-6];
  if(s<16384?(s-14336>>6)&8:s<60288&&Math.floor((s-46720)/448)&8)return 'Атака по всему отряду';
  const target=e.f?.id[n];
  return target?(U[target].size===2?'Атака · ':'Цель · ')+unit(target)+' · '+loc(e.f.slot[n]):'Цель · '+columns[n];
 }
 if(s<18432)return ['Завершить работу с гарнизоном','Нанять в гарнизон','Лечить гарнизон','Оставить бойца','Забрать бойца','Переставить гарнизон'][n];
 if(s<20480)return !n?'Отменить выбор':((s-18432>>6)&7)===1?unit(data.hire[n-1]):columns[n-1];
 if(s===22303)return template[n];
 if(s<22528){
  const tower=((s-20480)>>8)&1;
  return !n?'Уйти из лавки':tower?'Купить · '+data.spells[data.tower[n-1]]:n>data.stockIds.length?'Продать свитки':'Купить · '+potion[data.stockIds[n-1]];
 }
 if(s<31744)return ['Продолжить поход',...potion.slice(0,4),'Храм','Усилить бойца','Нанять бойца','Изменить строй'][n];
 if(s<36672)return (e.ids[n]?unit(e.ids[n])+' · ':'')+columns[n];
 if(s<37504)return s>=37440?['Лечение','Воскрешение'][n]:'Нанять · '+unit(data.hire[n]);
 if(s<39680)return 'Зелье · '+(n+1);
 if(s<39936)return ['Отложить строительство','Храм','Башня магии'][n];
 if(s<40960)return n?'Улучшить город':'Отложить улучшение';
 if(s<41088)return columns[n];
 if(s<46208)return ['Отложить строительство',building(0,0),'Развитие Сектанта',building(0,5),'Храм Скорби',building(0,13),building(0,15),'Вторая ветвь Чёрта'][n];
 if(s<46720)return columns[n]||'Копирование';
 if(s<61568)return n?'Взять · '+(potion[n-1]||data.tools[n-5]?.name||'Предмет'):'Сохранить снаряжение';
 if(s<64768)return n?(n===1?'Левая':'Правая')+' рука · '+item(e.hands[n-1]):'Обычный ход';
 if(s<65472)return columns[n]||'Особое действие';
 if(s<65536)return building(0,(s-65472<10?4:15)+n);
 if(s<73216)return n?'Предмет · '+(data.tools[n-1]?.name||n):'Оставить как есть';
 if(s<73472)return n?'Изучать магию · ур. '+n:'Отложить изучение';
 if(s<74176)return n?'Изучить · '+data.spells[data.spellLevels[a.bank-43][n-1]]:'Отложить изучение';
 if(s<77504)return spellCategory[n];
 return skillsCategory[n];
}
const item=v=>v<1?'Свободно':v<=4?potion[v-1]:data.tools[v-5]?.name||'Предмет';
const fullAction=a=>label(a)+(a.sub?' · '+subLabel(a,a.sub[1]):'');
const chosen=step=>A[step-1];
function actionTopic(a){
 const s=a.s;
 if(s<4096)return 'Переход';
 if(s<4352)return 'Жезловик';
 if(s<5120)return 'Цель на карте';
 if(s<5632)return 'Наём в городской гарнизон';
 if(s<6144)return 'Бойцы из города';
 if(s<14336)return 'Маршрут Герцога';
 if(a.combat)return 'Боевая тактика';
 if(s<20480)return 'Гарнизон';
 if(s===22303)return 'Стартовый отряд';
 if(s<22528)return 'Лавка';
 if(s<31744)return 'Приказ отряду';
 if(s<36672)return 'Выбор позиции';
 if(s<39680)return 'Наём и лечение';
 if(s<46208||s>=65472&&s<65536)return 'Строительство';
 if(s<73216)return 'Снаряжение';
 if(s<74176)return 'Изучение заклинаний';
 return s<77504?'Заклинание на карте':'Навык героя';
}


function describeAI(e,p){
 const x=e.ai, name=e.battleName;
 const topic='Кланы · день '+e.day+(x.turn?' · раунд '+x.turn:'');
 if(x.who<0){
  const losses=tally(x.before[1])-tally(x.hp[1]);
  return {topic,title:name,detail:(x.bird?'Рух атакует первым. ':'')+(losses?'До схватки нейтралы потеряли '+losses+' HP. ':'')+'Кланы и нейтралы действуют автоматически.',icon:'swords'};
 }
 const side=+(x.who>=6), other=1-side, j=x.who%6;
 const actor=unit(x.ids[side][j]), buff=U[x.ids[side][j]].spell===8;
 const targets=x.ids[buff?side:other].flatMap((id,k)=>has(x.mask,k)?[unit(id)]:[]);
 let title=actor+(buff?' усиливает союзника':' атакует');
 const diffs=x.ids[other].flatMap((id,k)=>{
  const was=p.ai.hp[other][k],now=x.hp[other][k];
  return id&&was!==now?[unit(id)+' '+was+' → '+now+' HP']:[];
 });
 let detail=diffs.join(' · ')||targets.join(' · ')+' · без урона';
 if(buff)detail=targets.length?targets.join(' · ')+' · усиление атаки':'Нет доступной цели для усиления';
 if(!x.mask){title=actor+' пропускает ход';if(!buff)detail='Ближнюю атаку из заднего ряда закрывают свои бойцы.'}
 if(x.deviation){
  title=actor+' · удар через фланг';
  detail+=' · в полном бою цель вне досягаемости';
 }
 return {topic,title,detail,icon:'swords'};
}
const eventNames={4:'Гимнер выдвигается к печати',7:'Буран',8:'Призвана Валькирия',11:'Гимнер повержен',12:'Каменный дождь',14:'Гонец добрался до цели',16:'Печать разрушена',19:'Засада на юге',21:'Великаны вышли на охоту',22:'Ритуал завершён'};
const eventDetails={4:'Кланы отправили Хранителя знаний к месту ритуала.',7:'Урон водой до 15 HP каждому незащищённому бойцу.',8:'На карте появился дополнительный отряд Кланов.',11:'Путь к освобождению Бетрезена открыт.',12:'Гимнер начал ритуал. Его отряд попал под удар земли.',14:'Кланы получили сообщение.',16:'Выполнено условие победы Легионов.',19:'Отряд противника перенесён в южный проход.',21:'Два отряда великанов получили приказ двигаться.',22:'Гимнер выжил и закончил ритуал.'};
function describe(e,t){
 const p=prev(t),k=e.k,a=e.a,b=e.b,x=e.extra,day=e.day;
 if(e.ai)return describeAI(e,p);
 const prefix=e.clan?'Горные кланы':e.f?sideLabel(e)+' · бой '+e.num:'Легионы';
 let title='', detail='', topic=prefix+' · день '+day,icon=e.f?'swords':e.clan?'shield':'map';
 const change=p.gold-e.gold;
 const gold=change?' · '+hpDiff(p.gold,e.gold)+' зол.':'';
 const hit=(ids,h,old)=>ids.flatMap((id,j)=>id&&h[j]!==old[j]?[unit(id)+' '+old[j]+' → '+h[j]+' HP']:[]);
 const delta=e.f&&p.f&&k!==9?[...hit(e.ids,e.hp,p.hp),...hit(e.f.id,e.f.life,p.f.life)].join(' · '):'';
 const g=e.group;
 switch(k){
  case 0:title='Поход начинается в столице';detail='Герцог должен остановить Гимнера. Ашкаэль защищает столицу Легионов. В тумане войны открыто '+data.views[e.map.view].area+' клеток.';break;
  case 1:title=building(a,b);detail='Постройка · '+form(a,b)+gold;icon='build';break;
  case 2:title='Шаг · '+compass[a];detail=locationLabel(e)+' · осталось '+b+' очк. движения';icon='steps';break;
  case 3:title=a===5?'Лечение в храме':a===6?'Воскрешение в храме':potion[a-1];detail=unit(e.ids[b])+' · '+p.hp[b]+' → '+e.hp[b]+' HP'+gold;icon='bottle';break;
  case 4:title='Наём · '+unit(e.ids[b]);detail=columns[b]+gold;icon='star';break;
  case 5:title='Перестроение';detail=columns[a]+' ⇄ '+columns[b];break;
  case 6:title='Открыт тайник № '+(a+1);detail=[...e.inv.flatMap((v,n)=>v>p.inv[n]?[potion[n]+' × '+(v-p.inv[n])]:[]),...data.scrolls[a].map(v=>'Свиток «'+v+'»')].join(' · ')||'Добыча получена'+gold;icon='bag';break;
  case 7:title='День '+day;detail='Запас движения восстановлен · '+e.mp+' очк.'+gold;icon='sun';break;
  case 8:title=unit(b)+' · уровень '+U[b].level;detail=unit(p.ids[a])+' → '+unit(b)+' · '+columns[a];icon='level';break;
  case 9:title=groupName(g)+(e.forced?' атакует':'');detail=listNames(e.f.id);icon='swords';break;
  case 10:title='Раунд '+(a+1);detail=groupName(g)+' · в строю '+e.f.life.filter(Boolean).length;break;
  case 11:title=unit(e.ids[a])+(b<6?(U[e.ids[a]].role===3?' помогает':' атакует'):[' защищается',' ждёт',' отступает'][b-6]);detail=delta||(b<6?'Цель · '+(unit(e.f.id[b]))+' · без урона':columns[a]);break;
  case 12:title=unit(e.f.id[a])+' атакует';detail=delta||(b<6?'Цель · '+unit(e.ids[b])+' · без урона':'Удар без урона');break;
  case 13:title='Копирование';detail=unit(e.ids[a]);break;
  case 14:title=unit(e.ids[a])+' отступает';break;
  case 16:title='Победа · '+groupName(a);detail=(e.summon?'Призванное существо':e.defending>=0?'Гарнизон':'Отряд Герцога')+' · всего побед '+e.wins;icon='check';break;
  case 17:title=S.wins?'Победа Легионов':S.lost?'Поход завершён':'Лимит похода';detail='Герцог · '+e.duke+' побед. Призывы и магия · '+e.other+'. Гарнизон · '+e.guard+'. Всего решений · '+A.length+'.';icon='check';break;
  case 19:title=potion[a+4];detail='Усилен боец · '+unit(e.ids[b]);icon='bottle';break;
  case 20:title='Призыв подкрепления';detail=unit(e.f.id[a]);break;
  case 21:title=unit(e.f.id[a])+(b>=0?' усиливает союзника':' ждёт');detail=b>=0?unit(e.f.id[b])+' · повышение урона':'Нет доступной цели для усиления';break;
  case 22:title='Паралич';detail=unit(e.f.id[a]);break;
  case 24:{
   const q=chosen(e.step);
   title=fullAction(q);
   const p=q.odds[q.chosen]*(q.sub?data.states[q.sub[0]][2][q.sub[1]]:1);
   topic='PPO · решение '+e.step+' / '+A.length;
   detail=actionTopic(q)+' · '+prop(p);
   if(q.options&&q.target>=0&&q.target<2506)detail+=' · '+targetName(q.target);
   icon='brain';break;
  }
  case 25:title=unit(e.f.id[a])+' пропускает ход';break;
  case 26:title=unit(e.ids[a])+' пропускает ход';break;
  case 27:title=unit(e.f.id[a])+' защищается';break;
  case 28:case 32:title='Периодический урон';detail=delta||'Потеря '+b+' HP';break;
  case 29:title=(a?'Правая':'Левая')+' рука';detail=item(b);icon='bag';break;
  case 30:title='Применено · '+item(a>>8);detail=delta||columns[b];icon='bottle';break;
  case 34:title=unit(e.ids[a])+' пропускает ход';break;
  case 35:title='Превращение · '+unit(b);break;
  case 36:case 47:title=k===36?'Башня магии':'Храм';detail='Строительство в столице'+gold;icon='build';break;
  case 37:title='Изучено · '+data.spells[a];detail='Магия уровня '+b;icon='star';break;
  case 38:title=data.spells[a];detail=b>=0&&b<data.groups.length?'Цель · '+groupName(b)+(e.delta?' · −'+e.delta+' HP':'')+' · осталось '+tally(e.affected)+' HP в отряде':'Магия на карте';icon='star';break;
  case 39:title='Призыв · '+unit(b);detail='Цель · '+groupName(a);icon='star';break;
  case 40:title=b===1?'Призыв победил':b<0?'Призванный боец погиб':'Призыв завершён';detail='Противник · '+groupName(a);break;
  case 31:title=B.labels[a];detail='Руины очищены · +'+b+' зол.';icon='bag';break;
  case 41:title='Взят город · '+B.names[a];detail='Город перешёл под контроль Легионов.';icon='build';break;
  case 44:title=data.sources[a].join(' · ');detail=e.gear.some((id,j)=>id&&id!==p.gear[j])?'Герцог надел предмет автоматически':'Добыча помещена в сумку';icon='bag';break;
  case 48:title=B.names[a]+' · уровень '+b;detail='Улучшение города'+gold;icon='build';break;
  case 49:title='Проданы драгоценности';detail='Торговец выплатил '+b+' зол.';icon='coin';break;
  case 50:title=e.f?'Преображение':goals[a];detail=e.f?unit(e.f.id[a]):'Цель · '+targetName(b);icon='trail';break;
  case 51:title=eventNames[a]||'Событие сценария';detail=eventDetails[a]||'';topic='Сценарий · день '+day;icon='star';break;
  case 52:title=groupName(a)+' · остановка';detail=where(coords(b))+' · осталось '+x+' очк. движения';break;
  case 53:title='Наём в гарнизон';detail=unit(data.hire[a])+gold;break;
  case 54:title='Лечение гарнизона';detail=columns[a]+gold;break;
  case 55:title='Герцог · уровень '+a;detail='Навык · '+data.skills[b];icon='level';break;
  case 56:title=a?'Из гарнизона в отряд':'Из отряда в гарнизон';detail=columns[b]+' → '+columns[x];break;
  case 57:title='Смена позиций в гарнизоне';detail=columns[a]+' ⇄ '+columns[b];break;
  case 58:title=a?'Лавка заклинаний':b===data.stockIds.length?'Продажа свитков':'Покупка в лавке';detail=(a?data.spells[data.tower[b]]:b===data.stockIds.length?'Свитки':potion[data.stockIds[b]])+gold;icon='shop';break;
  case 60:title='Нападение · '+groupName(a);detail=sideLabel(e)+' · бонус брони '+b;icon='swords';break;
  case 61:title=b===1?'Бой выигран':b<0?'Поражение':'Отступление';detail=sideLabel(e)+' · '+groupName(a);icon='swords';break;
  case 70:title='Сбор отряда · '+groupName(a);detail=groupText(a,e)+' · '+x+' зол.';break;
  case 71:title='Постройка Кланов';detail='Ветвь '+(a+1)+' · осталось '+b+' зол.';icon='build';break;
  case 72:title='Кланы изучили магию';detail=data.clanSpells[a];icon='star';break;
  case 73:title=data.clanSpells[b];detail='Отряд · '+groupName(a);icon='star';break;
  case 74:title=p.ai.hp[1].some(Boolean)?(p.ai.hp[0].some(Boolean)?'Бой не завершён':'Победа нейтралов'):'Победа Кланов';detail=groupName(a)+' · '+groupName(b)+' · '+p.ai.turn+' раунд.';icon='swords';break;
  case 75:title='Кланы захватили город';detail=B.names[a];break;
  case 76:title='Кланы поставили жезл';detail=mine(b);break;
  case 77:title=groupName(a)+' открыл тайник';detail='Тайник № '+(b+1)+' · '+where(data.items[b]);break;
  case 78:title=groupName(a)+' начинает атаку';detail='Цель · '+(b>1?B.names[b-2]:b?'столица':'Герцог');break;
  case 79:title='Сломан жезл Кланов';detail=mine(a);break;
  case 80:title='Нанята Баронесса';detail=B.capital+' · '+b+' HP'+gold;icon='star';break;
  case 81:title='Баронесса · остановка';detail=where(coords(b))+' · осталось '+x+' очк. движения';break;
  case 82:title=x?'Заменён чужой жезл':'Установлен жезл';detail=mine(a)+gold;icon='star';break;
  case 83:title='Баронесса остановилась';detail='Путь перекрыт · '+mine(a);break;
  case 84:title='Баронесса ждёт золота';detail=mine(a)+' · нужно 150 зол.';break;
  case 85:title=x?'Баронесса уцелела':'Баронесса погибла';detail=groupName(a)+' · '+x+' HP у Баронессы';icon='swords';break;
  case 86:title=e.clan?'Пополнение гарнизона':'Путь Баронессы';detail=e.clan?groupName(a)+' · '+b+' зол.':mine(a);break;
  case 87:title='В гарнизон нанят · '+unit(b);detail=B.names[a]+' · '+loc(x)+' · '+(p.gold-e.gold)+' зол.';break;
  case 88:title='В отряд Герцога · '+unit(b);detail=B.names[a]+' · '+loc(x&255)+' → '+loc(x>>8);break;
  case 89:title='Кланы сняли жезл Легионов';detail=mine(b);break;
  case 93:title=groupName(a)+' · переход';detail=where(ownedPos(a,p))+' → '+where(coords(b))+' · осталось '+x+' очк. движения';icon='steps';break;
  case 94:title='Баронесса · переход';detail=where(coords(p.map.bar[0]))+' → '+where(coords(b))+' · осталось '+x+' очк. движения';icon='steps';break;
  case 95:title=groupName(a)+' · лечение';detail=b?'Магия Кланов':'Лечение в поселении';break;
  case 96:title='Перехват Баронессы';detail=b<0?'Парализовать врага не удалось':'Попытка сдержать бойца · '+unit(roster(a,e)[b]);icon='swords';break;
  case 97:title=unit(roster(a,e)[b])+(e.blocked?' пропускает ход':' атакует Баронессу');detail='Баронесса · '+p.map.bar[1]+' → '+x+' HP';icon='swords';break;
  default:throw Error('Missing event '+k);
 }
 if(sightings.includes(t))detail='Гимнер в поле зрения · '+detail;
 return {title,detail:detail||locationLabel(e),topic,icon};
}
const story=E.map(describe);


let fog=false,terrain=false,skipAI=false,drawnView=-1,camps=[],places=[];
const mineColors={gold:'#f4c467',infernal:'#fa856d',runes:'#9ecde8',death:'#c8a9ff'};
markup.mine='<path d="M15 1 26 13 15 27 4 13Z" stroke="#142022" stroke-width="2.5" fill="currentColor"/><path d="M15 5 18 13 15 22 10 13Z" fill="#fff9cd" opacity=".8"/>';
const shown=(v,p)=>!!(Math.floor((v[p[0]-1]||0)/2**p[1])%2);
function groundTiles(){
 const c=$('terrainTiles').getContext('2d');
 c.fillStyle='#526548';c.fillRect(0,0,1536,1536);
 const tile=([r,col],bg,fg,mark)=>{
  const x=(col-1)*32,y=(r-1)*32;
  c.fillStyle=bg;c.fillRect(x,y,32,32);c.fillStyle=fg;c.font='19px Georgia';c.fillText(mark,x+7,y+22);
 };
 B.terrain.forest.forEach(p=>tile(p,'#284537','#6b996a','♠'));
 B.terrain.water.forEach(p=>tile(p,'#244957','#659ba6','≈'));
 B.terrain.road.forEach(p=>tile(p,'#a1825e','#f6dca5','·'));
 B.blocks.forEach(p=>tile(p,'#383d39','#7c8175','▲'));
}
function drawFog(view){
 $('fog').hidden=!fog;
 if(!fog||drawnView===view)return;
 const ctx=$('fog').getContext('2d'),v=data.views[view];
 ctx.clearRect(0,0,1536,1536);
 for(let y=1;y<=48;y++)for(let x=1;x<=48;x++){
  if(shown(v.lit,[y,x]))continue;
  ctx.fillStyle=shown(v.chart,[y,x])?'#08131788':'#0e1919';
  ctx.fillRect((x-1)*32,(y-1)*32,32.2,32.2);
 }
 drawnView=view;
}
function initMap(){
 $('board').setAttribute('aria-label','Первая миссия Легионов, 48 на 48 клеток');
 $('bossJump').innerHTML=face(leaderId(B.gymner,E[0]))+'К Гимнеру';
 $('baroness').innerHTML=face(87);
 $('obstacles').setAttribute('d',B.blocks.map(([r,c])=>'M'+32*(c-1)+' '+32*(r-1)+'h32v32h-32Z').join(''));
 $('camps').innerHTML=data.places.map((p,g)=>'<button data-camp="'+g+'" aria-label="'+groupName(g)+'" style="'+locationStyle(p)+'"></button>').join('');
 camps=all('[data-camp]');
 camps.forEach((el,g)=>{
  tipFor(el,()=>'<strong>'+groupName(g)+' · '+where(ownedPos(g,E[i]))+'</strong>'+groupText(g,E[i]));
  el.onclick=()=>groupInfo(g);
 });
 const bagTime=data.items.map((p,k)=>E.findIndex(e=>e.k===6&&e.a===k||e.k===77&&e.b===k));
 $('sites').innerHTML=data.items.map((p,k)=>structure(p,'chest','Тайник № '+(k+1),bagTime[k])).join('')+
  B.mines.map((m,k)=>structure(m.position,'mine',mine(k),E.findIndex(e=>e.k===82&&e.a===k||e.k===76&&e.b===k))).join('')+
  B.towns.map((p,k)=>structure(p,'castle',B.names[k],E.findIndex(e=>e.k===41&&e.a===k),'town')).join('')+
  structure(B.hostile,'castle',B.stronghold,E.findIndex(e=>same(e.cell,B.hostile)),'empire')+
  B.sites.map((p,k)=>structure(p,k<4?'ruin':k===4?'trader':'trainer',B.labels[k],E.findIndex(e=>same(e.cell,p)))).join('')+
  structure(B.home,'castle',B.capital+' · столица Легионов',0,'origin');
 places=all('#sites .site');
 places.forEach((el,k)=>{
  const t=+el.dataset.time;
  if(el.classList.contains('mine'))el.style.color=mineColors[B.mines[k-15].kind];
  const info=()=>'<strong>'+el.dataset.tip+'</strong>'+(el.dataset.status||'')+(t>=0?'<br>Первое событие · день '+E[t].day:'');
  tipFor(el,info);
  el.removeAttribute('data-time');
  el.onclick=()=>popup('<h2>'+el.dataset.tip+'</h2><p>'+(el.dataset.status||'')+'</p>'+
   (t>=0?'<button class="primary" data-time="'+t+'">День '+E[t].day+' · '+story[t].title+'</button>':'<p>В этом походе посещение не записано.</p>'));
 });
 groundTiles();
 $('seek').max=last;
 $('jump').innerHTML=option(-1,'Выбрать бой')+starts.map((s,n)=>option(n,(n+1)+'. '+inBattle(E[s])+' · '+E[s].battleName+' · день '+E[s].day)).join('');
 $('actionJump').innerHTML=A.map((a,j)=>option(j,'№ '+(j+1)+' · День '+E[a.event].day+' · '+fullAction(a))).join('');
 $('markers').innerHTML=starts.map(s=>'<span class="'+(E[s].ai?'automated':E[s].g===B.gymner?'special':'')+'" style="left:'+100*s/last+'%"></span>').join('');
 $('turnbar').innerHTML='<div class="transport"><button id="prevDay" class="icononly" title="Предыдущий день" aria-label="Предыдущий день">'+ico('prev')+'</button>'+
  '<div class="select"><select id="daylist" aria-label="Выбрать день">'+dayStarts.map((t,n)=>option(n,'День '+E[t].day)).join('')+'</select>'+ico('chev')+'</div>'+
  '<button id="nextDay" class="icononly" title="Следующий день" aria-label="Следующий день">'+ico('next')+'</button></div>'+
  '<div class="transport orderPicker"><button id="prevOrder" class="icononly" title="Предыдущее решение PPO" aria-label="Предыдущее решение PPO">'+ico('prev')+'</button>'+
  '<div class="select"><select id="orderlist" aria-label="Решение на ленте">'+option(-1,'Все '+A.length+' решений PPO')+$('actionJump').innerHTML+'</select>'+ico('chev')+'</div>'+
  '<button id="nextOrder" class="icononly" title="Следующее решение PPO" aria-label="Следующее решение PPO">'+ico('next')+'</button></div>'+
  '<button id="scope" title="Пропускать или показывать ходы Горных кланов при автопросмотре" aria-pressed="false">Все ходы</button>';
 $('daylist').onchange=ev=>jump(dayStarts[+ev.target.value]);
 $('orderlist').onchange=ev=>jump(choices[+ev.target.value]??0);
 for(const [id,times] of [['Day',dayStarts],['Order',choices]]){
  $('prev'+id).onclick=()=>jump(times.findLast(t=>t<i)??0);
  $('next'+id).onclick=()=>jump(times.find(t=>t>i)??last);
 }
 $('scope').onclick=()=>{
  skipAI=!skipAI;$('scope').setAttribute('aria-pressed',String(skipAI));
  $('scope').textContent=skipAI?'Только Легионы':'Все ходы';
 };
 $('sight').onclick=()=>{fog=!fog;$('sight').setAttribute('aria-pressed',String(fog));displayMap()};
 $('ground').onclick=()=>{terrain=!terrain;$('terrainTiles').hidden=!terrain;$('ground').setAttribute('aria-pressed',String(terrain))};
}
function showMarkers(e){
 const view=data.views[e.map.view];
 camps.forEach((el,g)=>{
  const ids=encounters[g], n=ids.find(k=>i<ends[k]), live=wide(e.map.left,g);
  const done=!live&&ids.some(k=>i>=ends[k]);
  const p=ownedPos(g,e);
  el.hidden=(!live&&!done)||(fog&&(!wide(e.map.seen,g)||!live));
  if(el.hidden)return;
  el.style.cssText=locationStyle(p);
  const boss=g===B.gymner;
  const hero=boss||g===0||g===B.movers[1];
  const style=done?'cleared':hero?'large'+(boss?' boss':''):n===undefined||fog?'skipped':'mid';
  const cls='camp '+style+(isClan(g)?' clan-token':'')+(e.k===93&&e.a===g?' walking':'');
  if(el.className===cls&&el.dataset.n===String(n)&&el.dataset.fog===String(fog))return;
  el.className=cls;el.dataset.n=String(n);el.dataset.fog=String(fog);
  el.innerHTML=done?ico('check'):hero?face(leaderId(g,e))+(n===undefined||fog?'':'<b>'+(n+1)+'</b>'):n===undefined||fog?'<span></span>':String(n+1);
 });
 places.forEach((el,k)=>{
  el.hidden=fog&&k<35&&!wide(e.map.known,k);
  if(k<15){
   const taken=wide(e.map.opened,k);
   el.classList.toggle('taken',taken);el.dataset.status=taken?'Уже открыт':'Ещё не открыт';
  } else if(k<25){
   const j=k-15,visible=!fog||has(e.map.visibleRods,j);
   const owner=has(e.map.rods,j)?1:visible&&has(e.map.enemy,j)?2:0;
   el.classList.toggle('redRod',owner===1);el.classList.toggle('iceRod',owner===2);
   const land=has(e.map.sources,j)?'Легионы':has(e.map.theirs,j)?'Кланы':'Нейтралы';
   el.dataset.status=land+(owner?' · Жезл '+(owner===1?'Легионов':'Кланов')+' '+where(coords(e.map.rodAt[j])):'');
  } else if(k<28){
   const j=k-25;
   el.dataset.status=(has(e.map.towns,j)?'Легионы':has(e.map.foes,j)?'Кланы':'Нейтралы')+' · ур. '+e.map.levels[j];
   el.classList.toggle('ours',has(e.map.towns,j));
  }
 });
 const at=$('baroness'), [spot,life,mp]=e.map.bar;
 at.hidden=!life;
 if(life){at.style.cssText=locationStyle(coords(spot));at.title='Баронесса · '+life+' HP · '+mp+' очк. движения'}
 const mark=$('actorPin'), target=e.k===93?coords(e.b):e.k===94||e.k===82||e.k===85?coords(spot):null;
 mark.hidden=!target||fog&&!shown(view.lit,target);
 if(!mark.hidden)mark.style.cssText=locationStyle(target);
}
function displayMap(){
 const e=E[i],active=e.battle>=0&&!mapOnly;
 $('board').classList.toggle('running',!!timer&&rate<=2);
 $('tip').hidden=true;$('battle').hidden=!active;$('board').inert=active;
 if(!active){
  const from=dayStarts.findIndex(t=>E[t].day===e.day);
  const begin=trail===2?0:dayStarts[Math.max(0,from-2)];
  const end=trail===2?last:dayStarts[from+3]??last;
  $('future').setAttribute('d',trail&&!fog?poly(i,end):'');
  const path=trail?poly(begin,i):'';
  $('road').setAttribute('d',path);$('shadow').setAttribute('d',path);
  $('duke').style.cssText=locationStyle(e.xy);
  drawFog(e.map.view);showMarkers(e);
 }else displayBattle(e);
 $('jump').value=e.battle;$('day').textContent='День '+e.day;$('gold').textContent=num(e.gold);
 $('mp').innerHTML=e.mp+'<small> / '+cap(e)+'</small>';$('wins').textContent=e.wins;
 $('daylist').value=dayStarts.findLastIndex(t=>t<=i);$('orderlist').value=e.step-1;
 $('prevDay').disabled=!i;$('nextDay').disabled=i>=dayStarts.at(-1);
 $('prevOrder').disabled=!i;$('nextOrder').disabled=i>=choices.at(-1);
 $('understats').textContent=(fog?'Обзор Легионов · '+data.views[e.map.view].area+' из 2 304 клеток · журнал наблюдателя':'Вся карта · '+A.length+' решений PPO · '+player.length+' боёв Легионов · '+auto.length+' боёв Кланов');
 document.querySelector('.caption').innerHTML=fog?'Разведано '+pct(data.views[e.map.view].area/2304,1):'<span class="legend"></span>Бои <span class="skipped-legend"></span>Без боя';
}


function recruitment(e){
 const used=e.ids.reduce((n,id)=>n+(id&&idBase(id)!==1?U[id].size:0),0);
 const left=e.ai?'Горные кланы':e.defending>=0?'Гарнизон':e.summon?'Призыв':'Лидерство';
 const cap=e.ai||e.defending>=0||e.summon?6:e.capacity;
 return '<div class="recruits"><div class="row"><span class="kicker">'+left+' · '+used+' / '+cap+'</span><button class="goldlink" data-roster>'+
 (e.ai||e.defending>=0||e.summon?'Отряд Герцога':e.townGuard>=0?'Гарнизон города':'Гарнизон столицы')+'</button></div><div class="rank-holes">'+
 Array.from({length:cap===6?6:5},(_,j)=>'<span class="'+(j<used?'used':j<cap?'free':'locked')+'"></span>').join('')+'</div></div>';
}
function hireInfo(){
 const e=E[i],away=e.defending>=0||e.ai||e.summon,town=e.townGuard>=0&&!away,team=data.teams[away?e.party:town?e.townGuard:e.fort];
 popup('<h2>'+(away?'Отряд Герцога':'Гарнизон · '+(town?B.names[e.town]:B.capital))+' · день '+e.day+'</h2>'+
 team.ids.map((k,j)=>k?'<div class="codex-unit">'+face(k)+'<span><b>'+unit(k)+' · '+roman[U[k].level]+'</b><small>'+pos(j)+' · '+team.hp[j]+' / '+team.maxhp[j]+' HP</small></span></div>':'').join('')+
 '<h3>Стоимость найма '+(town?'в городе':'в столице')+'</h3>'+compact(data.hire.map((k,n)=>[unit(k),data.hireCost[n]+' зол.'])));
}
function fieldInfo(e){
 if(e.ai){
  const c=e.ai,d=c.deviation;
  const tip=d?'Обычная досягаемость позволяла ударить '+d.available.map(k=>unit(c.ids[1-d.side][k])+' ('+loc(c.slots[1-d.side][k])+')').join(' или ')+'.':'';
  return '<button class="observer" data-observer><span>'+ico('swords')+' Автобой Кланов · '+(c.n+1)+'</span><small>'+
    (tip||'Показан ход ИИ. Герцог в этой схватке не участвует.')+'</small></button>';
 }
 if(e.summon||e.defending>=0)return '';
 const [spot,h,mp,dest]=e.map.bar;
 let out='';
 if(h>0||e.k===85||e.k===97){
  out+='<button class="bar-card" data-bar>'+face(87)+'<span><b>Баронесса</b><small>'+where(coords(spot))+
    (dest>=0?' · '+mineral[B.mines[dest].kind]:' · без цели')+'</small></span><span class="bar-life">'+h+' HP<small>'+mp+' / 20 ОД</small></span></button>';
 }
 if(e.learned||h)out+='<button class="spellbar" data-magic>'+ico('star')+'Магия · '+e.spells+'<span>Жезлы · '+e.rods+'</span><span>Адская мана · '+e.mana[0]+'</span></button>';
 return out;
}
function observer(){
 const e=E[i],x=e.ai;if(!x)return;
 const d=x.deviation, right=d?.target;
 let note='';
 if(d){
  const actor=unit(x.ids[d.side][d.actor]),other=1-d.side;
  note='<p><strong>'+actor+'</strong> ('+pos(x.slots[d.side][d.actor])+') выбрал цель «'+unit(x.ids[other][right])+
  '» ('+pos(x.slots[other][right])+'). Урон по цели · '+d.lost+' HP.</p><p>В полном бою на этом ходу '+(d.available.length===1?'доступна одна цель — ':'доступны цели — ')+(
  d.available.map(k=>unit(x.ids[other][k])+' ('+pos(x.slots[other][k])+')').join(', '))+'.</p>';
 }
 popup('<div class="kicker">Наблюдатель · день '+e.day+'</div><h2>Автобой '+(x.n+1)+' · '+e.battleName+'</h2>'+note+
  '<p>Здесь каждый живой боец ходит один раз за раунд. Инициатива определяется заново перед следующим ходом. Цель выбирается по переднему ряду, здоровью и силе атаки, без проверки дальности до противоположного фланга.</p>'+
  '<p>Нет команд ожидания, защиты и отхода. Обычный удар учитывает иммунитет. Одноразовые обереги при такой атаке не расходуются и не защищают. Лимит составляет 12 раундов.</p>'+
  (x.who<0?'':compact([['Ходит',unit(x.ids[+(x.who>=6)][x.who%6])],['Инициатива с броском',x.rank],['Раунд',x.turn]]))+
  '<div class="info-list">'+flags.filter(t=>E[t].ai.n===x.n).map(t=>listRow(t,story[t].title,story[t].detail,'swords')).join('')+'</div>');
}
function magicInfo(){
 const e=E[i];
 popup('<h2>Книга заклинаний · день '+e.day+'</h2>'+compact(e.mana.map((n,j)=>[['Адская','Жизнь','Смерть','Руны','Эльфы'][j],n]))+
 '<h3>Изученные заклинания</h3>'+compact(data.spells.flatMap((s,j)=>has(e.learned,j)?[[s,atType(38).filter(t=>t<=i&&E[t].a===j).length+' примен.']]:[]))+
 '<div class="info-list">'+indices((v,t)=>t<=i&&[37,38].includes(v.k)).map(t=>listRow(t,story[t].title,story[t].detail,'star')).join('')+'</div>');
}
function barInfo(){
 const e=E[i],z=e.map.bar;
 popup('<h2>Баронесса · день '+e.day+'</h2>'+compact([['Здоровье',z[1]+' / 100'],['Очки движения',z[2]+' / 20'],['Цель',z[3]<0?'Не выбрана':mine(z[3])],['Поставлено жезлов',e.rods]])+
 '<div class="info-list">'+indices(v=>[80,82,83,84,85].includes(v.k)).map(t=>listRow(t,story[t].title,story[t].detail,'star')).join('')+'</div>');
}
function showTimeline(h,force){
 const marked=segments[logMode],cursor=marked.findLast(t=>t<=i);
 if(force||!$('logselect')){
  const names={story:'Основное',battles:'Бои',orders:'Решения',clans:'Кланы',items:'Предметы',level:'Рост',all:'Все'};
  const nav='<div class="logtabs">'+Object.entries(names).map(([key,title])=>'<button data-log="'+key+'" class="mini" aria-pressed="'+(key===logMode)+'">'+title+'</button>').join('')+'</div>';
  const picker='<select id="logselect" aria-label="Открыть любую запись журнала">'+marked.map((t,j)=>option(t,(j+1)+' · День '+E[t].day+' · '+story[t].title)).join('')+'</select>';
  h.innerHTML=nav+picker+'<div class="info-list" id="logrows"></div>';
  h.scrollTop=0;
 }
 const rows=$('logrows');
 if(rows.dataset.cursor===String(cursor))return;
 rows.dataset.cursor=String(cursor);
 const point=marked.indexOf(cursor);
 if(!rows.children.length||point<+rows.dataset.start+3||point>+rows.dataset.end-4){
  const start=Math.max(0,point-28),end=Math.min(marked.length,Math.max(58,point+38));
  rows.dataset.start=start;rows.dataset.end=end;
  rows.innerHTML=marked.slice(start,end).map(t=>{
   const e=E[t],s=story[t],lead=e.k===24?'№ '+e.step+' · ':e.k===9||e.k===91?'Бой '+e.num+' · ':'';
   return listRow(t,lead+s.title,s.detail,s.icon);
  }).join('');
 }
 for(const button of rows.children)button.className=+button.dataset.time===cursor?'on':+button.dataset.time<i?'done':'';
 const current=rows.querySelector('.on');
 if(current)h.scrollTop+=current.getBoundingClientRect().top-h.getBoundingClientRect().top-98;
}
function construction(){
 return '<div class="info-list"><p class="info-legend">Постройки и улучшения · '+builds.filter(t=>t<=i).length+' из '+builds.length+'</p>'+
 builds.map(t=>listRow(t,story[t].title,story[t].detail,t<=i?'check':'build')).join('')+
 '<button data-tree>'+ico('build')+'Доступные постройки</button><button data-magic>'+ico('star')+'Книга заклинаний</button></div>';
}
function displayEvent(){
 const s=story[i],e=E[i],back=e.battle>=0&&mapOnly;
 const caption=back?'К бою':e.ai?'Автобой':e.clan?'Отряд ИИ':e.k===24?'Разбор шага':!i?'Первое решение':'К решению';
 $('event').classList.toggle('deviation',!!e.ai?.deviation);
 $('event').innerHTML='<div class="row"><span class="kicker">'+s.topic+'</span><button class="goldlink" id="inspect">'+ico(back||e.clan?'swords':'brain')+caption+'</button></div><h2>'+s.title+'</h2><p>'+s.detail+'</p>';
 $('inspect').onclick=()=>{
  if(back){mapOnly=false;render();return}
  if(e.ai){observer();return}
  if(e.clan){if([71,72,75].includes(e.k))clanInfo();else groupInfo(e.a);return}
  openAction(Math.max(0,e.step-1));
 };
 if(mode==='log'&&$('logselect'))$('logselect').value=segments[logMode].findLast(t=>t<=i)??segments[logMode][0];
}
function tick(){
 if(i===last){stop();return}
 const ms=({0:680,1:980,2:320,4:1080,6:720,7:540,8:950,9:1250,10:380,11:730,12:760,16:1050,24:540,30:1180,38:960,51:1220,52:130,55:1300,74:650,82:950,91:900,92:525,93:110,94:160})[E[i].k]||500;
 let t=i+1;
 if(skipAI)while(t<last&&E[t].clan)t++;
 timer=setTimeout(()=>{move(t,false);if(timer)tick()},ms/rate);playLabel();
}
function showHelp(){
 popup('<h2>Управление повтором</h2><p>Пробел запускает или ставит поход на паузу. Стрелки вправо и влево листают по одному событию, вверх и вниз переключают бои. Home и End ведут к началу и итогу. Вторая строка под картой позволяет выбрать любой день и любое решение PPO.</p>'+
 '<p>По умолчанию видны все действия. Кнопка «Все ходы» позволяет пропускать действия Кланов при автоматическом воспроизведении. В журнале они останутся.</p>'+
 '<p>На карте можно включить обзор Легионов. Неисследованные клетки закрыты, разведанные за границей обзора затемнены. Журнал, бой и справочник всегда доступны наблюдателю. Герцог получает приказ идти к Гимнеру только при прямой видимости цели.</p>'+
 '<p>Номера указывают на бои. Голубая рамка принадлежит Кланам. Изображения и фон декоративные. Кнопка «Рельеф» покажет игровые клетки, воду, лес и преграды этой миссии.</p>');
}
document.addEventListener('change',ev=>{if(ev.target.id==='logselect')jump(+ev.target.value)});
document.addEventListener('click',ev=>{
 const el=ev.target.closest('[data-magic],[data-observer],[data-bar],[data-clan]');
 if(!el)return;
 const d=el.dataset;
 if(d.magic!==undefined)magicInfo();
 if(d.observer!==undefined)observer();
 if(d.bar!==undefined)barInfo();
 if(d.clan!==undefined)clanInfo();
});


function highlights(){
 const moments=[
  [hires[0],hires.length?E[hires[0]].ids[E[hires[0]].b]:1,'Первый наём','Начальный состав'],
  [flags[0],flags.length?E[flags[0]].f.id[1]||30:30,'Удар через фланг','Как проходит автобой'],
  [atType(82)[0],87,'Первый жезл','Разведка Баронессы'],
  [atType(41)[0],1,'Захват города',B.names[E[atType(41)[0]]?.a]],
  [atType(55)[0],1,'Навык Герцога',data.skills[E[atType(55)[0]]?.b]],
  [sightings[0],leaderId(B.gymner,E[0]),'Гимнер обнаружен','Первое появление в обзоре'],
  [quest,1,'Идти к Гимнеру','Решение № '+E[quest]?.step],
  ...bosses.map(t=>[t,E[t].ids.find(Boolean),E[t].summon?unit(E[t].ids.find(Boolean)):'Герцог против Гимнера','Бой '+E[t].num+' · '+story[ends[E[t].num-1]].title])
 ].filter(([t])=>Number.isInteger(t));
 $('highlights').innerHTML='<div class="row"><h2>Ключевые моменты</h2><button class="goldlink" data-time="'+last+'">Итог похода</button></div><div class="chapters">'+
  moments.sort((a,b)=>a[0]-b[0]).map(([t,id,title,desc])=>'<button data-time="'+t+'">'+face(id)+'<span><small>День '+E[t].day+'</small><b>'+title+'</b><span>'+desc+'</span></span></button>').join('')+'</div>';
 if(!auto.length)return;
 const total=atType(92).length, hits=flags.filter(t=>E[t].ai.deviation.lost>0).length, affected=new Set(flags.map(t=>E[t].ai.n)).size;
 $('breakdown').innerHTML='<div class="row"><h2>Горные кланы и нейтралы</h2><button class="goldlink" data-clan>Сводка Кланов</button></div>'+
  '<p class="lead">В '+auto.length+' схватках записано '+total+' ходов бойцов. В '+affected+' боях цели '+flags.length+' атак находились за пределами обычной досягаемости. Урон прошёл в '+hits+' случаях. Нажмите на число в последнем столбце, чтобы посмотреть такой удар.</p>'+
  table(['День','Бой','Кланы','Нейтралы','Раунды','Победитель','Через фланг'],auto.map(t=>{
   const e=E[t],end=ends[e.num-1],z=E[end-1],odd=flags.filter(j=>E[j].ai.n===e.ai.n);
   return [e.day,'<button class="goldlink" data-time="'+t+'">'+ico('swords')+' '+e.num+'</button>',groupName(e.a),groupName(e.b),z.ai.turn,
     !z.ai.hp[1].some(Boolean)?'Кланы':z.ai.hp[0].some(Boolean)?'Без победы':'Нейтралы',
     odd.length?'<button class="goldlink" data-time="'+odd[0]+'">'+odd.length+' ↗</button>':'—'];
  }));
}
function clanInfo(){
 popup('<h2>Горные кланы · за весь поход</h2>'+compact([['Победы над нейтралами',S.clans_wins],['Потеряно в этих боях',S.clans_losses],
  ['Применено заклинаний',S.clans_spells],['Открыто тайников',S.clans_bags],['Установлено жезлов',S.clans_rods],['Нанято отрядов',S.clans_hires],
  ['Бойцов получили уровень',S.clans_levels]])+'<p>Действия Кланов выполняет встроенная логика противника. Они не входят в решения и награды PPO.</p>'+
  '<div class="info-list">'+flags.map(t=>listRow(t,story[t].title,story[t].detail,'swords')).join('')+'</div>');
}
function groupInfo(g){
 const e=E[i],ids=roster(g,e),battles=encounters[g],live=wide(e.map.left,g);
 popup('<div class="kicker">'+(isClan(g)?'Горные кланы':'Нейтралы')+' · день '+e.day+'</div><h2>'+groupName(g)+'</h2>'+
 '<p>'+(live?where(ownedPos(g,e)):'В этот момент на карте отсутствует')+' · '+(wide(e.map.seen,g)?'В поле зрения Легионов':'Вне обзора')+'</p>'+
 ids.map(k=>'<div class="codex-unit">'+face(k)+'<span><b>'+unit(k)+' · '+roman[U[k].level]+'</b><small>'+ability(U[k])+' · '+U[k].accuracy+'% · инициатива '+U[k].initiative+'</small></span><b>'+U[k].hp+' HP</b></div>').join('')+
 '<h3>Схватки в этом походе</h3>'+(battles.length?'<div class="info-list">'+battles.map(n=>{
  const t=starts[n];return listRow(t,'Бой '+(n+1)+' · '+E[t].battleName,inBattle(E[t])+' · '+story[ends[n]].title,'swords');
 }).join('')+'</div>':'<p>В боях не участвовал.</p>'));
}
function showGroups(){
 const host=$('codex');
 host.innerHTML='<div class="kicker">Справочник карты · Разрушенная печать</div><h1>Все '+data.groups.length+' отрядов</h1>'+
 '<p class="lead">Все отряды сценария, включая подкрепления. Показан состав на день '+E[i].day+'. В карточке каждого отряда есть ссылки на его бои.</p>'+
 '<div class="codex-search"><input type="search" id="searchGroups" autocomplete="off" placeholder="Поиск по отряду или бойцу" aria-label="Поиск по отряду или бойцу">'+
 '<select id="fraction" aria-label="Сторона"><option value="0">Все стороны</option><option value="1">Горные кланы</option><option value="2">Нейтралы</option></select>'+
 '<select id="orderGroups" aria-label="Участие в боях"><option value="all">Все отряды</option><option value="legions">Бои с Легионами</option><option value="ai">Автобои</option><option value="skipped">Без боя</option></select></div>'+
 '<div class="under"><span id="found" aria-live="polite"></span><button class="goldlink" data-clan>Сводка Кланов</button></div><div id="groupGrid"></div>';
 const normalized=v=>v.toLowerCase().replaceAll('ё','е').replace(/[^а-яa-z0-9]/g,'');
 const filter=()=>{
  const text=normalized($('searchGroups').value),side=+$('fraction').value,order=$('orderGroups').value;
  const found=data.groups.map((_,g)=>g).filter(g=>{
   const matches=encounters[g],kind=isClan(g)?1:2;
   return (!side||kind===side)&&normalized(groupName(g)+' '+groupText(g,E[i])).includes(text)&&
    (order==='all'||(order==='skipped'?!matches.length:matches.some(n=>!!E[starts[n]].ai===(order==='ai'))));
  });
  found.sort((g,h)=>(encounters[g][0]??Infinity)-(encounters[h][0]??Infinity));
  $('found').textContent='Отрядов · '+found.length+' из '+data.groups.length;
  $('groupGrid').innerHTML=found.map(g=>{
   const ids=roster(g,E[i]),n=encounters[g][0];
   return '<button class="pane groupcard" data-formation="'+g+'"><div class="row"><small>'+(isClan(g)?'Горные кланы':'Нейтралы')+
    '</small><small>'+(n===undefined?'◇ Без боя':'Бой '+(n+1))+'</small></div><h3>'+groupName(g)+'</h3><div class="lineup">'+ids.map(k=>face(k)).join('')+
    '</div><p>'+listNames(ids)+'</p><div class="row"><span>'+(n===undefined?'Нет боя':'Первый бой · день '+E[starts[n]].day)+'</span>'+ico('swords')+'</div></button>';
  }).join('')||'<p class="lead">Отряды не найдены.</p>';
 };
 $('fraction').onchange=$('orderGroups').onchange=$('searchGroups').oninput=filter;filter();
}


function navPreview(a,j){
 if(!a.options)return '';
 const v=a.options[j],x=(v&255)-128,y=(v>>>8&255)-128,power=v>>>16&255,r=v>>>24;
 if(a.s>=6144&&j===8)return '<small>Разведано около '+pct(r/128,0)+'</small>';
 if(!x&&!y&&!power&&!r)return '';
 return '<small>Δx '+x+' · Δy '+y+(power?' · уровни врага '+power:'')+' · новых клеток '+(a.s<4096?r%32:r)+'</small>';
}
function distribution(a,odds,choice,leaf=false){
 return Object.entries(odds).sort((a,b)=>b[1]-a[1]).map(([j,v])=>{
  const selected=choice===+j;
  return '<div class="action-prob '+(selected?'active':'')+'"><div class="row"><span>'+(selected?ico('check')+' ':'')+
   (leaf?subLabel(a,+j):label(a,+j)+navPreview(a,+j))+'</span><b>'+prop(v)+'</b></div>'+gauge(v,1,selected?'var(--gold)':'#83aea1')+'</div>';
 }).join('');
}
function explain(){
 const a=A[act],e=E[a.event];
 $('actionJump').value=act;$('actPrev').disabled=!act;$('actNext').disabled=act===A.length-1;
 const vector=a.input.map((x,j)=>'<span><small>'+j+'</small>'+num(x,3)+'</span>').join('');
 const secondary=a.sub?'<h3 class="subchoice">Уточняющий выбор</h3>'+distribution(a,data.states[a.sub[0]][2],a.sub[1],true):'';
 const route=a.options?compact([['Уровни с учётом размера',a.party&255],['Здоровье отряда',pct((a.party>>>8&255)/255,1)],['Клетка',where(e.xy)]]) : '';
 const p=a.odds[a.chosen]*(a.sub?data.states[a.sub[0]][2][a.sub[1]]:1);
 const until=A[act+1]?.event??E.length;
 const impacts=indices((v,t)=>t>a.event&&t<until&&!v.clan&&![2,94].includes(v.k)).slice(0,5);
 $('explain').innerHTML='<div class="trio"><div class="pane"><div class="kicker">Наблюдение · № '+a.s+'</div><h2>'+actionTopic(a)+'</h2>'+
 compact([['День',e.day],['Сеть',a.bank+1],['Выбор',data.mode==='sampled'?'По вероятностям':'Максимум']])+route+
 '<details><summary>Базовые признаки сети</summary><div class="vector">'+vector+'</div></details><h3>Обзор Легионов</h3>'+
 compact([['Открыто клеток',data.views[e.map.view].area+' / 2 304'],['Гимнер виден',wide(e.map.seen,B.gymner)?'Да':'Нет']])+
 (a.s>=6144&&a.s<14336?'<p>Приказ идти к Гимнеру '+(Object.hasOwn(a.odds,1)?'доступен.':'скрыт.')+'</p>':'')+'</div>'+
 '<div class="pane"><div class="kicker">Вероятности PPO</div><h2>Доступные действия</h2>'+distribution(a,a.odds,a.chosen)+secondary+'</div>'+
 '<div class="pane"><div class="kicker">Решение '+(act+1)+' из '+A.length+'</div><h2>'+fullAction(a)+'</h2>'+
 compact([['Вероятность',prop(p)],['Награда шага',reward(a.points)],['Сумма с начала',score(e.total)]])+
 (impacts.length?'<h3>После выбора</h3><div class="info-list">'+impacts.map(t=>listRow(t,story[t].title,story[t].detail,story[t].icon)).join('')+'</div>':'<p>Следующее решение принимается сразу после этого выбора.</p>')+
 '<button class="goldlink" data-time="'+a.event+'">'+ico('play')+' Открыть в повторе</button></div></div>';
}
function guide(){
 $('agentlinks').innerHTML=[[0,'Старт'],[A.findIndex(a=>a.s>=4864&&a.s<5120),'Разведка'],[A.findIndex(a=>a.s>=77504),'Навык'],[quest===undefined?-1:E[quest].step-1,'К Гимнеру'],[A.length-1,'Последний ход']].filter(v=>v[0]>=0).map(([n,name])=>'<button data-act="'+n+'">'+name+' · № '+(n+1)+'</button>').join('');
 $('manual').innerHTML='<div class="pane"><h2>Как читать решение</h2><p>Галочкой отмечен реальный выбор. На карте сеть видит только разрешённые цели. У заклинаний и навыков есть второе распределение. Вероятность конкретного действия равна произведению двух вероятностей.</p><p>Указана награда из записи до масштабирования для обучения. Её сумма включает последствия до следующего решения. Бои Кланов с нейтралами не добавляют решений PPO.</p></div>';
}
const metrics=['Победы по вероятностям','Победы по максимуму','Увидели Гимнера','Приказ идти к Гимнеру','Победы Герцога','Дней в походе'];
function training(){
 const q=data.training;
 $('training').innerHTML='<div class="kicker">Разрушенная печать · Легионы · CUDA March</div><h1>Ход обучения</h1>'+
 '<p class="lead">Чистая PPO с нуля на '+q.device+'. Промежуточные проверки и независимый итоговый замер по '+num(q.holdout)+' партий на каждый режим.</p>'+
 '<div class="metrics four">'+[[pct(q.wins[0]/q.holdout),'Побед по вероятностям'],[pct(q.wins[1]/q.holdout),'Побед по максимуму'],[num(q.speed/1e6,2)+' млн/с','Решений с проверками'],[num(q.seconds/60,2)+' мин','Длительность обучения']].map(([n,k])=>'<div class="pane"><b>'+n+'</b><small>'+k+'</small></div>').join('')+
 '</div><div id="series">'+metrics.map((name,j)=>'<button data-series="'+j+'">'+name+'</button>').join('')+'</div>'+
 '<div class="pane" id="sealChart"></div><div class="pane"><h2>Итоговый запуск</h2>'+compact([['Решения',num(q.steps)],['Эпизоды',num(q.episodes)],['Обновления PPO',num(q.updates)],['Без проверок',num(q.net/1e6,2)+' млн/с'],['Номер эпизода с нуля',data.episode],['Начальное зерно',q.seed],['Отпечаток весов',data.hash]])+
 '<p>На карте включён туман войны. Действия по маршруту доступны после разведки. В момент этого повтора агент получил только обученные веса, без подсказок бота и эволюционного поиска.</p></div>';
}
function drawChart(){
 if(!$('sealChart'))return;
 const rows=data.training.curve,k=chartMode+1,unit=chartMode<4?'%':'',max=unit?100:Math.max(...rows.map(p=>p[k]),1),last=rows.at(-1),x=p=>62+998*p[0]/last[0],y=v=>242-210*v/max;
 all('[data-series]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.series===chartMode));
 $('sealChart').innerHTML='<h2>'+metrics[chartMode]+' · '+num(last[k],2)+unit+'</h2><svg viewBox="0 0 1100 290" style="width:100%;font-size:17px;fill:var(--muted)">'+
 [0,.25,.5,.75,1].map(f=>'<text x="0" y="'+y(max*f)+'">'+num(max*f,unit?0:1)+unit+'</text><path d="M62 '+y(max*f)+'h998" stroke="#34443d"/><text x="'+(49+998*f)+'" y="278">'+num(last[0]*f/60,1)+'</text>').join('')+
 '<polyline stroke="#f0c37f" stroke-width="3" fill="none" points="'+rows.map(p=>x(p)+','+y(p[k])).join(' ')+'"/>'+
 rows.map(p=>'<circle cx="'+x(p)+'" cy="'+y(p[k])+'" r="'+(p===last?6:3)+'" fill="#f3c079"><title>'+num(p[0]/60,2)+' мин · '+num(p[k],2)+unit+'</title></circle>').join('')+
 '</svg><p>Время обучения в минутах. Крупная точка справа — проверка итоговых весов.'+(chartMode>1?' Показан выбор по вероятностям.':'')+'</p>';
}
