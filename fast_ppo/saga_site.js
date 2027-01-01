// The data contains GPU snapshots. No map orders or battles are simulated in the browser.
const size=B.w-2, width=B.w, sq=width*width, N=data.menus;
const coords=c=>[Math.floor(c/width),c%width], cell=p=>p[0]*width+p[1];
const where=p=>p[0]>0?'('+p[1]+', '+p[0]+')':'вне карты';
const at=c=>where(coords(c)), same=(c,p)=>cell(p)===c;
const locationStyle=p=>'left:'+((p[1]-.5)/size*100)+'%;top:'+((p[0]-.5)/size*100)+'%';
const safe=v=>String(v??'').replace(/[<>&"']/g,k=>({'<':'&lt;','>':'&gt;','&':'&amp;','"':'&quot;',"'":'&#39;'})[k]);
const pretty=k=>safe(data.names[k]||k), contents=items=>Object.entries(items||{}).map(([k,n])=>pretty(k)+(n>1?' × '+n:'')).join(' · ');
const heldName=v=>!v?'Свободно':v<=4?potion[v-1]:data.tools[v-5]?.name||'Предмет';
const role=j=>safe(B.heroes[j]||'Отряд')+(B.heroes.filter(v=>v===B.heroes[j]).length>1?' '+(B.heroes.slice(0,j).filter(v=>v===B.heroes[j]).length+1):'');
const faction=n=>B.sides[n]||'Нейтралы';
const color=['#c8af88','#e25e45','#69abec','#e2b64c','#baa0e2'];
const terrain=['Равнина','Дорога','Лес','Вода'];
const pools=['Адская мана','Мана жизни','Мана смерти','Мана рун','Мана рощи'];
const mineral=['Золотой рудник',...pools];
const mineName=j=>mineral[B.mines[j].resource]+' '+where(B.mines[j].pos);
const locationLabel=c=>B.forts.find(f=>same(c,f.gate))?.name||at(c);
const labelLoc=j=>{
 if(j===B.marker)return ['','','Северный проход','Хьюберт','Вход в темницу','','','Разлом'][data.mission]||B.locID[j];
 if(data.mission===4&&B.locID[j]==='LO0002')return 'Темница Астерота';
 return 'Область '+where(B.loc[j]);
};
const targetName=c=>c<0?'—':c<sq?locationLabel(c):c<sq+B.loc.length?labelLoc(c-sq):
 c<sq+B.loc.length+B.ruins.length?B.ruins[c-sq-B.loc.length].name:B.shops[c-sq-B.loc.length-B.ruins.length]?.name||'Объект';
const groupName=g=>{
 if(g<0)return 'Баронесса';
 const j=B.controls.indexOf(g);
 if(j>=0)return role(j);
 const v=B.groups[g];
 if(!v)return 'Отряд';
 return safe(v.name)||(data.groups[g]?.length?unit(mainID(g)):'Гарнизон');
};
const E=data.events.map(raw=>{
 const map=data.worlds[raw.scene],team=data.teams[raw.team],stock=data.stocks[raw.stock];
 const e={...raw,...map,...team,...stock,map,xy:coords(raw.cell),num:raw.battle+1,defending:raw.defending??-1};
 e.piece=e.pieces[e.sel];e.mp=e.piece[1];
 e.slot=B.controls.indexOf(e.identity);
 e.person=e.auto?groupName(e.focus):e.defending>=0?groupName(e.defending):e.identity===-2?'Баронесса':role(e.slot>=0?e.slot:e.sel);
 e.spells=e.learned;
 if(e.f){
  e.battlePrefix=e.auto?'ИИ · ':e.defending>=0?'Оборона · ':'';
  e.battleName=e.person+' · '+groupName(e.g);
  if(e.auto){
   e.ai={ids:[e.ids],boost:[[]],slots:[[0,1,2,3,4,5]]};
   e.actor=[11,13,14,26,32,34,35].includes(e.k)?e.a:[12,20,21,22,25,27,28,33].includes(e.k)?6+e.a:-1;
  }
 }
 return e;
});
// During a siege the selected field party can be far from the active
// garrison. The timeline and decision inspector follow the actual party.
E.forEach((e,t)=>{
 if(e.defending>=0||e.auto&&e.focus>=0){
  const tile=track(e.defending>=0?e.defending:e.focus,t).tile;
  if(tile>=0)e.xy=coords(tile);
  e.mp='—';
 }else if(e.identity===-2&&e.bar[0]>=0){
  e.xy=coords(e.bar[0]);e.mp=e.bar[2];
 }
});
const last=E.length-1, prev=t=>E[Math.max(t-1,0)];
const starts=atType(9),player=starts.filter(t=>!E[t].auto),auto=starts.filter(t=>E[t].auto);
const hires=atType(4),builds=indices(e=>[1,36,47,48].includes(e.k)),choices=atType(24),flags=atType(70);
const bosses=player.filter(t=>E[t].g===B.target);
const M={start:bosses[0]??atType(57).at(-1)??last};
const chapters={start:0,final:last,quest:M.start,fight:starts[0]??last};
const A=data.actions.map(([s,chosen,event,sub,combat,dynamic,options],j)=>({
 s,chosen,event,sub,combat,step:j+1,odds:dynamic||data.states[s][1],options,bank:N.phases.findLastIndex(f=>f<=s)
}));
const byDay=indices((e,t)=>!t||e.day!==prev(t).day);
const encounters=B.groups.map((_,g)=>starts.filter(t=>E[t].g===g||E[t].focus===g));

const verbs={damage:'Урон',debuff:'Ослабление',summon:'Призыв',buff:'Усиление',heal:'Лечение',ward:'Защита',moves:'Очки хода',terrain:'Рельеф'};
const goals=['Завершить ход отряда','К цели сценария','Атаковать отряд','К тайнику','К городу или руинам','В столицу','В лавку','На разведку','Один шаг'];
const field=['Продолжить поход',...potion.slice(0,4),'Храм','Усилить бойца','Набор бойцов','Изменить строй'];
const skillParts=['Навык','Экипировка','Командование','Бой','Защита'];
const stripes=['Отложить строительство','Линия Одержимого','Линия Сектанта','Другая ветвь Сектанта','Храм скорби','Линия Чёрта','Демоническая бездна','Другая ветвь Бездны'];
const questAction=e=>data.mission<=3?labelLoc(B.marker):data.mission===4?e.stage?'К Астероту':has(e.quest,0)?'К проходу':'За ключом':data.mission===5?'К одному из трёх городов':data.mission===6?'К Астероту':'К Утеру или разлому';
function offer(sh,n){
 const shop=B.shops[sh],v=shop?.goods[n];if(!v)return 'Предложение '+(n+1);
 if(shop.kind==='mage')return data.spells[data.spellIds.indexOf(v[0])]||v[0];
 if(shop.kind==='mercs')return unit(data.goods[N.market[sh][0]+n][2]);
 return pretty(v[0]);
}
function label(a,n=a.chosen){
 const s=a.s,e=E[a.event];
 if(s<2048)return n===8?'Закончить ход':'Шаг · '+compass[n];
 if(s<4096)return n===6?'Завершить день':role(n);
 if(s<4352)return n?'Нанять Баронессу':'Отложить наём Баронессы';
 if(s<5120)return n?'Купить · '+offer(B.store[e.cell]-1,n-1):'Уйти из лавки';
 if(s<5632)return n?'В гарнизон · '+unit(data.hire[n-1]):'Без подкреплений';
 if(s<6144){
  if(!n)return 'Закончить перевод бойцов';
  const j=B.forts.findIndex(v=>same(e.cell,v.gate));
  const q=j<0?null:track(B.fields+j,a.event);
  const id=q?.ids.find((v,i)=>v&&q.hp[i]&&q.slots[i]===n-1);
  return 'В отряд Герцога · '+(id?unit(id)+' · ':'')+columns[n-1];
 }
 if(s<14336)return n===1?questAction(e):goals[n];
 if(s<16384||s>=46720&&s<61056){
  if(n>=6)return ['Защищаться','Ждать','Отступить'][n-6];
  if(s<16384?(s-14336>>6)&8:s<N.post&&Math.floor((s-46720)/448)&8)return 'Действие по всему отряду';
  const after=E[a.event+1], actor=after?.k===11?U[e.ids[after.a]]:null;
  if(s>=N.post||actor?.role===3||[6,8,24].includes(actor?.spell))return (e.ids[n]?unit(e.ids[n])+' · ':'')+columns[n];
  return e.f?.id[n]?'Цель · '+unit(e.f.id[n])+' · '+loc(e.f.slot[n]):'Цель · '+columns[n];
 }
 if(s<18432)return n?'Враг · '+compass[n-1]:'Ближайший противник';
 if(s<20480 || (s<22528 && data.training.profile==='town-finish'))return 'Разведка · '+compass[n];
 if(s<22528)return n?'Позиция '+n:'Отменить';
 if(s<31744){
  if(n===7&&B.shops[B.store[e.cell]-1]?.kind==='trainer')return 'Тренировать бойца';
  return field[n];
 }
 if(s<36672)return (e.ids[n]?unit(e.ids[n])+' · ':'')+columns[n];
 if(s<37504)return s>=37440?['Лечение','Воскрешение'][n]:'Нанять · '+unit(data.hire[n]);
 if(s<38400)return s<37760?['Защита','Сила и точность','Скорость','Постоянное усиление','Стихийная защита'][n]:pretty(N.tonic[4*Math.floor((s-37760)/128)+n]);
 if(s<39680)return 'Купить зелье · '+(n+1);
 if(s<39936)return ['Отложить строительство','Храм','Башня магии'][n];
 if(s<40960)return n?'Улучшить город':'Отложить улучшение';
 if(s<41088)return columns[n];
 if(s<46208)return stripes[n];
 if(s<46720)return columns[n]||'Копирование';
 if(s<61568)return n?'Взять · '+potion[n-1]:'Сохранить снаряжение';
 if(s<64768||s>=N.use&&s<N.target)return n?(n===1?'Левая':'Правая')+' рука · '+heldName(e.hands[n-1]):'Обычный ход';
 if(s<65472)return columns[n]||'Особое действие';
 if(s<65536)return building(0,(s-65472<10?4:15)+n);
 if(s<N.use)return n?'Взять · '+({orb:'сфера',talisman:'талисман'}[N.equipRoot[n]]||pretty(N.equipRoot[n])):'Сохранить снаряжение';
 if(s<N.study){
  const block=N.branches.filter(b=>b.row<=s).sort((a,b)=>b.row-a.row)[0];
  return !block?columns[n]||'Цель предмета':block.count?'Группа предметов '+(n+1):pretty(block.keys[n]);
 }
 if(s<N.levels[0])return n?'Изучать магию · '+roman[n]:'Отложить изучение';
 if(s<N.root)return n?'Изучить · '+data.spells[data.spellLevels[N.levels.findLastIndex(r=>s>=r)][n-1]]:'Отложить изучение';
 if(s<N.skill)return n?verbs[data.spellGroups[n-1][0].split('_')[0]]||'Заклинания '+n:'Не колдовать';
 return skillParts[n];
}
const subLabel=(a,n)=>a.s>=N.skill?data.skills[6*(a.chosen-1)+n]:data.spells[data.spellGroups[a.chosen-1][1][n]];
const fullAction=a=>label(a)+(a.sub?' · '+subLabel(a,a.sub[1]):'');
function actionTopic(a){
 const s=a.s;
 if(s<2048)return 'Переход';
 if(s<4096)return 'Выбор отряда';
 if(s<4352)return 'Жезловик';
 if(s<5120)return 'Лавка';
 if(s<6144)return 'Гарнизон';
 if(s<14336)return 'Маршрут';
 if(a.combat)return 'Боевая тактика';
 if(s<22528)return s<18432?'Цель атаки':'Разведка';
 if(s<31744)return 'Приказ отряду';
 if(s<36672)return 'Выбор позиции';
 if(s<39680)return 'Наём и лечение';
 if(s<46208||s>=65472&&s<65536)return 'Строительство';
 if(s<N.study)return 'Снаряжение';
 if(s<N.root)return 'Изучение заклинаний';
 return s<N.skill?'Заклинание на карте':'Навык героя';
}
const questNames=({
 2:{EV0008:'Засада на Бетрезена',EV0009:'Открыт северный выход',EV000E:'Подкрепление нежити',EV000F:'Подкрепление нежити',EV0012:'Бетрезен вышел на север',EV0018:'Отряд Бетрезена погиб',EV001B:'Тотем обменян на награду'},
 3:{EV0009:'Встреча с Хьюбертом',EV000C:'Отряд Бетрезена погиб',EV000D:'Подкрепление Империи',EV000F:'Присоединился Страж Хьюберта',EV0011:'Присоединился Скваер'},
 4:{EV0009:'Ключ открыл проход',EV000A:'Астерот освобождён',EV000B:'Открыт вход в темницу',EV0012:'Ловушка у прохода',EV0014:'Засада на Герцога'},
 5:{EV0006:'Отряд Астерота уничтожен',EV0007:'Астерот вышел из подчинения',EV0009:'Астерот вернулся',EV000B:'Три города у Легионов',EV000C:'Открыт горный проход',EV000D:'Подкрепление Кланов',EV000F:'Прибыли дикие гиганты',EV0012:'Началась охота на Астерота',EV0018:'Волны гигантов остановлены',EV001A:'Магическая ловушка'},
 6:{EV0002:'Астерот покинул лагерь',EV0004:'Построение демонов',EV0008:'Волна демонов каждые 8 дней',EV0009:'Волна демонов каждые 15 дней',EV000A:'Волна демонов каждые 25 дней',EV000B:'Три отряда сектантов разбиты',EV000C:'Демонолог погиб, волны прекратились',EV0010:'Астерот преследует Герцога',EV0012:'Отряд Астерота разбит',EV0014:'Астерот преследует Герцога',EV0015:'Присоединился первый отряд орков',EV0016:'Орк вернулся с наградой и союзниками'},
 7:{EV0003:'Вынужденный бой',EV0007:'Открыт разлом',EV0015:'Гуркенаш перешёл к Легионам',EV0016:'Отряд Утера разбит',EV0019:'Прибыла нежить',EV001E:'Орки вышли из союза',EV0021:'Два отряда демонов у разлома',EV0022:'Прибыла Тиамат',EV0024:'Противник прорвался к разлому',EV0026:'Утер выступил к разлому',EV0027:'Утер достиг разлома',EV002E:'Утер досрочно выступил к разлому'}
})[data.mission]||{};
const enacted=['Победа или поражение','Подкрепление','Заклинание','Заклинание по области','Смена стороны','Встреча','Засада','Изменение условия','Дипломатия','Предмет','Перемещение','','','Раскрытие области','Открытие прохода','Исчезновение объекта','','','Новый приказ','Забрать предмет','Увести отряд'];
const orders=['Ожидание','Самостоятельные действия','Охрана позиции','Оборона','Преследование','Сопровождение','Захват поселения','Патруль','Переход в область','Охрана области','Агрессивный поиск'];
const knownSpells={53:'Парасеус',72:'Драконья порча',89:'Проклятие',90:'Сила огня',91:'Великий Хронос'};
const point=t=>E[t].day+' д. · '+E[t].person;
const specialStep=k=>[9,15,16,17,37,48,55,57,61,63,64,70,71,72,73,74,75,77,80,82,84,89].includes(k);
function track(g,t){
 const list=data.tracks[g];
 let lo=0,hi=list.length;
 while(lo+1<hi){const m=(lo+hi)>>1;if(list[m][0]<=t)lo=m;else hi=m}
 const [,tile,side,order,target,ids,hp,slots]=list[lo];
 const j=B.controls.indexOf(g),p=j<0?null:E[t].pieces[j],a=data.teams[p?.[5]];
 if(!p||p[2]!==1)return {tile,side,order,target,ids,hp,slots};
 return {tile:p[0],side:p[2],order,target,ids:a?.ids||ids,hp:a?.hp||hp,slots:a?[0,1,2,3,4,5]:slots};
}
function actorId(g,x){
 const slot=x.slots.findIndex((v,j)=>v===B.groups[g].leader&&x.ids[j]&&x.hp[j]);
 return x.ids[slot]||x.ids.filter((k,j)=>k&&x.hp[j]).sort((a,b)=>U[b].hp-U[a].hp)[0]||x.ids.find(k=>k)||0;
}
const warName=(e,t)=>e.auto?faction(track(e.focus,t).side)+' · '+groupName(e.focus):e.person;
function lootText(n){
 const [src,quest,...stock]=B.loot[n]||[-1,0];
 return [quest&1?'Рунический ключ':'',quest&2?'Тотем Агшлисги':'',
  contents(data.allSources[src]),...stock.map((v,j)=>v?pretty(data.potionKeys[j])+(v>1?' × '+v:''):'')].filter(Boolean).join(' · ')||'Припасы';
}
function describe(e,t){
 const {k,a,b,extra}=e,p=prev(t),who=e.person,actor=j=>unit(e.ids[j]),foe=j=>unit(e.f?.id[j]);
 const f=(title,detail='',icon='star',topic=who)=>({title,detail,icon,topic});
 const army=warName(e,t);
 const result=n=>n===1?'Победа':n===0?'Отступление':n===-2?'Бой прерван':'Поражение';
 const delta=(old,hp)=>{
  const d=hp-old;
  return d?(d>0?' +':' −')+Math.abs(d)+' HP':'';
 };
 const outcome=(our)=>{
  if(!p.f||!e.f)return '';
  const row=our?e.f.life:e.hp,old=our?p.f.life:p.hp;
  return row.map((hp,j)=>hp!==old[j]?(our?foe(j):actor(j))+delta(old[j],hp):'').filter(Boolean).join(' · ');
 };
 switch(k){
 case 0:return f(data.title,data.goal,'map','Миссия '+data.mission+' из 7');
 case 1:return f(bp(e),'Постройка завершена · '+data.buildings[b]?.gold+' зол.','build');
 case 2:return f('Ход отряда окончен',who+' · '+locationLabel(e.cell),'sun');
 case 3:return f(a===1?'Воскрешение в храме':'Лечение в храме',actor(b)+delta(p.hp[b],e.hp[b]),'shield');
 case 4:return f('Наём · '+actor(b),pos(b)+' · '+Math.max(0,p.gold-e.gold)+' зол.','shield');
 case 5:return f('Перестроение',columns[a]+' ↔ '+columns[b],'steps');
 case 7:return f('День '+e.day,'Казна · '+num(e.gold)+' зол. · Исследовано '+pct(e.explored/size**2,1),'sun','Легионы');
 case 8:return f(actor(a)+' · уровень '+roman[U[b]?.level||1],pos(a)+' · '+e.hp[a]+' HP','level');
 case 9:return f(army+' ⚔ '+groupName(a),'Бой '+e.num+' из '+starts.length+(e.summon?' · Вызванное существо':'')+(e.defending>=0&&e.ids[e.leader]?' · '+unit(e.ids[e.leader]):''),'swords',e.auto?'Бой ИИ':e.defending>=0?'Оборона':'Начало боя');
 case 10:return f('Раунд '+(a+1),army+' · '+groupName(e.g),'swords','Бой '+e.num);
 case 11:return f(actor(a)+' · '+(b<6?'атака':['защита','ожидание','отход'][b-6]),outcome(true)||outcome(false)||(b<6?'Без изменения здоровья':pos(a)),'swords',army);
 case 12:return f(foe(a)+' · атака',outcome(false)||outcome(true)||'Без изменения здоровья','swords',groupName(e.g));
 case 13:return f(actor(a)+' · копирование',pos(a),'star',army);
 case 14:return f(actor(a)+' вышел из боя',pos(a),'steps',army);
 case 15:return f('Разбит отряд · '+groupName(a),who+' · '+at(extra)+(b?' · Магия':''),'check');
 case 16:return f(B.ruins[a].name,'Руины зачищены · +'+b+' зол.','coin');
 case 17:return f(S.won?'Цель достигнута':'Эпизод завершён',(S.won?data.goal:S.reason_text)+' · '+num(S.steps)+' решений','star','Итог · день '+e.day);
 case 18:return f('Покупка',b+' зол.','shop');
 case 19:return f('Применено зелье',actor(b)+' · '+potion[a+4],'bottle');
 case 20:return f(foe(a)+' · призыв','Новых бойцов · '+b,'star',groupName(e.g));
 case 21:return f('Особая способность',outcome(false)||outcome(true)||'Изменился состав или состояние отряда','star','Бой '+e.num);
 case 22:return f(foe(a)+' · паралич',e.ids.filter((u,j)=>has(b,j)).map(unit).join(' · ')||'Эффект отражён','star',groupName(e.g));
 case 23:return f('Тренировка · '+actor(a),'+'+b+' опыта','level');
 case 24:{
  const action=A[e.step-1];
  return f(fullAction(action),'№ '+e.step+' · '+actionTopic(action)+' · '+prop(action.odds[action.chosen]),'brain','Решение PPO · '+who);
 }
 case 25:return f(foe(a)+' пропускает ход',b===6?'Паралич':'Окаменение','shield',groupName(e.g));
 case 26:return f(actor(a)+' пропускает ход','Паралич','shield',army);
 case 27:return f(foe(a)+' · защита','Защитная стойка','shield',groupName(e.g));
 case 28:case 32:return f((k===28?foe(a):actor(a))+' · периодический урон',outcome(k===28),'swords');
 case 29:return f('Экипирован предмет',heldName(b)+' · '+(a?'правая':'левая')+' рука','bag');
 case 30:return f(heldName(a>>8),actor(b)+delta(p.hp[b],e.hp[b]),'bottle');
 case 33:return f(foe(a)+' · копирование',unit(b),'star');
 case 34:return f(actor(a)+' · потеря хода','Боевой эффект','shield');
 case 35:return f('Превращение',unit(b),'star');
 case 36:case 47:return f(k===47?'Построен храм':'Построена башня магии',b+' зол.','build');
 case 37:return f('Изучено · '+data.spells[a],'Уровень '+roman[b],'star');
 case 38:return f(data.spells[a],(b<0?who:groupName(b))+' · Заклинание на карте','star');
 case 39:return f('Призыв · '+unit(b),'Противник · '+groupName(a),'star');
 case 40:return f(result(b)+' призванного отряда',groupName(a),'swords');
 case 44:return f('Снаряжение',contents(data.allSources[a]),'bag');
 case 45:return f(data.tools[a].name,outcome(false)||outcome(true)||'Предмет использован в бою','star');
 case 46:return f('Эффект артефакта',data.gear[a]?.name||'Снаряжение Герцога','star');
 case 48:return f('Улучшение · '+B.forts.filter(f=>!f.capital)[a]?.name,'Новый уровень '+roman[b],'build');
 case 49:return f('Проданы драгоценности','Предметов · '+a+' · +'+b+' зол.','coin');
 case 50:return f(foe(a)+' · пропуск хода','Боевой эффект','shield');
 case 55:return f('Навык · '+data.skills[b],'Уровень '+roman[a]+' · '+e.upper+' очков хода','level');
 case 56:return f('Действует '+role(a),locationLabel(e.cell)+' · '+b+' очков хода','steps');
 case 57:return f(a===7?'Задача выполнена':'Сценарий проигран',a===7?data.goal:S.reason_text,'star','Сценарий');
 case 58:{
  const fort=B.forts[B.fortLoot.indexOf(a)];
  return f(fort?'Запасы поселения · '+safe(fort.name):'Получены предметы',lootText(a),'bag');
 }
 case 59:return f(goals[a],targetName(b)+' · '+extra+' очков хода','trail');
 case 60:return f(groupName(a)+' · переход',at(b)+' → '+at(track(a,t).tile),'steps',faction(track(a,t).side));
 case 61:return f('Прибыл отряд · '+groupName(a),at(b)+(B.groups[a].idle?' · Неуправляемый отряд':''),'star','Подкрепление');
 case 62:case 67:return f(groupName(a)+(k===62?' разбит':' покидает карту'),at(b),'swords','Карта');
 case 63:return f(groupName(a)+' · смена стороны',faction(b)+' → '+faction(track(a,t).side),'star','Сценарий');
 case 64:return f(groupName(a)+' · новый владелец',faction(b)+' → '+faction(e.owners[a-B.fields]),'build','Карта');
 case 65:return f('Подкрепление · '+unit(b),groupName(a)+' · '+faction(track(a,t).side),'shield','Наём');
 case 66:return f(groupName(a)+' · новый приказ',orders[track(a,t).order]||'Назначена цель','trail','Сценарий');
 case 68:return f(groupName(a)+(b?' · повышение':' · состав и здоровье'),b?unit(b):'В строю '+track(a,t).hp.filter(Boolean).length+' бойцов','shield',faction(track(a,t).side));
 case 69:case 73:return f(knownSpells[Math.abs(b)]||'Заклинание по области',groupName(a)+' · '+(k===69?track(a,t).hp:e.hp).filter(Boolean).length+' в строю','star','Сценарий');
 case 70:return f(questNames[B.script[a].id]||B.script[a].effects.map(v=>enacted[v.kind]).filter(Boolean).filter((v,j,q)=>q.indexOf(v)===j).join(' · ')||'Событие',B.script[a].id+(b>=0?' · '+groupName(b):''),'star','Сценарий');
 case 71:return f('Открыта область',labelLoc(a)+' · Радиус '+b,'map','Сценарий');
 case 72:return f('Проход открыт','Убрано горных клеток · '+B.changes.length,'map','Сценарий');
 case 74:return f('Передан предмет',a===1?'Рунический ключ':'Тотем Агшлисги','bag','Сценарий');
 case 75:return f('Изменение карты','Объект исчез','map','Сценарий');
 case 76:return f(result(b)+' в бою',who+' · '+groupName(a),'swords',e.auto?'Бой ИИ':'Завершение боя');
 case 77:return f(groupName(a)+' пропускает ход','Парасеус · Паралич отряда на карте','star',faction(track(a,t).side));
 case 78:return f('Покупка · '+offer(extra,a-N.market[extra][0]),B.shops[extra].name+' · '+b+' зол.','shop');
 case 79:return f('Заклинание противника',groupName(a)+' · '+(['','Ослабление точности','Усиление урона','Усиление брони'][b]||'Усиление'),'star','Магия ИИ');
 case 80:return f('Нанята Баронесса',b+' зол. · '+at(a),'coin','Жезловик');
 case 81:return f('Баронесса · переход',at(b)+' · '+mineName(a),'steps','Жезловик');
 case 82:return f('Поставлен жезл '+at(b),mineName(a)+' · 150 зол.','star','Баронесса');
 case 83:return f('Путь к источнику закрыт',mineName(a)+' · Баронесса ждёт','shield','Жезловик');
 case 84:return f('Баронесса погибла','Нападавший · '+groupName(a),'swords','Жезловик');
 case 85:return f(army+' готов к походу',at(e.cell)+' · '+b+' очков хода','sun','Легионы');
 case 86:return f('Ход соперников','День '+e.day+' · Приказы ИИ и действия нейтральных отрядов','sun','Переход хода');
 case 87:return f(who+' · переход',at(a)+' → '+at(b)+' · '+terrain[B.base[b]]+' · −'+e.upper+' ОД','steps');
 case 88:return f('Тайник открыт',contents(B.caches[a].items)||at(b),'bag');
 case 89:return f('В отряд Герцога · '+unit(b),groupName(a)+' · '+columns[extra&255]+' → '+columns[extra>>8],'shield');
 default:return f('Событие '+k,'День '+e.day+' · '+locationLabel(e.cell),'star');
 }
}
const story=E.map(describe);


let fog=false,ground=1,skipAI=false,places=[],camps=[],zones=[],shade='',soil=data.soil.slice(),cursor=0;
const seen=p=>data.sight[p]>=0&&data.sight[p]<=i;
const sees=(a,b,r)=>{
 const [x,y]=coords(a),[ux,uy]=coords(b),dx=Math.abs(ux-x),dy=Math.abs(uy-y);
 return a>=0&&Math.max(dx,dy)<=r&&(dx+dy<2*r||dx+dy===0);
};
function visible(e,p){
 if(p<0)return false;
 const post=B.watch[p];
 if(post&&e.owners.some((owner,j)=>owner===1&&has(post[+(e.towns[j]>=3)],j)))return true;
 if(e.bar[1]&&sees(e.bar[0],p,5))return true;
 return e.pieces.some(([c,,side,,r])=>side===1&&sees(c,p,r));
}
const groundColors=['rgba(78,100,58,.21)','rgba(238,192,114,.73)','rgba(11,70,43,.64)','rgba(16,87,127,.83)'];
const minesColors=['#ffcb56','#fa8165','#8fcfec','#ce9dfa','#eaceb9','#90db8d'];
const pathCell=([r,c])=>'M'+32*(c-1)+' '+32*(r-1)+'h32v32h-32Z';
function groundTiles(stage){
 const cv=$('terrainTiles'),ctx=cv.getContext('2d'),side=16;
 cv.height=cv.width=side*size;
 const hills=new Set(B.hills.map(cell));
 if(stage)B.changes.forEach(p=>hills.delete(p));
 const stop=new Set(B.blocks.map(cell));
 for(let r=1;r<=size;r++)for(let c=1;c<=size;c++){
  const p=r*width+c,x=(c-1)*side,y=(r-1)*side;
  ctx.fillStyle=groundColors[B.base[p]];ctx.fillRect(x,y,side,side);
  if(hills.has(p)){
   ctx.fillStyle='#484a3f';ctx.fillRect(x,y,side,side);
   ctx.beginPath();ctx.moveTo(x,y+15);ctx.lineTo(x+8,y+1);ctx.lineTo(x+16,y+15);ctx.fillStyle='#a5a08a';ctx.fill();
   ctx.beginPath();ctx.moveTo(x+8,y+1);ctx.lineTo(x+16,y+15);ctx.lineTo(x+10,y+13);ctx.fillStyle='#67675d';ctx.fill();
  }else if(stop.has(p)){
   ctx.fillStyle='rgba(20,25,17,.62)';ctx.fillRect(x,y,side,side);
  }else if(B.base[p]===2){
   ctx.fillStyle='rgba(14,40,26,.55)';ctx.beginPath();ctx.moveTo(x+8,y+1);ctx.lineTo(x+15,y+13);ctx.lineTo(x+2,y+13);ctx.fill();
  }
 }
 $('obstacles').setAttribute('d',B.blocks.map(pathCell).join('')+[...hills].map(p=>pathCell(coords(p))).join(''));
 cv.dataset.stage=stage;
}
function drawSoil(){
 let changed=false;
 if(cursor&&data.spread[cursor-1][0]>i){soil=data.soil.slice();cursor=0;changed=true}
 while(cursor<data.spread.length&&data.spread[cursor][0]<=i){
  for(const [p,side] of data.spread[cursor++][1])soil[p]=side;
  changed=true;
 }
 const cv=$('ownership');
 if(ground!==2||!changed&&cv.dataset.pos===String(cursor))return;
 cv.dataset.pos=cursor;cv.width=cv.height=size;
 const ctx=cv.getContext('2d');
 for(let p=0;p<sq;p++)if(soil[p]){
  ctx.fillStyle=color[soil[p]]+'8c';ctx.fillRect(p%width-1,Math.floor(p/width)-1,1,1);
 }
}
function drawFog(e){
 const cv=$('fog');cv.hidden=!fog;
 if(!fog)return;
 const key=[e.explored,e.pieces.map(p=>[p[0],p[2],p[4]]),e.bar,e.owners,e.towns].join('/');
 if(shade===key)return;
 shade=key;
 cv.width=cv.height=size;
 const ctx=cv.getContext('2d');
 for(let r=1;r<=size;r++)for(let c=1;c<=size;c++){
  const p=r*width+c;
  if(visible(e,p))continue;
  ctx.fillStyle=seen(p)?'#0d161ca8':'#0a1116';ctx.fillRect(c-1,r-1,1,1);
 }
}
function renderPath(j,a,b){
 let h='',old=-1;
 for(let t=a;t<=b;t++){
  const p=E[t].pieces[j],c=p[0];
  if(c<0||p[2]!==1){old=-1;continue}
  if(old===c)continue;
  const [y,x]=coords(c);
  h+=(old<0||!sees(old,c,2)?'M':'L')+xy([y-1,x-1]).join(' ');
  old=c;
 }
 return h;
}
function siteText(site,e){
 const {kind,j,v}=site;
 if(kind==='chest')return (wide(BigInt(e.picked),j)?'Открыт':'Не открыт')+' · '+contents(v.items);
 if(kind==='mine')return faction(soil[cell(v.pos)])+(e.rods[j]?' · Рядом жезл':'');
 if(kind==='fort')return faction(e.owners[j])+' · '+(v.capital?'Столица':'Город '+roman[e.towns[j]]);
 if(kind==='ruin')return has(e.closed,j)?'Зачищены':'Награда · '+v.gold+' зол. '+contents(v.items);
 if(kind==='shop')return v.kind==='trainer'?'Тренировка бойцов':v.goods.map((a,n)=>offer(j,n)).join(' · ');
 return data.goal;
}
function initMap(){
 $('board').style.setProperty('--extent',size);
 $('bossJump').innerHTML=face(actorId(B.target,track(B.target,0)))+'К развязке';
 $('baroness').innerHTML=face(87);
 $('duke').hidden=true;
 markup.mine='<path d="M15 1 4 14 15 27 26 14Z" fill="currentColor" stroke="#26211b" stroke-width="2"/><path d="M15 3 10 14 15 24 20 14Z" fill="#fffffe" opacity=".58"/>';
 markup.goal='<circle cx="15" cy="14" r="11" fill="#996c35" stroke="#ffdb83" stroke-width="2"/><path d="m15 4 3 8 8 2-8 2-3 8-3-8-8-2 8-2Z" fill="#fff1bc"/>';
 const add=(kind,j,v,p,icon,name,t,extra='')=>places.push({kind,j,v,p,name,t,html:structure(p,icon,safe(name),t,extra)});
 B.caches.forEach((v,j)=>add('chest',j,v,v.pos,'chest','Тайник № '+(j+1),E.findIndex(e=>e.k===88&&e.a===j)));
 B.mines.forEach((v,j)=>add('mine',j,v,v.pos,'mine',mineName(j),E.findIndex(e=>e.k===82&&e.a===j)));
 B.forts.forEach((v,j)=>add('fort',j,v,v.gate,'castle',v.name,E.findIndex(e=>e.k===64&&e.a===B.fields+j),v.capital?'empire':'town'));
 B.ruins.forEach((v,j)=>add('ruin',j,v,v.gate,'ruin',v.name,encounters[B.ruinFirst+j]?.[0]));
 B.shops.forEach((v,j)=>add('shop',j,v,v.pos,({mercs:'merc',trainer:'trainer'})[v.kind]||'trader',v.name,E.findIndex(e=>e.k===78&&e.extra===j)));
 const z=data.mission<=3||data.mission===7?[B.marker]:data.mission===4?[B.marker,B.locID.indexOf('LO0002')]:[];
 z.filter(j=>j>=0).forEach(j=>add('goal',j,{},B.loc[j],'goal',labelLoc(j),M.start));
 $('sites').innerHTML=places.map(p=>p.html).join('');
 all('#sites .site').forEach((el,k)=>{
  const v=places[k];v.el=el;el.removeAttribute('data-time');
  if(v.kind==='mine')el.style.color=minesColors[v.v.resource];
  if(v.kind==='fort'&&B.goals.includes(v.j))el.classList.add('quest-city');
  const content=()=>'<strong>'+safe(v.name)+'</strong>'+siteText(v,E[i]);
  tipFor(el,content);
  el.onclick=()=>popup('<h2>'+safe(v.name)+'</h2><p>'+where(v.p)+' · '+siteText(v,E[i])+'</p>'+
   (v.kind==='fort'?'<button data-formation="'+(B.fields+v.j)+'">Гарнизон</button>':'')+
   (v.t>=0?'<div class="info-list">'+listRow(v.t,story[v.t].title,story[v.t].detail,'map')+'</div>':''));
 });
 $('camps').innerHTML=B.groups.map((g,j)=>'<button data-camp="'+j+'" aria-label="'+groupName(j)+'"></button>').join('');
 camps=all('[data-camp]');
 camps.forEach((el,j)=>{
  tipFor(el,()=>{const v=track(j,i);return '<strong>'+groupName(j)+' · '+at(v.tile)+'</strong>'+faction(v.side)+' · '+v.ids.filter((u,n)=>u&&v.hp[n]).map(unit).join(' · ')});
  el.onclick=()=>groupInfo(j);
 });
 $('seek').max=last;
 $('jump').innerHTML=option(-1,'Выбрать бой')+starts.map((t,j)=>option(j,(j+1)+' · '+(E[t].auto?'ИИ · ':'')+E[t].person+' / '+groupName(E[t].g))).join('');
 $('markers').innerHTML=starts.map(t=>'<span class="'+(E[t].auto?'automated':E[t].g===B.target?'special':'')+'" style="left:'+100*t/last+'%"></span>').join('');
 $('actionJump').innerHTML=A.map((a,j)=>option(j,(j+1)+' · '+point(a.event)+' · '+fullAction(a))).join('');
 const picker=(type,title,items,cls='')=>'<div class="transport '+cls+'"><button id="prev'+type+'" class="icononly" aria-label="Назад · '+title+'">'+ico('prev')+'</button><div class="select"><select id="'+type.toLowerCase()+'list" aria-label="'+title+'">'+items+'</select>'+ico('chev')+'</div><button id="next'+type+'" class="icononly" aria-label="Далее · '+title+'">'+ico('next')+'</button></div>';
 $('turnbar').innerHTML=picker('Day','День',byDay.map((t,j)=>option(j,'День '+E[t].day)).join(''))+
 picker('Order','Решение на ленте',option(-1,'Все '+num(A.length)+' решений PPO')+$('actionJump').innerHTML,'orderPicker')+
 '<button id="scope" aria-pressed="false" title="Пропускать при воспроизведении только самостоятельные действия ИИ">Все ходы</button>';
 $('daylist').onchange=ev=>jump(byDay[+ev.target.value]);
 $('orderlist').onchange=ev=>jump(choices[+ev.target.value]??0);
 for(const [key,list] of [['Day',byDay],['Order',choices]]){
  $('prev'+key).onclick=()=>jump(list.findLast(t=>t<i)??0);
  $('next'+key).onclick=()=>jump(list.find(t=>t>i)??last);
 }
 $('scope').onclick=()=>{skipAI=!skipAI;$('scope').setAttribute('aria-pressed',String(skipAI));$('scope').textContent=skipAI?'Без ходов ИИ':'Все ходы'};
 $('sight').onclick=()=>{fog=!fog;$('sight').setAttribute('aria-pressed',String(fog));displayMap()};
 $('ground').onclick=()=>{
  ground=(ground+1)%3;$('ground').setAttribute('aria-pressed',String(!!ground));
  $('ground').textContent=['Фон','Рельеф','Земли'][ground];displayMap();
 };
}
function showMarkers(e){
 const active=e.f?e.focus:e.k===60||e.k===61||e.k===77?e.a:B.controls[e.sel];
 const pin=$('actorPin');pin.hidden=true;
 camps.forEach((el,g)=>{
  const v=track(g,i),p=v.tile,j=B.controls.indexOf(g),our=j>=0&&v.side===1,goal=g===B.target,atFort=g>=B.fields&&g<B.first;
  const hidden=p<0||(fog&&!visible(e,p)&&!our)||atFort&&g!==active&&e.g!==g;
  el.hidden=hidden;if(hidden)return;
  const next=encounters[g].find(t=>t>=i),strong=our||goal||j>=0||g===active;
  const position=locationStyle(coords(p));
  el.style.cssText=position+';--faction:'+color[v.side];
  if(g===active){pin.hidden=false;pin.style.cssText=position}
  const cls='camp '+(strong?'large':next===undefined||fog?'skipped':'mid')+(our?' ally':'')+(goal?' boss':'')+(g===active?' walking':'')+(B.groups[g].idle?' idle':'');
  const id=actorId(g,v),no=next==null||fog||our?'':(E[next].num||'');
  if(el.className===cls&&el.dataset.symbol===id+'-'+no)return;
  el.dataset.symbol=id+'-'+no;el.className=cls;
  el.innerHTML=strong?face(id)+(our?'<b>'+(j+1)+'</b>':no?'<b>'+no+'</b>':''):no||'<span></span>';
 });
 places.forEach(v=>{
  const {kind,el,p,j}=v;
  el.hidden=fog&&!seen(cell(p));
  if(el.hidden)return;
  if(kind==='chest')el.classList.toggle('taken',wide(BigInt(e.picked),j));
  if(kind==='ruin')el.classList.toggle('taken',has(e.closed,j));
  if(kind==='mine')el.classList.toggle('redRod',e.rods[j]===1);
  if(kind==='fort'){el.classList.toggle('ours',e.owners[j]===1);el.style.setProperty('--fort-color',color[e.owners[j]])}
 });
 $('baroness').hidden=!e.bar[1];
 if(e.bar[1]){
  $('baroness').style.cssText=locationStyle(coords(e.bar[0]));
  if([81,82,83].includes(e.k)){pin.hidden=false;pin.style.cssText=$('baroness').style.cssText}
 }
}
function displayMap(){
 const e=E[i],active=!!e.f&&!mapOnly;
 $('tip').hidden=true;$('battle').hidden=!active;$('board').inert=active;
 if(!active){
  if($('terrainTiles').dataset.stage!==String(e.stage))groundTiles(e.stage);
  $('terrainTiles').hidden=ground===0;$('ownership').hidden=ground!==2;
  const day=byDay.findLastIndex(t=>t<=i),begin=trail===2?0:byDay[Math.max(day-2,0)],end=trail===2?last:byDay[day+3]??last;
  const path=trail?renderPath(e.sel,begin,i):'';
  $('road').setAttribute('d',path);$('shadow').setAttribute('d',path);
  $('future').setAttribute('d',trail&&!fog?renderPath(e.sel,i,end):'');
  drawSoil();drawFog(e);showMarkers(e);
 }else displayBattle(e);
 $('jump').value=e.battle??-1;$('day').textContent='День '+e.day;$('gold').textContent=num(e.gold);
 $('mp').textContent=e.mp+' ОД';$('wins').textContent=e.wins+e.guardWins;
 $('wins').title='Полевые отряды · '+e.wins+'   Оборона · '+e.guardWins;
 $('daylist').value=byDay.findLastIndex(t=>t<=i);$('orderlist').value=e.step-1;
 $('prevDay').disabled=!i;$('nextDay').disabled=i>=byDay.at(-1);
 $('prevOrder').disabled=!i;$('nextOrder').disabled=i>=choices.at(-1);
 $('understats').textContent=(fog?'Обзор Легионов · '+num(e.explored)+' из '+num(size*size)+' клеток · журнал наблюдателя':'Вся карта · '+num(A.length)+' решений PPO · '+player.length+' боёв Легионов · '+auto.length+' боёв ИИ');
 document.querySelector('.caption').innerHTML=fog?'Разведано '+pct(e.explored/(size*size),1):'<span class="legend"></span>Бои <span class="skipped-legend"></span>Без боя';
}


function recruitment(e){
 if(e.auto||e.defending>=0||e.summon||e.identity<0)return '<div class="service">'+e.person+' · '+(e.auto?'ИИ':e.summon?'Призыв':'Оборона')+'</div>';
 return '<div class="recruit-line"><b>'+e.person+'</b><span>Места '+e.load+' / '+e.capacity+'</span><button class="mini" data-roster>Наём</button></div>';
}
const countUnits=a=>a.ids.filter((k,j)=>k&&a.hp[j]).length;
const stocksOf=(e,j)=>data.stocks[e.pieces[j][6]];
function squadInfo(j){
 const e=E[i],id=B.controls[j],p=e.pieces[j],x=track(id,i),army=data.teams[p[5]],inventory=stocksOf(e,j);
 const steps=choices.filter(t=>E[t].a>=2048&&E[t].a<4096&&E[t].b===j);
 const first=steps.find(t=>t>=i)??steps.at(-1),skills=army?data.skills.filter((k,n)=>has(army.skills,n)):[];
 popup('<h2>'+role(j)+'</h2><p>'+faction(x.side)+' · '+at(x.tile)+'</p>'+
   compact([['Уровень',roman[p[3]]||'—'],['Очки хода',p[1]],['Победы',e.kills[j]],['Обзор',p[4]]])+
   table(['Боец','Позиция','HP'],x.ids.flatMap((id,n)=>id?[[unit(id),columns[x.slots[n]],x.hp[n]+' / '+(army?.maxhp[n]||U[id].hp)]]:[]))+
   (skills.length?'<p>'+skills.join(' · ')+'</p>':'')+(inventory?hands(inventory):'')+
   (first===undefined?'':'<div class="info-list">'+listRow(first,first>=i?'Следующий выбор отряда':'Последний выбор отряда',point(first),'brain')+'</div>')+
   '<button data-formation="'+id+'">Все бои отряда</button>');
}
function hireInfo(){
 popup('<h2>Бойцы Легионов</h2>'+table(['Боец','Размер','Цена'],data.hire.map((k,j)=>[unit(k),U[k].size,num(data.hireCost[j])]))+
 '<p>Золото и постройки общие. У каждого отряда свои свободные места, предметы и навыки. Нанять другого героя нельзя. Баронессу можно нанять отдельным решением, пока нет живой Баронессы.</p>');
}
function magicInfo(){
 const e=E[i];
 popup('<h2>Книга заклинаний</h2>'+compact(e.mana.map((n,j)=>[pools[j],num(n)]))+
 table(['Заклинание','Статус','В этом походе'],data.spells.map((s,j)=>[s,has(e.once,j)?'Сотворено сегодня':has(e.learned,j)?'Изучено':data.spellLevels.some(v=>v.includes(j))?'Родная книга':'Лавка',atType(38).filter(t=>E[t].a===j&&t<=i).length]))+
 '<p>«Парасеус» лишает выбранный отряд следующего хода на карте. Паралич в тактическом бою учитывается отдельно.</p>');
}
function fieldInfo(e){
 const cards=e.pieces.map(([p,mp,side,lv,sight,k],j)=>{
  const v=track(B.controls[j],i),u=data.teams[k];
  if(side!==1||p<0)return '';
  return '<button class="unit-chip '+(e.sel===j?'selected':'')+'" data-squad="'+j+'">'+face(actorId(B.controls[j],v))+
   '<span>'+role(j)+' · '+roman[lv]+'<small>'+at(p)+' · '+(u?countUnits(u):v.hp.filter(Boolean).length)+' в строю</small></span><b>'+mp+' ОД</b></button>';
 }).join('');
 const bar=e.bar;
 return '<div class="compass-card">'+cards+'</div>'+
 '<button class="spellbar" data-spells>'+ico('star')+'Книга заклинаний<span>'+data.spells.filter((s,j)=>has(e.learned,j)).length+' изучено</span></button>'+
 (bar[1]?'<button class="bar-card" data-bar>'+face(87)+'<span>Баронесса<small>'+at(bar[0])+' · '+bar[2]+' ОД</small></span><span class="bar-life">'+bar[1]+' HP<small>Жезлов · '+e.rods.filter(v=>v===1).length+'</small></span></button>':'')+
 '<button class="observer" data-goal>'+data.goal+'<small>События · '+flags.filter(t=>t<=i).length+' · Исследовано '+pct(e.explored/size**2,1)+'</small></button>';
}
function inventoryPairs(e){
 const found=[];
 data.sources.forEach((v,j)=>{
  if(!wide(BigInt(e.acquired),j))return;
  for(const [k,n] of Object.entries(v))if(!wide(BigInt(e.sold),j)||!(k in data.prices))found.push([pretty(k),n]);
 });
 return found.concat(e.charges.flatMap((v,j)=>v?[[data.tools[j].name,'Зарядов '+v]]:[]));
}
function campaignInventory(e){
 const j=e.slot>=0&&!e.auto&&e.defending<0?e.slot:e.sel;
 const bag=stocksOf(e,j)||e;
 return '<div class="recruit-line"><b>'+role(j)+'</b><span>Инвентарь</span></div>'+hands(bag)+
 '<div class="baglist">'+bag.gear.map((v,k)=>v?'<button class="artifact" data-gear="'+v+'">'+ico('star')+'<span>'+['Артефакт','Артефакт','Знамя','Книга','Сапоги'][k]+' · '+data.gear[v].name+'</span></button>':'').join('')+
 (bag.quest?'<div class="bagrow"><span>'+(has(bag.quest,0)?'Рунический ключ':'Тотем Агшлисги')+'</span></div>':'')+
 '<div class="bagrow"><span>Зелья</span><small>В сумке и руках</small><b>Всего</b></div>'+
 potion.map((s,k)=>'<button data-item="'+k+'"><i class="flask b'+k+'">'+ico('bottle')+'</i><span>'+s+'</span><small></small><b>'+bag.inv[k]+'</b></button>').join('')+
 '</div><h3>Все предметы</h3>'+compact(inventoryPairs(bag));
}
function potionHistory(j){
 const k=E[i].slot>=0&&!E[i].auto&&E[i].defending<0?E[i].slot:E[i].sel;
 const counts=E.map(e=>stocksOf(e,k)?.inv[j]||0);
 popup('<h2>'+potion[j]+'</h2><p>'+role(k)+' · '+counts[i]+' шт.</p><div class="info-list">'+counts.flatMap((v,t)=>!t||v===counts[t-1]?[]:[listRow(t,story[t].title,counts[t-1]+' → '+v,'bottle')]).join('')+'</div>');
}
function construction(){
 return '<div class="info-list"><p class="info-legend">Постройки и улучшения · '+builds.filter(t=>t<=i).length+' из '+builds.length+'</p>'+
 builds.map(t=>listRow(t,story[t].title,story[t].detail,t<=i?'check':'build')).join('')+
 '<button data-tree>'+ico('build')+'Доступные постройки</button><button data-spells>'+ico('star')+'Книга заклинаний</button></div>';
}
const segments={story:indices(e=>!e.auto&&specialStep(e.k)),battles:starts,orders:choices,
 ai:indices(e=>e.auto||[60,65,66,68,77,79].includes(e.k)),magic:indices(e=>[37,38,39,40,69,73,77,79].includes(e.k)),
 items:indices(e=>[3,19,29,30,44,45,46,49,58,74,78,88].includes(e.k)),level:indices(e=>[8,55].includes(e.k)),
 scenario:indices(e=>[57,61,63,64,70,71,72,73,74,75].includes(e.k)),all:E.map((_,t)=>t)};
const segmentsTitle={story:'Основное',battles:'Бои',orders:'Решения',ai:'ИИ',magic:'Магия',items:'Предметы',level:'Рост',scenario:'Сценарий',all:'Все'};
function showTimeline(h,force){
 const marked=segments[logMode],cursor=marked.findLast(t=>t<=i)??marked[0];
 if(force||!$('logselect')||$('logselect').dataset.mode!==logMode){
  const nav='<div class="logtabs">'+Object.entries(segmentsTitle).map(([k,v])=>'<button data-log="'+k+'" class="mini" aria-pressed="'+(k===logMode)+'">'+v+'</button>').join('')+'</div>';
  const picker='<select id="logselect" data-mode="'+logMode+'" aria-label="Записи журнала">'+marked.map((t,j)=>option(t,(j+1)+' · День '+E[t].day+' · '+story[t].title)).join('')+'</select>';
  h.innerHTML=nav+picker+'<div class="info-list" id="logrows"></div>';h.scrollTop=0;
  $('logselect').onchange=ev=>jump(+ev.target.value);
 }
 const rows=$('logrows');
 if(!marked.length){rows.innerHTML='<p>В этом эпизоде таких событий нет.</p>';return}
 if(rows.dataset.cursor===String(cursor))return;
 rows.dataset.cursor=String(cursor);$('logselect').value=cursor;
 const index=marked.indexOf(cursor);
 if(!rows.children.length||index<+rows.dataset.start+3||index>+rows.dataset.end-4){
  const start=Math.max(0,index-28),end=Math.min(marked.length,Math.max(58,index+38));
  rows.dataset.start=start;rows.dataset.end=end;
  rows.innerHTML=marked.slice(start,end).map(t=>{
   const e=E[t],s=story[t],lead=e.k===24?'№ '+e.step+' · ':e.k===9?'Бой '+e.num+' · ':'';
   return listRow(t,lead+s.title,s.detail,s.icon);
  }).join('');
 }
 for(const button of rows.children)button.className=+button.dataset.time===cursor?'on':+button.dataset.time<i?'done':'';
 const current=rows.querySelector('.on');
 if(current)h.scrollTop+=current.getBoundingClientRect().top-h.getBoundingClientRect().top-98;
}

function scenarioInfo(){
 popup('<h2>'+data.title+'</h2><p>'+data.goal+'</p>'+
 '<div class="info-list">'+segments.scenario.map(t=>listRow(t,story[t].title,story[t].detail,'star')).join('')+'</div>');
}
function displayEvent(){
 const s=story[i],e=E[i],back=e.f&&mapOnly,bot=e.auto||[60,65,66,68,77,79].includes(e.k),script=[57,70,71,72,73,74,75].includes(e.k);
 const label=back?'К бою':bot?'Об отряде':script?'События':e.k===24?'Разбор шага':!i?'Первое решение':'К решению';
 $('event').innerHTML='<div class="row"><span class="kicker">'+s.topic+'</span><button class="goldlink" id="inspect">'+ico(back||bot?'swords':script?'star':'brain')+label+'</button></div><h2>'+s.title+'</h2><p>'+s.detail+'</p>';
 $('inspect').onclick=()=>{
  if(back){mapOnly=false;render();return}
  if(bot){groupInfo(e.auto&&e.focus>=0?e.focus:e.k===76?e.a:e.a);return}
  if(script){scenarioInfo();return}
  openAction(Math.max(0,e.step-1));
 };
}
function tick(){
 if(i===last){stop();return}
 const ms=({0:680,1:980,4:1080,7:540,8:950,9:1250,10:380,11:730,12:760,16:1050,24:540,30:1180,38:960,55:1300,60:115,68:120,81:140,86:400,87:180})[E[i].k]||420;
 let t=i+1;
 if(skipAI)while(t<last&&(E[t].auto||[60,65,66,68,77,79,86].includes(E[t].k)))t++;
 timer=setTimeout(()=>{move(t,false);if(timer)tick()},ms/rate);playLabel();
}
document.addEventListener('click',ev=>{
 const el=ev.target.closest('[data-squad],[data-bar],[data-spells],[data-goal]');
 if(!el)return;
 if(el.hasAttribute('data-squad'))squadInfo(+el.dataset.squad);
 if(el.hasAttribute('data-spells'))magicInfo();
 if(el.hasAttribute('data-goal'))scenarioInfo();
 if(el.hasAttribute('data-bar'))popup('<h2>Баронесса</h2><p>Автоматически движется к ближайшему разведанному источнику, останавливается перед угрозой. Жезл стоит 150 золотых.</p><div class="info-list">'+indices(e=>e.k>=80&&e.k<=84).map(t=>listRow(t,story[t].title,story[t].detail,story[t].icon)).join('')+'</div>');
});
function showHelp(){
 popup('<h2>Управление повтором</h2><p>Пробел запускает поход и ставит на паузу. Стрелки вправо и влево листают события. Вверх и вниз переключают бои. Home и End ведут к началу и итогу.</p>'+
 '<p>Под картой можно выбрать бой, день или любое решение PPO. В журнале есть фильтры по всем приказам, боям, сценарным событиям и магии. Кнопка «Все ходы» включает пропуск самостоятельных действий ИИ при воспроизведении.</p>'+
 '<p>Фигуры с цифрами 1–6 обозначают отряды игрока. Маршрут показан для действующего отряда. Светлое кольцо отмечает текущую фигуру. Нажмите на отряд для подробностей.</p>'+
 '<p>«Туман» показывает разведанную территорию и текущий обзор. Отчёт и журнал сохраняют сведения наблюдателя. Кнопка «Рельеф» переключает отображение земель, фона и игрового рельефа.</p>'+
 '<p>Это запись фактической симуляции на GPU. Координаты указаны с единицы по горизонтали, затем по вертикали. Условные портреты и фоновый рисунок взяты из прежнего проигрывателя.</p>');
}


const handover=d=>d.items.map((v,j)=>pretty(v.key)+(v.charges?' · '+v.charges+' зар.':'')+
 (d.item_prices?' ('+num(d.item_prices[j])+' зол.)':'')).join(' · ')||'Нет предметов';
const skillsOf=d=>data.skills.filter((s,j)=>has(d.skill_mask,j)).join(' · ');
function highlights(){
 const moments=[];
 const add=(t,title,detail,id)=>{if(Number.isInteger(t)&&t>=0)moments.push([t,id||E[t].ids.find(Boolean)||1,title,detail||story[t].detail])};
 const pending=atType(55).filter(t=>E[t].day===1&&E[t].sel===0&&E[t].a<=data.start.level);
 for(const t of pending)add(t,'Навык за '+roman[E[t].a]+' уровень',data.skills[E[t].b]);
 add(hires[0],'Первый наём');
 add(choices.find(t=>E[t].a>=2048&&E[t].a<4096&&E[t].b>0&&E[t].b<6),'Смена отряда');
 add(atType(80)[0],'Наём Баронессы','Разведка и жезлы',87);
 add(player[0],'Первый бой Легионов',player[0]!==undefined?groupName(E[player[0]].g):'');
 add(auto[0],'Бой других отрядов','Первое столкновение ИИ');
 add(atType(37)[0],'Первое заклинание',data.spells[E[atType(37)[0]]?.a]);
 add(atType(77)[0],'Парасеус','Паралич на карте');
 add(atType(55)[0],'Первый навык');
 add(atType(82)[0],'Первый жезл',null,87);
 add(atType(63).find(t=>track(E[t].a,t).side===1),'Присоединение отряда');
 if(data.mission===5){
  const taken=new Set();
  for(const t of atType(64)){
   const e=E[t],j=e.a-B.fields;
   if(!B.goals.includes(j)||e.owners[j]!==1||taken.has(j))continue;
   taken.add(j);
   add(t,B.forts[j].name,'Первый захват · '+B.goals.filter(k=>e.owners[k]===1).length+' из 3');
  }
 }else add(atType(64).find(t=>track(E[t].a,t).side===1),'Захват поселения');
 add(atType(72)[0],'Проход открыт');
 const keyEvents=({2:['EV0008','EV001B'],3:['EV000D'],4:['EV0012','EV0014'],5:['EV0007','EV0009','EV0012'],6:['EV000B','EV000C','EV0010','EV0014','EV0016'],7:['EV0021','EV0022','EV0026','EV002E']})[data.mission]||[];
 for(const id of keyEvents){
  const t=atType(70).find(n=>B.script[E[n].a].id===id);
  if(t!==undefined)add(t,questNames[id],story[t].detail);
 }
 if(data.mission>=6){
  const t=starts.find(n=>E[n].g===B.target||E[n].auto&&E[n].focus===B.target);
  if(t!==undefined)add(t,'Бой за цель миссии',story[t].title);
 }
 add(bosses[0],'Решающая встреча');
 add(last,S.won?'Цель достигнута':'Итог попытки',S.reason_text);
 $('highlights').innerHTML='<div class="row"><h2>Ключевые моменты</h2><button class="goldlink" data-time="'+last+'">Итог похода</button></div><div class="chapters">'+
  moments.sort((a,b)=>a[0]-b[0]).map(([t,id,title,desc])=>'<button data-time="'+t+'">'+face(id)+'<span><small>День '+E[t].day+'</small><b>'+title+'</b><span>'+desc+'</span></span></button>').join('')+'</div>';
 const start=data.start,d=data.duke;
 const progress=e=>roman[U[e.ids[e.leader]].level]+' · '+e.xp[e.leader]+' / '+U[e.ids[e.leader]].threshold+' XP';
 $('breakdown').innerHTML='<div class="row"><h2>'+data.title+'</h2><button class="goldlink" data-goal>Все события сценария</button></div>'+
 '<p class="lead">'+data.goal+'. '+(S.won?'Победа на '+S.day+'-й день.':'Эта партия закончилась без победы. Причина — '+S.reason_text+'.')+'</p>'+
 (S.won&&data.mission>=6?'<p>'+(S.boss_kill?'Целевой отряд разбили Легионы.':'Целевой отряд погиб в столкновении других сторон. Сценарий засчитал победу Легионам.')+'</p>':'')+
 table(['Отряд','Приказы','Победы','Конец эпизода'],B.controls.map((g,j)=>{
  const p=E[last].pieces[j],n=E[last].kills[j],turns=atType(56).filter(t=>E[t].a===j).length;
  return ['<button class="goldlink" data-formation="'+g+'">'+role(j)+'</button>',turns,n,p[0]<0?'Вне карты':p[2]===1?'Ур. '+roman[p[3]]+' · '+at(p[0]):faction(p[2])];
 }))+'<p>Победы полевых отрядов · '+S.victories+' &nbsp; Оборона · '+S.guard_wins+'</p><div class="pane handoff"><h2>Переход Герцога</h2>'+
 compact([['Старт из миссии '+start.mission,progress(E[0])],['Начальные навыки',skillsOf(start)],
 ...pending.map(t=>['Выбор за '+roman[E[t].a]+' уровень','<button class="goldlink" data-time="'+t+'">'+data.skills[E[t].b]+'</button>']),
 ['Из прошлой миссии',handover(start)],
 ['К концу эпизода',progress(E[last])],...(data.ordinary?[]:[[S.won?'Сохранён после победы':'Сохранён Герцог миссии '+d.mission,'Уровень '+roman[d.level]+' · '+(d.xp??0)+' XP'],['Навыки',skillsOf(d)],['Предметы',handover(d)]])])+
 (d.schema===1?'<p>В этом запуске остаток опыта между миссиями обнулялся.</p>':'')+
 '<p>'+(data.ordinary?'Это отдельный пример игры итоговой модели. На переход между миссиями он не влияет.':S.won?'Выбрано '+d.items.length+' из '+d.eligible.length+' предметов Герцога.'+
 (d.item_prices?' Сумма по ценам каталога — '+num(d.item_prices.reduce((a,b)=>a+b,0))+' зол.':''):'Герцог и все перенесённые предметы последней победы сохраняются без изменений.')+
 ' Веса сети между картами не передаются.</p></div>'+
 '<details><summary>Все бои за '+S.day+' дн. · '+starts.length+'</summary>'+
 table(['День','Бой','Сторона','Соперник','Итог'],starts.map((t,j)=>{
  const e=E[t],end=atType(76).find(v=>v>t&&v<(starts[j+1]??E.length));
  return [e.day,'<button class="goldlink" data-time="'+t+'">'+ico('swords')+' '+e.num+'</button>',warName(e,t),groupName(e.g),end?story[end].title:'Прерван'];
 }))+'</details>';
}
function groupInfo(g){
 if(g<0||!B.groups[g])return;
 const info=B.groups[g],v=track(g,i),lastSeen=v.tile<0?data.tracks[g].findLast(x=>x[1]>=0):null;
 const matches=encounters[g];
 popup('<h2>'+groupName(g)+'</h2><p>'+info.key+' · '+faction(v.side)+' · '+(v.tile>=0?at(v.tile):lastSeen?'Покинул карту':'Ещё не появился')+'</p>'+
 compact([['Приказ',info.idle?'Без управления':B.controls.includes(g)&&v.side===1?'Командование PPO':orders[v.order]||'—'],['Базовое движение',info.speed],['Бои в повторе',matches.length]])+
 table(['Боец','Ур.','Позиция','HP'],v.ids.flatMap((k,j)=>k?[[unit(k),roman[U[k].level],columns[v.slots[j]],v.hp[j]+' / '+U[k].hp]]:[]))+
 (contents(info.items)?'<p>Исходные предметы · '+contents(info.items)+'</p>':'')+
 '<div class="info-list">'+matches.map(t=>listRow(t,story[t].title,story[t].detail,'swords')).join('')+'</div>');
}
function showGroups(){
 const host=$('codex');
 host.innerHTML='<div class="kicker">Справочник карты · '+data.title+'</div><h1>Отряды на карте</h1>'+
 '<p class="lead">Состав на день '+E[i].day+'. Включены все отряды, участвовавшие в этом эпизоде, и гарнизоны поселений. Нажмите на карточку, чтобы перейти к бою.</p>'+
 '<div class="codex-search"><input type="search" id="searchGroups" autocomplete="off" placeholder="Поиск по отряду или бойцу" aria-label="Поиск по отряду или бойцу">'+
 '<select id="fraction" aria-label="Сторона">'+option(0,'Все стороны')+B.sides.map((s,k)=>option(k+1,s)).join('')+'</select>'+
 '<select id="orderGroups" aria-label="Участие в боях"><option value="all">Все отряды</option><option value="legions">Бои с Легионами</option><option value="ai">Бои ИИ</option><option value="skipped">Без боя</option></select></div>'+
 '<div class="under"><span id="found" aria-live="polite"></span><button class="goldlink" data-goal>События</button></div><div id="groupGrid"></div>';
 const normalized=v=>v.toLowerCase().replaceAll('ё','е').replace(/[^а-яa-z0-9]/g,'');
 const filter=()=>{
  const text=normalized($('searchGroups').value),side=+$('fraction').value,order=$('orderGroups').value;
  const found=B.groups.map((_,g)=>g).filter(g=>{
   if(g>=B.first&&data.tracks[g].length===1)return false;
   const v=track(g,i),matches=encounters[g];
   if(side&&v.side!==side-1)return false;
   if(order==='legions'&&!matches.some(t=>!E[t].auto)||order==='ai'&&!matches.some(t=>E[t].auto)||order==='skipped'&&matches.length)return false;
   return normalized([B.groups[g].key,groupName(g),...v.ids.filter(Boolean).map(unit)].join(' ')).includes(text);
  }).sort((g,h)=>(encounters[g][0]??Infinity)-(encounters[h][0]??Infinity));
  $('found').textContent='Отрядов · '+found.length;
  $('groupGrid').innerHTML=found.map(g=>{
   const v=track(g,i),ids=v.ids.filter(Boolean),n=encounters[g][0];
   return '<button class="pane groupcard" data-formation="'+g+'"><div class="row"><small>'+faction(v.side)+
    '</small><small>'+(n===undefined?'◇ Без боя':'Бой '+E[n].num)+'</small></div><h3>'+groupName(g)+'</h3><div class="lineup">'+ids.map(k=>face(k)).join('')+
    '</div><p>'+(ids.map(unit).join(' · ')||'Пустой гарнизон')+'</p><div class="row"><span>'+(n===undefined?at(v.tile):'Первый бой · день '+E[n].day)+'</span>'+ico('swords')+'</div></button>';
  }).join('')||'<p class="lead">Отряды не найдены.</p>';
 };
 $('fraction').onchange=$('orderGroups').onchange=$('searchGroups').oninput=filter;filter();
}


function navPreview(a,j){
 if(!a.options)return '';
 const v=a.options[j],x=(v&255)-128,y=(v>>>8&255)-128,power=v>>>16&255,r=v>>>24;
 if(a.s>=2048&&a.s<4096){
  if(j>=B.heroes.length)return '';
  return '<small>Ход '+x+' · здоровье ≈ '+pct(y*6/255,0)+' · уровни '+power+(r?' · угрозы рядом '+r:'')+'</small>';
 }
 if(!x&&!y&&!power&&!r)return '';
 return '<small>Δx '+x+' · Δy '+y+(power?' · уровни врага '+power:'')+
  (a.s<2048?' · '+terrain[r/8]:r?' · угрозы рядом '+r:'')+'</small>';
}
function distribution(a,leaf=false){
 const [s,chosen]=leaf?a.sub:[a.s,a.chosen],odds=leaf?data.states[s][1]:a.odds;
 return odds.map((p,n)=>[p,n]).filter(([,n])=>has(data.states[s][0],n)).sort((x,y)=>y[0]-x[0]).map(([p,j])=>{
  const selected=chosen===j;
  return '<div class="action-prob '+(selected?'active':'')+'"><div class="row"><span>'+(selected?ico('check')+' ':'')+
   (leaf?subLabel(a,j):label(a,j)+navPreview(a,j))+'</span><b>'+prop(p)+'</b></div>'+gauge(p,1,selected?'var(--gold)':'#83aea1')+'</div>';
 }).join('');
}
function explain(){
 const a=A[act],e=E[a.event];
 $('actionJump').value=act;$('actPrev').disabled=!act;$('actNext').disabled=act===A.length-1;
 const vector=data.states[a.s][2].map((x,j)=>'<span><small>'+j+'</small>'+num(x,3)+'</span>').join('');
 const secondary=a.sub?'<h3 class="subchoice">Уточняющий выбор</h3>'+distribution(a,true):'';
 const p=a.odds[a.chosen]*(a.sub?data.states[a.sub[0]][1][a.sub[1]]:1);
 const until=A[act+1]?.event??E.length,impacts=[];
 for(let t=a.event+1;t<until&&impacts.length<6;t++)if(!E[t].auto&&![85,86].includes(E[t].k))impacts.push(t);
 $('explain').innerHTML='<div class="trio"><div class="pane"><div class="kicker">Наблюдение · № '+a.s+'</div><h2>'+actionTopic(a)+'</h2>'+
 compact([['День',e.day],['Сеть',a.bank+1],['Выбор',S.mode==='sampled'?'По вероятностям':'Максимум'],['Отряд',e.person],['Клетка',where(e.xy)],['Осталось хода',e.mp]])+
 '<details><summary>Базовые признаки сети</summary><div class="vector">'+vector+'</div></details><h3>Обзор Легионов</h3>'+
 compact([['Разведано клеток',num(e.explored)+' / '+num(size*size)],['Обзор карты',pct(e.explored/size/size,1)]])+
 (a.s>=6144&&a.s<14336?'<p>Приказ идти к цели сценария '+(has(data.states[a.s][0],1)?'доступен.':'скрыт.')+'</p>':'')+'</div>'+
 '<div class="pane"><div class="kicker">Вероятности PPO</div><h2>Доступные действия</h2>'+distribution(a)+secondary+'</div>'+
 '<div class="pane"><div class="kicker">Решение '+(act+1)+' из '+A.length+'</div><h2>'+fullAction(a)+'</h2>'+
 compact([['Вероятность',prop(p)],['Событие',num(a.event+1)+' из '+num(E.length)]])+
 (impacts.length?'<h3>После выбора</h3><div class="info-list">'+impacts.map(t=>listRow(t,story[t].title,story[t].detail,story[t].icon)).join('')+'</div>':'<p>Следующее решение принимается сразу после этого выбора.</p>')+
 '<button class="goldlink" data-time="'+a.event+'">'+ico('play')+' Открыть в повторе</button></div></div>';
}
function guide(){
 $('agentlinks').innerHTML=[[0,'Старт'],[A.findIndex(a=>a.s>=2048&&a.s<4096),'Выбор отряда'],[A.findIndex(a=>a.combat),'Бой'],
 [A.findIndex(a=>a.sub&&a.s<N.skill),'Магия'],[A.findIndex(a=>a.s>=N.skill),'Навык'],[A.findIndex(a=>a.s>=6144&&a.s<14336&&a.chosen===1),'К цели'],
 [A.length-1,'Последний ход']].filter(v=>v[0]>=0).map(([n,name])=>'<button data-act="'+n+'">'+name+' · № '+(n+1)+'</button>').join('');
 $('manual').innerHTML='<div class="pane"><h2>Как читать решение</h2><p>Галочкой отмечен реальный выбор. На карте PPO получает сведения из разведанных областей и текущего обзора. У заклинаний и навыков есть второе распределение. Вероятность конкретного действия равна произведению двух вероятностей.</p><p>Бои других фракций с нейтралами не добавляют решений PPO. Каждый из них можно открыть на вкладке повтора.</p></div>';
}

const metrics=['Победы по вероятностям','Дней в походе','Разбито отрядов','Герцог с магией','Уровень Герцога','Разведано клеток','Млн решений/с',...data.training.extra.map(v=>v[0])];
function training(){
 const q=data.training,z=q.holdout.final,prev=q.continuation;
 if(q.pending){
  $('training').innerHTML='<div class="kicker">'+data.title+' · Легионы · CUDA March</div><h1>Первая победа</h1>'+
  '<p class="lead">Обучающая партия. Показаны данные до завершения пакета с первой победой. Итоговая проверка весов ещё не проведена.</p>'+
  '<div class="pane">'+compact([['Прошло',num(q.seconds,2)+' с'],['Обновления PPO',num(q.updates)],['Партии',num(q.episodes)],['Победы',num(q.wins)],['Скорость',num(q.net/1e6,2)+' млн/с'],['Решения',num(q.steps)],['Номер партии',S.index],['Отпечаток записи',data.hash]])+'</div>'+
  (q.townTraining?townResults(q):'')+
  '<div id="series">'+metrics.map((name,j)=>'<button data-series="'+j+'">'+name+'</button>').join('')+'</div><div class="pane" id="sealChart"></div>';
  return;
 }
 $('training').innerHTML='<div class="kicker">'+data.title+' · Легионы · CUDA March</div><h1>Ход обучения</h1>'+
 '<p class="lead">'+(prev?'Дообучение чистой PPO на ':'Чистая PPO с нуля на ')+q.device+'. Промежуточные проверки по '+num(q.control)+' партий, итоговый замер по '+num(z.sampled.episodes)+' на каждый режим.</p>'+
 '<div class="metrics four">'+[[pct(z.sampled.win_rate,2),'Побед по вероятностям'],[pct(z.greedy.win_rate,2),'Побед по максимуму'],[num(q.net/1e6,2)+' млн/с','Решений при обучении'],[num(q.seconds/60,2)+' мин','Время по бюджету']].map(([n,k])=>'<div class="pane"><b>'+n+'</b><small>'+k+'</small></div>').join('')+
 '</div>'+(q.lost?'<div class="pane"><p>При сбоях CUDA утрачено '+num(q.lost,2)+' с из бюджета. Метрики и скорость рассчитаны по сохранённым обновлениям. Пропущенный интервал на графике оставлен пустым.</p></div>':'')+
 (q.townTraining?townResults(q):'')+
 '<div id="series">'+metrics.map((name,j)=>'<button data-series="'+j+'">'+name+'</button>').join('')+'</div>'+
 '<div class="pane" id="sealChart"></div><div class="pane"><h2>Проверка весов</h2>'+
 table(['Веса','По вероятностям','По максимуму','Средний день','Разбито отрядов'],Object.entries(q.holdout).map(([id,f])=>[id==='final'?'Итоговые':'Лучшие на проверке',num(f.sampled.wins)+' / '+num(f.sampled.episodes),num(f.greedy.wins)+' / '+num(f.greedy.episodes),num(f.sampled.day,2),num(f.sampled.victories,2)]))+
 '<p>Средний день и число разбитых отрядов даны для выбора по вероятностям.</p></div>'+finalProgress(q)+'<div class="pane"><h2>Итоговый запуск</h2>'+
 compact([['Решения',num(q.steps)],['Эпизоды',num(q.episodes)],['Обновления PPO',num(q.updates)],['Победы в обучении',num(q.wins)],['С проверками и записью',num(q.speed/1e6,2)+' млн/с'],['Эпизод повтора',S.index],['Начальное зерно повтора',S.seed],['Запись',S.kind==='training'?'Обучение':S.kind==='validation'?'Промежуточная проверка':'Итоговая проверка'],['Веса',S.checkpoint==='first-win'?'Первая победа':S.checkpoint==='validation'?'Лучшие на проверке':S.checkpoint==='control-34'?'Первая проверка с 34 победами':S.checkpoint==='control-record'?'Рекорд по числу отрядов':S.checkpoint==='control-closest'?'Лучший подход к руинам':'Итоговые'],['Отпечаток записи',data.hash]])+
 '<p>'+(prev?'До начала этого отрезка модель прошла '+num(prev.prior_steps)+' решений за '+num(prev.prior_seconds/60,1)+' мин. График и счётчики показывают дополнительное время обучения. ':'В каждой миссии сеть начинает с равных вероятностей допустимых действий. ')+
 (data.start.schema>=3?'Герцог сохраняет уровень, навыки и до пяти самых дорогих предметов из победной партии. ':'В этом запуске Герцог получил уровень, навыки и до трёх случайных предметов из победной партии. ')+
 (data.start.schema>=2?'На старте сохранён опыт внутри уровня · '+num(data.start.xp)+' XP. ':'В этом запуске опыт внутри уровня при переходе обнулялся. ')+
 (prev?'Веса и оба накопленных момента Adam взяты из последнего сохранения. Начальный шаг Adam — '+num(prev.adam_step)+'.':'Веса сети и состояние оптимизатора создаются заново.')+'</p></div>'+
 (q.schedule && q.split?'<div class="pane"><h2>Смена награды за опыт</h2>'+
 '<p>После '+num(q.split.seconds,2)+' с обучения изменились только награды за опыт. На момент смены было принято '+num(q.split.steps)+
 ' решений. Веса сети и состояние оптимизатора сохранились.</p>'+
 table(['Часть обучения','За 1 XP сразу','За победу','Побед при обучении','Партий'],[
 ['До смены','+1/32','+550',num(q.split.wins),num(q.split.episodes)],
 ['После смены','+1/8','+550 и весь новый опыт',num(q.wins-q.split.wins),num(q.episodes-q.split.episodes)]])+
 '<p>Выбранная запись относится к '+(q.earlyReplay?'первой':'второй')+' части обучения.</p></div>':'')+
 (q.dukeRewards?'<div class="pane"><h2>Развитие Герцога</h2>'+
 '<p>Дополнительная награда в выбранном повторе до общего масштабирования. Унаследованный опыт и навыки исключены.</p>'+
 table(['Прирост','Количество','Награда'],[
 ['Опыт в боях',S.duke_xp_gained-S.duke_training_xp,num((S.duke_xp_gained-S.duke_training_xp)*q.dukeRewards.xp,2)],
 ['Опыт у тренера',S.duke_training_xp,num(S.duke_training_xp*q.dukeRewards.xp,2)],
 ['Новые уровни',S.duke_level_gains,num(S.duke_level_gains*q.dukeRewards.level,2)],
 ['Ранги лидерства',S.duke_leadership_gains,num(S.duke_leadership_gains*q.dukeRewards.leadership,2)],
 ...(q.dukeRewards.win_xp?[[S.won?'Бонус за опыт при победе':'Бонус за опыт при победе · цель не достигнута',
    S.won?S.duke_xp_gained:0,num(S.won?S.duke_xp_gained*q.dukeRewards.win_xp:0,2)]]:[])])+
 (q.dukeRewards.win_xp?'<p>За каждое очко опыта Герцога начисляется '+num(q.dukeRewards.xp,3)+
 ' сразу. При победе к базовым 550 добавляется ещё '+num(q.dukeRewards.win_xp,0)+' за очко опыта этой миссии.</p>':'')+'</div>':'')+
 (['salt-exploration','salt-clearing'].includes(q.profile)?'<div class="pane"><h2>'+(q.profile==='salt-clearing'?'Зачистка карты':'Разведка')+' и путь к ключу</h2>'+
 compact([['Эпизодов в пакете',num(q.params.batch)],['Темп обучения',prev?num(prev.lr,5):num(q.params.lr,4)+' → '+num(q.params.final_lr,5)],['Коэффициент энтропии',prev?num(prev.entropy,3):num(q.params.entropy,3)+' → '+num(q.params.final_entropy,3)],['Ограничение PPO',num(q.params.clip,2)],['Дисконтирование',num(q.params.gamma,4)],['Параметр GAE',num(q.params.gae,3)]])+
 (q.profile==='salt-clearing'?'<p>Отряд Герцога получает боевой бонус за первый разгром каждого исходного отряда. Три и десять таких побед дают разовые награды. После восьми появляется дополнительная награда за приближение к руинам. Ключ можно забрать в любое время. Победы гарнизона и Баронессы в зачистку не входят.</p>':'<p>Среда поощряет разведку и первое сокращение пути к руинам, затем к проходу и к выходу.</p>')+
 '<p>Расстояние рассчитано по карте для награды. Пока Герцог не разведает цель, её координаты и приказ идти к ней скрыты от сети.</p>'+
 '<p>График пути показывает, насколько близко Герцог подходил к входу в руины за партию. Ноль означает, что он мог атаковать охрану. Получение ключа учитывается отдельно.</p></div>':'');
}
function townResults(q){
 const t=q.townTraining,[unique,taken,lost,defended,pairs]=t.total;
 const headings=['Минута','Партии',...t.names,'≥1','≥2','Все 3','Победы, %'];
 const totals=t.minutes.reduce((s,v)=>s.map((n,j)=>n+v[j]),Array(8).fill(0));
 const rate=row=>row[7]?pct(row[7]/row[1],6):'0%';
 return '<div class="pane"><h2>Три города · обучающие партии</h2>'+
 '<p>По городам считаются партии хотя бы с одним захватом. В колонках ≥1, ≥2 и «Все 3» учитывается одновременное владение. Доля побед рассчитана по обучающим партиям. Пакеты отнесены к минуте завершения.</p>'+
 table(headings,[...t.minutes.map(row=>[...row.map(n=>num(n)),rate(row)]),['Всего',...totals.slice(1).map(n=>num(n)),rate(totals)]])+
 (t.approach?.length?'<h3>Путь к третьему городу</h3>'+
 '<p>Партии, в которых Легионы всё ещё держали два города, когда подошли к последней цели. Учитывается город, который ещё ни разу не брали в этой партии.</p>'+
 table(['Минута','До 26 клеток','До 19','До 12','Вход разведан','У ворот'],t.approach.map(row=>row.map(n=>num(n)))):'')+
 '<h3>Как держалась оборона</h3>'+
 table(['Город','Партий с захватом','Все захваты','Потери','Владели 5 ночей подряд'],t.names.map((name,k)=>[safe(name),...[unique,taken,lost,defended].map(v=>num(v[k]))]))+
 '<p>Первую одновременно занятую пару считаем один раз за партию. '+[[0,1],[0,2],[1,2]].map(([a,b],k)=>safe(t.names[a])+' и '+safe(t.names[b])+' — '+num(pairs[k])).join(' · ')+'.</p>'+
 '<p>Первые одновременные владения одним, двумя и тремя городами приносят 600, 2 400 и 6 000 очков. Первые пять ночей удержания каждого города дают ещё 120.'+
 (q.profile==='town-finish'?' Суллония даёт ещё 2 000 за первое взятие. После первой пары PPO отдельно учится выбирать направление разведки. За приближение к последнему городу при удержании двух есть разовые награды. Расстояние используется только для награды. Скрытые цели остаются недоступными для приказа.':
 t.transition?' На старте дообучения все логиты выбора назначения Герцога после открытия прохода умножены на '+num(t.transition.logit_factor,2)+'.':'')+'</p></div>';
}
function finalProgress(q){
 const z=q.holdout.final;
 const cell=(n,m)=>num(n)+' · '+pct(n/m,2);
 const end=Object.entries(z.sampled.losses).filter(([k,n])=>n+z.greedy.losses[k]>0)
    .map(([k,n])=>[k[0].toUpperCase()+k.slice(1),n,z.greedy.losses[k]]);
 const counts=rows=>table(['Событие','По вероятностям','По максимуму'],
     rows.map(([k,a,b])=>[k,cell(a,z.sampled.episodes),cell(b,z.greedy.episodes)]));
 return '<div class="pane"><h2>Что удалось в новых партиях</h2>'+
 '<p>Здесь используются итоговые веса. Считаем партии, в которых событие произошло хотя бы раз. Одно прохождение может попасть в несколько строк.</p>'+
 counts(q.milestones)+(end.length?'<h2>Почему закончились остальные партии</h2>'+counts(end):'')+'</div>';
}
let selectedCheck=-1;
function drawChart(){
 const panel=$('sealChart');
 if(!panel)return;
 const q=data.training,rows=q.curve,k=chartMode+1;
 const unit=(!chartMode||q.extra[chartMode-7]?.[1])?'%':'';
 const last=rows.at(-1),small=innerWidth<660;
 const width=small?416:1100,start=small?70:92,area=width-start-(small?23:43);
 const record=['Рекорд по городам','Рекорд по отрядам'].includes(metrics[chartMode]);
 const max=Math.max(...rows.map(p=>p[k]),1);
 const x=p=>start+area*Math.min(1,p[0]/q.budget),y=v=>242-210*v/max;
 const digits=record?0:max<0.1?4:max<2?3:2;
 const increments=record&&max<4?Array.from({length:max+1},(_,n)=>n/max):[0,.25,.5,.75,1];
 const length=rows.length-1;
 if(selectedCheck<0||selectedCheck>length)selectedCheck=length;
 all('[data-series]').forEach(el=>el.setAttribute('aria-pressed',+el.dataset.series===chartMode));
 panel.innerHTML='<h2>'+metrics[chartMode]+' · <span id="measure"></span></h2>'+
 '<svg viewBox="0 0 '+width+' 290" style="width:100%;font-size:'+(small?15:17)+'px;fill:var(--muted)" role="img" aria-label="'+metrics[chartMode]+'">'+
 increments.map(f=>'<text x="0" y="'+y(max*f)+'">'+num(max*f,max>=100||record&&max<4?0:max<2?3:1)+unit+'</text><path d="M'+start+' '+y(max*f)+'h'+area+'" stroke="#34443d"/>').join('')+
 [0,.25,.5,.75,1].map(f=>'<text text-anchor="middle" x="'+(start+area*f)+'" y="278">'+num(q.budget*f/60,1)+'</text>').join('')+
 '<path stroke="#f0c37f" stroke-width="3" fill="none" d="'+rows.map((p,j)=>(!j||p[0]-rows[j-1][0]>60?'M':'L')+x(p)+' '+y(p[k])).join(' ')+'"/>'+
 rows.map(p=>'<circle cx="'+x(p)+'" cy="'+y(p[k])+'" r="'+(p===last?5:3)+'" fill="#f3c079"><title>'+num(p[0]/60,2)+' мин · '+num(p[k],digits)+unit+'</title></circle>').join('')+
 '<path id="checkLine" stroke="#ffe0a2" stroke-dasharray="4 4"/><circle id="checkMarker" r="6" fill="#ffdf99" stroke="#1b241f" stroke-width="2"/></svg>'+
 '<div class="reviewPoint"><input type="range" min="0" max="'+length+'" value="'+selectedCheck+'" id="checkNumber" aria-label="Промежуточная проверка"><output id="checkMoment" for="checkNumber"></output></div>'+
 '<p>По горизонтали показаны минуты обучения. Нажмите на график или передвиньте ползунок для выбора проверки. '+
 (chartMode===6?'Скорость усреднена с начала обучения.':metrics[chartMode].startsWith('Рекорд')?'Показан максимум в каждой проверке.':'Показан выбор по вероятностям.')+'</p>';
 function focusCheck(j){
  selectedCheck=j;
  const p=rows[j];
  $('measure').textContent=num(p[k],digits)+unit;
  $('checkNumber').value=j;
  $('checkMoment').textContent=num(p[0]/60,2)+' мин · '+(j+1)+' / '+rows.length;
  $('checkLine').setAttribute('d','M'+x(p)+' 22V242');
  $('checkMarker').setAttribute('cx',x(p));
  $('checkMarker').setAttribute('cy',y(p[k]));
 }
 $('checkNumber').oninput=e=>focusCheck(+e.target.value);
 panel.querySelector('svg').onclick=e=>{
  const bounds=e.currentTarget.getBoundingClientRect();
  const target=(e.clientX-bounds.left)*width/bounds.width;
  let j=0;
  for(let n=1;n<rows.length;n++)if(Math.abs(x(rows[n])-target)<Math.abs(x(rows[j])-target))j=n;
  focusCheck(j);
 };
 focusCheck(selectedCheck);
}
window.addEventListener('resize',()=>{if($('sealChart')?.offsetWidth)drawChart()});
