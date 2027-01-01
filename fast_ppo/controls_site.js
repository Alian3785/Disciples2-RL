document.addEventListener('click',ev=>{const el=ev.target.closest('[data-gear]');if(el){const v=data.gear[el.dataset.gear];popup('<h2>'+v.name+'</h2><p>'+v.label+'</p>')}});
$('play').onclick=play;$('first').onclick=()=>jump(0);
$('back').onclick=()=>move(i-1);$('forth').onclick=()=>move(i+1);
$('nextfight').onclick=()=>nextBattle();$('bossJump').onclick=()=>jump(M.start);
$('jump').onchange=ev=>jumpBattle(+ev.target.value);
$('seek').oninput=ev=>move(+ev.target.value);
$('speed').onclick=()=>{
 rate=({1:2,2:4,4:8,8:16,16:0.5,0.5:1})[rate];$('speed').textContent=String(rate).replace('.',',')+'×';
 if(timer){clearTimeout(timer);tick()}
};
$('togglegrid').onclick=()=>{
 const grid=$('squares'),on=grid.getAttribute('visibility')==='hidden';
 for(const el of [grid,$('obstacles')])el.setAttribute('visibility',on?'visible':'hidden');
 $('togglegrid').setAttribute('aria-pressed',String(on));
};
$('trail').onclick=()=>{
 trail=(trail+1)%3;
 $('trail').setAttribute('aria-pressed',String(!!trail));
 $('trail').innerHTML=ico('trail')+['Без пути','Маршрут','Весь путь'][trail];
 displayMap();
};
$('expand').onclick=()=>expandMap(!$('replay').classList.contains('expanded'));
$('help').onclick=showHelp;
$('dialog').onclick=ev=>{if(ev.target===$('dialog'))$('dialog').close()};
$('actPrev').onclick=()=>openAction(act-1);$('actNext').onclick=()=>openAction(act+1);
$('actionJump').onchange=ev=>openAction(+ev.target.value);
$('goEvent').onclick=()=>jump(A[act].event);
document.addEventListener('click',ev=>{
 const el=ev.target.closest('[data-page],[data-panel],[data-unit],[data-enemy],[data-item],[data-time],[data-series],[data-left],[data-review],[data-log],[data-act],[data-roster],[data-tree],[data-formation],a[href^="#"]');
 if(!el)return;
 const d=el.dataset;
 if(el.tagName==='A'){ev.preventDefault();setPage(el.hash.slice(1));return}
 if(d.panel){mode=d.panel;viewHistory(true)}
 if(d.log){logMode=d.log;viewHistory(true)}
 if(d.roster!==undefined)hireInfo();
 if(d.tree!==undefined)treeInfo();
 if(d.formation!==undefined)groupInfo(+d.formation);
 if(d.left!==undefined){
  setPage('codex');$('orderGroups').value='skipped';$('searchGroups').value='';$('fraction').value='0';$('orderGroups').onchange();
 }
 if(d.unit!==undefined)details(+d.unit);
 if(d.enemy!==undefined)enemyDetails(+d.enemy);
 if(d.item!==undefined)itemDetails(+d.item);
 if(d.time!==undefined)jump(+d.time,!!el.closest('#highlights,#breakdown'));
 if(d.act!==undefined)openAction(+d.act);
 if(d.review!==undefined){$('dialog').close();$('breakdown').scrollIntoView()}
 if(d.series!==undefined){chartMode=+d.series;drawChart()}
});
document.addEventListener('keydown',ev=>{
 if($('dialog').open||ev.ctrlKey||ev.altKey||ev.metaKey)return;
 if(ev.code==='Escape'&&$('replay').classList.contains('expanded')){expandMap(false);return}
 if(['INPUT','SELECT','TEXTAREA'].includes(ev.target.tagName))return;
 if(page==='agent'&&['ArrowRight','ArrowLeft'].includes(ev.code)){
  ev.preventDefault();openAction(act+(ev.code==='ArrowRight'?1:-1));return;
 }
 if(page!=='replay')return;
 const fn={ArrowRight:()=>move(i+1),ArrowLeft:()=>move(i-1),ArrowUp:()=>nextBattle(-1),ArrowDown:()=>nextBattle(),Home:()=>jump(0),End:()=>jump(last),Space:play}[ev.code];
 if(fn&&!(ev.code==='Space'&&ev.target.tagName==='BUTTON')){ev.preventDefault();fn()}
});
window.addEventListener('popstate',readHash);
window.addEventListener('resize',drawChart);
document.addEventListener('visibilitychange',()=>{if(document.hidden)stop()});
initMap();highlights();guide();training();readHash();
