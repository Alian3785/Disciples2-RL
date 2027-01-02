// The first four fields and per-opponent, per-slot and map fields follow
// NumberGrid.observation. CUDA slots for enemies are compact: restore their
// formation before emitting a target index, stats or queue priority.
D void coordinates(float *x,int tile) {
    x[0]=(tile/SALT_SIZE)/float(SALT_SIZE-1);
    x[1]=(tile%SALT_SIZE)/float(SALT_SIZE-1);
}
D bool revealed(const Session &f,int tile) {
    return unsigned(tile)<NCELLS &&
        (f.chart[2*(tile/SALT_SIZE)+(tile%SALT_SIZE)/64]&flag64(tile%SALT_SIZE%64));
}

#ifndef LEGIONS_SAGA
D void discover(Session &f,int tile,int radius) {
    int y=tile/SALT_SIZE,x=tile%SALT_SIZE;
    for(int row=max(1,y-radius);row<=min(SALT_SIZE-2,y+radius);row++) {
        int d=radius-int(radius && abs(row-y)==radius);
        int l=max(1,x-d),h=min(SALT_SIZE-2,x+d);
        if(h<l) continue;
        int offset=2*row;
        if(l<64) f.chart[offset]|=(~0ull<<l)&(~0ull>>(63-min(63,h)));
        if(h>=64) f.chart[offset+1]|=(~0ull<<max(0,l-64))&(~0ull>>(127-h));
    }
}
#endif

__device__ __noinline__ void visibility(Session &f,const Episode &ep,const Party &p) {
#ifdef LEGIONS_SAGA
    int towns=ep.posts;
    #pragma unroll 1
    for(int j=0;j<2*SALT_SIZE;j++) f.chart[j]=ep.chart[j];
#else
    int towns=ep.captured;
    if(f.last_day<0) discover(f,HOME,6);
    if(f.last_pos!=ep.pos || f.last_sight!=p.sight()) discover(f,ep.pos,p.sight());
    if(f.last_towns!=towns)
        for(int i=0;i<N_TOWNS;i++) if(ep.owned(i)) discover(f,city_gate[i],5);
#endif
    f.last_pos=ep.pos;f.last_sight=p.sight();
    if(f.last_day!=ep.nights || f.last_towns!=towns) {
        f.surface=ep.land;
        f.last_day=ep.nights;f.last_towns=towns;
    }
}

D void map_cell(float *out,const Session &f,int t) {
    if(revealed(f,t)) {
        int owner=f.surface.owner(t);
        out[O_GRID+t]=(1+profile_ground[t]+8*min(2,owner))*(1.f/24);
    }
}
// The most expensive feature block is independent across tiles.
EXPORT void profile_grid(const Session *states,float *observations) {
    const auto &f=states[blockIdx.x];
    float *out=observations+blockIdx.x*OBS;
    for(int t=threadIdx.x;t<NCELLS;t+=blockDim.x) map_cell(out,f,t);
}

__device__ __noinline__ void world_view(float *out,const Session &f,const Episode &ep) {
    #pragma unroll 1
    for(int g=0;g<CAMPS;g++) {
#ifdef LEGIONS_SAGA
        int tile=ep.at[g];
        if(!ep.exists(g) || ep.side[g]==1 || !revealed(f,tile)) continue;
#else
        if(!ep.remaining.has(g)) continue;
        int tile=ep.location(g);
        if(!revealed(f,tile)) continue;
#endif
        float *x=out+O_ENEMIES+5*profile_opponent[g];
        coordinates(x,tile);
        x[2]=1;
        u64 hp=ep.health(g);
        int n=0,total=0;
        #pragma unroll
        for(int j=0;j<6;j++) {
            int v=lane(hp,j);
            n+=v>0;total+=v;
        }
        x[3]=n/6.f;x[4]=total/float(PROFILE_HP);
        float *wound=out+O_WOUNDS+2*profile_opponent[g];
        int base=0;
        for(int i=0;i<6;i++) base+=lane(enemy_health[g],i);
        wound[0]=max(0,base-total)/float(max(1,base));
        wound[1]=bool(ep.curse(g))/3.f;
    }
    #pragma unroll 1
    for(int i=0;i<N_BAGS;i++) {
#ifdef LEGIONS_SAGA
        int tile=sg_chest[i];
        bool opened=ep.picked[i/32]&(1u<<(i%32));
#else
        int tile=salt_chest[i];
        bool opened=ep.opened&flag64(i);
#endif
        if(!revealed(f,tile)) continue;
        float *x=out+O_CHESTS+PROFILE_CHEST*i;
        for(int j=0;j<PROFILE_CHEST-1;j++) x[j]=profile_chest_info[(PROFILE_CHEST-1)*i+j];
        x[PROFILE_CHEST-1]=!opened;
    }
    for(int i=0;i<SALT_RUINS;i++) {
        if(!revealed(f,profile_ruin_gate[i])) continue;
        float *x=out+O_RUINS+PROFILE_RUIN*i;
        for(int j=0;j<PROFILE_RUIN-1;j++) x[j]=profile_ruin_info[(PROFILE_RUIN-1)*i+j];
#ifdef LEGIONS_SAGA
        x[PROFILE_RUIN-1]=bool(ep.closed&bit(i));
#else
        x[PROFILE_RUIN-1]=!ep.remaining.has(RUIN_FIRST+i);
#endif
    }
    for(int i=0;i<PROFILE_SHOPS;i++) {
        if(revealed(f,profile_shops[i])) coordinates(out+O_SITES+2*i,profile_shops[i]);
    }
    for(int i=0;i<N_TOWNS;i++) {
#ifdef LEGIONS_SAGA
        int id=SG_CAPS+i,tile=sg_fgate[id],owner=ep.owner(id);
        bool goal=PROFILE_GOALS&bit(id);
#else
        int tile=city_gate[i],owner=ep.owned(i)?1:0;
        bool goal=false;
#endif
        if(!revealed(f,tile)) continue;
        float *x=out+O_TOWNS+6*i;
        coordinates(x,tile);x[2]=ep.town_level(i)/5.f;
        x[3]=owner==1;x[4]=owner>1;x[5]=goal;
    }
    for(int i=0;i<PROFILE_MINES;i++) {
        int tile=profile_mines[i];
        if(!revealed(f,tile)) continue;
        float *x=out+O_MINES+5*i;
        coordinates(x,tile);x[2]=profile_kind[i]/5.f;
        x[3]=ep.land.owner(tile)==1;x[4]=.05f;
    }
}

__device__ __noinline__ void local_view(float *out,const Session &f,const Episode &ep,const Party &p) {
    float *x=out+O_TERRAIN;
    for(int i=0;i<25;i++) {
        int y=ep.pos/SALT_SIZE+i/5-2,z=ep.pos%SALT_SIZE+i%5-2,tile=y*SALT_SIZE+z;
        if(unsigned(z)>=SALT_SIZE || !revealed(f,tile)) continue;
        x[i]=travel_terrain[tile]/3.f;
        out[O_LOCAL_LAND+i]=min(2,ep.land.owner(tile))*.5f;
    }
    for(int i=0;i<8;i++) {
        int tile=ep.pos+delta[i];
        if(!revealed(f,tile)) continue;
#ifdef LEGIONS_SAGA
        int cost=sg_stride(p,ep.enchantments,tile);
#else
        int variant=p.alive()?(army[7]?0:(p.forestwalk()?2:1)):5;
        int cost=tile_cost[4*variant+travel_terrain[tile]];
#endif
        x[25+profile_dirs[i]]=cost/12.f;
    }
#ifdef LEGIONS_SAGA
    x[33]=p.flying && p.alive();
#else
    x[33]=bool(army[7]) && p.alive();
#endif
    x[34]=!p.alive();
    #pragma unroll 1
    for(int j=0;j<PROFILE_FORTS;j++) {
        float *g=out+O_GARRISONS+j*29;
#ifdef LEGIONS_SAGA
        int tile=sg_fgate[j],idx=SG_FIELDS+j;
        if(!revealed(f,tile)) continue;
        g[0]=ep.owner(j)==1;g[1]=sg_guard_capacity(ep,j)/6.f;
        g[3]=ep.defending && ep.focus==idx;
        if(!ep.exists(idx)) continue;
        u64 ids=ep.roster(idx),life=ep.health(idx);
        int formation=ep.formation(idx);
#else
        if(!j) {
            g[0]=1;g[1]=1;g[3]=ep.defending;g[4]=ep.pending_fort!=0;
            const auto &def=ep.reserve;
            for(int i=0;i<6;i++) if(def.id(i)) {
                int k=def.id(i);
                g[2]+=unit_size[k]/6.f;
                float *v=g+5+4*i;
                v[0]=profile_unit[k]/float(PROFILE_TYPES+1);
                v[1]=def.life(i)/float(max(1,def.maximum(i)));
                v[2]=unit_size[k]==2;v[3]=unit_level[k]/10.f;
            }
            continue;
        }
        int town=j-1,idx=profile_defender[town];
        if(!revealed(f,city_gate[town])) continue;
        g[0]=ep.owned(town);g[1]=min(6,ep.town_level(town)+1)/6.f;
        if(idx<0 || !ep.remaining.has(idx) || ep.location(idx)!=city_gate[town]) continue;
        u64 ids=enemy_id[idx],life=ep.health(idx);
        int formation=enemy_slot[idx];
#endif
        for(int i=0;i<6;i++) if(int k=lane(ids,i)) {
            int slot=(formation>>(4*i))&15;
            if(slot>=6) continue;
            g[2]+=unit_size[k]/6.f;
            float *v=g+5+4*slot;
            v[0]=profile_unit[k]/float(PROFILE_TYPES+1);
            v[1]=lane(life,i)/float(max(1,int(unit_hp[k])));
            v[2]=unit_size[k]==2;v[3]=unit_level[k]/10.f;
        }
    }
}

__device__ __noinline__ void unit_view(ProfileStep &q,float *out) {
    const Combat *b=q.combat;
    const auto &p=b?*q.fighters:*q.party;
    #pragma unroll 1
    for(int z=0;z<(b?12:6);z++) {
        bool enemy=z>=6;
        int i=z%6;
        int k=enemy?b->enemy(i):(b?b->forms.get(i):p.id(i));
        if(!k) continue;
        int slot=enemy?6+b->slot(i):i;
        if(unsigned(slot)>=12) continue;
        int hp=enemy?b->foes.get(i):p.life(i);
        int cap=enemy?unit_hp[k]:(b?b->capacity(i):p.maximum(i));
        float *x=out+O_UNITS+9*slot;
        x[0]=hp/float(max(1,cap));
        if(b) {
            x[2]=bool((enemy?b->enemy_guard:b->defending)&bit(i));
            x[3]=((enemy?b->enemy_escaped:b->escaped)&bit(i))?1.f:
                 ((enemy?b->routed:b->fleeing)&bit(i))?.5f:0.f;
        }
        x[4]=cap/100.f;
        x[5]=(enemy?b->strength(i):(b?b->hero_attack(i,p):unit_damage[k]))/300.f;
        x[6]=(b && !enemy?b->accuracy(i,p):unit_accuracy[k])/100.f;
        x[7]=(b && !enemy?b->armor(i,p):unit_armor[k])/100.f;
        x[8]=(enemy?b->enemy_speed(i):(b?b->speed(i,p):unit_initiative[k]))/100.f;
        x=out+O_TRAITS+4*slot;
        x[0]=unit_role[k]/4.f;x[1]=(__ffs(unit_source[k]))/9.f;
        x[2]=unit_immune[k]/511.f;x[3]=unit_ward[k]/511.f;
        x=out+O_GROWTH+5*slot;
        x[0]=profile_unit[k]/float(PROFILE_TYPES);
        x[1]=unit_level[k]/100.f;x[2]=unit_exp[k]/1000.f;
        x[3]=unit_threshold[k]/10000.f;x[4]=enemy?0.f:p.exp(i)/float(max(1,int(unit_threshold[k])));
        x=out+O_EFFECTS+18*slot;
        x[0]=unit_size[k]/2.f;
        if(!b) continue;
        x[1]=bool((enemy?b->imp:b->ally_imp)&bit(i));
        int disabled=enemy?(b->stone|b->long_paralysis):(b->paralyzed|b->ally_long);
        x[2]=bool(disabled&bit(i));
        x[3]=bool((enemy?b->foe_weak:b->weak)&bit(i));
        x[4]=bool((enemy?b->foe_slow:b->slow)&bit(i));
        x[5]=bool((enemy?b->summoned:b->conjured)&bit(i));
        x[6]=bool((enemy?b->acted:b->allied_acted)&bit(i));
        x[7]=bool((enemy?b->foe_revived:b->revived_once)&bit(i));
        x[8]=byte(enemy?b->foe_wards:b->ally_wards,i)/511.f;
        const auto &dot=enemy?b->foe_dot:b->ally_dot;
        for(int j=0;j<3;j++) {
            int amount=byte(dot.amounts[j],i);
            x[9+3*j]=amount!=0;
            x[10+3*j]=amount/300.f;
            x[11+3*j]=!amount?0.f:min(9,max(0,q.round-byte(dot.ages[j],i)))/9.f;
        }
    }
    if(q.order) {
        auto &order=*q.order;
        bool pending=false;
        for(int t=0;t<order.count;t++) {
            int who=order.at(t);
            if(who>=12) continue;
            pending|=who==q.actor;
            if(!pending) continue;
            int slot=who<6?who:6+b->slot(who-6);
            if(unsigned(slot)<12)
                out[O_UNITS+slot*9+1]=(order.count-t)/24.f*(t<order.regular?1.f:-1.f);
        }
    }
}

__device__ __noinline__ void observe(ProfileStep &q, float *out,int s,int kind) {
    auto &f=*q.state;
    auto &ep=*q.world;
    auto &p=*q.party;
    visibility(f,ep,p);
    coordinates(out,ep.pos);
    out[2]=(1+ep.victories)/float(PROFILE_ENEMIES+1);
    out[3]=min(1.f,f.score.steps/float(TRAJECTORY));
    world_view(out,f,ep);
    local_view(out,f,ep,p);
    unit_view(q,out);
    float *x=out+O_CONTEXT;
    x[0]=q.combat!=nullptr;
    x[1]=q.combat?(profile_opponent[q.combat->group]+1)/float(PROFILE_GROUPS):0.f;
    x[2]=q.round/75.f;x[3]=max(0,q.actor)/11.f;
    coordinates(x+4,ep.pos);
    x[6]=p.gold/1000.f;x[7]=(*q.mp)/20.f;
    x[8]=ep.temple;x[9]=ep.tower;
    x[10]=p.capacity()/6.f;x[11]=p.load/6.f;x[12]=p.vacant()/6.f;
    x[13]=f.score.peak_load/6.f;x[14]=p.leader/5.f;x[15]=p.alive();
    x[16]=ep.settlement();x[17]=ep.defending;
    x[18]=q.combat && q.combat->is_summon();
    x[19]=p.swaps/3.f;x[20]=p.equipped_today!=0;
    for(int k=0;k<5;k++) x[21+k]=ep.mana[k]/1000.f;
    coordinates(x+26,HOME);x[28]=1; // Warrior
    for(int i=0;i<27;i++) out[O_SKILLS+i]=bool(p.skills&bit(i));
    for(int i=0;i<25;i++) out[O_BUILD+i]=-1;
    for(int i=0;i<PROFILE_BUILDINGS;i++)
        out[O_BUILD+profile_build[i]-18]=(p.built&bit(i))?1:
            (!(SALT_BUILD&bit(i)) || (p.built&conflicts[i]))?-1:0;
    out[O_BUILD+profile_civic[1]-18]=ep.temple;
    out[O_BUILD+profile_civic[2]-18]=ep.tower;
    for(int i=0;i<24;i++) out[O_POTIONS+i]=p.count(i)/10.f;
    for(int i=0;i<6;i++) {
        int flags=p.buffs(i);
        for(int j=0;j<20;j++) out[O_BUFFS+i*20+j]=bool(flags&bit(j));
    }
    for(int i=0;i<SPELL_COUNT;i++) {
        x=out+O_SPELLS+4*i;
        x[0]=bool(ep.learned&bit(i));x[1]=bool(ep.once&bit(i));
        x[2]=bool(ep.twice&bit(i));x[3]=bool(ep.enchantments&bit(i));
    }
    for(int i=0;i<5;i++) out[O_GEAR+i]=p.kit.get(i)/255.f;
    for(int i=0;i<2;i++) out[O_GEAR+5+i]=p.hand(i)/255.f;
#ifdef BATTLE_TOOLS
    for(int i=0;i<N_TOOLS;i++) {
        out[O_ITEM_CHARGES+tool_key[i]*2]+=p.kit.left(i)/5.f;
        out[O_ITEM_CHARGES+tool_key[i]*2+1]+=int(p.hand(0)==i+5)+2*int(p.hand(1)==i+5);
    }
#endif
#ifdef LEGIONS_SAGA
    for(int i=0;i<128;i++) out[O_GEAR+7+i]=bool(p.kit.acquired[i/64]&flag64(i%64));
#else
    for(int i=0;i<24;i++) out[O_GEAR+7+i]=bool(p.kit.data&flag64(40+i));
#endif
    x=out+O_GOAL;
#ifdef SALTY_DUNGEON
    int goal=PROFILE_EXIT;
    if(revealed(f,goal)) {
        coordinates(x,goal);
        x[2]=x[0]-out[0];x[3]=x[1]-out[1];
    }
    x[4]=ep.key;
#endif
    // Native menus that have no NumberGrid equivalent require a context:
    // the critic cannot see the policy's legal-action mask.
    if(kind>=0) out[O_MENU+(kind==NORMAL_MENU?family(s):18+kind)]=1.f;
    out[O_DAY]=(ep.nights+1)/100.f;
}
