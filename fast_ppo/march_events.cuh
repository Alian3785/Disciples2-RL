// Dynamic actors occupy existing March battle slots. A slot can be absent,
// friendly, or hostile. Only hostile slots are goals or zones of control.
#ifdef MARCH_EVENTS
D void event_init(Episode &ep) {
    auto &s=ep.story;
    for(int i=0;i<EV_SIDES;i++) s.relation[i]=ev_relations[i];
#ifdef EVENT_VARIABLES
    for(int i=0;i<EV_VARS;i++) s.vars[i]=ev_initial_vars[i];
#endif
#ifdef EVENT_INVENTORY
    for(int i=0;i<EV_ITEMS;i++) s.items[i]=ev_initial_items[i];
#endif
#ifdef EVENT_STACKS
    #pragma unroll 1
    for(int i=0;i<EV_STACKS;i++) {
        int g=ev_group[i];
        s.pos[i]=ev_initial_active[i]?ev_locations[g]:-1;
        s.owner[i]=ev_initial_owners[i];
        s.order[i]=ev_initial_orders[i];
        s.destination[i]=-1;
        if(s.pos[i]<0 || s.relation[s.owner[i]]>=0) ep.remaining.toggle(g);
    }
#endif
}

D int event_position(const Episode &ep,int g) {
    if(g<0) return ep.pos;
    if(g>=CAMPS) return ep.remaining.has(CITY_FIRST+g-CAMPS)?city_gate[g-CAMPS]:-1;
#ifdef EVENT_STACKS
    if(ev_index[g]>=0) return ep.story.pos[ev_index[g]];
#endif
    if(g>=CITY_FIRST && g<RUIN_FIRST && ep.m[M_guard0+g-CITY_FIRST]) return -1;
    return ep.remaining.has(g)?ev_locations[g]:-1;
}
D bool event_in_zone(const Episode &ep,int g,u32 mask) {
    int pos=event_position(ep,g);
    return pos>=0 && (ev_zones[pos]&mask);
}
D bool event_adjacent(int x,int y) {
    int dy=x/EV_WIDTH-y/EV_WIDTH,dx=x%EV_WIDTH-y%EV_WIDTH;
    return dy>=-1 && dy<=1 && dx>=-1 && dx<=1;
}

D int event_count_item(const Party &p,const Episode &ep,int item) {
    if(item<24) return p.count(item);
#ifdef EVENT_INVENTORY
    if(item<40) return ep.story.items[item-24];
#endif
#ifdef EVENT_EQUIPMENT
    if(item>=40) {
        int key=item-40;
#ifdef BATTLE_TOOLS
        if(ev_gear_is_tool[key]) {
            int n=0;
            #pragma unroll 1
            for(int i=0;i<N_TOOLS;i++) n+=ev_tool_kind[i]==key && p.kit.left(i)>0;
            return n;
        }
#endif
        int sources=ev_gear_valuable[key]?p.valuables:int(p.kit.data>>40);
        int n=0;
        #pragma unroll 1
        for(int i=0;i<EV_SOURCES;i++)
            if(sources&bit(i)) n+=ev_gear_counts[key*EV_SOURCES+i];
        return n;
    }
#endif
    return 0;
}
D void event_item(Party &p,Episode &ep,int item,int delta) {
    if(item<24) {
        int before=p.count(item),after=min(15,max(0,before+delta));
        for(int j=before;j<after;j++) p.receive(item);
        for(int j=before;j>after;j--) p.consume(item);
        if(item<4 && after<before) {
            int left=after;
            for(int h=0;h<2;h++) if(p.hand(h)==item+1 && left--<=0) p.unhand(h);
        }
#ifdef EVENT_POTIONS
        ep.m[EV_GAIN+ev_bottle[item]]+=max(0,after-before);
        ep.m[EV_SPENT+ev_bottle[item]]+=max(0,before-after);
#endif
        ep.m[M_event_potions]+=max(0,after-before);
        ep.m[M_event_lost_items]+=max(0,before-after);
    }
#ifdef EVENT_INVENTORY
    else {
        int &v=ep.story.items[item-24];
        int next=min(65535,max(0,v+delta));
        ep.m[M_event_lost_items]+=max(0,v-next);
        v=next;
    }
#endif
}
D void event_resource(Party &p,Episode &ep,int pool,int q) {
    if(pool==0) {
        ep.credit(p,q);
        ep.m[M_event_gold]+=q;
    } else {
        int &v=ep.mana[pool-1];
        int gain=min(MAX_RESOURCE-v,q);
        v+=gain;
        ep.m[M_event_mana]+=gain;
#ifdef WORLD_MAGIC
        ep.m[M_credited_mana_infernal+pool-1]+=gain;
#endif
    }
}
#if defined(EVENT_STACKS) || defined(EVENT_TELEPORT)
D bool event_free(const Episode &ep,int pos,int skip) {
    if(pos<0 || pos>=NCELLS || !ev_allowed[ep.land.tile(pos)] || pos==ep.pos) return false;
#ifdef EVENT_STACKS
    for(int j=0;j<EV_STACKS;j++) if(j!=skip && ep.story.pos[j]==pos) return false;
#endif
    return true;
}
#endif
#ifdef EVENT_TELEPORT
D void event_teleport(const Party &p,Episode &ep,int pos) {
    if(pos!=ep.pos && (pos==HOME || ep.owned(pos==city_gate[0]?0:(pos==city_gate[1]?1:-1))
                       || event_free(ep,pos,-1))) {
        ep.pos=pos;
        ++ep.m[M_event_moves];
    } else ++ep.m[M_event_blocked];
}
#endif
#ifdef EVENT_STACKS
D void event_stack_trace(const Party &p,Episode &ep,int i) {
    // Movement, ownership and disappearance can also occur between triggers.
    EVENT(52,ev_group[i],ep.story.pos[i],ep.story.owner[i]|(ep.story.order[i]<<8)
                                      |(int(ep.remaining.has(ev_group[i]))<<16));
}
D void event_sync(const Party &p,Episode &ep,int i) {
    auto &s=ep.story;
    int g=ev_group[i];
    bool enemy=s.pos[i]>=0 && s.relation[s.owner[i]]<0;
    if(ep.remaining.has(g)!=enemy) ep.remaining.toggle(g);
    if(!enemy && s.forced==g) s.forced=-1;
    event_stack_trace(p,ep,i);
}
D void event_spawn(const Party &p,Episode &ep,int i) {
    auto &s=ep.story;
    if(s.pos[i]<0) {
        for(int j=0;j<9;j++) {
            int pos=ev_spawn_cells[9*i+j];
            if(pos<0) break;
            if(!event_free(ep,pos,i)) continue;
            s.pos[i]=pos;
            s.owner[i]=ev_initial_owners[i];
            s.order[i]=ev_initial_orders[i];
            s.destination[i]=-1;
#ifdef WORLD_MAGIC
            int g=ev_group[i];
            ep.set_health(g,0);
            ep.cursed[g>>6]&=~flag64(g&63);
#endif
            ++ep.m[M_event_spawns];
            event_sync(p,ep,i);
            return;
        }
    }
    ++ep.m[M_event_blocked];
}
D void event_remove(const Party &p,Episode &ep,int i) {
    if(ep.story.pos[i]<0) return;
    ep.story.pos[i]=-1;
#ifdef WORLD_MAGIC
    int g=ev_group[i];
    ep.set_health(g,0);
    ep.cursed[g>>6]&=~flag64(g&63);
#endif
    ++ep.m[M_event_removed];
    event_sync(p,ep,i);
}
D void event_owner(const Party &p,Episode &ep,int i,int side) {
    if(ep.story.pos[i]<0) return;
    ep.story.owner[i]=side;
    event_sync(p,ep,i);
}
D void event_move(const Party &p,Episode &ep,int i,int to) {
    if(ep.story.pos[i]<0 || !event_free(ep,to,i)) {++ep.m[M_event_blocked];return;}
    if(ep.story.pos[i]==to) return;
#ifdef WORLD_MAGIC
    int g=ev_group[i];
    u64 hp=ep.health(g);
#endif
    ep.story.pos[i]=to;
#ifdef WORLD_MAGIC
    ep.set_health(g,hp);
#endif
    ++ep.m[M_event_moves];
    event_stack_trace(p,ep,i);
}
D void event_beside(const Party &p,Episode &ep,int i) {
    for(int d=0;d<8;d++) {
        int next=ep.pos+delta[d];
        if(event_free(ep,next,i) && event_adjacent(ep.pos,next)) {
            event_move(p,ep,i,next);
            return;
        }
    }
    ++ep.m[M_event_blocked];
}
D void event_force(Episode &ep,int i) {
    int g=ev_group[i];
    if(ep.remaining.has(g) && ep.story.forced<0) ep.story.forced=g;
    else ++ep.m[M_event_blocked];
}
D void event_order(const Party &p,Episode &ep,int i,int order,int dest) {
    if(ep.story.pos[i]<0) return;
    ep.story.order[i]=order;
    ep.story.destination[i]=dest;
    event_stack_trace(p,ep,i);
}
#endif
D void event_relations(const Party &p,Episode &ep,int side) {
#ifdef EVENT_STACKS
    for(int i=0;i<EV_STACKS;i++)
        if(ep.story.owner[i]==side && ep.story.pos[i]>=0) event_sync(p,ep,i);
#endif
}

#ifdef EVENT_MOVEMENT
// A relocated goal uses the current walk graph. Keep the eight real legal
// directions and the same 0/1/2 progress labels as the static compass.
D u32 event_compass(const Episode &ep,int target,u32 view) {
    if(target>=CAMPS || ev_index[target]<0) return view;
    int pos=ep.story.pos[ev_index[target]];
    if(pos<0 || pos==ev_locations[target]) return view;
    int base=ep.land.tile(pos)*NCELLS, at=ep.pos;
    int legal_steps=ev_walk[ep.land.tile(at)], now=ev_hops[base+at];
    int best=256,bearing=0;
    u32 result=0;
    #pragma unroll
    for(int d=0;d<8;d++) if(legal_steps&bit(d)) {
        int distance=ev_hops[base+at+delta[d]];
        if(distance<best) {best=distance;bearing=d;}
        result|=u32(1+(distance>now)-(distance<now))<<(16+2*d);
    }
    #pragma unroll
    for(int d=1;d<8;d++)
        if(legal_steps&bit(rotate_action[8*bearing+d])) result|=bit(d-1);
    return result|(bearing<<13);
}
#endif
#ifdef EVENT_ORDERS
// Stand guards an ordinary contact zone. Guard/defend also initiate a fight
// if adjacent. Process one step per day; a newly spawned force waits a day.
D void event_orders(const Party &p,Episode &ep,Random &r) {
    auto &s=ep.story;
    #pragma unroll 1
    for(int i=0;i<EV_STACKS;i++) {
        int src=s.pos[i],cmd=s.order[i],g=ev_group[i];
        if(src<0 || !cmd) continue;
        bool hostile=ep.remaining.has(g);
        if(hostile && cmd!=EV_MOVE && event_adjacent(src,ep.pos)) {
            if(s.forced<0) event_force(ep,i);
            continue;
        }
        if(cmd==EV_GUARD) continue;
        if(cmd==EV_ROAM) {
            int first_dir=r.range(8);
            for(int j=0;j<8;j++) {
                int d=(first_dir+j)&7, pos=src+delta[d];
                if((ev_walk[ep.land.tile(src)]&bit(d)) && event_free(ep,pos,i)) {
                    event_move(p,ep,i,pos);
                    break;
                }
            }
            continue;
        }
        bool pursuit=cmd==EV_ATTACK || cmd==EV_BERSERK || cmd==EV_NORMAL;
        if(pursuit && !hostile) continue;
        int target=pursuit?ep.pos:s.destination[i];
        if(cmd==EV_DEFEND_STACK) target=event_position(ep,target);
        if(target<0 || target==src) continue;
        if((cmd==EV_DEFEND_STACK || cmd==EV_SECURE_CITY) && event_adjacent(target,src)) continue;
        int base=ep.land.tile(target)*NCELLS;
        int best=ev_hops[base+src],next=-1;
        if(cmd==EV_NORMAL && best>3) continue;
        #pragma unroll 1
        for(int d=0;d<8;d++) {
            int pos=src+delta[d];
            if(!(ev_walk[ep.land.tile(src)]&bit(d)) || !event_free(ep,pos,i)) continue;
            int cost=ev_hops[base+pos];
            if(cost<best) {best=cost; next=pos;}
        }
        if(next>=0) {
            event_move(p,ep,i,next);
            if(cmd==EV_MOVE && next==target) event_order(p,ep,i,EV_STAND,-1);
            if(pursuit && s.forced<0 && event_adjacent(next,ep.pos)) event_force(ep,i);
        }
    }
}
#endif

#ifdef EVENT_HERO_SPELL
D void event_spell_hero(Party &p,Episode &ep,int &mp,int amount,int element) {
    for(int j=0;j<6;j++) if(p.life(j)) {
        int k=p.id(j);
        if(!element) {
            int give=min(amount,p.maximum(j)-p.life(j));
            p.hp.set(j,p.life(j)+give);
            ep.m[M_event_healing]+=give;
        } else if(!((unit_immune[k]|unit_ward[k]|potion_ward(p.buffs(j))|p.wards(j))&element)) {
            int loss=min(amount,p.life(j));
            p.hp.set(j,p.life(j)-loss);
            ep.m[M_event_damage]+=loss;
            ep.m[M_deaths]+=p.life(j)==0;
        }
    }
    mp=min(mp,p.moves());
    if(!p.alive()) p.hands=0;
    if(!p.live()) {ep.lost=1; ep.m[M_event_losses]=1;}
}
#endif
#ifdef EVENT_ENEMY_SPELL
D void victory(int,int,Episode&,Party&,int&,bool);
D void event_spell_enemy(Party &p,Episode &ep,int &mp,int g,int amount,int element) {
    if(!ep.remaining.has(g)) return;
    u64 hp=ep.health(g);
    for(int j=0;j<6;j++) if(lane(hp,j)) {
        int k=lane(enemy_id[g],j);
        if(!element) {
            int give=min(amount,lane(enemy_health[g],j)-lane(hp,j));
            hp=put(hp,j,lane(hp,j)+give,10);
            ep.m[M_event_healing]+=give;
        } else if(!((unit_immune[k]|unit_ward[k])&element)) {
            int loss=min(amount,lane(hp,j));
            hp=put(hp,j,lane(hp,j)-loss,10);
            ep.m[M_event_damage]+=loss;
        }
    }
    ep.set_health(g,hp);
    if(!hp) {
        victory(g,g,ep,p,mp,false);
        ++ep.m[M_event_spell_kills];
    }
    EVENT(53,g,int(!hp),hp);
}
#endif
D void event_trace(const Party &p,Episode &ep,int id,int mp) {
    EVENT(51,id,mp,ep.land.stage);
}
// Large programs can be reached from multiple sites in the world loop.
// Emit them once on CUDA instead of inlining every effect at every call.
#if defined(EVENT_SHARED_CHECK) && defined(__CUDACC__)
__device__ __noinline__
#else
D
#endif
void event_check(Party &p,Episode &ep,Random &r,int &mp,u32 triggers,int old=-1) {
    auto &sc=ep.story;
    if(!(sc.enabled&triggers) || ep.clear || ep.lost || ep.nights>=DAYS) return;
    // Teleports are effects, never an additional entry in this dispatch.
    int day=ep.nights+1, arrival=ep.pos;
    u32 entered=ev_zones[arrival]&~(old<0?0u:ev_zones[old]);
    // MARCH_EVENT_PROGRAM
}
#endif

// The no-event specialization uses exactly the original fixed-site lookups.
D int march_zone(const Episode &ep,int pos) {
    int fixed=zone_at[ep.land.tile(pos)];
#ifdef EVENT_STACKS
    int contact=fixed;
    #pragma unroll 1
    for(int i=0;i<EV_STACKS;i++) {
        int g=ev_group[i],at=ep.story.pos[i];
        if(at<0 || !ep.remaining.has(g)) continue;
        if(at==pos) return g;
        if((contact==255 || (!ep.remaining.has(contact) && contact<CITY_FIRST))
           && event_adjacent(at,pos)) contact=g;
    }
    return contact;
#else
    return fixed;
#endif
}
D int march_site(const Episode &ep,int pos) {
#ifdef EVENT_STACKS
    for(int i=0;i<EV_STACKS;i++)
        if(ep.story.pos[i]==pos && ep.remaining.has(ev_group[i])) return ev_group[i];
#endif
    return site_at[ep.land.tile(pos)];
}
D bool march_defeated(const Episode &ep,int g) {
#ifdef EVENT_STACKS
    if(ev_index[g]>=0) return ep.story.killed(g);
#endif
    return !ep.remaining.has(g);
}
#ifdef EVENT_FOG
D u64 sight_row(int x,int radius) {
    if(radius<0) return 0;
    int left=max(0,x-radius),right=min(EV_WIDTH-1,x+radius);
    return ((1ull<<(right-left+1))-1)<<left;
}
#endif
D void scout(const Party &p,Episode &ep) {
#ifdef EVENT_FOG
    if(!ep.story.hidden || !p.alive()) return;
    int x=ep.pos%EV_WIDTH,y=ep.pos/EV_WIDTH,r=p.sight();
    #pragma unroll 1
    for(int row=max(0,y-r);row<=min(EV_HEIGHT-1,y+r);row++) {
        u64 hidden=ev_fog[row]&~ep.story.scouted[row];
        if(!hidden) continue;
        // The game reveals the square without its four outer corners.
        int d=abs(row-y),w=r-int(d==r);
        u64 view=hidden&sight_row(x,w);
        ep.story.scouted[row]|=view;
        if(r>HERO_SIGHT && view) {
            int usual=d>HERO_SIGHT?-1:HERO_SIGHT-int(d==HERO_SIGHT);
            u64 ordinary=sight_row(x,usual);
            ep.m[M_skill_reveals]+=__popcll(view&~ordinary);
        }
    }
#endif
}
D bool event_visible(const Episode &ep,int g) {
#ifdef EVENT_FOG
    int pos=event_position(ep,g);
    return pos<0 || !(ev_zones[pos]&ep.story.hidden) ||
           (ep.story.scouted[pos/EV_WIDTH]&flag64(pos%EV_WIDTH));
#else
    return true;
#endif
}
D u32 march_targets(const Episode &ep,int j) {
    u32 result=ep.remaining.section(j);
#ifdef EVENT_FOG
    int first_id=j?region_end[j-1]:0;
    for(u32 mask=result;mask;mask&=mask-1) {
        int i=first(mask);
        if(!event_visible(ep,first_id+i)) result&=~(1u<<i);
    }
#endif
    return result;
}
D bool event_pending(const Episode &ep) {
#ifdef EVENT_BATTLES
    return ep.story.forced>=0;
#else
    return false;
#endif
}
D void event_day(Party &p,Episode &ep,Random &r,int &mp) {
#ifdef MARCH_EVENTS
    if(ep.nights>=DAYS || ep.clear || ep.lost) return;
#ifdef EVENT_ORDERS
    if(ep.nights) event_orders(p,ep,r);
#endif
    event_check(p,ep,r,mp,EV_DAY|EV_STATE);
    scout(p,ep);
#endif
}
D void event_changed(Party &p,Episode &ep,Random &r,int &mp,int from=-1) {
#ifdef MARCH_EVENTS
    u32 phases=EV_STATE;
    if(from>=0 && ep.pos!=from && (ep.story.enabled&EV_STEP)) {
#ifdef EVENT_SITE_ENTRY
        phases|=EV_STEP;
#else
        if(ev_zones[ep.pos]&EV_ENTRIES) phases|=EV_STEP;
#endif
    }
    if(phases) event_check(p,ep,r,mp,phases,from);
    scout(p,ep);
#endif
}
