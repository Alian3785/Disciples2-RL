// Port of number_grid_reference_rewards.{world,battle,finish}. Only native
// events are rewarded. No CUDA distance, target-hint or skill shaping.
__device__ void ProfileStep::encounter(const Combat &battle) {
    xp_before=world->m[M_xp];
    for(int i=0;i<6;i++) entry[i]=fighters->id(i);
    if(!live() || battle.is_summon() || battle.garrison) return;
    auto &s=state->score;
    s.event+=.25f+.05f*s.pending;
    s.pending=false;
    ++s.engaged;
#ifdef LEGIONS_SAGA
    int f=battle.group-SG_FIELDS;
    if(unsigned(f)<SG_FORTS && (PROFILE_GOALS&bit(f)) && !(s.city_seen&bit(f))) {
        s.event+=6.f;s.city_seen|=bit(f);
    }
#endif
}

__device__ void ProfileStep::resolve(int result,const Combat &b,const Party &p) {
    if(!live() || result==-2) return;
    auto &s=state->score;
    s.ended=true;
    if(result!=1) {s.event-=.25f;return;}
    if(b.is_summon()) {s.event+=R_MAGIC_KILL;return;}
    ++s.won;
    if(!b.garrison) ++s.personal;
    int g=b.group;
    if(unsigned(g)<CAMPS) {
        u32 &bits=s.paid[g>>5],m=1u<<(g&31);
        s.defeated+=!(bits&m);bits|=m;
    }
    float hp=0.f;
    int n=0,survivors=0;
    for(int i=0;i<6;i++) if(entry[i]) {
        ++n;
        survivors+=p.life(i)>0;
        hp+=min(1.f,p.life(i)/float(max(1,p.maximum(i))));
        if(entry[i]!=p.id(i) && p.id(i)) {
            int lv=unit_level[p.id(i)];
            bool leader=i==p.leader && !b.garrison;
            bool promoted=leader?(lv>=2 && lv<=4):unit_number[entry[i]]!=unit_number[p.id(i)];
            if(promoted) s.event+=3.f+.5f*lv;
        }
    }
    int xp=max(0,world->m[M_xp]-xp_before);
    s.event+=4.5f+.2f*xp/(xp+100.f)+.4f*(survivors+hp)/max(1,n);
}

D int temp_items(const Party &p) {
    int stock=0;
    #pragma unroll 1
    for(int i=0;i<20;i++) if(!(P_PERMANENT&bit(i))) stock+=p.count(i+4);
    return stock;
}

D int picked_bags(const Episode &ep) {
#ifdef LEGIONS_SAGA
    return __popc(ep.picked[0])+__popc(ep.picked[1])+__popc(ep.picked[2]);
#else
    return __popcll(ep.opened);
#endif
}

D int goal_count(const Episode &ep) {
#ifdef LEGIONS_SAGA
    return __popc(PROFILE_GOALS&ep.posts);
#else
    return 0;
#endif
}

D int max_hp_flags(const Party &p) {
    int cap=0;
    for(int i=0;i<6;i++) if(p.id(i)) cap=max(cap,p.maximum(i));
    return (cap>200)+2*(cap>250);
}

D int battle_uses(const Episode &ep) {
    int n=0;
    for(int j=0;j<4;j++) n+=ep.m[M_combat_50+j];
#ifdef BATTLE_TOOLS
    n+=ep.m[M_gear_orbs]+ep.m[M_gear_talisman];
#endif
    return n;
}

__device__ __noinline__ void progress(ProfileStep &q,Episode &ep,Party &p,bool final) {
    auto &f=*q.state;
    auto &s=f.score;
    const bool reset=q.initial;
    int hp=0;
    for(int i=0;i<6;i++) hp+=p.life(i);
    int alive=__popc(p.live()),stock=temp_items(p),bags=picked_bags(ep);
    int towns=goal_count(ep),used=battle_uses(ep);
    int turns=ep.enemy_actions+ep.tactics;
    int flags=max_hp_flags(p);
    bool moved=!reset && s.pos!=ep.pos;
    bool combat=q.combat!=nullptr;
    if(reset) {
        s.previous=-1;s.peak_load=p.load;s.permanent=flags;
        s.hero_level=p.level();s.city_count=towns;
    } else {
        ++s.steps;
        float value=s.event;
        s.event=0;
        if(s.last_action<8) value-=.002f;
        if(moved) {
            unsigned char &at=f.visits[ep.pos];
            bool fresh=!at;
            int collected=max(0,bags-s.loot);
            bool useful=ep.settlement() || profile_service[ep.pos] || collected;
            value+=.01f+(R_NEW+.001f)*fresh+useful*(.05f+.10f*fresh);
            value-=min(.08f,.015f*at)+.03f*(s.previous==ep.pos);
            if(collected) value+=4.f*max(0,stock-s.temporary);
            s.previous=s.pos;
            s.visits_total+=fresh;
            at=min(7,int(at)+1);
        }
        if(s.last_action==43) value-=R_TURN+R_REST*(s.last_mp>0);
        value+=.0025f*max(0,turns-s.last_turns-int(s.ended));
        s.ended=false;
        value+=R_CAST*(ep.m[M_spell_casts]-s.spells);
        value+=__popc(ep.learned&~s.learned);
        value+=.05f*(ep.m[M_sale_count]-s.sales)-.004f*(ep.m[M_swaps]-s.swaps);
        value+=R_EQUIP*(ep.m[M_equipped]+ep.m[M_gear_reserved]>s.equips)+R_USE*(used-s.uses);
        value+=2.f*(s.drinks-s.pickups);
        if(!combat || (!q.combat->is_summon() && !q.combat->garrison)) {
            s.hp_loss+=max(0,s.prev_hp-hp);
            s.deaths+=max(0,s.prev_alive-alive);
            int gain=min(s.hp_loss,ep.m[M_temple_healed]-s.healed);
            int revived=min(s.deaths,ep.m[M_temple_revive]-s.revived);
            value+=.01f*gain+.5f*revived;
            s.hp_loss-=gain;s.deaths-=revived;
            if(ep.m[M_hires]>s.hired && p.load>s.peak_load) {
                value+=12.f;
                s.peak_load=p.load;
            }
        }
        if(!combat) {
            value+=3.f*__popc(flags&~s.permanent);
            s.permanent|=flags;
        }
        value-=R_VACANCY*max(0,p.vacant());
        value+=40.f*(towns-s.city_count)-32.f*(!s.city_count && towns);
#ifdef SALTY_DUNGEON
        if(ep.m[M_dragon_beaten] && !s.tracked) {s.tracked=1;value+=R_TRACKED;}
        if(ep.key && !s.key) {s.key=1;value+=R_KEY;}
#endif
        if(final) {
            if(ep.clear) value+=R_WIN;
            else value+=ep.lost?R_LOST:R_TIMEOUT;
            value+=5.f*s.defeated/PROFILE_ENEMIES;
        }
        s.total+=value;
        q.metrics[PM_REWARD]=value;
    }
    s.last_turns=turns;s.pos=ep.pos;s.last_mp=*q.mp;
    s.temporary=stock;s.loot=bags;s.pickups=s.drinks;
    s.prev_hp=hp;s.prev_alive=alive;
    s.healed=ep.m[M_temple_healed];s.revived=ep.m[M_temple_revive];
    s.sales=ep.m[M_sale_count];s.swaps=ep.m[M_swaps];s.hired=ep.m[M_hires];
    s.spells=ep.m[M_spell_casts];s.learned=ep.learned;
    s.equips=ep.m[M_equipped]+ep.m[M_gear_reserved];s.uses=used;
    s.city_peak=max(s.city_peak,towns);s.city_count=towns;
    s.peak_day=max(s.peak_day,ep.nights+1);
    s.hero_level=max(s.hero_level,p.level());
}
