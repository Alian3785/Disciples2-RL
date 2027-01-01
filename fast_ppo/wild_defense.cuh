// S143. A contextual decision uses the ordinary action mask, critic and
// PPO transition. Only already active orders are observable. The ETA assumes
// the march is uninterrupted: the party can still intercept the attackers.
D u32 fort_pack(int x,int y,int z,int w) {
    return u32(min(x,255))|(u32(min(y,255))<<8)|(u32(min(z,255))<<16)|(u32(min(w,255))<<24);
}
D int fort_fraction(int value,int full) {
    return 255*value/max(1,full);
}
D float4 fort_features(u32 packed) {
    return make_float4(float(packed&255)/255.f,float((packed>>8)&255)/255.f,
                       float((packed>>16)&255)/255.f,float(packed>>24)/255.f);
}
D float4 fort_candidate(const NavTrial &t,int a) {
    return fort_features(a>=1 && a<=6?t.options[a+2]:0);
}
D float fort_logit(int bank,const NavTrial &t,int a) {
    return nav_dot(nav_w(bank,a),fort_features(t.party))
          +nav_dot(nav_w(bank,9+a),fort_features(t.options[0]))
          +nav_dot(nav_w(bank,18+a),fort_features(t.options[1]))
          +nav_dot(nav_w(bank,27),fort_candidate(t,a));
}

// An actual interception always describes its own target. In the management
// menus, select the closest incoming army in turns, then in cells.
D int fort_incoming(const Episode &ep,int site,int attacker,int &eta) {
    if(site==N_TOWNS && attacker>=0) {eta=1;return attacker;}
    int gate=site==N_TOWNS?HOME:city_gate[site],g=-1,best=256;
    eta=255;
    #pragma unroll 1
    for(u64 bits=ep.moving&ep.orders&~(ep.pending|ep.pending_fort);bits;bits&=bits-1) {
        int i=wild_first(bits);
        if(ep.destination[i]!=gate) continue;
        int pos=ep.mobile[i];
        int days=wild_eta[(site*WILD_SPEEDS+wild_speed[i])*NCELLS+pos];
        if(days==255 || days>eta) continue;
        int dist=salt_dist(gate,pos);
        if(days<eta || dist<best) {eta=days;best=dist;g=salt_mover[i];}
    }
    return g;
}

__device__ __noinline__ void fort_describe(NavTrial &t,const Party &p,const Episode &ep,
                                            int site,int attacker,int kind) {
    const Party &def=ep.defenders[site];
    int total=0,maximum=0,levels=0,slots=0,guardian=0;
    #pragma unroll
    for(int j=0;j<6;++j) {
        int k=def.id(j);
        if(k) {
            total+=def.life(j); maximum+=def.maximum(j);
            if(def.life(j)) {
                levels+=unit_level[k]*unit_size[k];
                slots+=unit_size[k];
            }
            if(site==N_TOWNS && j==SALT_SLOT)
                guardian=fort_fraction(def.life(j),def.maximum(j));
        }
        // Slot context follows the selected operation, including the
        // troop offered by the Duke, not the unit occupying the same cell.
        int unit=0,hp=0,cap=0;
        if(kind==1 && j<5) {
            unit=offer[j];hp=cap=unit_hp[unit];
        } else if(kind>=2) {
            const Party &src=kind==3?p:def;
            unit=src.id(j);
            if(unit) {hp=src.life(j);cap=src.maximum(j);}
        }
        t.options[3+j]=unit?fort_pack(fort_fraction(hp,cap),16*unit_level[unit],
                                      64*unit_size[unit],64*unit_role[unit]):0;
    }
    t.party=fort_pack(guardian,fort_fraction(total,maximum),4*levels,42*slots);
    int eta=0,g=fort_incoming(ep,site,attacker,eta);
    t.options[0]=t.options[1]=0;
    t.options[2]=fort_pack(g+1,eta,site,kind);
    if(g<0) return;
    u64 hp=ep.health(g);
    int power=0,life=0,full=0,melee=0,ranged=0,area=0,support=0;
    #pragma unroll
    for(int j=0;j<6;++j) {
        int k=lane(enemy_id[g],j),now=lane(hp,j);
        full+=lane(enemy_health[g],j);
        if(!k || !now) continue;
        life+=now;
        power+=unit_level[k]*unit_size[k];
        int role=unit_role[k];
        melee+=role==0;ranged+=role==1;area+=role==2;support+=role==3;
    }
    // Proximity has a distinct representation for no incoming threat.
    t.options[0]=fort_pack(4*power,fort_fraction(life,full),(life+7)/8,255/max(1,eta));
    t.options[1]=fort_pack(42*melee,42*ranged,42*area,42*support);
}

template<bool learn>
D int context_draw(Agent &agent,Random &r,Episode &ep,int s,int cost,NavTrial &t);

template<bool learn>
D int fort_choice(Agent &agent,Random &r,Episode &ep,const Party &p,int s,int cost,
                  int site,int attacker,int kind) {
#ifdef WILD_GUIDE
    agent.site=site;
    agent.attacker=attacker;
    agent.service=kind;
    ++ep.m[M_fort_choices];
    return choice<learn>(agent,r,ep,s,cost);
#endif // WILD_GUIDE
    if(!nav_weights || agent.evaluation==2) return choice<learn>(agent,r,ep,s,cost);
    NavTrial t;
    fort_describe(t,p,ep,site,attacker,kind);
    ++ep.m[M_fort_choices];
    if(t.options[2]&255) {
        ++ep.m[M_fort_alerts];
        ep.m[M_fort_early_alerts]+=((t.options[2]>>8)&255)>1;
    }
    return context_draw<learn>(agent,r,ep,s,cost,t);
}
