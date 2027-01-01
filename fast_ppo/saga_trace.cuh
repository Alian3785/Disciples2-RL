// The same device program runs for training and inspection. Only a
// requested replay supplies a trace. All policy decisions have a row,
// including menus that produce no world change or pass on a cast.
    u64 *trace=nullptr;
    int written=0,entry_hurt=0;
    SG_FN void store_row(const Party &p,int event,int a,int b,u64 extra) {
        u64 *x=trace+TRACE_WORDS*written++;
        x[0]=event | (u64(day())<<8) | (u64(pos)<<20) | (u64(moves+tactics+(event==24))<<34);
        x[1]=p.units.lo; x[2]=p.hp.lo; x[3]=p.front_xp; x[4]=p.back_xp;
        x[5]=u32(a)|(u64(u32(b))<<32); x[6]=extra;
        x[7]=(u32(p.identity+1)&65535u)|(u64(p.leader)<<16)|(u64(selected)<<24)|
             (u64(focus+1)<<32)|(u64(versus+1)<<44)|(u64(automatic)<<56)|(u64(defending)<<57);
        x[8]=u32(p.gold)|(u64(p.skills)<<32); x[9]=p.inv;x[10]=p.more;
        x[16]=p.units.hi; x[17]=p.hp.hi;
        x[18]=u32(p.hands)|(u64(u32(p.built))<<32);x[19]=p.kit.data;
        x[24]=p.doses.front; x[25]=p.doses.back;
        x[26]=u32(learned)|(u64(u32(once))<<32);
        x[29]=p.kit.acquired[0];x[30]=p.kit.acquired[1];
        x[31]=p.kit.sold[0];x[32]=p.kit.sold[1];
#ifdef BATTLE_TOOLS
        for(int i=0;i<(N_TOOLS+7)/8;i++) x[33+i]=p.kit.charges[i];
#endif
        x[41]=u32(fired)|(u64(u32(enabled))<<32);
        x[42]=mana[0]|(u64(mana[1])<<16)|(u64(mana[2])<<32)|(u64(mana[3])<<48);
        x[43]=mana[4]|(u64(temple)<<16)|(u64(tower)<<17)|(u64(stage)<<18)|
              (u64(p.quest)<<20)|(u64(terminal)<<24)|(u64(u32(levels))<<32);
        x[44]=bar_at+1|(u64(bar_hp)<<16)|(u64(bar_mp)<<32);
        x[45]=u32(picked[0])|(u64(picked[1])<<32);x[46]=picked[2]|(u64(closed)<<32);
        u64 forts=0,rods=0;
        for(int i=0;i<SG_FORTS;i++) forts|=u64(owner(i))<<(4*i);
        x[47]=forts;
        for(int i=0;i<SALT_MINES;i++) {
            if(i==16) {x[48]=rods;rods=0;}
            rods|=u64(land.rod_side[i])<<((i&15)*4);
        }
        x[SALT_MINES>16?49:48]=rods;
        #pragma unroll 1
        for(int i=0;i<SG_PARTIES;i++) {
            int g=sg_control[i];
            x[50+i]=u32(at[g]+1)|(u64(mp[i])<<16)|(u64(side[g])<<32)|
                    (u64(heroes[i].level())<<40)|(u64(heroes[i].sight())<<48);
        }
        x[56]=u32(rest_mask)|(u64(victories)<<32);
        x[57]=u32(m[M_quest_city_peak])|(u64(m[M_explored])<<32);
        x[58]=p.kit.pending;
        if(((event>=60 && event<=69) || event==89) && unsigned(a)<CAMPS) {
            x[59]=u32(at[a]+1)|(u64(side[a])<<16)|(u64(order[a])<<24)|
                  (u64(u32(target[a]+1))<<32);
            x[60]=troops[a];x[61]=life[a];x[62]=u32(formation_bits[a])|(u64(still(a))<<32);
        }
        if(event==0 || event==7 || event==17 || event==64 || event==48 || event==82) {
            for(int j=0;j<SG_FORTS;j++) x[63+j]=land.progress.cursor[j];
            for(int w=0;w<2;w++) {
                u64 mines=0;
                for(int j=16*w;j<min(16*w+16,SALT_MINES);j++)
                    mines|=u64(land.mine(j))<<((j&15)*4);
                x[78+w]=mines;
            }
        }
        x[80]=u32(m[M_duke_kills])|(u64(m[M_beth_kills])<<32);
        x[81]=u32(m[M_ai_battles])|(u64(m[M_rod_income])<<32);
        x[82]=u32(m[M_spell_casts])|(u64(m[M_guard_wins])<<32);
        x[83]=u32(m[M_city_captures])|(u64(m[M_first_join])<<32);
        x[84]=u32(m[M_key_found])|(u64(m[M_opened_pass])<<32);
        x[85]=u32(m[M_side_losses])|(u64(m[M_baroness_dead])<<32);
        x[86]=u32(clear)|(u64(lost)<<32);x[87]=p.load|(u64(p.capacity())<<16);
    }
    D void record(const Party &p,int event,int a=0,int b=0,u64 extra=0) {
        if(trace && written<MARCH_TRACE_LIMIT) store_row(p,event,a,b,extra);
    }
    D void record_choice(int s,int a) {record(heroes[selected],24,s,a);}
    D void note(int event,int a=0,int b=0,u64 extra=0) {record(heroes[selected],event,a,b,extra);}
