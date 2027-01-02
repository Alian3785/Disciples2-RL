// S106 policy. It observes the current stack, legal menus and charted opponents.
// A genome contains fixed map waypoints and thresholds, never a sequence of RNG outcomes.
constexpr int PRINCE_GENES=96;
constexpr int PRINCE_STATS=66;
constexpr int PRINCE_ROUTE=32;
D int prince_distance(const Episode &ep,int tile,int goal) {
    return ep.dist(goal,tile);
}

__device__ __noinline__ int WildAgent::suggest(int s,int mask) {
    const Episode &ep=*world;
    const Party &p=ep.heroes[ep.selected];
    const int *x=greedy;
    int a=-1;
    if(s>=2048 && s<4096) {
        if(x[8]>=12 && (mask&4)) return 2;
        if(mask&1) return 0;
        if((mask&2) && x[31]) return 1;
        return mask&64?6:first(mask);
    }
    if(s<2048) return direction;
    if(s>=GOAL_ID && s<LANDMARK_ID) {
        int day=ep.day(),from=ep.pos;
        if(x[8]>=12 && ep.selected<2) {
            if(!(mask&256)) return 0;
            int dest=-1;
            if(ep.selected==1) {
                if(x[8]>=14 && day<=x[16]) return 0;
                bool joined=ep.control(sg_control[2]);
                const int escort[]={16*98+20,17*98+25,19*98+29,27*98+36,45*98+44,57*98+64,
                                    76*98+66,77*98+60,80*98+63,83*98+66};
                if(x[8]>=13 && joined && (ep.learned&0x1d0000)==0x1d0000) return 0;
                if(joined) {
                    if((ep.learned&0x1d0000)==0x1d0000) return 0;
                    dest=76*98+66;
                } else if(x[8]>=17 && x[30]>=8) {
                    const int detour[]={16*98+20,17*98+25,19*98+29,27*98+36,40*98+39,45*98+44,
                        43*98+46,31*98+57,37*98+56,45*98+64,56*98+65,57*98+64,
                        76*98+66,77*98+60,80*98+63,83*98+66};
                    while(veteran<16 && (from==detour[veteran] || ep.dist(detour[veteran],from)==255 ||
                        (x[30]==9 && veteran==7))) ++veteran;
                    if(veteran>=16) return 0;
                    dest=detour[veteran];
                } else if(x[8]>=16 && x[30]>=6) {
                    const int detour[]={16*98+20,17*98+25,19*98+29,27*98+36,45*98+44,
                        43*98+46,44*98+50,46*98+54,44*98+56,40*98+55,45*98+64,56*98+65,57*98+64,
                        76*98+66,77*98+60,80*98+63,83*98+66};
                    while(veteran<17 && (from==detour[veteran] || ep.dist(detour[veteran],from)==255 ||
                        (x[30]==7 && veteran>=8 && veteran<=11))) ++veteran;
                    if(veteran>=17) return 0;
                    dest=detour[veteran];
                } else if(x[8]>=14 && x[30]>=4) {
                    const int detour[]={16*98+20,17*98+25,20*98+29,25*98+37,
                        x[30]==4?35*98+37:36*98+41, 39*98+44,44*98+50,46*98+54,46*98+63,56*98+65,
                        76*98+66,76*98+61,79*98+63,80*98+63};
                    while(veteran<14 && (from==detour[veteran] || ep.dist(detour[veteran],from)==255)) ++veteran;
                    if(veteran>=14) return 0;
                    dest=detour[veteran];
                } else if(x[8]>=13 && x[30]>=2) {
                    const int detour[]={16*98+20,17*98+25,20*98+29,25*98+37,34*98+37,37*98+37,47*98+46,
                           x[30]==2?57*98+64:48*98+54,x[30]==2?62*98+68:46*98+63,x[30]==2?64*98+66:56*98+65,
                           76*98+66,76*98+61,79*98+63,80*98+63};
                    while(veteran<14 && from==detour[veteran]) ++veteran;
                    if(veteran>=14) return 0;
                    dest=detour[veteran];
                } else {
                    while(veteran<10 && (from==escort[veteran] ||
                         (veteran==6 && (x[30]&1)))) ++veteran;
                    if(veteran>=10) return 0;
                    if(x[8]>=13 && veteran==6 && (x[9]&2)) {
                        if(from==62*98+70) mp=1;
                        if(!mp) dest=62*98+70;
                    }
                    if(dest<0) dest=escort[veteran];
                }
            } else if(x[8]>=19 && day>=7 && !waypoint &&
                      (!ep.control(sg_control[1]) || day>24 || traded>=20)) {
                if(ep.control(sg_control[2]) || day>54) return 0;
                // The Duke can complete the alliance if the envoy was killed.
                if(traded<20) traded=20;
                const int reserve[]={12*98+20,17*98+25,19*98+30,25*98+33,27*98+36,
                    40*98+39,45*98+44,46*98+54,46*98+63,56*98+65,76*98+66,77*98+60,80*98+63,83*98+66};
                while(traded<34 && from==reserve[traded-20]) ++traded;
                if(traded>=34 || ep.mp[0]<2) return 0;
                dest=reserve[traded-20];
            } else if(x[8]>=16 && x[31]>=5) {
                if(traded>=20) return 0;
                bool west=x[31]>=8;
                if(day>23) return 0;
                const int corner[]={98+14,2*98+12,98+21,98+25,18*98+1,98+10,98+13,98+23};
                int shelter=x[8]>=24?(x[8]-24)%8:0;
                const int east[]={12*98+20,17*98+25,19*98+30,25*98+33,19*98+30,16*98+27,15*98+27,
                    shelter==4?10*98+22:shelter==5?3*98+14:(shelter==2||shelter==3||shelter==7)?4*98+20:corner[shelter],
                    shelter==4?15*98+16:shelter==5?6*98+11:(shelter==3||shelter==7)?98+23:corner[shelter],
                    shelter==5?3*98+8:corner[shelter],corner[shelter]};
                const int path[]={24*98+8,39*98+18,20*98+11,4*98+13,98+14};
                const int homeward[]={12*98+20,17*98+25,19*98+30,25*98+33,19*98+30,17*98+25,12*98+20,HOME};
                const int *route=(x[7]&16384)?homeward:west?path:east;
                int len=(x[7]&16384)?8:west?5:(x[8]>=24?11:8);
                if(x[31]==6 && day<=1) return 0;
                if(x[31]==7 && day<=2) return 0;
                if(x[31]==9 && day<=3) return 0;
                while(traded<len && from==route[traded]) ++traded;
                if(traded>=len) return 0;
                dest=route[traded];
                if(ep.mp[0]<2) return 0;
                if(x[8]>=17 && ep.settlement() && p.live()!=p.occupied() && day<10) return 0;
                if(x[8]>=17 && traded==(west?1:3) && ep.dist(dest,from)==1 &&
                    (ep.owner(sg_fort[dest]-1)==1 || !ep.exists(SG_FIELDS+sg_fort[dest]-1))) {
                    // Enter a cleared town even when a party member has fallen.
                } else if((traded<=(west?1:3)) && (p.live()!=p.occupied() || p.life(p.leader)<90)) {
                    if(p.live()!=p.occupied()) traded=west?2:4;
                    return 0;
                }
            } else if(x[8]>=14) {
                if(!x[31] || day>7) return 0;
                if(from==22*98+9) traded=1;
                dest=x[31]==1?98+14:x[31]==2?(traded?18*98+1:22*98+9):x[31]==3?3*98+17:7*98+17;
            } else {
                if(x[8]>=13 || !x[31] || day>19) return 0;
                bool west=(x[31]&1);
                int target=west?39*98+18:25*98+33;
                if(from==target || ep.owner(sg_fort[target]-1)==1) return 0;
                const int via[]={24*98+8,16*98+20,17*98+25,19*98+29};
                int route=west?1:3;
                while(traded<route && from==via[traded+(!west)]) ++traded;
                dest=traded<route?via[traded+(!west)]:target;
            }
            if(dest==from || ep.dist(dest,from)==255) return 0;
            if(x[8]>=13 && ep.selected==1 && ep.mp[1]<2) return 0;
            if(x[8]>=14 && ep.selected==1 && ep.mp[1]<=x[12]) return 0;
            int dirs=sg_direct(ep,p,ep.mp[ep.selected]),best=100000,pick=-1;
            for(int q=dirs;q;q&=q-1) {
                int d=first(q),tile=from+delta[d],foe=sg_danger(ep,tile);
                int value=ep.dist(dest,tile)*40+sg_stride(p,ep.enchantments,tile)*2;
                if(x[8]>=13 && ep.selected==1 && veteran==5 && (x[9]&1) && tile/98>49 && tile%98<56) value+=45;
                if(foe>=0 && ep.visible(foe) && ep.at[foe]!=dest) value+=x[4];
                if(x[8]>=18 && !ep.selected && x[31]>=5 && tile==dest) value-=150;
                if(x[8]>=16 && !ep.selected && x[31]>=5 && foe>=0 && ep.visible(foe) && ep.at[foe]!=dest) value+=16;
                if(x[8]>=17 && !ep.selected && x[31]>=5 && foe>=0 && ep.visible(foe) && ep.at[foe]==dest) value-=100;
                if(x[8]==23 && !ep.selected && traded>=20 && foe>=0 && ep.visible(foe)) value+=90;
                if(x[8]>=14 && ep.selected==1 && tile==service && x[15]) value+=70;
                if(x[8]>=18 && ep.selected==1 && x[9]>=2) {
                    int threat=999;
                    if(ep.visible(149)) threat=sg_gap(tile,ep.at[149]);
                    if(ep.visible(12)) threat=min(threat,sg_gap(tile,ep.at[12]));
                    if(threat<6 && (ep.mp[1]<7 || x[9]==3)) value+=min(7,6-threat)*52;
                }
                if(x[8]>=15 && ep.selected==1) {
                    const int threats[]={12,149,113,33};
                    for(int i=0;i<4;i++) {
                        int g=threats[i];
                        if(!ep.visible(g)) continue;
                        int gap=sg_gap(tile,ep.at[g]);
                        if(gap<3) value+=(3-gap)*x[5];
                        if(foe==g) value+=140;
                        if(x[14] && gap<=5 && ep.mp[1]<5) value+=x[14]*(6-gap);
                    }
                }
                if(value<best) {best=value;pick=d;}
            }
            if(pick<0) return 0;
            if(x[8]>=13 && ep.selected==1 && ep.mp[1]<5 && best>=ep.dist(dest,from)*40) return 0;
            if(x[8]>=14 && ep.selected==1) service=from;
            direction=pick;return 8;
        }
        if(x[8]<12 && ep.selected) {
            if(ep.selected!=1 || !x[31] || !(mask&256)) return 0;
            bool west=(x[31]&1);
            int target=west?39*98+18:25*98+33;
            if(from==target || ep.owner(sg_fort[target]-1)==1 || day>=20) return 0;
            const int via[]={24*98+8,16*98+20,17*98+25,19*98+29};
            int route=west?1:3;
            while(veteran<route && from==via[veteran+(!west)]) ++veteran;
            if(veteran<route && x[31]<=2) target=via[veteran+(!west)];
            int dirs=sg_direct(ep,p,ep.mp[1]),best=100000,pick=-1;
            for(int q=dirs;q;q&=q-1) {
                int d=first(q),tile=from+delta[d],foe=sg_danger(ep,tile);
                int value=ep.dist(target,tile)*40+sg_stride(p,ep.enchantments,tile);
                if(foe>=0 && ep.visible(foe) && ep.at[foe]!=target) value+=33;
                if(value<best) {best=value;pick=d;}
            }
            if(pick<0) return 0;
            direction=pick;return 8;
        }
        int worst=100;
        for(int j=0;j<6;j++) if(p.life(j) && (x[8]<12 || j==p.leader)) worst=min(worst,100*p.life(j)/max(1,p.maximum(j)));
        if(from==HOME && day<=x[16]) return 0;
        if(from==HOME && !p.alive()) return 0;
        if(from==HOME && !p.load && day<=15) return 0;
        bool boss=ep.visible(SG_OBJECTIVE);
        bool rush=day>=x[19] || boss;
        if(!rush && worst<x[17] && !ep.settlement()) return 0;
        if(!rush && worst<x[18] && ep.settlement()) return 0;
        if(from==HOME && day<10 && p.load<3 && x[8]!=0) return 0;
        int goal=-1;
        if(boss) {
            goal=ep.at[SG_OBJECTIVE];
            last_foe=SG_OBJECTIVE;
        } else if(!rush) {
            // Recover at the capital if a fighter died close to home.
            if(x[8]<12 && p.live()!=p.occupied() && x[20]>0 && ep.temple) {
                if(ep.settlement()) return 0;
                int near=ep.dist(HOME,from),town=HOME;
                for(int i=0;i<N_TOWNS;i++) if(ep.owned(i)) {
                    int t=sg_fgate[SG_CAPS+i],d=ep.dist(t,from);
                    if(d<near) {near=d;town=t;}
                }
                if(near<=x[20]) goal=town;
            }
            if(goal<0) {
                #pragma unroll 1
                while(waypoint<PRINCE_GENES-PRINCE_ROUTE) {
                    int target=x[PRINCE_ROUTE+waypoint];
                    if(target<0) break;
                    // 0..9603: visit the actual tile, 10000+: clear a known
                    // stationary camp, 20000+: allow one tile of tolerance.
                    int tile=target%10000,d=ep.dist(tile,from);
                    if(target>=40000) {
                        if(ep.exists(RUIN_FIRST+1)) {
                            if(ep.visible(RUIN_FIRST+1) && (mask&16) && sg_gap(from,tile)<=3) return 4;
                            if(d && d<255) {goal=tile;break;}
                        }
                    } else if(target>=30000) {
                        if(day<tile) return 0;
                    } else if(target>=20000) {
                        if(d>1 && d<255) {goal=tile;break;}
                    } else if(target>=10000) {
                        if(d && d<255 && (!ep.sees(tile) || ep.ahead(tile,1)>=0)) {goal=tile;break;}
                    } else if(d && d<255) {goal=tile;break;}
                    ++waypoint;
                }
            }
        }
        if(goal<0) {
            // Rendezvous on the road to the rift, then approach the
            // demon's starting area or the rift according to the genome.
            goal=x[21];
            if(day>=x[23]) goal=x[22];
            if(day>=x[25]) goal=x[24];
            if(goal<0 || goal==from || ep.dist(goal,from)==255) return 0;
        }
        if(!boss && goal!=HOME && day<x[19] && x[26]>0 && worst>=x[17]) {
            int best=999,extra=-1;
            for(int w=0;w<SG_WORDS;w++) {
                for(u64 bits=ep.visible_candidates(w);bits;bits&=bits-1) {
                    int g=64*w+__ffsll(bits)-1;
                    if(g>=SG_FIELDS || !ep.hostile(g,1) || !ep.visible(g)) continue;
                    int tile=ep.at[g],d=ep.dist(tile,from);
                    if(d>x[26] || !d || sg_exp_value(ep,g)<x[27]) continue;
                    int cost=d*4+ep.dist(goal,tile);
                    if(cost<best) {best=cost;extra=tile;}
                }
            }
            if(extra>=0) goal=extra;
        }
        // Select the ordinary single-step submenu. Static distances are
        // reusable map knowledge. Every actual step must be scouted and legal.
        if(!(mask&256)) return 0;
        int dirs=sg_direct(ep,p,ep.mp[ep.selected]);
        if(!dirs) return 0;
        int pick=-1,best=999999,standard=sg_next_step(ep,goal,from,false);
        for(int q=dirs;q;q&=q-1) {
            int d=first(q),tile=from+delta[d];
            int value=ep.dist(goal,tile)*40+sg_stride(p,ep.enchantments,tile)*2+(d!=standard);
            if(tile==stop) value+=48;
            if(x[8]>=24 && !boss && day>=30 && day<76 && x[2]>0) {
                if(ep.visible(33) && sg_gap(tile,ep.at[33])<2) value+=x[2];
                if(ep.visible(82) && sg_gap(tile,ep.at[82])<2) value+=x[2];
            }
            if(x[8]>=21 && !boss && day<76) {
                if(ep.visible(12)) {
                    int gap=sg_gap(tile,ep.at[12]);
                    if(gap<3) value+=(3-gap)*110;
                }
                if(((x[8]>=22 && x[8]<24) || (x[8]>=24 && x[1]>0)) && day>=30) {
                    const int mobile[]={33,82,34};
                    for(int i=0;i<3;i++) if(ep.visible(mobile[i])) {
                        int gap=sg_gap(tile,ep.at[mobile[i]]);
                        if(gap<2) value+=(2-gap)*60;
                    }
                }
            }
            if(x[8]==20 && !boss && day>=30 && day<73) {
                const int rivals[]={33,82,34};
                for(int i=0;i<3;i++) {
                    int h=rivals[i];
                    if(!ep.visible(h)) continue;
                    int gap=sg_gap(tile,ep.at[h]);
                    if(gap<3) value+=(3-gap)*75;
                    if(gap<=5 && ep.mp[2]<6) value+=x[27]*(6-gap);
                }
            }
            if(x[8]>=15 && !boss && ep.visible(113)) {
                int gap=sg_gap(tile,ep.at[113]);
                if(gap<3) value+=(3-gap)*120;
                if(gap<=5 && ep.mp[2]<6) value+=x[27]*(6-gap);
            }
            if((x[7]&65536) && !boss && day<45 && ep.visible(82)) {
                int gap=sg_gap(tile,ep.at[82]);
                if(gap<=2) value+=320;
                if(gap<5) value+=64*(5-gap);
                if(ep.mp[2]<7 && gap<=6) value+=95*(7-gap);
            }
            if((x[7]&4096) && !boss && day<77) {
                // Leave room to turn around before the last move of the day.
                const int threats[]={12,82,33,34,113,55,1};
                for(int j=0;j<7;j++) if(ep.visible(threats[j])) {
                    int gap=sg_gap(tile,ep.at[threats[j]]);
                    if(gap<=1) value+=400;
                    if(gap<4) value+=28*(4-gap);
                    if(ep.mp[2]<6 && gap<=5) value+=80*(6-gap);
                }
            }
            int g=sg_danger(ep,tile);
            if(g>=0 && ep.visible(g) && ep.at[g]!=goal) {
                value+=x[28];
                if(x[8]>=15 && g<SG_FIELDS && (g==113 || g==55 || (x[8]>=21 && g==12))) value+=230;
                if(x[8]>=14 && g<SG_FIELDS && !boss) {
                    int risk=0;
                    for(int i=0;i<6;i++) if(lane(ep.health(g),i)) {
                        int k=lane(ep.roster(g),i);
                        risk+=immune_to(k,p.id(p.leader)) || unit_damage[k]>=95;
                    }
                    if(risk) value+=x[20];
                }
                if(g>=SG_FIELDS && g<SG_FIELDS+SG_CAPS) value+=500;
            }
            if(value<best) {pick=d;best=value;}
        }
        if(pick<0) return 0;
        if((x[7]&262144) && !boss && day<45 && ep.visible(82) &&
            sg_gap(from,ep.at[82])<=5 && ep.mp[2]>=3) {
            int far=sg_gap(from,ep.at[82]);
            for(int q=dirs;q;q&=q-1) {
                int d=first(q),tile=from+delta[d],gap=sg_gap(tile,ep.at[82]);
                if(gap>far && sg_danger(ep,tile)<0) {pick=d;far=gap;}
            }
        }
        if((x[7]&8192) && !boss && day<76 && ep.visible(113) &&
            sg_gap(from,ep.at[113])<6 && ep.mp[2]>=3) {
            // Evade the undead group while it is in sight, even if the
            // next move would lead away from the waypoint.
            int far=sg_gap(from,ep.at[113]);
            for(int q=dirs;q;q&=q-1) {
                int d=first(q),tile=from+delta[d];
                int gap=sg_gap(tile,ep.at[113]);
                if(gap>far && sg_danger(ep,tile)<0) {pick=d;far=gap;}
            }
        }
        if(x[8]>=15 && !boss && best>=ep.dist(goal,from)*40+100 && ep.mp[2]<7 && !(x[7]&8192)) return 0;
        if(x[8]>=13 && !boss && ep.mp[2]<3 && day<75 && best>=ep.dist(goal,from)*40) return 0;
        direction=pick;stop=from;
        return 8;
    }
    bool combat_menu=(s>=LANDMARK_ID && s<LANDMARK_ID+2048) || (s>=NAV && s<EQUIP_ID) || (s>=COPY_ID && s<CAPITAL_ID);
    if(combat_menu || s>=STUDY_ROOT) {
        a=prince_battle(ep,combat_menu && team?*team:p,combat,actor,round,s,mask,spell_foe,x);
    }
    if(a<0) a=prince_party(ep,p,s,mask,x);
    return a<0?first(mask):a;
}

__device__ __noinline__ int WildAgent::act(int s,int,Random &r) {
    // Match the native greedy actor's consumption of the episode stream.
    r.draw();
    int mask=legal[s];
    int a=suggest(s,mask);
    if(a<0 || a>=9 || !(mask&bit(a))) {++violations;return first(mask);}
    return a;
}

EXPORT void prince_games(const int *x,int *out,u64 *trace,u32 start,u32 seed,int count,int repeats) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    if(id>=count) return;
    Random r(start+(repeats==1?id:id%repeats),seed);
    Episode ep;
    Agent agent{};
    agent.world=&ep;
    agent.greedy=x+(id/repeats)*PRINCE_GENES;
    agent.evaluation=1;
    sg_play<false>(ep,agent,r,trace);
    int *y=out+id*PRINCE_STATS;
    sg_outcome(y,ep);
    const Party &p=ep.heroes[0];
    y[43]=agent.violations;y[44]=agent.waypoint;y[45]=ep.at[SG_DUKE];
    int levels=0,armor=0;
    for(int j=0;j<6;j++) {
        y[46+j]=p.id(j);
        levels+=unit_level[p.id(j)];
        armor+=unit_armor[p.id(j)];
    }
    y[52]=levels;y[53]=armor;y[54]=ep.learned;y[55]=ep.mana[0];
    y[56]=ep.curse(SG_OBJECTIVE);
    const Party &hero=ep.heroes[agent.greedy[8]>=12?2:0];
    y[57]=hero.count(12);
    y[58]=0;
    for(int j=0;j<6;j++) if(hero.id(j)) y[58]|=hero.buffs(j);
    y[59]=hero.casting;
    y[60]=ep.at[sg_control[2]];y[61]=agent.veteran;
    y[62]=ep.mana[1];y[63]=ep.mana[2];y[64]=ep.mana[3];y[65]=hero.carried;

}
