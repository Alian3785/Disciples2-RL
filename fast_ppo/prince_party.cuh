// S106. All choices use the native menu masks.
// 8 opening roster, 9 construction order, 10 healing threshold, 11 skills,
// 12 later recruits, 13 tonic targeting, 14 front line, 15 hand reserves.
D bool prince_gargoyle(int k) {
    int n = unit_number[k];
    return n == 55 || n == 56 || n == 167;
}

// Large ranged units occupy a column. Move a small caster forward only
// if the genome requests it and a leader can add another ranged caster.
D int prince_front(const Party &p, int style) {
    int empty = 7 & ~p.occupied();
    int best = -1, score = -1;
    for (int j = 3; j < 6; ++j) {
        int k = p.id(j);
        if (!p.life(j) || unit_size[k]!=1 || unit_role[k]!=2) continue;
        if (!(empty & swap_dests(p,j,p.large(),p.occupied()))) continue;
        int value = p.life(j) + 60 * unit_level[k];
        if (style == 3 && unit_level[k] < 2) continue;
        if (value > score) { best = j; score = value; }
    }
    return best;
}

// The skill picker traverses two menus. Recompute the same desired ability
// at both menus, including when several level gains are queued at dawn.
D int prince_skill(const Party &p, int style) {
    int offers = skill_offers(p,p.skill_level()+1);
    if (offers & SK_LEADERSHIP) return 6;
    if (offers & SK_PATHFINDING) return 7;
    if (style == 1 && (offers & SK_WEAPON_MASTER)) return 9;
    if (style == 2 && (offers & SK_ADVANCED_PATHFINDING)) return 8;
    if (style == 3 && (offers & SK_MIGHT)) return 12;
    if (offers & SK_FIRE_WARD) return 22;
    if (offers & SK_NATURAL_ARMOR) return 13;
    if (offers & SK_WEAPON_MASTER) return 9;
    if (offers & SK_TOUGHNESS) return 16;
    if (offers & SK_MIGHT) return 12;
    if (offers & SK_ACCURACY) return 14;
    if (offers & SK_ADVANCED_PATHFINDING) return 8;
    if (offers & SK_NATURAL_HEALING) return 18;
    if (offers & SK_KEEN_SIGHT) return 11;
    if (offers & SK_FIRST_STRIKE) return 15;
    if (offers & SK_CRITICAL_HIT) return 17;
    if (offers & SK_ORB_LORE) return 3;
    return offers ? first(offers) : 0;
}

D int prince_party(const Episode &ep,const Party &p,int s,int mask,const int *x) {
    int roster = x[8], builds = x[9], extra = x[12], front = x[14];
    if (s >= BARONESS_ID && s < 4352) return 0;
    if (s >= 4352 && s < 4608) {
        // All four S106 merchants offer Life, Healing, Restoration in this order.
        if (ep.selected || p.gold < 500) return 0;
        if ((mask & bit(1)) && p.count(3) < 2) return 1;
        if ((mask & bit(3)) && p.count(1) < 3) return 3;
        if ((mask & bit(2)) && p.count(0) < 2) return 2;
        return 0;
    }
    if (s >= 4608 && s < 4864 && roster>=12) return (mask&16)?4:(mask&8)?3:(mask&32)?5:(mask&2)?1:0;
    if (s >= 4608 && s < 4864) return (mask&32)?5:(mask&8)?3:(mask&16)?4:first(mask);
    if (s >= 4864 && s < 5120) return (mask&2)?1:(mask&4)?2:0;
    if (s >= 5120 && s < 5632) {
        if(roster>=16 && x[6] && p.gold>=150 && ep.day()<60 &&
           (!ep.selected || ep.pos==39*98+18 || ep.pos==25*98+33)) {
            if(x[6]==2 && (mask&4)) return 2;
            if(x[6]==3 && (mask&8)) return 3;
            if(mask&2) return 1;
            if(mask&4) return 2;
        }
        return 0;
    }
    if (s >= 5632 && s < GOAL_ID) {
        if (ep.pos != HOME || p.load >= 3) return 0;
        if(roster>=12 && (x[31] || roster>=13)) return (mask&32)?5:(mask&2)?1:0;
        if ((roster == 1 || roster == 2) && (mask & bit(1))) return 1;
        if ((roster == 2 || roster == 3 || (roster>=4 && roster<=7) || roster==10) && (mask & bit(5))) return 5;
        return 0;
    }
    if (s >= CIVIC_ID && s < TOWN_ID) {
        if(roster>=12) return (mask&4)?2:((roster>=17 || ep.day()>=20) && (mask&2))?1:0;
        if(roster==0 && builds>=4 && ep.day()<15 && (builds&1)) return 0;
        if (roster>=4) {
            if (!builds && !p.caster && p.gold>=200) return 0;
            if (builds==2 && (mask&4)) return 2;
            if (mask&2) return 1;
            if (mask&4) return 2;
            return 0;
        }
        if (p.spire == 0 && (builds == 0 || builds == 3) && p.gold >= 300) return 0;
        if ((builds == 2 || builds == 3) && (mask & bit(2))) return 2;
        if (mask & bit(1)) return 1;
        if ((mask & bit(2)) && (p.spire || builds == 2 || ep.day() >= 6)) return 2;
        return 0;
    }
    if (s >= TOWN_ID && s < TRAINER_ID) {
        if((x[7]&128) && ep.day()>=22 && p.gold>=1500 && (mask&2)) return 1;
        return 0;
    }
    if (s >= TRAINER_ID && s < BUILD_ID) {
        if (x[12]==0 && (mask & bit(p.leader)) && p.level() < 6) return p.leader;
        for (int i=0; i<6; ++i)
            if ((mask & bit(i)) && prince_gargoyle(p.id(i))) return i;
        return first(mask);
    }
    if (s >= BUILD_ID && s < COPY_ID) {
        if(roster>=12) return 0;
        if(roster==0 && builds>=4) {
           if((p.spire==0 || (p.spire<2 && ep.day()>=x[29])) && (mask&32)) return 5;
           return 0;
        }
        if(roster>=4) {
            if((roster==8 || roster==3) && (mask&32)) return 5;
            if(roster==9 && (mask&2) && !p.melee) return 1;
            if(roster==9 && (mask&16)) return 4;
            if(!p.caster && (mask&4)) return 2;
            if((roster==5 || roster==6 || roster==8 || roster==11) && !p.melee && (mask&2)) return 1;
            if(p.caster==1 && (mask&4)) return 2;
            if(builds==3 && (mask&2)) return 1;
            if(p.caster==3 && ep.day()>=x[29] && (mask&4)) return 2;
            if((mask&2) && (p.caster!=3 || p.gold>2400 || ep.day()<x[29]-6)) return 1;
            return 0;
        }
        // Finish the common spire line before spending the bank on branches.
        if (p.spire < 2 && (mask & bit(5))) return 5;
        if (p.spire < 2 || !ep.temple || !ep.tower) return 0;
        if (extra == 2 && (mask & bit(4))) return 4;
        if (extra == 1 && (mask & bit(1))) return 1;
        if ((roster == 1 || roster == 2) && (mask & bit(6))) return 6;
        if ((roster == 2 || roster == 3 || (roster>=4 && roster<=7) || roster==10) && (mask & bit(2))) return 2;
        if (p.gold > 1500 && (mask & bit(1))) return 1;
        return 0;
    }
#ifdef BINARY_VIEW
    if (s >= BRANCH_ID && s < BRANCH_ID+64) {
        // Warlock -> Demonologist -> Incubus. Moloch -> Demon Lord -> Lord.
        int fork = s-BRANCH_ID;
        return (fork == 3 || fork == 12) && (mask & 2) ? 1 : 0;
    }
#endif
    if (s >= SKILL_ROOT && s < SKILL_LEAVES+4096) {
        int skill = prince_skill(p,x[11]);
        int a = s < SKILL_LEAVES ? 1+skill/6 : skill%6;
        return (mask & bit(a)) ? a : first(mask);
    }
    if ((s >= EQUIP_ID && s < USE_ID) || (s >= TOOL_EQUIP && s < TOOL_USE)) {
        if (x[15] == 3 && (mask & (bit(5)|bit(6)))) return first(mask & (bit(5)|bit(6)));
        if (x[15] == 2 && (mask & bit(4)) && p.count(3)>1) return 4;
        if (x[15] == 1 && !p.hands && (mask & bit(2)) && p.count(1)>1) return 2;
        return 0;
    }
    if (s >= FIELD_ID && s < SLOT_ID) {
        if((roster<12 && ep.selected) || (roster>=12 && ep.selected==1)) return 0;
        if(roster>=17 && !ep.selected && (mask&256) && x[10]==3 && p.leader==1 && p.load==3 &&
            (swap_dests(p,1,p.large(),p.occupied())&32)) return 8;
        if((x[7]&16384) && roster>=16 && !ep.selected && ep.pos==HOME &&
            (mask&32) && (p.wounded() || p.live()!=p.occupied())) return 5;
        if(roster>=16 && !ep.selected && ep.pos!=HOME) {
            if((mask&32) && (p.wounded() || p.live()!=p.occupied())) return 5;
            if((mask&4) && p.life(p.leader)<105) return 2;
            return 0;
        }
        if(roster>=12 && !ep.selected) return ((x[31] || roster>=13) && (mask&128) && (hire_mask(p,ep)&1))?7:0;
        bool home = ep.pos == HOME && !ep.selected;
        bool boss = ep.near_boss();
        int dead = p.occupied() & ~p.live();
        if (dead && (mask & bit(5))) return 5;
        if (dead && (mask & bit(4)) && !ep.settlement()) return 4;
        if (mask & 46) {
            int pct = 100, deficit = 0;
            for (int j=0; j<6; ++j) if (p.life(j)) {
                int cap = p.maximum(j);
                int value = 100*p.life(j)/max(1,cap);
                if (value < pct) { pct = value; deficit = cap-p.life(j); }
            }
            int threshold = x[10]==0 ? 50 : x[10]==1 ? 35 : x[10]==2 ? 65 : 80;
            if ((mask & bit(5)) && (pct<80 || p.gold>1400 || boss)) return 5;
            if (!ep.settlement() && pct < (boss ? 92 : threshold)) {
                if (deficit>130 && (mask & bit(3))) return 3;
                if (deficit>55 && (mask & bit(2))) return 2;
                if (mask & 14) return first(mask & 14);
            }
        }
        if(roster==0 && (mask&256) && (front&1) && p.load>=2 && p.leader<3 && p.level()<=x[30] && !boss &&
           (swap_dests(p,p.leader,p.large(),p.occupied()) & bit(p.leader+3))) return 8;
        if (home && (mask & bit(8)) && p.load >= 3 && roster>=4 && front==3 && p.vacant()>0) {
            int want = front == 1 ? 1 : front >= 2 ? 2 : 0;
            int have = __popc(p.occupied() & 7)-1;
            bool need = p.vacant()>0 && !(hire_mask(p,ep) & bit(2))
                        && p.gold>=price[2] && (extra==0 || (extra==3 && p.load==3));
            if ((need || have<want) && prince_front(p,need?0:front)>=0) return 8;
        }
        if ((x[7]&768) && ep.selected==2 && (mask&128) && p.alive() && p.gold>=500
                && ((x[7]&512) || ep.day()>=45) && hire_mask(p,ep)) return 7;
        if ((mask & bit(7)) && !ep.selected) {
            int jobs = hire_mask(p,ep);
            if(roster==0 && !(jobs&4)) jobs=0;
            if(jobs && (roster!=7 || p.load<2) && (roster!=10 || p.load<1)) {
                if(roster!=9 || p.shrine || p.load>1) return 7;
            }
            if (trainer_access[ep.pos] && p.gold>=(roster==0?4:750)) return 7;
        }
        if((x[7]&2048) && ep.selected==2 && !boss && (mask&64) && ep.day()<76 &&
           p.count(11)>1 && p.alive() && !(p.buffs(p.leader)&P_PROTECTION) && prince_threat(ep,3))
            return 6;
        if ((mask & bit(6)) && (boss || (p.tonics() & P_PERMANENT))) return 6;
        return 0;
    }
    if (s >= SLOT_ID && s < HIRE_ID) {
        int phase = (s-SLOT_ID)/448;
        if(roster>=17 && !ep.selected && phase==2 && (mask&2)) return 1;
        if(roster>=17 && !ep.selected && phase==3 && (mask&32)) return 5;
        if(roster==0 && phase==2 && (mask&bit(p.leader))) return p.leader;
        if(roster==0 && phase==3 && p.leader<3 && (mask&bit(p.leader+3))) return p.leader+3;
        if (phase == 2) {
            int j = prince_front(p,0);
            return j>=0 && (mask & bit(j)) ? j : first(mask);
        }
        if (phase == 3) {
            int empty = mask & 7 & ~p.occupied();
            return first(empty ? empty : mask);
        }
        if (phase == 1 || phase == 10) {
            if (mask & bit(p.leader)) return p.leader;
            int best = first(mask);
            for (int i=0; i<6; ++i) if ((mask & bit(i)) && unit_level[p.id(i)]>unit_level[p.id(best)]) best=i;
            return best;
        }
        if (phase == 0 || phase == 9) {
            int hint = ((s-SLOT_ID)/64)%7-1;
            return hint>=0 && (mask & bit(hint)) ? hint : first(mask);
        }
        if((x[7]&2048) && phase==4 && ep.selected==2 && (mask&bit(p.leader))) return p.leader;
        if (phase >= 4 && phase <= 8) {
            int mode = x[13];
            if(roster==0) mode=3;
            if (mode==3 && phase==4) {
                for(int i=0;i<6;i++) if((mask&bit(i)) && unit_base[p.id(i)]==19) return i;
            }
            if (mode == 0 || (mode == 1 && phase == 4) || (mode == 2 && phase != 4))
                if (mask & bit(p.leader)) return p.leader;
            int best = -1;
            for (int i=0; i<6; ++i)
                if ((mask & bit(i)) && prince_gargoyle(p.id(i)) &&
                    (best<0 || unit_level[p.id(i)]>unit_level[p.id(best)])) best=i;
            return best<0 ? first(mask) : best;
        }
        return first(mask);
    }
    if (s >= HIRE_ID && s < TONIC_ID) {
        if (s >= HIRE_ID+64*12) return (mask & 2) ? 1 : 0;
        if(ep.selected==2 && (x[7]&768)) {
            int desired=x[5]%5;
            if(mask&bit(desired)) return desired;
            if(mask&bit(1)) return 1;
            return first(mask);
        }
        if (roster>=4) {
            if(roster>=12 && (mask&1)) return 0;
            if(roster==9 && (mask&8)) return 3;
            if(roster==8 && (mask&4)) return 2;
            int mages=__popc(p.occupied()&56);
            int want=roster==4?3:roster==5?2:roster==6?1:roster==7?2:roster==11?1:0;
            if(mages<want && (mask&2)) return 1;
            if(p.load>=3 && extra==0 && (mask&2)) return 1;
            if(p.load>=3 && extra==2 && (mask&4)) return 2;
            if(p.load>=3 && extra==3 && (mask&8)) return 3;
            if(mask&1) return 0;
            return first(mask);
        }
        if (roster==0 && (mask&4)) return 2;
        if (p.load>=3) {
            if (extra==2 && (mask & bit(3))) return 3;
            if ((extra==1 || (extra==3 && p.load>=4)) && (mask & bit(0))) return 0;
        }
        if (mask & bit(2)) return 2;
        if (mask & bit(3)) return 3;
        return first(mask);
    }
    if (s >= TONIC_ID && s < CIVIC_ID) {
        if((x[7]&2048) && ep.selected==2 && !ep.near_boss()) {
            if(s<TONIC_ID+256) {
                for(int page=0;page<5;page++) if((tonic_page[page]&P_PROTECTION) && (mask&bit(page))) return page;
            } else {
                int page=(s-TONIC_ID-256)/128;
                for(int j=0;j<4;j++) if((mask&bit(j)) && (bit(tonic_index[4*page+j])&P_PROTECTION)) return j;
            }
        }
        if (s < TONIC_ID+256 && (mask & bit(3))) return 3;
        return first(mask);
    }
    return -1;
}
