// S106 invariants. Test IDs below refer to the unmodified scenario roster.
SG_FN int prince_case(int t,Episode &ep,Random &r) {
    Agent script{nullptr,nullptr,0,nullptr,0};
    Party &p=ep.heroes[0];
    const int duke=SG_DUKE,guard=SG_FIELDS+2;
    if(t>=28) return 0;
    if(t<4 || t==21) {
        int k=t==2?125:t==3?245:244;
        p.units=p.hp=Six{};p.leader=4;
        p.place(4,k,unit_hp[k]);
        Combat b(12,p,put(0,0,k,10),4,put(0,0,unit_hp[k],10));
        if(t==1) {
            if(summon(b,r,ep,0)!=1 || !b.summoned || b.enemy(first(b.summoned))!=101) return 11;
            int live=alive_enemies(b.foes);
            b.foes.set(0,0);b.credit(live);
            return b.foes.any() || b.share!=unit_exp[k]?12:0;
        }
        if(t==21) {
            p.place(0,9,47);b.escaped|=1;b.paralyzed|=1;
        }
        if(!(aid_targets(4,b,p)&1)) return 13;
        attack(4,0,0,b,p,r,ep);
        if(t==3) {
            int occupied=0;
            for(int i=0;i<6;i++) if(b.active&bit(i)) {
                if(occupied&bit(i)) return 14;
                occupied|=bit(i);
                if(unit_size[b.forms.get(i)]==2) {
                    if(i>=3) return 15;
                    occupied|=bit(i+3);
                }
            }
            return occupied==63 && !aid_targets(4,b,p)?0:16;
        }
        if(b.conjured!=1 || b.forms.get(0)!=(t==2?249:101) || p.life(0)!=unit_hp[b.forms.get(0)]) return 17;
        if(t==21 && (b.paralyzed&1)) return 18;
        dismiss_conjured(b,p,4);
        return (b.active!=bit(4) || p.life(0)!=(t==21?47:0))?19:0;
    }
    if(t>=4 && t<=7 || t==26) {
        p.units=p.hp=Six{};p.leader=1;p.place(1,196,800);
        Combat b(SG_OBJECTIVE,p,put(0,0,319,10),1,put(0,0,900,10));
        ep.automatic=true;
        if(unit_long_disable[319]!=2 || unit_long_disable[93] || unit_long_disable[178]!=2) return 20;
        if(t==4) {
            if(!long_recovers(2,2,10) || long_recovers(2,2,11) || !long_recovers(3,2,20) ||
               long_recovers(3,2,21) || !long_recovers(11,2,99)) return 21;
            stun(b,1,0,2);stun(b,1,0,3);surrender_spell(b,0);
            if(!(b.ally_long&2) || byte(b.ally_long_at,1)!=2) return 22;
            Turns order;
            turn<false>(1,false,11,order,b,p,script,r,ep);
            return b.ally_long || b.foes.get(0)!=900?23:0;
        }
        if(t==7) {
            stun(b,1,0);
            if(!(b.paralyzed&2) || b.ally_long) return 24;
            surrender_spell(b,0);
            return b.paralyzed?25:0;
        }
        if(t==26) {
            petrify(b,0,1,2);petrify(b,0,1,3);
            if(byte(b.paralyzed_at,0)!=2) return 26;
            enemy_turn<false>(0,11,b,p,script,r,ep);
            return b.long_paralysis || p.life(1)!=800?27:0;
        }
        int count=0;
        for(int i=0;i<64;i++) {
            p.hp.set(1,800);b.ally_long=0;
            enemy_turn<false>(0,t==5?39:40,b,p,script,r,ep);
            count+=bool(b.ally_long&2);
            if(b.paralyzed&2) return 28;
        }
        return t==5?(count?0:29):(count?30:0);
    }
    if(t==8) {
        if(rolled_hit(196,300,5)!=300 || rolled_hit(196,299,5)!=300 || rolled_hit(196,0,5)) return 31;
        if(rolled_hit(1,300,5)!=305 || rolled_hit(1,400,5)!=400) return 32;
        return mitigated(rolled_hit(196,299,5),50,false)==150?0:33;
    }
    if(t==9 || t==10 || t==11 || t==24) {
        Combat b(1,p);
        int ids[]={70,70,9,30,160,30},live[]={4,3,3,3,2,2};
        int sum=0;
        if(t==11) {
            b.active=15;
            b.ids.set(0,70);b.ids.set(1,70);
            b.foes=Six{};b.summoned=b.killed_before=0;
            b.credit(3);b.credit(3);
            return b.share==17?0:34;
        }
        if(t==24) {
            b.active=3;b.conjured=2;b.foes=Six{};b.summoned=b.killed_before=0;
            b.ids.set(0,70);b.ids.set(1,9);b.credit(1);
            if(b.share!=35) return 35;
            p.place(2,100,0);b.active=1;
            p.place(1,100,80);b.forms.set(1,100);
            // Exercise the real support resurrection branch, then a later kill.
            int healer=0;
            for(int k=1;k<SG_COMPACT;k++) if(unit_second[k]==14) {healer=k;break;}
            if(!healer) return 36;
            b.forms.set(0,healer);
            aid(0,2,b,p,ep,r);
            b.credit(2);
            return b.share==70 && b.share-b.revived_at.get(2)==35?0:37;
        }
        for(int i=0;i<6;i++) {
            if(i%3==0) b.share=b.killed_before=b.counter_share=b.counted_party=0;
            int j=i%3;
            b.foes=Six{};
            if(t==9) {
                b.active=bit(live[i])-1;b.ids.set(j,ids[i]);b.credit(bit(j));
            } else {
                for(int s=0;s<live[i];s++) b.foes.set(s,50);
                p.place(j,ids[i],0);b.active=0;b.credit_counter(p,bit(j));
            }
            if(j==2) {
                int subtotal=t==9?b.share:b.counter_share;
                if(subtotal!=(i==2?42:48)) return 40+i;
                sum+=subtotal;
            }
        }
        return sum==90?0:47;
    }
    if(t==12) return SG_WARRIORS==(bit(1)|bit(2))?0:48;
    if(t==13) {
        ep.set_health(12,put(ep.health(12),0,64,10));
        if(ep.land.owner(ep.at[12])==4 || ep.fort(12)>=0) return 49;
        sg_restore(ep);
        return lane(ep.health(12),0)==79?0:50;
    }
    if(t==14) {
        if(sg_ai_profile(ep,82)!=0 || sg_data(82,4)!=20) return 51;
        ep.set_health(82,put(ep.health(82),1,0,10));
        int profile=sg_ai_profile(ep,82);
        if(profile!=20 || tile_cost[profile+T_WATER]!=12 || tile_cost[profile+T_FOREST]!=8) return 52;
        if(sg_data(82,4)/tile_cost[profile]!=5 || tile_cost[profile+1]!=4) return 53;
        ep.set_health(82,put(ep.health(82),1,10,10));
        return sg_ai_profile(ep,82)?54:0;
    }
    if(t==15 || t==20 || t==23 || t==27) {
        const int g=(t==15?guard:1);
        int k=t==15?9:100;
        ep.troops[g]=put(0,0,k,10);ep.life[g]=6;ep.formation_bits[g]=2;
        ep.army_xp[6*g]=0;ep.craft[4]=3;
        if(t==15) {
            ep.focus=g;ep.defending=true;
            Party reserve;sg_unpack(reserve,ep,g);
            Combat b(1,reserve);
            b.share=17;
            sg_reward_battle(ep,b,reserve,1);
            if(ep.army_xp[6*g]!=17 || lane(ep.health(g),0)!=6) return 55;
            b.share=unit_threshold[k];
            sg_reward_battle(ep,b,reserve,1);
            if(ep.army_xp[6*g]!=unit_threshold[k]-1 || lane(ep.roster(g),0)!=9) return 56;
            p.built|=4;b.share=2;sg_reward_battle(ep,b,reserve,1);
            return lane(ep.roster(g),0)==10 && !ep.army_xp[6*g] &&
                   lane(ep.health(g),0)==unit_hp[10]?0:57;
        }
        if(t==20) {
            sg_camp_xp(ep,g,0,125,true);
            return ep.army_xp[6*g]==94 && lane(ep.roster(g),0)==100?0:58;
        }
        if(t==23) {
            ep.focus=guard;ep.defending=true;
            Party reserve;sg_unpack(reserve,ep,guard);
            Combat b(g,reserve);b.counter_share=24;
            sg_reward_battle(ep,b,reserve,-1);
            return ep.army_xp[6*g]==24?0:59;
        }
        sg_camp_xp(ep,g,0,42,false);sg_camp_xp(ep,g,0,48,false);
        if(ep.army_xp[6*g]!=90 || lane(ep.health(g),0)!=6 || lane(ep.roster(g),0)!=100) return 60;
        sg_camp_xp(ep,g,0,5,false);
        return lane(ep.roster(g),0)==101 && lane(ep.health(g),0)==170 && !ep.army_xp[6*g]?0:61;
    }
    int start=12*98+19,dest=13*98+19,enemy=17;
    if(t==17) {
        if(sg_zone(ep,start,dest,1)>=0 || sg_entry_enemy(ep,duke,dest,1)!=enemy) return 62;
        ep.place(duke,dest);
        if(sg_zone(ep,dest,dest+1,1)!=enemy || sg_zone(ep,dest,start,1)>=0) return 63;
        return 0;
    }
    if(t==18) {
        ep.troops[enemy]=9;ep.life[enemy]=90;
        if(sg_entry_enemy(ep,duke,dest,1)>=0 || ep.ahead(ep.at[enemy],1)!=enemy) return 64;
        ep.troops[enemy]=put(9,1,30,10);ep.life[enemy]=put(90,1,20,10);
        return sg_entry_enemy(ep,duke,dest,1)==enemy?0:65;
    }
    if(t==19) {
        ep.place(duke,HOME+2);
        ep.place(enemy,HOME);
        if(sg_entry_enemy(ep,duke,HOME+1,1)>=0) return 66;
        ep.place(enemy,HOME+1);
        return sg_entry_enemy(ep,duke,HOME,1)<0 && sg_zone(ep,HOME,HOME+98,1)<0?0:67;
    }
    if(t==25) {
        ep.place(16,dest-99);
        return sg_entry_enemy(ep,duke,dest,1)==16?0:68;
    }
    if(t==16 || t==22) {
        if(t==22) {
            dest=22*98+9;start=dest-1;
            ep.place(enemy,dest+1);
            if(!(sg_bags[dest*3]|sg_bags[dest*3+1]|sg_bags[dest*3+2])) return 69;
        }
        ep.place(duke,start);
        ep.troops[enemy]=30;ep.formation_bits[enemy]=0;ep.life[enemy]=1;
        if(sg_contact(ep,dest)>=0 || sg_entry_enemy(ep,duke,dest,1)!=enemy) return 70;
        int cost=sg_stride(p,0,dest);
        ep.mp[0]=cost+(t==16?0:18);
        int expected=max(0,ep.mp[0]-cost-(p.moves()+1)/2);
        ep.automatic=true;
        if(sg_step<false>(ep,p,script,r,dest)) return 71;
        if(ep.pos!=dest || ep.at[duke]!=dest || ep.m[M_battle_count]!=1 || ep.mp[0]!=expected) return 72;
        if(ep.picked[0] || ep.picked[1] || ep.picked[2]) return 73;
        return ep.exists(enemy)?74:0;
    }
    return 99;
}
EXPORT void prince_checks(int *out) {
    int t=threadIdx.x;
    Random r(t,65239);
    Episode ep;
    sg_start_game(ep);
    out[t]=prince_case(t,ep,r);
}
