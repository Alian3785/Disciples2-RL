// S106 policy preferences. The regular masked menus, combat resolver and
// spell book still own every action and resource payment.
// Genome: lethal, area, support, guard %, field HP, mana reserve, focus, magic.
// Focus: 0 general, 1 escorts first, 2 Uther first, 3 Tiamat first.
// Magic bits: field casts, advanced curses, initiative before damage reduction.
// Indices are in the Legions warrior book including Paraseus and Nibor's shop.
enum PrinceSpell {
    PR_PAIN=3, PR_MIST=5, PR_DAMAGE_DOWN=6, PR_SLOW=7, PR_MIND=8,
    PR_MISS=9, PR_BLIND=11, PR_FLAME=12, PR_EARTH=13, PR_CHRONOS=15,
    PR_STRENGTH=16, PR_ARMOR=18, PR_ACCURACY=19, PR_CALL=20
};

D bool prince_threat(const Episode &ep,int radius) {
    // A sighting by an ally is legitimate, but only spend in the vicinity.
    const int patrols[]={22,33,34,82,12,1,55,113,91,167,89,169};
    #pragma unroll 1
    for(int j=0;j<12;j++) {
        int g=patrols[j];
        if(ep.visible(g) && ep.hostile(g,1) && sg_gap(ep.pos,ep.at[g])<=radius) return true;
    }
    return false;
}

D int prince_research(const Episode &ep,int s,int mask,const int *x) {
    int options=funds(ep,learn_funds)&~ep.learned;
    if((x[7]&8) && (options&2)) {
        if(s<study_base[0]) return 1;
        if(s<study_base[1] && (mask&4)) return 2;
    }
    const int first_spell=(x[7]&4)?PR_SLOW:PR_DAMAGE_DOWN;
    const int second_spell=(x[7]&4)?PR_DAMAGE_DOWN:PR_SLOW;
    const int priority[]={(x[7]&16)?PR_BLIND:first_spell,(x[7]&16)?PR_MISS:second_spell,
                          (x[7]&16)?first_spell:PR_BLIND,(x[7]&16)?second_spell:PR_MISS,PR_CHRONOS,
                          PR_FLAME,PR_EARTH,PR_MIND,PR_MIST,2,1,PR_PAIN};
    int leaf=-1;
    for(int j=0;j<5;j++) if(s>=study_base[j]) leaf=j;
    for(int j=0;j<12;j++) {
        int k=priority[j];
        if(x[8]>=12 && j>=4) continue;
        // Researching another spell too early leaves no infernal mana
        // for the two accuracy curses on the day of interception.
        if((x[7]&64) && k!=PR_BLIND && k!=PR_MISS &&
           ep.mana[MAIN_POOL]<675+learn_cost[5*k+MAIN_POOL]+cast_cost[5*k+MAIN_POOL]) continue;
        if(x[8]>=14 && (x[7]&32) && k!=PR_DAMAGE_DOWN && k!=((x[7]&16)?PR_BLIND:PR_MISS)) continue;
        if(!(options&bit(k))) continue;
        if(!(x[7]&32) && (x[7]&16) && j>=2 && (ep.learned&2560)!=2560) continue;
        if(j>=4) {
            if(!(ep.learned&bit(second_spell))) continue;
            if(j<5 && !(x[7]&2)) continue;
            int budget=max(400,x[5]);
            if(ep.mana[MAIN_POOL]<budget+learn_cost[5*k+MAIN_POOL]+cast_cost[5*k+MAIN_POOL])
                continue;
        }
        for(int lv=0;lv<5;lv++) if(study_group[lv]&bit(k)) {
            if(leaf<0 && (mask&bit(lv+1))) return lv+1;
            int a=1+__popc(study_group[lv]&(bit(k)-1));
            if(leaf==lv && (mask&bit(a))) return a;
        }
    }
    // Choosing a school already commits to a spell on a multi-school day.
    return first(mask);
}

D int prince_cast(const Episode &ep,int s,int mask,int foe,const int *x) {
    bool root=s<CAST_LEAVES;
    if(x[8]>=12 && ep.selected!=2 && root) return 0;
    bool boss=foe==SG_OBJECTIVE;
    bool preparing=foe<0 && ep.visible(SG_OBJECTIVE);
    if((x[7]&1024) && ep.selected==2 && !preparing && !boss && foe<0 &&
        ep.day()<74 && prince_threat(ep,3) &&
        ep.mana[1]>=(((x[7]&32768) && ep.day()<45)?150:750)) {
        // Use the ordinary support window before movement. Keep enough life
        // mana to research and cast Blind, and infernal mana for both curses.
        int ready=ep.learned&funds(ep,cast_funds)&~ep.once&~ep.enchantments;
        const int defensive[]={PR_ARMOR,PR_STRENGTH};
        for(int spell=0;spell<2;spell++) {
            int k=defensive[spell];
            if(!(ready&bit(k))) continue;
            for(int c=0;c<CLASS_COUNT;c++) if(cast_group[c]&bit(k)) {
                if(root) {
                    if(mask&bit(c+1)) return c+1;
                } else if(s>=cast_base[c] && s<cast_base[c]+(64<<cast_width[c])) {
                    for(int a=0;a<cast_width[c];a++) if((mask&bit(a)) && cast_index[8*c+a]==k) return a;
                }
            }
        }
        return first(mask);
    }
    if(x[8]>=12 && root && !preparing && !boss) return 0;
    if(x[8]>=19 && root && preparing && (ep.learned&bit(PR_BLIND)) && ep.mana[1]<700 &&
         !(ep.once&bit(PR_BLIND))) return 0;
    if(root && !boss && !preparing) {
        if((x[7]&8) && foe>=0 && ep.day()<36 && (mask&2) && (ep.learned&2) && !(ep.once&2)) return 1;
        if(foe<0 || !(x[7]&1) || ep.visible(SG_OBJECTIVE)) return 0;
        int hp=0;
        for(int i=0;i<6;i++) hp+=lane(ep.health(foe),i);
        if(hp<x[4] || ep.mana[MAIN_POOL]<max(x[5],400)+200) return 0;
    }
    int avail=ep.learned&funds(ep,cast_funds)&~ep.once&~ep.enchantments;
    if(foe>=0) avail&=~ep.curse(foe);
    if((x[7]&64) && (boss || preparing)) {
        int keep=0;
        for(int spells=(bit(PR_BLIND)|bit(PR_MISS))&ep.learned&~ep.once;spells;spells&=spells-1)
            keep+=cast_cost[5*first(spells)+MAIN_POOL];
        for(int spells=avail&~(bit(PR_BLIND)|bit(PR_MISS));spells;spells&=spells-1) {
            int k=first(spells);
            if(cast_cost[5*k+MAIN_POOL] && ep.mana[MAIN_POOL]<keep+cast_cost[5*k+MAIN_POOL]) avail&=~bit(k);
        }
    }
    // A field action must leave enough infernal mana for the boss. Keep
    // Death, Life and Rune mana for accuracy debuffs and the shop buffs.
    if(!boss && !preparing) {
        avail&=bit(PR_MIST)|bit(1)|bit(2)|bit(PR_DAMAGE_DOWN)|bit(PR_SLOW)|bit(PR_PAIN);
    }
    const int priority[]={PR_BLIND,PR_MISS,PR_DAMAGE_DOWN,PR_SLOW,PR_CHRONOS,
                          PR_ARMOR,PR_ACCURACY,PR_CALL,PR_STRENGTH,
                          PR_FLAME,PR_EARTH,PR_MIND,PR_MIST,2,1,PR_PAIN};
    for(int j=0;j<16;j++) {
        int k=priority[j];
        if(!(avail&bit(k))) continue;
        for(int c=0;c<CLASS_COUNT;c++) if(cast_group[c]&bit(k)) {
            if(root) {
                if(mask&bit(c+1)) return c+1;
            } else if(s>=cast_base[c] && s<cast_base[c]+(64<<cast_width[c])) {
                for(int a=0;a<cast_width[c];a++)
                    if((mask&bit(a)) && cast_index[8*c+a]==k) return a;
            }
        }
    }
    return first(mask);
}

D int prince_battle(const Episode &ep,const Party &p,const Combat *combat,
                    int actor,int round,int s,int mask,int foe,const int *x) {
    if(s>=STUDY_ROOT && s<CAST_ROOT) return prince_research(ep,s,mask,x);
    if(s>=CAST_ROOT && s<SKILL_ROOT) return prince_cast(ep,s,mask,foe,x);
    bool copy=s>=COPY_ID && s<CAPITAL_ID;
    bool tactical=(s>=NAV && s<EQUIP_ID) || (s>=LANDMARK_ID && s<LANDMARK_ID+2048);
    if(!copy && !tactical) return -1;
    if(!combat || unsigned(actor)>=6) return first(mask);
    const Combat &b=*combat;
    int targets=mask&63;
    if(copy) {
        bool ally=s<COPY_ID+128;
        if(ally && !targets && (mask&64)) return 6;
        int score=-1,pick=first(mask);
        for(int i=0;i<6;i++) if(targets&bit(i)) {
            int v=ally?b.forms.get(i):b.enemy(i);
            int power=unit_damage[v]*(unit_role[v]==2?4:1)+unit_armor[v];
            if(!unit_role[v] && actor>=3) power=0;
            if(power>score) {score=power;pick=i;}
        }
        return pick;
    }
    if(!targets) return first(mask);
    int k=b.forms.get(actor);
    if(unit_role[k]==3 || unit_primary[k]==17) {
        int best=-1,pick=first(targets);
        for(int i=0;i<6;i++) if(targets&bit(i)) {
            int score=p.maximum(i)-p.life(i)+1000*int(!p.life(i))+25*int(i==p.leader);
            if(score>best) {best=score;pick=i;}
        }
        return pick;
    }
    bool boss=b.group==SG_OBJECTIVE;
    if(!boss && x[8]>=15 && (mask&256)) {
        // Gurkenash attacks with Death. He cannot break an undead
        // formation immune to this damage type without his escort.
        if(ep.selected==0 && x[8]>=24 && (b.group==113 || b.group==33 || b.group==82 ||
            b.group==34 || b.group==149 || b.group==55)) return 8;
        if((x[7]&131072) && ep.selected==2 && b.group==82) return 8;
        if(ep.selected==2 && x[8]>=21 && b.group==12 && (round>=1 || !p.life(2))) return 8;
        if(ep.selected==2 && x[8]>=21 && (b.group==22 || b.group==33 || b.group==82) &&
           p.life(p.leader)<x[29]*10 && round>=1 && (b.group!=22 || round>=2)) return 8;
        if(ep.selected==2 && x[8]==20 && (b.group==33 || b.group==82) &&
           p.life(p.leader)<450 && round>0) return 8;
        if(ep.selected==2 && (b.group==113 || b.group==55 ||
              (p.life(p.leader)<x[3] && actor==p.leader && round>0))) return 8;
        if(ep.selected==1 && (b.group==149 || b.group==12 || b.group==113 || b.group==33)) return 8;
        if(ep.selected==0 && p.life(p.leader)<70 && (x[8]<17 || b.group!=165)) return 8;
    }
    if(x[8]>=17 && ep.selected==0 && b.group==165 && actor==p.leader && (mask&64)) {
        if(round<x[11] && __popc(b.active)>1 && __popc(alive_enemies(b.foes))>=2) return 6;
    }
    if(!boss && x[8]<15 && actor==p.leader && x[3]>=80 && (mask&64) && __popc(b.active)>1 && round<10) {
        bool aoe=false;
        for(int i=0;i<6;i++) if((b.active&bit(i)) && unit_role[b.forms.get(i)]==2 && unit_damage[b.forms.get(i)]>0) aoe=true;
        if(aoe && (p.life(actor)*100<x[3]*b.capacity(actor) || round==0)) return 6;
    }
    if(!boss && x[8]<15 && actor==p.leader && (mask&64) && __popc(b.active)>1 &&
       p.life(actor)*100<x[3]*b.capacity(actor) && round<8 &&
       __popc(alive_enemies(b.foes))>1) return 6;
    if(unit_role[k]==2) return first(targets);
    int best=-1000000,pick=first(targets),power=b.hero_attack(actor,p);
    for(int i=0;i<6;i++) if(targets&bit(i)) {
        int v=b.enemy(i),hp=b.foes.get(i),role=b.role(i);
        bool normal=!(b.imp&bit(i));
        bool immune=normal && immune_to(v,k);
        bool ward=normal && (byte(b.foe_wards,i)&unit_source[k]);
        int hit=b.protected_damage(i,power);
        int score=b.strength(i)*(1+unit_twice[v])+x[1]*(role==2)+x[2]*(role==3)
                 +x[0]*int(!ward && hp<=hit)-min(350,hp)-80*int(ward)
                 -180*int(bool((b.stone|b.long_paralysis)&bit(i)))-20000*int(immune);
        if(boss) {
            // These are formation slots in the currently visible enemy
            // stack. The Doppelganger can change form before round one.
            int slot=b.slot(i);
            if(x[6]==1) score+=slot==4?3000:slot==1?2000:slot==0?1000:0;
            if(x[6]==2 && slot==2) score+=4000;
            if(x[6]==3 && slot==0) score+=4000;
        }
        if(score>best) {best=score;pick=i;}
    }
    return pick;
}
