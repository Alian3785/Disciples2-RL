// Factorization by a public observation of the current menu and party.
// No RNG, future combat result, seed, episode index or victory flag is an input.
__device__ int WildAgent::row(int s,int preferred,int count) const {
    const Episode &ep=*world;
    const Party &p=*party;
    int stage=ep.owned(SHORNHELM)?7:ep.distance()<8?6:ep.owned(0)?5:
              max(0,min(4,p.level()-1));
    int family=0;
    if(s<3328) family=0;
    else if(s<4096) family=1;
    else if(s<5120) family=2;
    else if(s<GOAL_ID) {
        family=attacker==ALLEMON?3:attacker==189?4:attacker==174?5:attacker==182?6:
               attacker==177 || attacker==178 || attacker==188?7:8;
        stage=2*min(3,p.gold/700)+int(ep.mana[MAIN_POOL]>=400);
    } else if(s<LANDMARK_ID) {
        family=!p.alive()?9:p.live()!=p.occupied()?10:ep.settlement()?11:p.wounded()?12:13;
    } else if(s<LANDMARK_ID+2048) {
        int g=combat->group;
        family=g==ALLEMON?14:g==189?15:g==188?16:g==174?17:18;
        stage=(actor==SALT_SLOT)+2*(round>0)+4*int(team->life(actor)*2<=team->maximum(actor));
    } else if(s<LANDMARK_ID+4096) {
        family=attacker>=0?19:20;
    } else if(s<LANDMARK_ID+6144) family=21;
    else if(s<FIELD_ID) family=22;
    else if(s<SLOT_ID) family=p.live()!=p.occupied()?23:ep.settlement()?24:25;
    else if(s<HIRE_ID) family=26;
    else if(s<TONIC_ID) family=27;
    else if(s<CIVIC_ID) family=28;
    else if(s<BUILD_ID) family=29;
    else if(s<COPY_ID) family=30;
    else if(s<NAV) family=31;
    else if(s<EQUIP_ID) {
        int g=combat->group;
        family=g==GUMTIK?32:g==5?33:g==74?34:g==8 || g==1?35:g==49 || g==3?36:
               p.level()<=2?37:p.level()<=4?38:39;
        stage=(actor==team->leader)+2*(round>0)+4*int(team->life(actor)*2<=team->maximum(actor));
    } else if(s<STUDY_ROOT) family=40;
    else if(s<CAST_ROOT) family=41;
    else if(s<CAST_LEAVES) {
        family=moment==ATTACKER_MAGIC?42:moment==CONTACT_MAGIC?43:44;
        if(moment==CONTACT_MAGIC && spell_foe>=0) {
            if(spell_foe==149 || spell_foe==102) family=48;
            else if(spell_foe==1 || spell_foe==8 || spell_foe==49) family=49;
            else if(spell_foe==GUMTIK) family=50;
            else if(p.level()<=2) family=51;
        }
        stage=min(3,ep.mana[MAIN_POOL]/400)+4*(spell_foe>=0 && full_health(spell_foe)>900);
    } else if(s<SKILL_ROOT) family=45;
    else family=s<SKILL_LEAVES?46:47;
    return ((family*STAGES+stage)*9+preferred)*9+count-1;
}

D int real_action(int mask,int preferred,int rank) {
    return rank?nth_bit(mask&~bit(preferred),rank-1):preferred;
}

__device__ int WildAgent::sample(int s,int mask,int preferred,u32 draw) {
    int count=__popc(mask);
    int key=row(s,preferred,count);
    const ActorRow &actor_row=policy[key];
    float u=float(draw>>8)*0x1p-24f;
    int rank=0;
    if(evaluation) rank=actor_row.mode;
    else {
        #pragma unroll
        for(int i=0;i<8;i++) rank+=u>=actor_row.cdf[i];
    }
    bool secondary=(s>=CAST_LEAVES && s<SKILL_ROOT) || s>=SKILL_LEAVES;
    int at=world->moves+world->tactics-int(secondary);
    if(codes) {
        int idx=key*9+rank;
        Token &token=codes[at*stride];
        if(secondary) token.leaf=idx+1;
        else token=Token{idx,0};
    }
#ifdef RECORD_MARCH
    if(odds) {
        int offset=2*at+int(secondary);
        policy_rows[offset]=key;
        for(int j=0;j<count;j++) {
            int a=real_action(mask,preferred,j);
            odds[9*offset+a]=actor_row.cdf[j]-(j?actor_row.cdf[j-1]:0.f);
        }
    }
#endif
    return real_action(mask,preferred,rank);
}
