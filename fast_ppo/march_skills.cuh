// The first promotion becomes selectable at dawn, never on a battle turn.
// A hero can win several fights in a day. Test each queued level against
// its own unlocks and the choices already made, not the current unit level.
D int skill_offers(const Party &p,int level) {
    if(level<2 || level>SKILL_LAST) return 0;
    int mask=skill_pool[level]&~p.skills;
#ifdef LEGIONS_SAGA
    int available=(level>=3)+(level>=6)+(level>=8)+(level>=10);
    if(p.capacity()<6-unit_size[p.id(p.leader)] && p.leadership()<available) mask|=SK_LEADERSHIP;
    if(!p.flying && level>=sg_forest_unlock && !p.knows(SK_FORESTWALK)) mask|=SK_FORESTWALK;
#else
    if(p.capacity()<5 && p.leadership()<skill_leadership[level]) mask|=SK_LEADERSHIP;
#endif
    return mask;
}

D int skill_leaf(int group,int mask,int context,int waiting) {
    int code=mask+(context<<6);
    if(!group) {
        code=0;
        #pragma unroll
        for(int i=5;i>=0;i--)
            code=3*code+int(bool(mask&bit(i)))+int(bool((mask&waiting)&bit(i)));
    }
    return SKILL_LEAVES+1024*group+code;
}

D void take_skill(Party &p,Episode &ep,int index,int &mp) {
    int old_cap=p.maximum(p.leader),old_mp=p.moves();
    int skill=bit(index);
    int ranks=p.leadership();
    p.skills|=(skill==SK_LEADERSHIP && ranks)?bit(23+ranks):skill;
#ifdef SAGA_GROWTH
    if(skill==SK_LEADERSHIP && p.leadership()>ranks)
        ep.duke_credit(p,p.leader,0,0,1);
#endif // SAGA_GROWTH
    ++ep.m[M_skill_picks];
    ++ep.m[M_learned_artifact_knowledge+index];
#ifdef HERO_EQUIPMENT
    p.kit.promote(skill,ep.m);
#endif
    // Keep missing HP and already spent movement, including a permanent potion.
    if(skill==SK_TOUGHNESS && p.alive())
        p.hp.set(p.leader,p.life(p.leader)+p.maximum(p.leader)-old_cap);
    int added=p.moves()-old_mp;
#ifdef HERO_EQUIPMENT
    if(skill==SK_MARCHING_LORE) ep.m[M_gear_boot_mp]+=added;
    else
#endif
    ep.m[M_rank_mp]+=added;
    mp=min(p.moves(),max(0,mp+added));
}

template<bool learn>
__device__ void choose_skills(Party &p,Agent &agent,Random &r,Episode &ep,int &mp) {
    int last=min(p.level(),SKILL_LAST);
    #pragma unroll 1
    for(int level=p.skill_level()+1;level<=last && !ep.capped();level++) {
        int offers=skill_offers(p,level);
        if(!offers) break;
#ifdef CUDA_PROFILE
        int index=agent.step->draw(SKILL_ROOT,r,ABILITY,offers);
        ++ep.moves;
#else // CUDA_PROFILE
        int groups=0,waiting=0;
        #pragma unroll
        for(int g=0;g<4;g++) if(offers&(63<<(6*g))) groups|=bit(g);
#ifdef HERO_EQUIPMENT
        waiting=p.kit.waiting()&offers;
#endif
        int band=(level>=3)+(level>=6)+(level>=10);
        int hurt=2*p.life(p.leader)<=p.maximum(p.leader);
        int full=p.vacant()==0;
        int context=band+4*int(bool(offers&SK_LEADERSHIP))+8*(waiting!=0)+16*hurt+32*full;
        int s=SKILL_ROOT+groups+(context<<4);
        int group=choice<learn>(agent,r,ep,s,0)-1;
        int local=(offers>>(group*6))&63;
        int ctx=band+4*(group==1?full:hurt)+8*(group==1?p.load>=2:p.leader<3);
        int t=skill_leaf(group,local,ctx,waiting);
        int a=(local&(local-1))?agent.act(t,0,r):first(local);
        // Just one path token and one GAE interval, like a conditional cast.
        if(learn) agent.condition(t*9+a);
#ifdef RECORD_MARCH
        if(ep.trace && ep.written>0 && ep.written<MARCH_TRACE_LIMIT) ep.trace[(ep.written-1)*TRACE_WORDS+6]=t*9+a;
#endif
        int index=6*group+a;
#endif // CUDA_PROFILE
        take_skill(p,ep,index,mp);
        EVENT(55,level,index,offers|(u64(mp)<<32));
    }
}
