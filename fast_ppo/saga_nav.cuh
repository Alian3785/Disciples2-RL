// Dynamic inputs to the same clipped PPO categorical. All coefficients
// start at zero. No forecast, hidden occupant or required path is encoded.
D int sg_center(int target);
D int sg_formation_level(const Party &p,int &fraction) {
    int hp=0,full=0,levels=0;
    for(int j=0;j<6;j++) if(p.id(j)) {
        hp+=p.life(j);full+=p.maximum(j);
        if(p.life(j)) levels+=unit_level[p.id(j)]*unit_size[p.id(j)];
    }
    fraction=255*hp/max(full,1);
    return min(255,levels);
}
D int sg_seen_power(const Episode &ep,int tile) {
    int g=ep.ahead(tile,1);
    if(g<0 || !ep.sees(tile)) return 0;
    int strength=0;
    for(int j=0;j<6;j++) if(lane(ep.health(g),j)) {
        int k=lane(ep.roster(g),j);
        strength+=unit_level[k]*unit_size[k];
    }
    return min(strength,255);
}
D int sg_nearby(const Episode &ep,int tile) {
    int power=0;
    for(int q=ep.walk(tile);q;q&=q-1) power+=sg_seen_power(ep,tile+delta[first(q)]);
    return min(power,255);
}
SG_FN void nav_describe(NavTrial &t,const Party &p,const Episode &ep,int s,const int *targets) {
    int hp=0;
    sg_formation_level(p,hp);
    t.party=u32(ep.mp[ep.selected])|(u32(hp)<<8)|(u32(ep.pos%SALT_SIZE)<<16)|(u32(ep.pos/SALT_SIZE)<<24);
    for(int a=0;a<9;a++) {
        t.options[a]=0x8080u;
        if(!(legal[s]&bit(a))) continue;
        if(s>=2048 && s<4096) {
            if(a>=SG_PARTIES) continue;
            int g=sg_control[a],life=0;
            int levels=sg_formation_level(ep.heroes[a],life);
            t.options[a]=u32(128+min(127,ep.mp[a])) | (u32(128+life/6)<<8) |
                         (u32(levels)<<16) | (u32(sg_nearby(ep,ep.at[g]))<<24);
            continue;
        }
        int dest=targets?targets[a]:-1;
        if(dest<0 || (s>=GOAL_ID && s<LANDMARK_ID && a==7)) continue;
        int tile=sg_center(dest);
        if(!ep.scouted(tile)) continue;
        int dx=tile%SALT_SIZE-ep.pos%SALT_SIZE,dy=tile/SALT_SIZE-ep.pos/SALT_SIZE;
        int power=sg_seen_power(ep,tile),extra=0;
        if(s<2048) extra=8*travel_terrain[tile];
        else if(ep.walk(tile)) extra=sg_nearby(ep,tile);
        t.options[a]=u32(128+dx) | (u32(128+dy)<<8) | (u32(power)<<16) | (u32(extra)<<24);
    }
}
