"""Hero equipment catalogue, fixed inventory and automatic equipment selection.

Data: installed Rise of the Elves GItem.dbf and Python reference
campaign_env_data.py / campaign_env_inventory.py. See docs/ITEMS.md.
"""
import jax
import jax.numpy as jnp

from stoix.envs.number_grid_item_catalog import (
    ARTIFACT, BANNER, BOOK, BOOTS, VALUABLE, USABLE, SCROLL, STAFF, SLOT_NAMES,
    BASE_ITEMS, MAGIC_ITEMS, TALISMAN_USES,
)
from stoix.envs.number_grid_hero_skills import lore_levels
from stoix.envs.number_grid_fog import revealed_at
from stoix.envs.number_grid_spell_items import SPELL_ITEMS
from stoix.envs.number_grid_updates import set_column, set_rows

ITEMS = (
    *BASE_ITEMS,
    # Scrolls and staves: map casts, number_grid_casting / number_grid_spell_items.
    *(dict(key=p['key'],name=p['name'],game_id=p['game_id'],category=SCROLL if p['category']=='scroll' else STAFF,
           price=p['price'],label=p['label']) for p in SPELL_ITEMS),
)
ITEM_BY_KEY = {p['key']: p for p in ITEMS}


def item_counts(value, label):
    if not isinstance(value, dict) or any(k not in ITEM_BY_KEY for k in value):
        raise ValueError(label+' must map known item keys to counts')
    if any(type(n) is not int or not 0 <= n <= 1000 for n in value.values()):
        raise ValueError(label+' must contain nonnegative counts no greater than 1000')
    return value


def remove_items(state, remove):
    """Compact inventory copies and their charge histories together."""
    inventory = state.item_inventory
    keep = (inventory >= 0) & ~remove
    destination = jnp.where(keep, jnp.cumsum(keep)-1, inventory.size)
    changes = dict(item_inventory=set_rows(jnp.full_like(inventory, -1), destination, inventory))
    if state.item_charges_spent.size:
        changes['item_charges_spent'] = set_rows(jnp.zeros_like(state.item_charges_spent), destination,
            state.item_charges_spent)
    return state.replace(**changes)


class ItemRules:
    def __init__(self, game_map):
        inventories = [item_counts(game_map.get('initial_items',{}),'initial_items')]
        inventories += [item_counts(c.get('items',{}),'Chest items') for c in game_map.get('chests',[])]
        chest_count = len(inventories)-1
        inventories += [item_counts(r.get('items',{}),'Ruin items') for r in game_map.get('ruins',[])]
        ruin_end = len(inventories)
        # City vault items go to the hero's inventory on capture (docs/WORLD.md).
        inventories += [item_counts(c.get('items',{}),'City items') for c in game_map.get('cities',[])]
        city_end = len(inventories)
        # Scenario "on day N" item events (docs/ITEMS.md); day 1 would need a reset grant.
        days = game_map.get('day_items', [])
        if not isinstance(days, list) or any(not isinstance(d, dict) or type(d.get('day')) is not int
                                             or d['day'] < 2 for d in days):
            raise ValueError('day_items must list objects with an integer day of at least 2')
        inventories += [item_counts(d.get('items',{}),'Day items') for d in days]
        # Every merchant copy may end up in the inventory; validated by number_grid_sites.
        from stoix.envs.number_grid_potions import merchants
        stock = [item_counts(m.get('items',{}),'Merchant items') for m in merchants(game_map)]
        stock += [item_counts(game_map.get('event_items', {}), 'Event items')]
        used = {key for contents in inventories+stock for key,count in contents.items() if count}
        self.items = tuple(p for p in ITEMS if p['key'] in used)
        self.multipliers = {stat for stat, key in (('damage', 'damage'), ('initiative', 'initiative'),
                                                  ('accuracy', 'accuracy_percent'))
                            if any(key in p for p in self.items)}
        self.keys = tuple(p['key'] for p in self.items)
        self.count = len(self.items)
        self.capacity = sum(sum(c.values()) for c in inventories+stock)
        talismans = {p['key'] for p in MAGIC_ITEMS if p['category'] == 'talisman'}
        self.charge_capacity = self.capacity if game_map.get('battle_items', False) and used & talismans else 0
        if self.capacity > 1000:
            raise ValueError('A scenario may contain at most 1000 equipment/valuable items')
        self.policy = game_map.get('equipment_auto_equip','price')
        if self.policy not in ('price','reference'):
            raise ValueError('equipment_auto_equip must be price or reference')
        self.require_skills = bool(game_map.get('equipment_requires_skills',False))
        # Banner 7, boots 8, artifacts 9, book 11; the lord's own lore from the start.
        self.skill_levels = lore_levels(game_map)
        # Table row 0 is the empty slot; state item IDs are zero-based, -1 empty.
        rows = ({},)+self.items
        self.tables = {key:jnp.array([p.get(key,default) for p in rows],dtype)
            for key,default,dtype in (
                ('category',-1,jnp.int32),('price',0,jnp.int32),('priority',0,jnp.int32),
                ('movement_percent',0,jnp.int32),('ward',0,jnp.uint32),('regeneration',0,jnp.int32),
                ('damage',1.,jnp.float32),('initiative',1.,jnp.float32),('armor',0,jnp.float32),
                ('accuracy_percent',0,jnp.int32),('experience',False,bool),('instant_retreat',False,bool),
                ('drain',False,bool),('discount',0,jnp.int32),('orbs',False,bool),
                ('talismans',False,bool),('forest',False,bool),('water',False,bool))}
        self.status_items = tuple((i,p) for i,p in enumerate(self.items) if 'status' in p)
        with jax.enable_x64(True):
            for key in ('damage','initiative'):
                self.tables[key]=jnp.array([p.get(key,1.) for p in rows],jnp.float64)
        self.has_drain = any(p.get('drain') for p in self.items)
        initial = [self.keys.index(key) for key,count in inventories[0].items() for _ in range(count)]
        self.initial_inventory = jnp.array(initial+[-1]*(self.capacity-len(initial)),jnp.int32)
        self.chest_loot = jnp.array([[c.get(key,0) for key in self.keys] for c in inventories[1:chest_count+1]],jnp.int32).reshape(chest_count,self.count)
        self.chest_positions = jnp.array([c['position'] for c in game_map.get('chests', [])], jnp.int32).reshape(-1, 2)
        # Chest and ruin loot features skip merchant- and city-only kinds: their columns are always zero.
        looted = {key for contents in inventories[:ruin_end] for key,count in contents.items() if count}
        self.loot_kinds = [i for i,key in enumerate(self.keys) if key in looted]
        self.observation_size = self.capacity+5+chest_count*len(self.loot_kinds)+self.charge_capacity
        self.loot_chests, self.loot_items, _ = self._tokens(inventories[1:chest_count+1])
        self.loot_ruins, self.ruin_items, self.ruin_loot = self._tokens(inventories[chest_count+1:ruin_end])
        self.loot_cities, self.city_items, self.city_loot = self._tokens(inventories[ruin_end:city_end])
        self.item_days = jnp.array([d['day'] for d in days], jnp.int32)
        self.loot_days, self.day_items, self.day_loot = self._tokens(inventories[city_end:])

    def _tokens(self, sources):
        """One token per item copy: its source index and item id; plus per-source counts."""
        tokens = [(s,self.keys.index(key)) for s,c in enumerate(sources) for key,count in c.items() for _ in range(count)]
        contents = jnp.array([[c.get(key,0) for key in self.keys] for c in sources],jnp.int32).reshape(len(sources),self.count)
        return jnp.array([s for s,_ in tokens],jnp.int32), jnp.array([i for _,i in tokens],jnp.int32), contents

    def value(self, state, key, slot=None):
        return self.tables[key][state.equipped+1 if slot is None else state.equipped[slot]+1]

    def movement_cap(self, state, base_points):
        """Boot percentage of the base allowance; truncate fractional points.

        Use the base, never the previously boosted cap or remaining movement.
        """
        percent=self.value(state,'movement_percent',4)
        return base_points+base_points*percent//100

    def collect(self, state, collected):
        return self._collect(state,collected,self.loot_chests,self.loot_items,self.chest_loot)

    def collect_ruins(self, state, collected):
        return self._collect(state,collected,self.loot_ruins,self.ruin_items,self.ruin_loot)

    def collect_cities(self, state, captured):
        return self._collect(state,captured,self.loot_cities,self.city_items,self.city_loot)

    def collect_days(self, state, resting):
        """The rest that begins day N grants its items; days only grow by one, so once."""
        return self._collect(state,resting & (self.item_days == state.day),self.loot_days,self.day_items,self.day_loot)

    def _collect(self, state, collected, sources, tokens, contents):
        if not len(tokens):
            return state
        gained = collected[sources]
        offset = jnp.sum(state.item_inventory >= 0)
        destinations = jnp.where(gained,offset+jnp.cumsum(gained)-1,self.capacity)
        inventory = set_rows(state.item_inventory,destinations,tokens)
        loot = jnp.sum(jnp.where(collected[:,None],contents,0),axis=0)
        # Added, not replaced: a city capture and a chest may pay out on the same move.
        return state.replace(item_inventory=inventory,last_item_loot=state.last_item_loot+loot)

    def choose(self, state, hero_alive, hero_level):
        if not self.capacity:
            return jnp.full(5,-1,jnp.int32)
        ids = state.item_inventory
        categories = self.tables['category'][ids+1]
        prices = self.tables['price'][ids+1]
        score = prices*16+jnp.where(categories==BANNER,self.tables['priority'][ids+1],0)
        if self.policy == 'reference':
            score += jnp.where(categories==BOOTS,self.tables['movement_percent'][ids+1]*100000,0)
        selected=[]
        artifact_slot=jnp.int32(-1)
        for n,category in enumerate((ARTIFACT,ARTIFACT,BANNER,BOOK,BOOTS)):
            valid=(ids>=0)&(categories==category)
            if n==1:
                valid &= jnp.arange(self.capacity)!=artifact_slot
            best=jnp.argmax(jnp.where(valid,score,-1))
            chosen=jnp.where(jnp.any(valid),ids[best],-1)
            if n==0:
                artifact_slot=best
            if category==BOOK and self.policy=='reference':
                # Reference books retain the first selection, unlike other gear.
                first=jnp.argmax(valid)
                retained=(state.equipped[3]>=0)&jnp.any(ids==state.equipped[3])
                chosen=jnp.where(retained,state.equipped[3],jnp.where(jnp.any(valid),ids[first],-1))
            selected.append(chosen)
        allowed=jnp.full(5,hero_alive)
        if self.require_skills:
            allowed &= hero_level>=jnp.array(self.skill_levels)
        return jnp.where(allowed,jnp.stack(selected),-1)

    def numeric_bonus(self, state, intrinsic, hero, *, casting=None):
        """Potions, battle-entry spells, artifacts, then banner. Round each layer."""
        base = intrinsic+state.potion_bonus+state.potion_temporary
        if casting is not None:
            base = jnp.concatenate((casting.stats(state, base[:, :5]), base[:, 5:]), axis=1)
        values = base
        slots=jnp.arange(12)
        with jax.enable_x64(True):
            # Products must reproduce Python float/round at e.g. 50*1.1*1.15.
            artifact_damage=jnp.prod(self.value(state,'damage')[:2].astype(jnp.float64))
            artifact_initiative=jnp.prod(self.value(state,'initiative')[:2].astype(jnp.float64))
            factors=jnp.array([1.,artifact_damage,1.,1.,artifact_initiative,1.,1.],jnp.float64)
            artifacts=jnp.rint(values.astype(jnp.float64)*factors).astype(jnp.float32)
        artifacts=set_column(artifacts,3,artifacts[:,3]+jnp.sum(self.value(state,'armor')[:2]).astype(artifacts.dtype))
        values=jnp.where((slots==hero)[:,None],artifacts,values)
        with jax.enable_x64(True):
            factors=jnp.array([1.,self.value(state,'damage',2),1.,1.,self.value(state,'initiative',2),1.,1.],jnp.float64)
            banner=jnp.rint(values.astype(jnp.float64)*factors).astype(jnp.float32)
        # GmodifL POWER is a relative percentage, with integer truncation.
        accuracy=values[:,2].astype(jnp.int32)
        accuracy=accuracy+accuracy*self.value(state,'accuracy_percent',2)//100
        banner=set_column(banner,2,jnp.minimum(100,accuracy))
        banner=set_column(banner,3,banner[:,3]+jnp.asarray(self.value(state,'armor',2)).astype(banner.dtype))
        values=jnp.where(((slots<6)&(state.unit_ids!=0))[:,None],banner,values)
        return values-base

    def counts(self,state):
        return jnp.sum(state.item_inventory[:,None]==jnp.arange(self.count)[None,:],axis=0)

    def observation(self,state):
        chest_loot = jnp.where(revealed_at(state, self.chest_positions)[:, None],
                               self.chest_loot[:, self.loot_kinds], 0)
        return jnp.concatenate(((state.item_inventory+1)/max(1,self.count),
                                (state.equipped+1)/max(1,self.count),chest_loot.reshape(-1),
                                state.item_charges_spent/float(TALISMAN_USES)))

    @property
    def metadata(self):
        return dict(items=list(self.items), slots=list(SLOT_NAMES),
                    policy=self.policy, requires_skills=self.require_skills,
                    skill_levels=list(self.skill_levels))
