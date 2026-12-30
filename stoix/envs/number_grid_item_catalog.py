"""Shared item definitions for the JAX campaigns and CUDA March.

This data module intentionally has no framework imports. Keep catalogue order
stable. Scroll and staff definitions are appended by the JAX campaign module.
"""
TALISMAN_USES = 5
(HEAL, REVIVE, SUMMON, STRIKE, DRAIN, DOT, BUFF, EXTRA_TURN, PARALYSIS, FEAR,
 TRANSFORM, LYCANTHROPY, WEAKEN) = range(13)
KIND_NAMES = ('heal', 'revive', 'summon', 'damage', 'drain', 'dot', 'damage_buff', 'extra_turn',
              'paralysis', 'fear', 'transform', 'lycanthropy', 'debuff_damage')
POISON, BURN, WATER = range(3)  # catalogue identifiers; tick order is poison, water, burn
# One-based JAX attack sources (number_grid_combat.ATTACK_TYPES).
EARTH, FIRE, WATER_SOURCE, DEATH, MIND, AIR = 2, 3, 4, 6, 7, 9
SOURCE_LABELS = {EARTH: 'Земля', FIRE: 'Огонь', WATER_SOURCE: 'Вода', DEATH: 'Смерть', MIND: 'Разум', AIR: 'Воздух'}
DOT_FIELDS = ('poison', 'burn', 'water')
# The four reference battle potions share the map potion inventory.
POTION_EFFECTS = {'healing': dict(kind=HEAL, amount=50), 'restoration': dict(kind=HEAL, amount=100),
                  'ointment': dict(kind=HEAL, amount=200), 'life': dict(kind=REVIVE, amount=1)}
# Reference summon templates (BATTLE_TEMPLATE_BY_NAME), by GUnits ID.
SUMMONS = (('squire', 'Squire', 'g000uu0001', 'Сквайр', 200),
           ('angel', 'Angel', 'g000uu0014', 'Ангел', 800),
           ('venerable_warrior', 'Venerable Warrior', 'g000uu0040', 'Старый ветеран', 800),
           ('imp', 'Imp', 'g000uu5034', 'Бес', 200),
           ('infernal_knight', 'Infernal Knight', 'g000uu0166', 'Адский рыцарь', 800),
           ('incubus', 'Incubus', 'g000uu0065', 'Инкуб', 800),
           ('zombie', 'Zombie', 'g000uu0087', 'Зомби', 400),
           ('skeleton_champion', 'Skeleton Champion', 'g000uu0089', 'Скелет-рыцарь', 800),
           ('vampire', 'Vampire', 'g000uu0083', 'Вампир', 800),
           ('lich', 'Lich', 'g000uu0084', 'Лич', 800),
           ('elder_vampire', 'Elder Vampire', 'g000uu0175', 'Высший вампир', 1000),
           # GItem 9012/9112 share attack g000aa9112 in Gtransf.dbf.
           ('elf_lord', 'Elf Lord', 'g000uu5008', 'Нейтральный лорд эльфов', 800),
           ('goblin', 'Goblin', 'g000uu5017', 'Гоблин', 200),
           ('orc', 'Orc', 'g000uu5013', 'Орк', 600),
           ('lizard_man', 'Lizard Man', 'g000uu5024', 'Человек-ящер', 600))
WEREWOLF = 'g000uu0092'


def _effect(kind, label, enemy=False, party=False, **values):
    return dict(kind=kind, label=label, enemy=enemy, party=party, **values)


def _damage(amount, source, party=True):
    who = 'вражескому отряду' if party else 'врагу'
    return _effect(STRIKE, f'Урон {who}: {amount}, {SOURCE_LABELS[source].lower()}, точность 80%',
                   True, party, amount=amount, accuracy=80, source=source)


def _drain(amount, share=False):
    extra = '; излишек лечит отряд' if share else ''
    return _effect(DRAIN, f'Похищение жизни у вражеского отряда: {amount}, точность 80%; '
                   f'герой лечится на половину урона{extra}', True, True,
                   amount=amount, accuracy=80, source=DEATH, share=share)


def _dot(dot, amount, party):
    name = ('Яд', 'Ожог', 'Обморожение')[dot]
    who = 'вражескому отряду' if party else 'врагу'
    source = (DEATH, FIRE, WATER_SOURCE)[dot]
    return _effect(DOT, f'{name} {who}, источник {SOURCE_LABELS[source]}, точность 80%, '
                   f'{amount} HP за срабатывание, растущий шанс снятия', True, party,
                   amount=amount, dot=dot, source=source, accuracy=80)


# Orb/talisman effects by base name; IDs are G000IG90xx (orb) and 91xx (talisman).
EFFECTS = (
    ('healing', 'Healing', 16, 400, _effect(HEAL, 'Лечение союзника: +100 HP', amount=100)),
    ('restoration', 'Restoration', 17, 400, _effect(HEAL, 'Лечение отряда: +30 HP', party=True, amount=30)),
    ('regeneration', 'Regeneration', 18, 600, _effect(HEAL, 'Лечение отряда: +75 HP', party=True, amount=75)),
    ('life', 'Life', 19, 800, _effect(REVIVE, 'Воскрешение союзника с 50% HP', amount=1, percent=50)),
    ('vigor', 'Vigor', 20, 400, _effect(BUFF, 'Отряду: +25% урона до конца боя',
                                        party=True, multiplier=1.25)),
    ('strength', 'Strength', 21, 600, _effect(BUFF, 'Отряду: +50% урона до конца боя',
                                              party=True, multiplier=1.5)),
    ('fire', 'Fire', 22, 400, _damage(25, FIRE)),
    ('inferno', 'Inferno', 23, 600, _damage(75, FIRE)),
    ('nosferat', 'Nosferat', 24, 600, _drain(25)),
    ('vampire', 'Vampire', 25, 800, _drain(75)),
    ('elder_vampires', 'Elder Vampires', 26, 1000, _drain(75, True)),
    ('thunder', 'Thunder', 27, 400, _damage(100, AIR, party=False)),
    ('lightning', 'Lightning', 28, 600, _damage(50, AIR)),
    ('earth', 'Earth', 29, 400, _damage(25, EARTH)),
    ('stone_rain', 'Stone Rain', 30, 600, _damage(75, EARTH)),
    ('water', 'Water', 31, 400, _damage(25, WATER_SOURCE)),
    ('icefall', 'Icefall', 32, 600, _damage(75, WATER_SOURCE)),
    ('poison', 'Poison', 33, 400, _dot(POISON, 20, False)),
    ('venom', 'Venom', 34, 600, _dot(POISON, 30, False)),
    ('bane', 'Bane', 35, 400, _dot(POISON, 10, True)),
    ('thanatos', 'Thanatos', 36, 800, _dot(POISON, 30, True)),
    ('frost', 'Frost', 37, 400, _dot(WATER, 10, True)),
    ('freezing', 'Freezing', 38, 600, _dot(WATER, 30, True)),
    ('fear', 'Fear', 39, 600, _effect(PARALYSIS, 'Длительный паралич врага, Разум, точность 80%, растущий шанс снятия',
                                     True, source=MIND, accuracy=80)),
    ('witches', 'Witches', 40, 800, _effect(TRANSFORM, 'Превращение врага в беса, Разум, точность 80%',
                                           True, source=MIND, accuracy=80)),
)
ORB_ONLY = (
    ('flame', 'Orb of Flame', 'G000IG9041', 1000, _dot(BURN, 15, True)),
    ('weakening', 'Orb of Weakening', 'G000IG9042', 1000,
     _effect(WEAKEN, 'Урон врага ×0,67 до конца боя, Разум', True, source=MIND, multiplier=.67)),
    ('rage', 'Orb of Rage', 'G000IG9043', 1000, _effect(EXTRA_TURN, 'Союзник ходит ещё раз в этом раунде')),
    # Reference-only: no GItem.dbf row in the installed Rise of the Elves.
    ('lycanthropy', 'Orb of Lycanthropy', None, 0,
     _effect(LYCANTHROPY, 'Превращение врага в оборотня, Разум', True, source=MIND, form=WEREWOLF)),
)


def _catalog():
    orbs, talismans = [], []
    for key, name, gid, label, price in SUMMONS:
        index = 1+[s[0] for s in SUMMONS].index(key)
        effect = _effect(SUMMON, f'Призыв в бой: {label}', summon=gid)
        orbs.append(dict(key=key+'_orb', name=name+' Orb', game_id=f'G000IG90{index:02d}', price=price, **effect))
        talismans.append(dict(key=key+'_talisman', name=name+' Talisman', game_id=f'G000IG91{index:02d}',
                              price=price, **effect))
    for key, name, index, price, effect in EFFECTS:
        orbs.append(dict(key='orb_of_'+key, name='Orb of '+name, game_id=f'G000IG90{index:02d}',
                         price=price, **effect))
        talismans.append(dict(key='talisman_of_'+key, name='Talisman of '+name,
                              game_id=f'G000IG91{index:02d}', price=price, **effect))
    for key, name, gid, price, effect in ORB_ONLY:
        orbs.append(dict(key='orb_of_'+key, name=name, game_id=gid, price=price, **effect))
    talismans.append(dict(key='talisman_of_nightmare', name='Talisman of Nightmare', game_id='G000IG9141',
                          price=600, **_effect(FEAR, 'Страх: враг бежит из боя, Разум', True, source=MIND)))
    for item in orbs:
        item.update(category='orb', uses=1, label='Сфера: '+item['label'])
    for item in talismans:
        item.update(category='talisman', uses=TALISMAN_USES,
                    label=f'Талисман, {TALISMAN_USES} зарядов, раз за бой: '+item['label'])
    return tuple(orbs), tuple(talismans)


ORBS, TALISMANS = _catalog()
MAGIC_ITEMS = ORBS+TALISMANS
MAGIC_BY_KEY = {item['key']: item for item in MAGIC_ITEMS}
ARTIFACT, BANNER, BOOK, BOOTS, VALUABLE, USABLE, SCROLL, STAFF = range(8)
SELL_PERCENT = 20  # Installed Globals/GVars.DBF: SELL_RATIO.
SLOT_NAMES = ('Артефакт 1', 'Артефакт 2', 'Знамя', 'Книга', 'Сапоги')


def _item(key, name, gid, category, price, label, **effects):
    return dict(key=key, name=name, game_id='G000IG'+gid, category=category,
                price=price, label=label, **effects)


BASE_ITEMS = (
    _item('runic_key', 'Рунический ключ', '7114', VALUABLE, 0,
          'Ключ от Соляной темницы: доставьте его ко входу; не продаётся'),
    _item('shadow_scroll', 'Свиток: Тень', '5068', VALUABLE, 400,
          'Свиток невидимости: трофей, продажа за 80 золота', sell_price=80),
    # S101 trophies: invisibility is not implemented; the zero-value quest totem
    # must survive automatic sales until its scripted exchange.
    _item('sanctuera_scroll', 'Sanctuera scroll', '5051', VALUABLE, 600,
          'Свиток невидимости: эффект пока недоступен, продажа за 120 золота', sell_price=120),
    _item('agshlisga_totem', 'Agshlisga Totem', '7101', VALUABLE, 0,
          'Тотем Агшлисга: сценарный предмет для обмена'),
    # GItem G000IG5092. Its invisibility spell is unavailable in both campaign
    # catalogues; preserve the Charmed Child trophy and its 20% resale value.
    _item('illudere_terra_scroll', 'Illudere terra scroll', '5092', VALUABLE, 2000,
          'Свиток невидимости: трофей, продажа за 400 золота', sell_price=400),
    _item('runestone','Runestone','2001',ARTIFACT,500,'Герою: +10 брони',armor=10),
    _item('holy_chalice','Holy Chalice','2002',ARTIFACT,1000,'Герою: +15 брони',armor=15),
    _item('skull_bracers','Skull Bracers','2003',ARTIFACT,1500,'Герою: +20 брони',armor=20),
    _item('horn_of_awareness','Horn of Awareness','2004',ARTIFACT,2000,'Герою: +25 брони',armor=25),
    _item('etched_circlet','Etched Circlet','2005',ARTIFACT,2500,'Герою: +35 брони',armor=35),
    _item('rusted_shackles','Rusted Shackles','2007',ARTIFACT,1500,'Герой отступает немедленно',instant_retreat=True),
    _item('dwarven_bracer','Dwarven Bracer','3001',ARTIFACT,500,'Герою: +10% урона',damage=1.10),
    _item('unholy_chalice','Unholy Chalice','3002',ARTIFACT,1000,'Герою: +15% урона',damage=1.15),
    _item('ring_of_strength','Ring of Strength','3003',ARTIFACT,1500,'Герою: +20% урона',damage=1.20),
    _item('runic_blade','Runic Blade','3004',ARTIFACT,2000,'Герою: +25% урона',damage=1.25),
    _item('mjolnirs_crown',"Mjolnir's Crown",'3005',ARTIFACT,2500,'Герою: +35% урона',damage=1.35),
    _item('ring_of_ages','Ring of the Ages','3006',ARTIFACT,3750,'Герою: +40% урона, +25% инициативы',damage=1.40,initiative=1.25),
    _item('bethrezens_claw',"Bethrezen's Claw",'3007',ARTIFACT,5000,'Герою: +40% урона, +50% инициативы',damage=1.40,initiative=1.50),
    _item('soul_crystal','Soul Crystal','3015',ARTIFACT,2000,'После попадания: паралич, 80%, Разум',status='paralysis',chance=.8,source=7),
    _item('horn_of_incubus','Horn of Incubus','3016',ARTIFACT,2000,'После попадания: окаменение, 80%, Земля',status='paralysis',chance=.8,source=2),
    _item('unholy_dagger','Unholy Dagger','3017',ARTIFACT,1500,'Герою: лечение на 25% нанесённого урона',drain=True),
    _item('wight_blade','Wight Blade','3018',ARTIFACT,5000,'После попадания: понижение формы, 75%, Смерть',status='decay',chance=.75,source=6),
    _item('thanatos_blade','Thanatos Blade','3019',ARTIFACT,1500,'После попадания: яд 20 HP, 80%, 1–6 ходов',status='poison',chance=.8,source=6,poison=20),
    _item('skull_of_thanatos','Skull of Thanatos','3020',ARTIFACT,3750,'После попадания: яд 35 HP, 80%, 1–6 ходов',status='poison',chance=.8,source=6,poison=35),
    _item('hags_ring',"Hag's Ring",'3021',ARTIFACT,2500,'После попадания: превращение, 70%, Разум',status='imp',chance=.7,source=7),
    _item('lute_of_charming','Lute of Charming','3022',ARTIFACT,1500,'Скидка 10% у торговцев',discount=10),
    _item('banner_protection','Banner of Protection','1001',BANNER,1000,'Отряду: +10 брони',armor=10,priority=3),
    _item('banner_resistance','Banner of Resistance','1002',BANNER,3000,'Отряду: +15 брони',armor=15,priority=7),
    _item('banner_striking','Banner of Striking','1003',BANNER,1000,'Отряду: +10% точности',accuracy_percent=10,priority=2),
    _item('banner_battle','Banner of Battle','1004',BANNER,3000,'Отряду: +15% точности',accuracy_percent=15,priority=6),
    _item('banner_speed','Banner of Speed','1005',BANNER,1000,'Отряду: +10% инициативы',initiative=1.10,priority=1),
    _item('banner_celerity','Banner of Celerity','1006',BANNER,3000,'Отряду: +15% инициативы',initiative=1.15,priority=5),
    _item('banner_strength','Banner of Strength','1007',BANNER,1000,'Отряду: +10% урона',damage=1.10,priority=4),
    _item('banner_might','Banner of Might','1008',BANNER,3000,'Отряду: +15% урона',damage=1.15,priority=8),
    _item('banner_fortitude','Banner of Fortitude','1015',BANNER,5000,'Отряду: +20 брони',armor=20,priority=10),
    _item('banner_war','Banner of War','1016',BANNER,5000,'Отряду: +20% урона',damage=1.20,priority=11),
    _item('banner_health','Banner of Health','1017',BANNER,5000,'Отряду: +10% регенерации при отдыхе',regeneration=1,priority=9),
    _item('tome_air','Tome of Air','4001',BOOK,400,'Герою: защита от первой атаки Воздуха',ward=256),
    _item('tome_water','Tome of Water','4002',BOOK,400,'Герою: защита от первой атаки Воды',ward=8),
    _item('tome_earth','Tome of Earth','4003',BOOK,400,'Герою: защита от первой атаки Земли',ward=2),
    _item('tome_fire','Tome of Fire','4004',BOOK,400,'Герою: защита от первой атаки Огня',ward=4),
    _item('tome_war','Tome of War','4005',BOOK,600,'Отряду: +25% опыта за бой',experience=True),
    _item('tome_arcanum','Tome of Arcanum','4006',BOOK,900,'Разрешает сферы в боевых слотах героя',orbs=True),
    _item('tome_sorcery','Tome of Sorcery','4007',BOOK,1200,'Разрешает талисманы в боевых слотах героя',talismans=True),
    _item('tome_mind','Tome of Thought','4008',BOOK,900,'Герою: защита от первой атаки Разума',ward=64),
    _item('elven_boots','Elven Boots','1010',BOOTS,1200,'Движение по лесу: 2 очка',forest=True),
    _item('elemental_boots','Boots of the Elements','1011',BOOTS,1600,'Движение по воде: 2 очка',water=True),
    _item('boots_speed','Boots of Speed','8003',BOOTS,400,'Отряду: +20% очков движения',movement_percent=20),
    _item('boots_traveling','Boots of Traveling','8004',BOOTS,1200,'Отряду: +40% очков движения',movement_percent=40),
    _item('boots_seven_leagues','Boots of Seven Leagues','8005',BOOTS,2000,'Отряду: +60% очков движения',movement_percent=60),
    *(_item(key,name,str(7001+i),VALUABLE,price,
            f'Цена продажи: {price*SELL_PERCENT//100} золота',sell_price=price*SELL_PERCENT//100)
      for i,(key,name,price) in enumerate((
          ('bronze_ring','Bronze Ring',250),('silver_ring','Silver Ring',500),
          ('emerald','Emerald',750),('gold_ring','Gold Ring',1000),('ruby','Ruby',1250),
          ('sapphire','Sapphire',1500),('diamond','Diamond',1750),
          ('ancient_relic','Ancient Relic',2000),('royal_scepter','Royal Scepter',2500),
          ('imperial_crown','Imperial Crown',5000)))),
    # Orbs and talismans: hero battle slots, number_grid_battle_items.
    *(dict(key=p['key'],name=p['name'],game_id=p['game_id'],category=USABLE,price=p['price'],label=p['label'])
      for p in MAGIC_ITEMS),
)
