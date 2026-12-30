"""Shared potions definitions for the JAX and CUDA campaign engines."""

HP, DAMAGE, ACCURACY, ARMOR, INITIATIVE = range(5)
# Secondary damage/accuracy columns of the 7-column potion layers. User request
# 2026-10-19: potions act only on the primary attack, like banners and artifacts.
# Installed Gmodif/GmodifL give all of them the same L_ATTACK class (QTY_DAMAGE,
# POWER percentages); D2ModdingToolset notes DOT damage ignores attack modifiers.
# These columns stay zero; the Python reference also boosted them.
SECONDARY_COLUMNS = (5, 6)


def _p(key, name, gid, effect, amount, duration='temporary', price=800):
    stat = dict(health=HP, damage=DAMAGE, accuracy=ACCURACY, armor=ARMOR,
                initiative=INITIATIVE).get(effect, -1)
    elements={'Fire':'Огонь','Water':'Вода','Earth':'Земля','Air':'Воздух'}
    suffix=dict(health='% к HP',damage='% к урону',accuracy='% к точности',
                armor=' брони',initiative='% к инициативе')
    label = ('+'+str(amount)+' HP' if effect == 'heal' else 'Воскрешение с 1 HP'
             if effect == 'revive' else 'Защита от первой атаки: '+elements[effect[5:]]
             if effect.startswith('ward_') else '+'+str(amount)+suffix[effect])
    return dict(key=key, name=name, game_id='G000IG'+gid, effect=effect,
                amount=amount, duration=duration, stat=stat, price=price, label=label)


POTIONS = (
    _p('healing','Банка исцеления','0005','heal',50,'instant',150),
    _p('restoration','Бутыль лечения','0006','heal',100,'instant',300),
    _p('ointment','Целебная мазь','0018','heal',200,'instant',600),
    _p('life','Зелье воскрешения','0001','revive',1,'instant',400),
    _p('protection','Зелье защиты','0002','armor',15,price=200),
    _p('bark','Зелье коры дерева','0003','armor',30,price=450),
    _p('invulnerability','Эликсир неуязвимости','0017','armor',50,price=700),
    _p('striking','Зелье меткости','0008','accuracy',15,price=200),
    _p('accuracy','Зелье точности','0009','accuracy',30,price=450),
    _p('swiftness','Зелье проворства','0011','initiative',15,price=200),
    _p('speed','Зелье скорости','0012','initiative',30,price=450),
    _p('celerity','Эликсир быстроты','0019','initiative',60,price=700),
    _p('vigor','Зелье бодрости','0014','damage',15,price=200),
    _p('strength','Зелье силы','0015','damage',30,price=450),
    _p('might','Эликсир энергии','0020','damage',50,price=700),
    _p('iron_skin','Зелье железной кожи','0004','armor',10,'permanent'),
    _p('highfather','Эликсир Всевышнего','0007','health',15,'permanent'),
    _p('fortune','Эликсир удачи','0010','accuracy',10,'permanent'),
    _p('quicksilver','Эликсир инициативы','0013','initiative',10,'permanent'),
    _p('titan','Эликсир Силы титана','0016','damage',10,'permanent'),
    _p('fire_ward','Эликсир защиты от Огня','0024','ward_Fire',0,price=400),
    _p('water_ward','Эликсир защиты от Воды','0022','ward_Water',0,price=400),
    _p('earth_ward','Эликсир защиты от Земли','0023','ward_Earth',0,price=400),
    _p('air_ward','Эликсир защиты от Воздуха','0021','ward_Air',0,price=400),
)
POTION_BY_KEY = {p['key']: p for p in POTIONS}
