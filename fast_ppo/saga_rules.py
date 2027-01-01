"""The Legions saga. Keys in the data files use the native 6-character object suffix."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAP_DIR = ROOT / "maps" / "legions"
DUKE_XP_UNIT = 8
DUKE_REWARDS = dict(xp=1/DUKE_XP_UNIT, level=24, leadership=8, win_xp=1)
TOWN_XP_UNIT = 128
TOWN_PROFILES = ("three-towns","town-finish")
FINISH_COUNTERS = ("finish_26","finish_19","finish_12","finish_charted","finish_adjacent")
TOWN_DUKE_REWARDS = dict(DUKE_REWARDS, xp=1/TOWN_XP_UNIT)
TOWN_METRICS = ("unique","taken","lost","defended","pair")
TOWN_COUNTERS = (*(f"target_{key}_{j}" for key in TOWN_METRICS for j in range(3)),
                 "target_peak_1","target_peak_2","target_peak_3","target_offered","target_hires")
OPENING_XP_UNIT = 32
OPENING_REWARDS = dict(DUKE_REWARDS, xp=1/OPENING_XP_UNIT, win_xp=0)
NAMES = ("the_broken_seal", "bethrezens_retreat", "the_dark_alliance", "the_salty_dungeon",
         "darkness_and_light", "the_ambush", "the_prince_of_hell")
TITLES = ("Разрушенная печать", "Бегство Бетрезена", "Тёмный союз", "Соляная темница",
          "Тьма и свет", "Засада", "Принц Ада")
GOALS = ("Победить Гимнера", "Вывести Бетрезена на север", "Привести Бетрезена к Хьюберту",
         "Достать рунический ключ и освободить Астерота", "Удержать Суллонию, Зал Тунсена и Малорин",
         "Разбить Астерота", "Защитить разлом и победить Утера-демона")
# The first entry always identifies the persistent Duke. Positions in a party and
# runtime IDs of generic unit types are never used as identity tests for a quest.
CONTROLLERS = (
    ("KC0000",),
    ("KC0001", "KC0013"),
    ("KC0001", "KC0006", "KC0057", "KC004B"),
    ("KC0000",),
    ("KC0001", "KC001F"),
    ("KC0001", "KC0013", "KC0006", "KC0030", "KC002F", "KC002D"),
    ("KC0002", "KC00BA", "KC0077"),
)
RACES = {"G000RR0000": 2, "G000RR0001": 3, "G000RR0002": 1, "G000RR0003": 4, "G000RR0004": 0}
SIDES = ("NEUTRAL", "HERETIC", "HUMAN", "DWARF", "UNDEAD")
SIDE_LABELS = ("Нейтралы", "Легионы", "Империя", "Горные кланы", "Орды нежити")
QUEST_ITEMS = frozenset({"runic_key", "agshlisga_totem"})
# These are episode budgets. They are separate from the training wall clock.
DAYS = (100, 125, 150, 200, 220, 160, 190)
LIMITS = (3000, 4608, 5888, 5504, 7500, 8192, 8192)


def scenario(value):
    """Return a one-based mission number."""
    name = str(value).strip().lower()
    if name.startswith("s10") and len(name) == 4 and name[-1] in "0123456":
        return int(name[-1]) + 1
    if name in NAMES:
        return NAMES.index(name) + 1
    if name in tuple("1234567"):
        return int(name)
    raise ValueError(f"Unknown Legions mission {value!r}")
