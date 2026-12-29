"""An independent six-encounter course. Coordinates are zero-based, (row, column)."""
from itertools import permutations, product


BOARD = (
    "............",
    ".0...1....2.",
    "............",
    "...#....#...",
    "...#........",
    ".....SS.....",
    ".....SS.....",
    "........#...",
    "...#....#...",
    "............",
    ".3....4...5.",
    "............",
)

# Small subset of the project's units, frozen for standalone reproduction.
# Max HP, base damage, initiative. All have 80 accuracy, 0 armor and 5% regen.
STATS = {
    "possessed": (120, 25, 50),
    "duke": (150, 50, 50),
    "cultist": (45, 15, 40),
    "goblin": (50, 15, 30),
    "goblin_archer": (40, 15, 50),
    "orc": (200, 55, 40),
    "squire": (100, 25, 50),
}
PARTY = ("possessed", "duke", "possessed", "cultist")
# The first two enemies occupy the front. The third is in front unless ranged.
SQUADS = (
    ("goblin", "goblin", "goblin"),
    ("goblin", "squire", "goblin_archer"),
    ("goblin", "orc", "goblin"),
    ("squire", "squire", "goblin"),
    ("goblin", "orc", "goblin_archer"),
    ("squire", "squire", "goblin_archer"),
)
MOVES = ((-1,-1), (-1,0), (-1,1), (0,-1), (0,1), (1,-1), (1,0), (1,1), (0,0))
HEIGHT, WIDTH = len(BOARD), len(BOARD[0])
N = WIDTH * HEIGHT
NAV = N * 64 * 2
FIGHT = 6 * 4 * 4 * 27
STATES = NAV + FIGHT
MAX_DAYS = 10
MAX_ROUNDS = 12
NAME = "six"
SOURCE = "six.cu"
MAX_MAP_STEPS = 10 * MAX_DAYS
MAX_BATTLE_STEPS = 4 * MAX_ROUNDS * len(SQUADS)
PATH_BYTES = 4
EXTRA_COUNTERS = ()


def pack(values, bits=8):
    return sum(int(x) << (j*bits) for j,x in enumerate(values))


def battle_orders(squad):
    # Initiative + uniform [0,10) gives a uniform permutation within each tier.
    # Every pair of different base initiatives here differs by at least 10.
    ranks = [STATS[u][2] for u in PARTY + squad]
    tiers = sorted(set(ranks), reverse=True)
    if any((x-y) < 10 for x,y in zip(tiers, tiers[1:])):
        raise ValueError("Overlapping initiative ranges require individual rolls")
    groups = [list(permutations(i for i,t in enumerate(ranks) if t==r)) for r in tiers]
    return [pack(sum(ids, ()), 3) for ids in product(*groups)]


def board_tables():
    if not all(len(row)==WIDTH for row in BOARD) or N > 255:
        raise ValueError("Invalid byte-addressed board")
    flat = "".join(BOARD)
    starts = [i for i,x in enumerate(flat) if x=='S']
    if len(starts)!=4 or any(flat.count(str(i))!=1 for i in range(6)):
        raise ValueError("Expected 4 spawns and 6 enemy squads")
    foes = [divmod(flat.index(str(i)), WIDTH) for i in range(6)]
    zones, legal, choices = [], [], []
    for cell in range(N):
        y,x = divmod(cell,WIDTH)
        mask = sum((1<<i) for i,(r,c) in enumerate(foes) if max(abs(r-y),abs(c-x))<=1)
        if mask.bit_count()>1 or (mask and cell in starts):
            raise ValueError("Overlapping encounters or spawn in enemy zone")
        zones.append(mask)
        acts = [i for i,(dy,dx) in enumerate(MOVES)
                if 0<=y+dy<HEIGHT and 0<=x+dx<WIDTH and BOARD[y+dy][x+dx]!='#']
        # A wall can never be visited. Its table row still has a safe dummy entry.
        if not acts or flat[cell]=='#':
            acts = [8]
        legal.append(sum(1<<a for a in acts))
        choices.append((len(acts), pack(acts, 4)))
    return starts, zones, legal, choices


def tables():
    starts, zones, legal, choices = board_tables()
    def array(name, values, typ="unsigned"):
        vals = ",".join(str(x) for x in values)
        return f"__device__ const {typ} {name}[]={{ {vals} }};\n"
    orders = [battle_orders(s) for s in SQUADS]
    # Small read-only LUTs contain geography, stats, and initiative permutations only.
    # There is no state-to-action path or cached combat outcome.
    out = f"""constexpr int STATE_BITS=15, TRAJECTORY={MAX_MAP_STEPS+MAX_BATTLE_STEPS};
constexpr int CELLS={N}, NAV={NAV}, STATES={STATES};
constexpr int DAYS={MAX_DAYS}, ROUNDS={MAX_ROUNDS};
constexpr unsigned PARTY={pack(STATS[u][0] for u in PARTY)}u;
"""
    out += array("start_pos", starts)
    out += array("zone", zones)
    out += array("valid", legal)
    out += array("num_moves", (n for n,_ in choices))
    out += array("choices", (v for _,v in choices), "unsigned long long")
    out += array("delta", [y*WIDTH+x for y,x in MOVES], "int")
    out += array("foe_hp", [pack(STATS[u][0] for u in s) for s in SQUADS])
    out += array("foe_damage", [pack(STATS[u][1] for u in s) for s in SQUADS])
    out += array("front_mask", [3 if s[2]=="goblin_archer" else 7 for s in SQUADS])
    out += array("norders", [len(s) for s in orders])
    out += array("order_base", [sum(map(len,orders[:i])) for i in range(len(orders))])
    out += array("orders", sum(orders, []))
    return out


def features():
    """Network inputs, not trainable state IDs. Identical observations are evaluated once."""
    import numpy as np
    inputs=np.zeros((STATES,32),dtype=np.float32)
    flat="".join(BOARD)
    y,x=np.divmod(np.arange(N),WIDTH)
    # Vectorize the grid of observations to keep the process start-up small.
    nav=inputs[:NAV].reshape(64,2,N,32)
    for f in range(6):
        alive=((np.arange(64)>>f)&1).reshape(64,1,1)
        r,c=divmod(flat.index(str(f)),WIDTH)
        dx,dy=c-x,r-y
        nav[:,:,:,4*f]=alive
        nav[:,:,:,4*f+1]=alive*np.clip(dx/3,-1,1)
        nav[:,:,:,4*f+2]=alive*np.clip(dy/3,-1,1)
        nav[:,:,:,4*f+3]=alive*np.maximum(np.abs(dx),np.abs(dy))/10
    nav[:,:,:,24]=(x-5.5)/6
    nav[:,:,:,25]=(y-5.5)/6
    nav[:,1,:,26]=1
    nav[:,:,:,27]=np.array([i.bit_count() for i in range(64)])[:,None,None]/6
    nav[:,:,:,28]=np.abs(y-5.5)/6
    nav[:,:,:,29]=np.abs(x-5.5)/6
    nav[:,:,:,30]=1
    for key in range(FIGHT):
        kind,code=divmod(key,27)
        who,health=divmod(kind,4)
        focus,hurt=divmod(health,2)
        group,actor=divmod(who,4)
        row=inputs[NAV+key]
        row[actor]=1
        row[4+group]=1
        for slot,unit in enumerate(SQUADS[group]):
            bucket=code//(3**slot)%3
            row[10+slot*3+bucket]=1
            if bucket:
                row[19+slot]=STATS[unit][1]/55
                row[22+slot]=STATS[unit][0]/200
        row[25]=hurt
        row[26]=int(SQUADS[group][2]=='goblin_archer')
        row[27]=focus
        row[28]=focus*hurt
        row[29]=actor==3
        row[30]=-1
    inputs[:,31]=1
    return inputs


def action_mask():
    """CPU-side legal action mask for decoding the exported neural network."""
    import numpy as np
    legal = np.zeros((STATES,9),dtype=bool)
    map_bits = np.tile(board_tables()[2],128)
    legal[:NAV] = (map_bits[:,None] & (1<<np.arange(9)))!=0
    for key in range(FIGHT):
        state,code=divmod(key,27)
        grp,who=divmod(state//4,4)
        active=[i for i in range(3) if code//(3**i)%3]
        front=2 if SQUADS[grp][2]=="goblin_archer" else 3
        group=[i for i in active if i<front] or active
        targets=[i for i in group if abs(who-i)<=1] or group
        legal[NAV+key,3]=True
        legal[NAV+key,[0] if who==3 else targets]=True
    return legal


def greedy_policy(model):
    """Decode only from the MLP parameters, without CUDA or learned tables."""
    import numpy as np
    raw=np.tanh(features() @ model["w1"]) @ model["w2"]
    logits=raw[:,:9].copy()
    logits[NAV:,:4]=raw[NAV:,10:14]
    return np.argmax(np.where(action_mask(),logits,-np.inf),axis=1)
