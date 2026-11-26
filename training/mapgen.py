"""Procedural UDMF WAD generator and multi-tier map pool for DevForge DOOM."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Iterable

from doom_env.wad import Lump, write_wad

CELL_SIZE = 64.0

# Thing DoomEdNums
THINGS = {
    "P": 1,     # Player 1 start
    "r": 13,    # RedCard
    "b": 5,     # BlueCard
    "y": 6,     # YellowCard
    "z": 3004,  # Zombieman
    "s": 9,     # ShotgunGuy
    "i": 3001,  # Imp
    "d": 3002,  # Demon
    "c": 65,    # ChaingunGuy
    "h": 2011,  # Stimpack
    "H": 2012,  # Medikit
    "v": 2018,  # GreenArmor
    "a": 2007,  # Clip
    "A": 2008,  # Shells
    "g": 2001,  # Shotgun
    "m": 2002,  # Chaingun
    "x": 2035,  # ExplosiveBarrel
}

DOOR_CHARS = {"D", "R", "B", "Y"}
LOCK_BY_DOOR = {
    "D": 0,
    "R": 129,  # Red key (card or skull)
    "B": 130,  # Blue key
    "Y": 131,  # Yellow key
}
DOOR_TEXTURES = {
    "D": "BIGDOOR2",
    "R": "DOORRED",
    "B": "DOORBLU",
    "Y": "DOORYEL",
}

WALL_TEXTURES = (
    "STARTAN2", "STONE2", "STONE3", "GRAY1", "GRAY4", "BROWN1",
    "BROWNGRN", "METAL1", "PIPE2", "WOOD1", "BRICK1", "TEKWALL1",
    "MARBLE1", "REDWALL",
)
FLOOR_FLATS = ("FLOOR0_1", "FLOOR4_8", "FLOOR5_1", "FLOOR7_1", "FLAT1_1", "FLAT14")
CEIL_FLATS = ("CEIL1_1", "CEIL3_5", "CEIL5_1")


def grid_to_udmf(grid: list[str], player_angle: int = 0) -> str:
    """Compile a 2D ASCII grid (row 0 = north/top) into a valid ZDoom UDMF TEXTMAP string.

    Legend:
      '#' = solid wall (void)
      '.' = open floor
      'P' = player start on floor
      'E' = exit sector (walk-over Exit_Normal)
      'D' = normal manual door
      'R','B','Y' = red/blue/yellow locked door
      things: r,b,y (keys), z,s,i,d,c (monsters), h,H,v,a,A,g,m,x (items/barrels)
    """
    rows = len(grid)
    cols = len(grid[0])

    # Deterministic visual theme seeded from map layout so every distinct map looks distinct
    theme_rng = random.Random(hash(("".join(grid), player_angle)))
    wall_tex = theme_rng.choice(WALL_TEXTURES)
    floor_tex_main = theme_rng.choice(FLOOR_FLATS)
    ceil_tex_main = theme_rng.choice(CEIL_FLATS)
    ceil_height_main = theme_rng.choice((112, 128, 144, 160))
    light_level = theme_rng.choice((152, 176, 192, 216))

    def cell(r: int, c: int) -> str:
        if 0 <= r < rows and 0 <= c < cols:
            return grid[r][c]
        return "#"

    def is_open(ch: str) -> bool:
        return ch != "#"

    # Assign sector IDs:
    # - Connected floor components share a floor sector (keeps sector count tiny).
    # - Each door cell gets its own sector (ceil=0).
    # - Exit cells share an exit sector (or one per exit cell).
    sec_id = [[-1] * cols for _ in range(rows)]
    sectors: list[dict] = []

    def add_sector(floor_tex: str, ceil_h: int) -> int:
        sid = len(sectors)
        sectors.append({"floor": floor_tex, "ceil_h": ceil_h})
        return sid

    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            if not is_open(ch) or sec_id[r][c] != -1:
                continue
            if ch in DOOR_CHARS:
                sec_id[r][c] = add_sector("FLAT5_4", 0)
            elif ch == "E":
                sec_id[r][c] = add_sector("GATE3", ceil_height_main)
            else:
                sid = add_sector(floor_tex_main, ceil_height_main)
                stack = [(r, c)]
                sec_id[r][c] = sid
                while stack:
                    cr, cc = stack.pop()
                    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and sec_id[nr][nc] == -1:
                            nch = grid[nr][nc]
                            if is_open(nch) and nch not in DOOR_CHARS and nch != "E":
                                sec_id[nr][nc] = sid
                                stack.append((nr, nc))

    # Vertex deduplication: grid corner (vr, vc) where row r spans y in [(rows-1-r)*64, (rows-r)*64]
    # Wait: row 0 at top (+y) gives intuitive top-down layout!
    vert_map: dict[tuple[int, int], int] = {}
    verts: list[tuple[float, float]] = []

    def get_vert(vr: int, vc: int) -> int:
        key = (vr, vc)
        if key not in vert_map:
            vert_map[key] = len(verts)
            verts.append((vc * CELL_SIZE, (rows - vr) * CELL_SIZE))
        return vert_map[key]

    sidedefs: list[str] = []
    linedefs: list[str] = []

    def add_side(sector: int, top: str = "-", mid: str = "-", bot: str = "-") -> int:
        idx = len(sidedefs)
        sidedefs.append(
            f'sidedef {{ sector = {sector}; texturetop = "{top}"; texturemiddle = "{mid}"; texturebottom = "{bot}"; }}'
        )
        return idx

    # Emit boundary lines between distinct sectors (or sector and void).
    # Doom convention: sidefront is to the RIGHT of v1 -> v2.
    # For cell (r, c) with corners:
    #   NW=(r, c), NE=(r, c+1), SE=(r+1, c+1), SW=(r+1, c)
    # Going clockwise around (r, c):
    #   North edge: NW -> NE (front=cell(r,c), back=cell(r-1,c))
    #   East edge:  NE -> SE (front=cell(r,c), back=cell(r,c+1))
    #   South edge: SE -> SW (front=cell(r,c), back=cell(r+1,c))
    #   West edge:  SW -> NW (front=cell(r,c), back=cell(r,c-1))
    # To avoid duplicates on shared edges between two open sectors, only emit each edge once.
    emitted_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    def edge_pair(r: int, c: int, direction: str):
        if direction == "N":
            return (r, c), (r, c + 1), r - 1, c
        if direction == "E":
            return (r, c + 1), (r + 1, c + 1), r, c + 1
        if direction == "S":
            return (r + 1, c + 1), (r + 1, c), r + 1, c
        return (r + 1, c), (r, c), r, c - 1

    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            s_here = sec_id[r][c]
            if s_here < 0:
                continue
            for direction in ("N", "E", "S", "W"):
                p1, p2, nr, nc = edge_pair(r, c, direction)
                undirected = (min(p1, p2), max(p1, p2))
                if undirected in emitted_edges:
                    continue
                nch = cell(nr, nc)
                s_there = sec_id[nr][nc] if (0 <= nr < rows and 0 <= nc < cols) else -1
                if s_here == s_there:
                    continue
                emitted_edges.add(undirected)

                # Ensure if one side is void (-1), the open sector is sidefront
                if s_there < 0:
                    v1, v2 = get_vert(*p1), get_vert(*p2)
                    mid_tex = "DOORTRAK" if ch in DOOR_CHARS else wall_tex
                    sf = add_side(s_here, mid=mid_tex)
                    linedefs.append(f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; blocking = true; dontpegbottom = true; }}")
                    continue

                # Two open sectors: orient so door sector is sideback (standard Doom door convention)
                if ch in DOOR_CHARS and nch not in DOOR_CHARS:
                    # Flip so nch is front, door is back
                    v1, v2 = get_vert(*p2), get_vert(*p1)
                    front_s, back_s = s_there, s_here
                    door_ch = ch
                    front_ch, back_ch = nch, ch
                else:
                    v1, v2 = get_vert(*p1), get_vert(*p2)
                    front_s, back_s = s_here, s_there
                    door_ch = nch if nch in DOOR_CHARS else None
                    front_ch, back_ch = ch, nch

                if door_ch is not None:
                    dtex = DOOR_TEXTURES[door_ch]
                    lock = LOCK_BY_DOOR[door_ch]
                    sf = add_side(front_s, top=dtex)
                    sb = add_side(back_s)
                    if lock == 0:
                        linedefs.append(
                            f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; "
                            f"special = 12; arg0 = 0; arg1 = 16; arg2 = 150; playeruse = true; monsteruse = true; repeatspecial = true; }}"
                        )
                    else:
                        linedefs.append(
                            f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; "
                            f"special = 13; arg0 = 0; arg1 = 16; arg2 = 0; arg3 = {lock}; playeruse = true; monsteruse = false; repeatspecial = true; }}"
                        )
                elif front_ch == "E" or back_ch == "E":
                    sf = add_side(front_s)
                    sb = add_side(back_s)
                    linedefs.append(
                        f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; "
                        f"special = 243; playercross = true; }}"
                    )
                else:
                    sf = add_side(front_s)
                    sb = add_side(back_s)
                    linedefs.append(
                        f"linedef {{ v1 = {v1}; v2 = {v2}; sidefront = {sf}; sideback = {sb}; twosided = true; }}"
                    )

    # Things
    things: list[str] = []
    for r in range(rows):
        for c in range(cols):
            ch = grid[r][c]
            if ch in THINGS:
                tx = (c + 0.5) * CELL_SIZE
                ty = (rows - r - 0.5) * CELL_SIZE
                ang = player_angle if ch == "P" else 0
                things.append(
                    f"thing {{ x = {tx:.1f}; y = {ty:.1f}; angle = {ang}; type = {THINGS[ch]}; "
                    f"skill1 = true; skill2 = true; skill3 = true; skill4 = true; skill5 = true; single = true; }}"
                )

    lines = ['namespace = "zdoom";']
    for vx, vy in verts:
        lines.append(f"vertex {{ x = {vx:.1f}; y = {vy:.1f}; }}")
    for sec in sectors:
        lines.append(
            f'sector {{ texturefloor = "{sec["floor"]}"; textureceiling = "{ceil_tex_main}"; '
            f'heightfloor = 0; heightceiling = {sec["ceil_h"]}; lightlevel = {light_level}; }}'
        )
    lines.extend(sidedefs)
    lines.extend(linedefs)
    lines.extend(things)
    return "\n".join(lines) + "\n"


def write_grid_wad(path: str | Path, grids: dict[str, tuple[list[str], int]]) -> Path:
    """Write one or more maps {map_name: (grid, player_angle)} into a single PWAD."""
    lumps: list[Lump] = []
    for map_name, (grid, angle) in grids.items():
        textmap = grid_to_udmf(grid, player_angle=angle).encode("utf-8")
        lumps.append(Lump(map_name.upper(), b""))
        lumps.append(Lump("TEXTMAP", textmap))
        lumps.append(Lump("ENDMAP", b""))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_wad(out, lumps, kind=b"PWAD")
    return out


# ---------------------------------------------------------------------------
# Procedural multi-room level generator across the 4 hackathon tiers
# ---------------------------------------------------------------------------

@dataclass
class RoomRect:
    r0: int
    c0: int
    h: int
    w: int

    @property
    def center(self) -> tuple[int, int]:
        return self.r0 + self.h // 2, self.c0 + self.w // 2

    def interior_cells(self) -> list[tuple[int, int]]:
        return [(r, c) for r in range(self.r0, self.r0 + self.h) for c in range(self.c0, self.c0 + self.w)]


def _carve_grid_rooms(
    rng: random.Random,
    room_rows: int,
    room_cols: int,
    min_rw: int = 3,
    max_rw: int = 6,
    door_prob: float = 0.7,
) -> tuple[list[list[str]], list[RoomRect], dict[tuple[int, int], tuple[int, int]]]:
    """Generate rooms of varied sizes separated by walls with randomized doorways and cover pillars."""
    row_hs = [rng.randint(min_rw, max_rw) for _ in range(room_rows)]
    col_ws = [rng.randint(min_rw, max_rw) for _ in range(room_cols)]
    row_starts = [1]
    for h in row_hs[:-1]:
        row_starts.append(row_starts[-1] + h + 1)
    col_starts = [1]
    for w in col_ws[:-1]:
        col_starts.append(col_starts[-1] + w + 1)

    total_h = sum(row_hs) + room_rows + 1
    total_w = sum(col_ws) + room_cols + 1
    canvas = [["#" for _ in range(total_w)] for _ in range(total_h)]

    rooms: list[RoomRect] = []
    macro_to_idx: dict[tuple[int, int], int] = {}
    for mr in range(room_rows):
        for mc in range(room_cols):
            r0 = row_starts[mr]
            c0 = col_starts[mc]
            rh = row_hs[mr]
            rw = col_ws[mc]
            rect = RoomRect(r0, c0, rh, rw)
            idx = len(rooms)
            rooms.append(rect)
            macro_to_idx[(mr, mc)] = idx
            for r in range(r0, r0 + rh):
                for c in range(c0, c0 + rw):
                    canvas[r][c] = "."
            # Optional interior cover pillar in larger rooms (never on room center)
            if rh >= 5 and rw >= 5 and rng.random() < 0.55:
                pr = rng.randint(r0 + 1, r0 + rh - 2)
                pc = rng.randint(c0 + 1, c0 + rw - 2)
                if (pr, pc) != rect.center:
                    canvas[pr][pc] = "#"

    # Build a random spanning tree of rooms first (guarantees 100% connectivity)
    start_node = (rng.randrange(room_rows), rng.randrange(room_cols))
    visited = {start_node}
    frontier = [start_node]
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    while frontier:
        cur = frontier[-1]
        mr, mc = cur
        nbrs = []
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = mr + dr, mc + dc
            if 0 <= nr < room_rows and 0 <= nc < room_cols and (nr, nc) not in visited:
                nbrs.append((nr, nc))
        if nbrs:
            nxt = rng.choice(nbrs)
            visited.add(nxt)
            frontier.append(nxt)
            edges.append((cur, nxt))
        else:
            frontier.pop()

    door_coords: dict[tuple[int, int], tuple[int, int]] = {}

    def connect(a: tuple[int, int], b: tuple[int, int], allow_door: bool = True):
        ia, ib = macro_to_idx[a], macro_to_idx[b]
        ra, rb = rooms[ia], rooms[ib]
        if a[0] == b[0]:  # horizontal neighbors
            left_r = ra if a[1] < b[1] else rb
            wall_c = left_r.c0 + left_r.w
            # Pick a doorway row where both sides are open '.'
            valid_rs = [
                r for r in range(left_r.r0, left_r.r0 + left_r.h)
                if canvas[r][wall_c - 1] == "." and canvas[r][wall_c + 1] == "."
            ]
            door_r = rng.choice(valid_rs) if valid_rs else (left_r.r0 + left_r.h // 2)
            dc_coord = (door_r, wall_c)
        else:  # vertical neighbors
            top_r = ra if a[0] < b[0] else rb
            wall_r = top_r.r0 + top_r.h
            valid_cs = [
                c for c in range(top_r.c0, top_r.c0 + top_r.w)
                if canvas[wall_r - 1][c] == "." and canvas[wall_r + 1][c] == "."
            ]
            door_c = rng.choice(valid_cs) if valid_cs else (top_r.c0 + top_r.w // 2)
            dc_coord = (wall_r, door_c)
        ch = "D" if (allow_door and rng.random() < door_prob) else "."
        canvas[dc_coord[0]][dc_coord[1]] = ch
        key = (min(ia, ib), max(ia, ib))
        door_coords[key] = dc_coord

    for a, b in edges:
        connect(a, b, allow_door=True)

    # Add occasional extra loop edges in Tier 2/4 if requested (handled via helper)
    return canvas, rooms, door_coords


def compute_subgoal_bfs(grid: list[str], has_r: bool, has_b: bool, has_y: bool) -> list[list[int]]:
    """Compute BFS shortest-path steps to the active subgoal (exit if reachable, else nearest reachable unheld key).

    Used ONLY for training-time potential-based reward shaping; unreachable cells have distance 9999.
    """
    from collections import deque

    rows, cols = len(grid), len(grid[0])
    locked_ok = {
        "R": has_r,
        "B": has_b,
        "Y": has_y,
    }
    needed_keys = set()
    if not has_r:
        needed_keys.add("r")
    if not has_b:
        needed_keys.add("b")
    if not has_y:
        needed_keys.add("y")

    def passable(ch: str) -> bool:
        if ch == "#":
            return False
        if ch in locked_ok:
            return locked_ok[ch]
        return True

    def bfs_from(sources: list[tuple[int, int]]) -> list[list[int]]:
        dist = [[9999] * cols for _ in range(rows)]
        q: deque[tuple[int, int]] = deque()
        for r, c in sources:
            dist[r][c] = 0
            q.append((r, c))
        while q:
            r, c = q.popleft()
            d1 = dist[r][c] + 1
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and dist[nr][nc] == 9999 and passable(grid[nr][nc]):
                    dist[nr][nc] = d1
                    q.append((nr, nc))
        return dist

    exits = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == "E"]
    dist_exit = bfs_from(exits)

    # Check if exit is reachable from player start or any floor cell that has keys
    # If exit is reachable from player start (or generally if all keys are held / no needed key blocks exit),
    # prefer exit wherever finite; for cells cut off from exit, guide to nearest reachable needed key!
    key_cells = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] in needed_keys]
    if not key_cells:
        return dist_exit

    dist_keys = bfs_from(key_cells)
    out = [[9999] * cols for _ in range(rows)]
    for r in range(rows):
        for c in range(cols):
            # If exit is reachable from (r, c), go to exit; otherwise go to nearest reachable needed key!
            if dist_exit[r][c] < 9999:
                out[r][c] = dist_exit[r][c]
            else:
                out[r][c] = dist_keys[r][c]
    return out


def generate_tier_map(tier: int, rng: random.Random, auto_open_doors: bool = False) -> tuple[list[str], int]:
    """Generate one procedural map for tier 1..4.

    Tier 1: Combat & Survival (open arena / 2 rooms with cover & enemies + exit)
    Tier 2: Multi-Room Exploration (4-6 rooms, unlocked doors, dead-ends, exit far away)
    Tier 3: Keycard -> Locked Door -> Exit (tree of rooms, keycard before locked door)
    Tier 4: Full Gauntlet (larger 6-9 rooms, 1-2 locks, ambushes, barrels, scarce ammo/health)
    """
    angle = rng.choice([0, 90, 180, 270])

    if tier == 1:
        # 1 big arena or 1x2 rooms with cover pillars, enemies, pickups, exit
        if rng.random() < 0.5:
            h, w = rng.randint(7, 9), rng.randint(9, 12)
            canvas = [["#" for _ in range(w)] for _ in range(h)]
            for r in range(1, h - 1):
                for c in range(1, w - 1):
                    canvas[r][c] = "."
            # Add 1-2 interior cover pillars
            if w >= 10 and h >= 7:
                canvas[h // 2][w // 2] = "#"
            # Player on left, exit on right, enemies in middle/right
            pr = rng.randint(2, h - 3)
            canvas[pr][1] = "P"
            er = rng.randint(2, h - 3)
            canvas[er][w - 2] = "E"
            free = [(r, c) for r in range(1, h - 1) for c in range(3, w - 2) if canvas[r][c] == "."]
            rng.shuffle(free)
            n_enemies = rng.randint(2, 4)
            enemy_pool = ["z", "z", "s", "i"]
            for pos in free[:n_enemies]:
                canvas[pos[0]][pos[1]] = rng.choice(enemy_pool)
            for pos in free[n_enemies : n_enemies + 2]:
                canvas[pos[0]][pos[1]] = rng.choice(["h", "a", "g", "v"])
            return ["".join(row) for row in canvas], angle
        else:
            canvas, rooms, _ = _carve_grid_rooms(rng, 1, 2, min_rw=4, max_rw=5, door_prob=0.0 if auto_open_doors else 0.5)
            p_cell = rooms[0].center
            e_cell = rooms[1].center
            canvas[p_cell[0]][p_cell[1]] = "P"
            canvas[e_cell[0]][e_cell[1]] = "E"
            cands = [pt for rm in rooms for pt in rm.interior_cells() if canvas[pt[0]][pt[1]] == "."]
            rng.shuffle(cands)
            for pt in cands[: rng.randint(2, 4)]:
                canvas[pt[0]][pt[1]] = rng.choice(["z", "s", "i"])
            for pt in cands[4:7]:
                canvas[pt[0]][pt[1]] = rng.choice(["h", "a", "g"])
            return ["".join(row) for row in canvas], angle

    if tier == 2:
        # 2x2 or 2x3 multi-room exploration with doors and dead-end branches
        rr, rc = rng.choice([(2, 2), (2, 3), (3, 2)])
        door_p = 0.0 if auto_open_doors else 0.75
        canvas, rooms, door_coords = _carve_grid_rooms(rng, rr, rc, min_rw=3, max_rw=4, door_prob=door_p)
        # BFS distances in room graph from room 0
        adj: dict[int, list[int]] = {i: [] for i in range(len(rooms))}
        for a, b in door_coords:
            adj[a].append(b)
            adj[b].append(a)
        start = rng.randrange(len(rooms))
        dist = {start: 0}
        q = [start]
        for u in q:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        exit_rm = max(dist, key=lambda k: dist[k])

        pr, pc = rooms[start].center
        canvas[pr][pc] = "P"
        er, ec = rooms[exit_rm].center
        canvas[er][ec] = "E"

        for idx, rm in enumerate(rooms):
            pts = [pt for pt in rm.interior_cells() if canvas[pt[0]][pt[1]] == "."]
            rng.shuffle(pts)
            # Place 0-2 enemies and occasional pickups
            n_en = rng.randint(0, 2) if idx != start else 0
            for _ in range(min(n_en, len(pts))):
                r, c = pts.pop()
                canvas[r][c] = rng.choice(["z", "z", "s", "i"])
            if pts and rng.random() < 0.5:
                r, c = pts.pop()
                canvas[r][c] = rng.choice(["h", "a", "A", "v"])
        return ["".join(row) for row in canvas], angle

    if tier == 3:
        # Tree of 2x3 or 3x2 rooms: keycard in one branch, locked door directly guarding exit room!
        rr, rc = rng.choice([(2, 2), (2, 3), (3, 2)])
        door_p = 0.0 if auto_open_doors else 0.7
        canvas, rooms, door_coords = _carve_grid_rooms(rng, rr, rc, min_rw=3, max_rw=4, door_prob=door_p)
        adj: dict[int, list[int]] = {i: [] for i in range(len(rooms))}
        for a, b in door_coords:
            adj[a].append(b)
            adj[b].append(a)

        # Pick a leaf room as exit (degree 1 in spanning tree) so locking its single door makes key mandatory!
        leaves = [i for i, nbrs in adj.items() if len(nbrs) == 1]
        exit_rm = rng.choice(leaves)
        exit_parent = adj[exit_rm][0]

        # BFS from exit_parent (without entering exit_rm) to pick distant start & key rooms
        dist = {exit_parent: 0}
        q = [exit_parent]
        for u in q:
            for v in adj[u]:
                if v != exit_rm and v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        candidates = [i for i in dist if i != exit_parent]
        start_rm = max(candidates, key=lambda i: dist[i]) if candidates else exit_parent
        key_cands = [i for i in dist if i != start_rm]
        key_rm = rng.choice(key_cands) if key_cands else start_rm

        key_char, lock_char = rng.choice([("r", "R"), ("b", "B"), ("y", "Y")])
        edge_key = (min(exit_rm, exit_parent), max(exit_rm, exit_parent))
        dr, dc = door_coords[edge_key]
        canvas[dr][dc] = "D" if auto_open_doors else lock_char

        pr, pc = rooms[start_rm].center
        canvas[pr][pc] = "P"
        er, ec = rooms[exit_rm].center
        canvas[er][ec] = "E"

        # Place keycard cleanly in key_rm (off-center if same as start_rm)
        k_pts = [pt for pt in rooms[key_rm].interior_cells() if canvas[pt[0]][pt[1]] == "."]
        kr, kc = rng.choice(k_pts)
        canvas[kr][kc] = key_char

        for idx, rm in enumerate(rooms):
            pts = [pt for pt in rm.interior_cells() if canvas[pt[0]][pt[1]] == "."]
            rng.shuffle(pts)
            n_en = rng.randint(1, 2) if idx != start_rm else 0
            for _ in range(min(n_en, len(pts))):
                r, c = pts.pop()
                canvas[r][c] = rng.choice(["z", "s", "i", "d"])
            if pts and rng.random() < 0.6:
                r, c = pts.pop()
                canvas[r][c] = rng.choice(["h", "H", "a", "g", "v"])
        return ["".join(row) for row in canvas], angle

    # Tier 4: Full Gauntlet (3x3 rooms, 2 keys or 1 key + tougher combat + barrels + scarce resources)
    rr, rc = rng.choice([(2, 3), (3, 3)])
    door_p = 0.0 if auto_open_doors else 0.8
    canvas, rooms, door_coords = _carve_grid_rooms(rng, rr, rc, min_rw=3, max_rw=4, door_prob=door_p)
    adj = {i: [] for i in range(len(rooms))}
    for a, b in door_coords:
        adj[a].append(b)
        adj[b].append(a)

    leaves = [i for i, nbrs in adj.items() if len(nbrs) == 1]
    exit_rm = rng.choice(leaves)
    exit_parent = adj[exit_rm][0]

    # Pick start farthest from exit_rm
    dist = {exit_rm: 0}
    q = [exit_rm]
    for u in q:
        for v in adj[u]:
            if v not in dist:
                dist[v] = dist[u] + 1
                q.append(v)
    start_rm = max(dist, key=lambda i: dist[i])

    # Place primary lock on exit_rm's door
    key1_char, lock1_char = rng.choice([("r", "R"), ("b", "B"), ("y", "Y")])
    e_edge = (min(exit_rm, exit_parent), max(exit_rm, exit_parent))
    dr, dc = door_coords[e_edge]
    canvas[dr][dc] = "D" if auto_open_doors else lock1_char

    # Optionally lock a second leaf (containing key1!) with a second key placed outside both leaves
    other_leaves = [i for i in leaves if i not in (exit_rm, start_rm)]
    locked_rooms = {exit_rm}
    if other_leaves and len(rooms) >= 6:
        k1_rm = rng.choice(other_leaves)
        k1_parent = adj[k1_rm][0]
        rem_keys = [pair for pair in [("r", "R"), ("b", "B"), ("y", "Y")] if pair[0] != key1_char]
        key2_char, lock2_char = rng.choice(rem_keys)
        k1_edge = (min(k1_rm, k1_parent), max(k1_rm, k1_parent))
        d2r, d2c = door_coords[k1_edge]
        canvas[d2r][d2c] = "D" if auto_open_doors else lock2_char
        locked_rooms.add(k1_rm)
        unlocked = [i for i in range(len(rooms)) if i not in locked_rooms and i != start_rm]
        k2_rm = rng.choice(unlocked) if unlocked else start_rm
        k2_pts = [pt for pt in rooms[k2_rm].interior_cells() if canvas[pt[0]][pt[1]] == "."]
        if k2_pts:
            r, c = rng.choice(k2_pts)
            canvas[r][c] = key2_char
    else:
        unlocked = [i for i in range(len(rooms)) if i not in locked_rooms and i != start_rm]
        k1_rm = rng.choice(unlocked) if unlocked else start_rm

    pr, pc = rooms[start_rm].center
    canvas[pr][pc] = "P"
    er, ec = rooms[exit_rm].center
    canvas[er][ec] = "E"

    k1_pts = [pt for pt in rooms[k1_rm].interior_cells() if canvas[pt[0]][pt[1]] == "."]
    if k1_pts:
        r, c = rng.choice(k1_pts)
        canvas[r][c] = key1_char

    # Give player a shotgun near start on gauntlet sometimes, plus ambushes & barrels
    s_pts = [pt for pt in rooms[start_rm].interior_cells() if canvas[pt[0]][pt[1]] == "."]
    if s_pts:
        r, c = rng.choice(s_pts)
        canvas[r][c] = rng.choice(["g", "A", "h"])

    for idx, rm in enumerate(rooms):
        pts = [pt for pt in rm.interior_cells() if canvas[pt[0]][pt[1]] == "."]
        rng.shuffle(pts)
        n_en = rng.randint(1, 3) if idx != start_rm else 0
        for _ in range(min(n_en, len(pts))):
            r, c = pts.pop()
            canvas[r][c] = rng.choice(["z", "s", "i", "d", "c"])
        if pts and rng.random() < 0.45:
            r, c = pts.pop()
            canvas[r][c] = rng.choice(["h", "H", "a", "A", "v", "x"])
    return ["".join(row) for row in canvas], angle


def build_map_pack(
    out_dir: str | Path,
    tiers: Iterable[int] = (1, 2, 3, 4),
    maps_per_tier: int = 16,
    seed_offset: int = 0,
    prefix: str = "train",
    auto_open_doors: bool = False,
) -> dict[int, list[tuple[str, str]]]:
    """Generate PWADs (plus sidecar .meta.json grids for training BFS shaping) and return {tier: [(wad, map)]}."""
    import json

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    pool: dict[int, list[tuple[str, str]]] = {}

    for tier in tiers:
        wad_path = out_root / f"{prefix}_tier{tier}.wad"
        maps: dict[str, tuple[list[str], int]] = {}
        meta: dict[str, list[str]] = {}
        entries: list[tuple[str, str]] = []
        for i in range(maps_per_tier):
            mname = f"MAP{i + 1:02d}"
            rng = random.Random(seed_offset + tier * 1000 + i)
            grid, ang = generate_tier_map(tier, rng, auto_open_doors=auto_open_doors)
            maps[mname] = (grid, ang)
            meta[mname] = grid
            entries.append((str(wad_path), mname))
        write_grid_wad(wad_path, maps)
        (out_root / f"{prefix}_tier{tier}.meta.json").write_text(json.dumps(meta))
        pool[tier] = entries
    return pool
