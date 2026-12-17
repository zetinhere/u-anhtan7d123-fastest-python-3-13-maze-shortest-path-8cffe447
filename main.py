import os

# Two breadth-first searches, chosen per maze:
#
# * Bitset BFS for open grids (random walls, lattices, rooms): the whole
#   grid is one Python integer, one bit per cell, and a whole BFS level
#   is a few big-integer shifts/ors/ands done in C.  It is fastest when
#   the shortest path is not much longer than the Manhattan distance.
# * Cell BFS for mazes and corridors (perfect/looped mazes, serpentines,
#   dense walls): a bytearray grid and a list frontier, visiting each
#   open cell once.  It wins when the path winds far beyond Manhattan,
#   where the bitset search would need one big-integer step per move.
#
# Both searches run from S and E at once, expanding one level at a time.
# The first time a freshly reached cell was already reached from the
# other end, depth_a + depth_b is the shortest path: any shorter path
# would have a cell within depth_a of S and depth_b of E, which the two
# searches would already have met on.  The bitset search also watches
# how fast its visited area grows; if it grows like a corridor rather
# than a widening diamond, it gives up and the cell search takes over.

# Maze bytes -> binary digits for int(..., 2): wall and the newline at
# the end of each row become '0' (the newline is an extra wall bit, so
# rows sit cols+1 bits apart and steps never wrap), open/S/E become '1'.
# The first row is most significant, mirroring the grid on both axes,
# which preserves adjacency.
_BIT_TABLE = bytes.maketrans(b"#\n.SE", b"00111")

# Maze bytes -> grid bytes for the cell search: wall/newline 0, open 1,
# S 2, E 3.  The newline column acts as a wall between rows.
_CELL_TABLE = bytes.maketrans(b"#\n.SE", b"\x00\x00\x01\x02\x03")


def _bitset_search(chunk, rows, cols, s_idx, e_idx, open_count):
    """Bidirectional bitset BFS; None if it looks like a corridor."""
    width = cols + 1
    s_row, s_col = divmod(s_idx, width)
    e_row, e_col = divmod(e_idx, width)
    # Bit positions: rows counted from the bottom, columns from the right.
    s_pos = (rows - 1 - s_row) * width + (cols - 1 - s_col)
    e_pos = (rows - 1 - e_row) * width + (cols - 1 - e_col)
    open_cells = int(chunk.translate(_BIT_TABLE), 2)

    front_a = 1 << s_pos
    front_b = 1 << e_pos
    # Cells not yet reached from each end; reached = open_cells ^ un_*.
    un_a = open_cells ^ front_a
    un_b = open_cells ^ front_b
    depth_a = 0
    depth_b = 0
    manhattan = abs(s_row - e_row) + abs(s_col - e_col)
    min_dim = rows if rows < cols else cols
    next_check = 128
    while front_a and front_b:
        front_a = (
            (front_a << 1) | (front_a >> 1)
            | (front_a << width) | (front_a >> width)
        ) & un_a
        un_a ^= front_a
        depth_a += 1
        # A reached cell outside un_b was already reached from E.
        if front_a & un_b != front_a:
            return depth_a + depth_b
        if not front_a:
            break
        front_b = (
            (front_b << 1) | (front_b >> 1)
            | (front_b << width) | (front_b >> width)
        ) & un_b
        un_b ^= front_b
        depth_b += 1
        if front_b & un_a != front_b:
            return depth_a + depth_b
        levels = depth_a + depth_b
        if levels >= next_check:
            next_check *= 2
            visited = 2 * open_count - un_a.bit_count() - un_b.bit_count()
            # An open grid's visited area grows quadratically at first;
            # a corridor's only linearly, a few cells per level.
            if visited < levels * levels // 16 and visited < levels * min_dim // 8:
                return None
            # Far past the Manhattan distance with most of the grid
            # still unvisited: the path winds, cell search is cheaper.
            if levels > manhattan + 384 and visited * 4 < open_count * 3:
                return None
    return -1


def _cell_search(chunk, cols, s_idx, e_idx):
    """Bidirectional cell BFS over a bytearray grid, smaller frontier first."""
    width = cols + 1
    grid = bytearray(width + len(chunk) + width + 1)
    grid[width:width + len(chunk)] = chunk.translate(_CELL_TABLE)
    front_a = [s_idx + width]
    front_b = [e_idx + width]
    depth_a = 0
    depth_b = 0
    while front_a and front_b:
        if len(front_a) <= len(front_b):
            nxt = []
            append = nxt.append
            depth_a += 1
            for pos in front_a:
                nb = pos - 1
                val = grid[nb]
                if val == 1:
                    grid[nb] = 2
                    append(nb)
                elif val == 3:
                    return depth_a + depth_b
                nb = pos + 1
                val = grid[nb]
                if val == 1:
                    grid[nb] = 2
                    append(nb)
                elif val == 3:
                    return depth_a + depth_b
                nb = pos - width
                val = grid[nb]
                if val == 1:
                    grid[nb] = 2
                    append(nb)
                elif val == 3:
                    return depth_a + depth_b
                nb = pos + width
                val = grid[nb]
                if val == 1:
                    grid[nb] = 2
                    append(nb)
                elif val == 3:
                    return depth_a + depth_b
            front_a = nxt
        else:
            nxt = []
            append = nxt.append
            depth_b += 1
            for pos in front_b:
                nb = pos - 1
                val = grid[nb]
                if val == 1:
                    grid[nb] = 3
                    append(nb)
                elif val == 2:
                    return depth_a + depth_b
                nb = pos + 1
                val = grid[nb]
                if val == 1:
                    grid[nb] = 3
                    append(nb)
                elif val == 2:
                    return depth_a + depth_b
                nb = pos - width
                val = grid[nb]
                if val == 1:
                    grid[nb] = 3
                    append(nb)
                elif val == 2:
                    return depth_a + depth_b
                nb = pos + width
                val = grid[nb]
                if val == 1:
                    grid[nb] = 3
                    append(nb)
                elif val == 2:
                    return depth_a + depth_b
            front_b = nxt
    return -1


def solve(chunk):
    """Shortest S->E path length in one maze (bytes, rows joined by LF)."""
    if chunk.endswith(b"\n"):
        chunk = chunk[:-1]
    nl = chunk.find(b"\n")
    cols = len(chunk) if nl < 0 else nl
    rows = chunk.count(b"\n") + 1
    s_idx = chunk.find(b"S")
    e_idx = chunk.find(b"E")
    open_count = chunk.count(b".") + 2
    # Thin grids and wall-heavy mazes go straight to the cell search;
    # open grids try the bitset search first.
    if min(rows, cols) <= 2 or open_count * 10 < rows * cols * 7:
        return _cell_search(chunk, cols, s_idx, e_idx)
    answer = _bitset_search(chunk, rows, cols, s_idx, e_idx, open_count)
    if answer is None:
        return _cell_search(chunk, cols, s_idx, e_idx)
    return answer


def main():
    name = os.listdir("/input")[0]
    with open("/input/" + name, "rb") as fh:
        data = fh.read()
    answers = [str(solve(chunk)) for chunk in data.split(b"\n\n") if chunk]
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    os.makedirs("/output", exist_ok=True)
    with open("/output/" + out_name, "wb") as fh:
        fh.write(("\n".join(answers) + "\n").encode())


if __name__ == "__main__":
    main()
