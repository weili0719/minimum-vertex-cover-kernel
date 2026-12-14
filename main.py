import os
import sys
from itertools import islice

sys.setrecursionlimit(10000)


def cover_size(adj, n):
    """Exact minimum vertex cover size of one graph.

    adj[v] is a bitmask of v's neighbours.  Leaf kernelisation first
    (a leaf's neighbour belongs to some minimum cover), then each
    remaining component is solved on its own: bipartite components by
    Koenig's theorem (maximum matching), the rest as a maximum clique
    in the complement graph with a greedy-colouring bound (Tomita-style
    branch and bound over bitmasks), since a minimum cover is the
    complement of a maximum independent set.
    """
    alive = 0
    for v in range(n):
        if adj[v]:
            alive |= 1 << v
    if not alive:
        return 0
    answer = 0
    # Leaf kernel: repeatedly take the neighbour of a degree-1 vertex
    # into the cover and drop both; isolated vertices drop for free.
    while True:
        m = alive
        parent = -1
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            nb = adj[v] & alive
            if nb and not (nb & (nb - 1)):
                parent = nb.bit_length() - 1
                break
            if not nb:
                alive &= ~lsb
        if parent < 0:
            break
        answer += 1
        alive &= ~(1 << parent)
        # vertices that became isolated are dropped on the next pass
    # Drop any isolated vertices left, then split into components.
    m = alive
    while m:
        lsb = m & -m
        v = lsb.bit_length() - 1
        m ^= lsb
        if not (adj[v] & alive):
            alive &= ~lsb
    while alive:
        lsb = alive & -alive
        comp = lsb
        frontier = lsb
        while frontier:
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                nxt |= adj[b.bit_length() - 1]
                f ^= b
            frontier = nxt & alive & ~comp
            comp |= frontier
        alive &= ~comp
        answer += component_cover(adj, comp)
    return answer


def component_cover(adj, comp):
    # Relabel the component's vertices 0..k-1.
    vs = []
    m = comp
    while m:
        lsb = m & -m
        vs.append(lsb.bit_length() - 1)
        m ^= lsb
    k = len(vs)
    if k == 1:
        return 0
    # Low degree in the graph = high degree in the complement: putting
    # those first sharpens the greedy colouring bound below.
    vs.sort(key=lambda v: (adj[v] & comp).bit_count())
    pos = [-1] * 40
    for i, v in enumerate(vs):
        pos[v] = i
    ladj = [0] * k
    for i, v in enumerate(vs):
        nb = adj[v] & comp
        mask = 0
        while nb:
            lsb = nb & -nb
            mask |= 1 << pos[lsb.bit_length() - 1]
            nb ^= lsb
        ladj[i] = mask
    # Bipartite?  Colour by BFS with bitmasks; a same-colour neighbour
    # settles it.  Dense non-bipartite graphs fail within a few steps.
    colour = [-1] * k
    colour[0] = 0
    side = [1, 0]
    frontier = 1
    seen = 1
    bipartite = True
    while frontier and bipartite:
        nxt = 0
        f = frontier
        while f:
            lsb = f & -f
            v = lsb.bit_length() - 1
            f ^= lsb
            nb = ladj[v]
            if nb & side[colour[v]]:
                bipartite = False
                break
            nxt |= nb
        if not bipartite:
            break
        nxt &= ~seen
        if nxt:
            c = 1 - colour[(frontier & -frontier).bit_length() - 1]
            f = nxt
            while f:
                lsb = f & -f
                colour[lsb.bit_length() - 1] = c
                f ^= lsb
            side[c] |= nxt
            seen |= nxt
        frontier = nxt
    if bipartite:
        return max_matching(ladj, colour, k)
    return k - max_clique_complement(ladj, k)


def max_matching(ladj, colour, k):
    # Koenig: minimum cover of a bipartite graph = maximum matching.
    # Kuhn's algorithm from the smaller side, seeded with a greedy
    # maximal matching so most augmentations are already done.
    left = [v for v in range(k) if colour[v] == 0]
    right = [v for v in range(k) if colour[v] == 1]
    if len(left) > len(right):
        left, right = right, left
    match_r = [-1] * k
    matched = 0
    for u in left:
        nb = ladj[u]
        while nb:
            lsb = nb & -nb
            v = lsb.bit_length() - 1
            nb ^= lsb
            if match_r[v] < 0:
                match_r[v] = u
                matched += 1
                break
    seen = [0] * k
    stamp = 0

    def augment(u):
        nb = ladj[u]
        while nb:
            lsb = nb & -nb
            v = lsb.bit_length() - 1
            nb ^= lsb
            if seen[v] == stamp:
                continue
            seen[v] = stamp
            if match_r[v] < 0 or augment(match_r[v]):
                match_r[v] = u
                return True
        return False

    done = [False] * k
    for v in range(k):
        if match_r[v] >= 0:
            done[match_r[v]] = True
    for u in left:
        if not done[u]:
            stamp += 1
            if augment(u):
                matched += 1
    return matched


def max_clique_complement(ladj, k):
    # Maximum independent set of the component = maximum clique of its
    # complement.  Branch and bound: greedy colouring of the candidate
    # set bounds any clique inside it (Tomita's MCQ scheme on bitmasks).
    full = (1 << k) - 1
    comp = [full & ~ladj[v] & ~(1 << v) for v in range(k)]
    # Greedy clique (independent set) for an initial lower bound:
    # repeatedly take a candidate of largest complement degree.
    best = 0
    cand = full
    while cand:
        bv = -1
        bd = -1
        m = cand
        while m:
            lsb = m & -m
            v = lsb.bit_length() - 1
            m ^= lsb
            d = (comp[v] & cand).bit_count()
            if d > bd:
                bd = d
                bv = v
        best += 1
        cand &= comp[bv]

    def expand(cand, depth):
        nonlocal best
        # Greedy colouring: order[] grouped by colour class, colours[]
        # non-decreasing; a clique in cand[:i+1] has at most colours[i]
        # vertices.
        order = []
        colours = []
        colour = 0
        rest = cand
        while rest:
            colour += 1
            avail = rest
            while avail:
                lsb = avail & -avail
                v = lsb.bit_length() - 1
                order.append(v)
                colours.append(colour)
                rest &= ~lsb
                avail &= ~lsb
                avail &= ~comp[v]
        for i in range(len(order) - 1, -1, -1):
            if depth + colours[i] <= best:
                return
            v = order[i]
            new_cand = cand & comp[v]
            if new_cand:
                expand(new_cand, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            cand &= ~(1 << v)

    expand(full, 0)
    return best


def solve(data):
    it = iter(map(int, data.split()))
    try:
        t = next(it)
    except StopIteration:
        return b""
    out = []
    for _ in range(t):
        n = next(it)
        m = next(it)
        adj = [0] * n
        for u, v in islice(zip(it, it), m):
            adj[u] |= 1 << v
            adj[v] |= 1 << u
        out.append(str(cover_size(adj, n)))
    return ("\n".join(out) + "\n").encode()


def main():
    try:
        names = os.listdir("/input")
    except OSError:
        names = []
    if names:
        name = names[0]
        with open("/input/" + name, "rb") as fh:
            data = fh.read()
        result = solve(data)
        stem = name[:-3] if name.endswith(".in") else name
        with open("/output/" + stem + ".out", "wb") as fh:
            fh.write(result)
    else:
        sys.stdout.buffer.write(solve(sys.stdin.buffer.read()))


if __name__ == "__main__":
    main()
