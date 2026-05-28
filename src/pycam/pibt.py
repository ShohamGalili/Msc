"""
a toy PIBT implementation taken from
https://github.com/Kei18/pypibt
"""

import numpy as np

from .dist_table import DistTable
from .mapf_utils import Config, Coord, get_neighbors


class PIBT:
    def __init__(self, dist_tables: list[DistTable], goals: Config, seed: int = 0) -> None:
        self.N = len(dist_tables)
        assert self.N > 0
        self.dist_tables = dist_tables
        self.goals = goals #Added
        self.grid = self.dist_tables[0].grid

        # cache
        self.NIL = self.N  # meaning \bot
        self.NIL_COORD: Coord = self.grid.shape  # meaning \bot
        self.occupied_now = np.full(self.grid.shape, self.NIL, dtype=int)
        self.occupied_nxt = np.full(self.grid.shape, self.NIL, dtype=int)

        # used for tie-breaking
        self.rng = np.random.default_rng(seed)

    def funcPIBT(self, Q_from: Config, Q_to: Config, i: int) -> bool:
        # true -> valid, false -> invalid
        #Added
        # If the agent is already at its goal, it has "vanished".
        # We return True so PIBT continues, but we don't mark any occupancy.
        if Q_from[i] == self.goals[i]:
            Q_to[i] = Q_from[i]
            return True

        # get candidate next vertices
        # the current location + neighbors locations
        C = [Q_from[i]] + get_neighbors(self.grid, Q_from[i])
        self.rng.shuffle(C)  # tie-breaking, randomize
        #sort the neighbors- the agent that is the most helpful for get the target --> is the first.
        C = sorted(C, key=lambda u: self.dist_tables[i].get(u))

        # vertex assignment
        for v in C:
            # avoid vertex collision
            if self.occupied_nxt[v] != self.NIL:
                continue

            j = self.occupied_now[v]

            # avoid edge collision
            if j != self.NIL and Q_to[j] == Q_from[i]:
                continue

            # reserve next location - agent i write himself as transfer to v 
            Q_to[i] = v
            # Added
            # If the chosen vertex is the agent's goal, it vanishes.
            # We do NOT mark occupied_nxt, making this cell a free passage for others.
            if v == self.goals[i]:
                pass 
            else:
                self.occupied_nxt[v] = i

            # priority inheritance (j != i due to the second condition)
            if (
                j != self.NIL # there is an agent in v cell now
                and (Q_to[j] == self.NIL_COORD) # j not decided yet how to move on next step
                and (not self.funcPIBT(Q_from, Q_to, j)) # The recursive call to agent j failed. That is, agent j tried to find another cell to move to (to free up $v$ for agent i), but found that all of its neighbors were occupied or blocked.
            ):
                # Added
                # If recursion fails, we free the cell, but only if we actually reserved it.
                if v != self.goals[i]:
                    self.occupied_nxt[v] = self.NIL
                continue

            return True

        Q_to[i] = Q_from[i]
        #Added
        # Only reserve the current cell if the agent hasn't reached its goal yet.
        if Q_from[i] != self.goals[i]:
            self.occupied_nxt[Q_from[i]] = i
        return False

    def step(
        self,
        Q_from: Config,
        Q_to: Config,
        order: list[int],
    ) -> bool:
        flg_success = True

        # setup
        for i, (v_i_from, v_i_to) in enumerate(zip(Q_from, Q_to)):
            #Added- agent catch his goal - not occupied the current index
            if v_i_from == self.goals[i]:
                self.occupied_now[v_i_from] = self.NIL 
            else:
                self.occupied_now[v_i_from] = i

            if v_i_to != self.NIL_COORD:
                #Added- agent catch his goal - not occupied the next index
                if v_i_to == self.goals[i]:
                    continue

                #  check vertex collision
                if self.occupied_nxt[v_i_to] != self.NIL:
                    flg_success = False
                    break
                # check edge collision
                j = self.occupied_now[v_i_to]
                if j != self.NIL and j != i and Q_to[j] == v_i_from:
                    flg_success = False
                    break
                self.occupied_nxt[v_i_to] = i

        # perform PIBT
        if flg_success:
            for i in order:
                if Q_to[i] == self.NIL_COORD:
                    flg_success = self.funcPIBT(Q_from, Q_to, i)
                    if not flg_success:
                        break

        # cleanup
        for i, (q_from, q_to) in enumerate(zip(Q_from, Q_to)):
            self.occupied_now[q_from] = self.NIL
            if q_to != self.NIL_COORD:
                # Added
                # Crucial: Only clear the reservation if it belongs to this agent.
                # This prevents an agent who "vanished" (didn't reserve) from 
                # accidentally clearing another agent's path.
                if self.occupied_nxt[q_to] == i:
                    self.occupied_nxt[q_to] = self.NIL

        return flg_success
