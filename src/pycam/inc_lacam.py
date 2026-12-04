from __future__ import annotations

from collections import deque
import numpy as np
from loguru import logger

from .lacam_inc_core import HighLevelNode, LowLevelNode
from .dist_table import DistTable
from .mapf_utils import Config, Configs, Deadline, Grid, get_neighbors
from .pibt import PIBT

class IncrementalLaCAM:
    def __init__(self) -> None:
        # הזיכרון המתמשך של האלגוריתם - נשאר בחיים בין פעימה לפעימה
        self.OPEN: deque[HighLevelNode] = deque([])
        self.EXPLORED: dict[Config, HighLevelNode] = {}
        
        # --- משתני המציאות החדשים שלנו ---
        self.current_root_timestamp: int = 0
        self.current_physical_node: HighLevelNode | None = None
        
        self._initialized: bool = False
        
        # משתני סביבה
        self.num_agents: int = 0
        self.grid: Grid | None = None
        self.goals: Config | None = None
        self.deadline: Deadline | None = None
        self.flg_star: bool = True
        self.rng: np.random.Generator | None = None
        self.dist_tables: list[DistTable] = []
        self.pibt: PIBT | None = None

    # ---------------------------------------------------------
    # הלוגיקה החדשה של הזמן וערך ה-G
    # ---------------------------------------------------------

    def get_relative_g(self, N: HighLevelNode) -> int:
        """
        חישוב G דינאמי: מרחק הקודקוד מנקודת ההווה של הסוכנים
        """
        return N.timestamp - self.current_root_timestamp

    def is_node_relevant(self, N: HighLevelNode) -> bool:
        """
        בדיקת רלוונטיות: אם חותמת הזמן של הקודקוד קטנה מזמן ההווה,
        הוא שייך לעבר (הסוכנים כבר עברו אותו או נטשו אותו) ואינו רלוונטי.
        """
        return N.timestamp >= self.current_root_timestamp

    # ---------------------------------------------------------
    # הפעלת פעימת חיפוש (Step)
    # ---------------------------------------------------------

    def step(
        self,
        grid: Grid,
        starts: Config,
        goals: Config,
        time_limit_ms: int = 3000,
        flg_star: bool = True,
        seed: int = 0,
        verbose: int = 1,
    ) -> Configs:
        
        self.grid = grid
        self.goals = goals
        self.deadline = Deadline(time_limit_ms)
        self.flg_star = flg_star
        self.verbose = verbose
        self.num_agents = len(starts)

        # עדכון יעדים (המטרות עשויות לזוז בין פעימות)
        self.dist_tables = [DistTable(self.grid, g) for g in self.goals]
        self.pibt = PIBT(self.dist_tables, self.goals)

        if not self._initialized:
            # --- זמן אפס: אתחול ראשוני ---
            self.rng = np.random.default_rng(seed=seed)
            self.current_root_timestamp = 0
            
            N_init = HighLevelNode(
                Q=starts,
                order=self.get_order(starts),
                h=self.get_h_value(starts),
                timestamp=self.current_root_timestamp # אתחול לשורש
            )
            self.EXPLORED[starts] = N_init
            self.current_physical_node = N_init
            self.OPEN.appendleft(N_init)
            self._initialized = True
            self.info(1, "Initialized iLaCAM* at timestamp 0")
            
        else:
            # --- פעימות הבאות: הסרט הנע מתקדם ---
            self.current_root_timestamp += 1 # הסוכנים זזו צעד פיזי 1!
            self.info(1, f"Advanced reality to timestamp {self.current_root_timestamp}")
            
            if starts in self.EXPLORED:
                self.current_physical_node = self.EXPLORED[starts]
            else:
                # מקרה חירום: אם הסוכנים נדחפו ידנית למקום שלא חקרנו
                self.current_physical_node = HighLevelNode(
                    Q=starts,
                    order=self.get_order(starts),
                    h=self.get_h_value(starts),
                    timestamp=self.current_root_timestamp
                )
                self.EXPLORED[starts] = self.current_physical_node

            # חשוב: דוחפים את ההווה החדש שלנו לראש המחסנית כדי שהחיפוש ימשיך ממנו!
            self.OPEN.appendleft(self.current_physical_node)

        # הרצת החיפוש
        return self._search_loop()


    def _search_loop(self) -> Configs:
        N_goal: HighLevelNode | None = None

        while len(self.OPEN) > 0 and not self.deadline.is_expired:
            N: HighLevelNode = self.OPEN[0]

            # --- 1. סינון בעזרת הזמן ---
            if not self.is_node_relevant(N):
                self.OPEN.popleft() # קודקוד עבר, לזרוק!
                continue

            # חישוב G לפי הזמן הנוכחי
            current_g = self.get_relative_g(N)
            
            # (אופציונלי: רענון היוריסטיקה אם המטרות זזו מאז שהקודקוד נוצר)
            # בגרסה הפשוטה, ניקח את ה-h שחושב מראש, אבל אפשר לרענן פה
            current_f = current_g + N.h

            # בדיקת הגעה ליעד
            if N_goal is None and N.Q == self.goals:
                N_goal = N
                self.info(1, f"Solution found from current state! relative cost={current_g}")
                if not self.flg_star:
                    self.OPEN.popleft()
                    break

            # גיזום (Lower bound check)
            if N_goal is not None and self.get_relative_g(N_goal) <= current_f:
                self.OPEN.popleft()
                continue

            # מיצינו את כל השכנים האפשריים לקודקוד זה
            if len(N.tree) == 0:
                self.OPEN.popleft()
                continue

            # שליפת האילוץ הבא מהעץ המקומי
            C: LowLevelNode = N.tree.popleft()
            if C.depth < self.num_agents:
                i = N.order[C.depth]
                v = N.Q[i]
                cands = [v] + get_neighbors(self.grid, v)
                self.rng.shuffle(cands)
                for u in cands:
                    N.tree.append(C.get_child(i, u))

            # PIBT Generation
            Q_to = self.configuration_generator(N, C)
            if Q_to is None:
                continue

            # --- יצירת קודקוד או עדכון קיים ---
            if Q_to in self.EXPLORED:
                N_known = self.EXPLORED[Q_to]
                N.neighbors.add(N_known)
                self.OPEN.appendleft(N_known)
            else:
                # הקסם השני: יצירת הקודקוד החדש עם timestamp של האבא + 1
                N_new = HighLevelNode(
                    Q=Q_to,
                    parent=N,
                    order=self.get_order(Q_to),
                    h=self.get_h_value(Q_to),
                    timestamp=N.timestamp + 1  # <--- אבן הדרך נקבעת כאן!
                )
                N.neighbors.add(N_new)
                self.OPEN.appendleft(N_new)
                self.EXPLORED[Q_to] = N_new

        if N_goal is not None:
            return self.backtrack(N_goal)
        else:
            return [] # אין פתרון או Timeout

    # ---------------------------------------------------------
    # פונקציות עזר (זהות למקור)
    # ---------------------------------------------------------
    def backtrack(self, _N: HighLevelNode | None) -> Configs:
        configs: Configs = []
        N = _N
        while N is not None:
            configs.append(N.Q)
            # עוצרים את השחזור בהווה! אין סיבה ללכת אחורה למיקומים ישנים
            if N == self.current_physical_node:
                break
            N = N.parent
        configs.reverse()
        return configs

    def get_order(self, Q: Config) -> list[int]:
        order = list(range(self.num_agents))
        self.rng.shuffle(order)
        order.sort(key=lambda i: self.dist_tables[i].get(Q[i]), reverse=True)
        return order

    def get_h_value(self, Q: Config) -> int:
        cost = 0
        for agent_idx, loc in enumerate(Q):
            c = self.dist_tables[agent_idx].get(loc)
            if c is None:
                return np.iinfo(np.int32).max
            cost += c
        return cost

    def configuration_generator(self, N: HighLevelNode, C: LowLevelNode) -> Config | None:
        Q_to = Config([self.pibt.NIL_COORD for _ in range(self.num_agents)])
        for k in range(C.depth):
            Q_to[C.who[k]] = C.where[k]
        success = self.pibt.step(N.Q, Q_to, N.order)
        return Q_to if success else None

    def info(self, level: int, msg: str) -> None:
        if self.verbose < level:
            return
        logger.debug(f"{int(self.deadline.elapsed):4d}ms  {msg}")

# MAIN
# from mapf_utils import Grid, Config
# from inc_lacam import IncrementalLaCAM

# def simulate_moving_target_search(grid: Grid, initial_starts: Config, initial_targets: Config, max_steps: int = 100):
    
#     # 1. יצירת מופע יחיד של האלגוריתם שילווה אותנו לאורך כל הסימולציה
#     planner = IncrementalLaCAM()
    
#     current_starts = initial_starts
#     current_targets = initial_targets
    
#     # 2. לולאת הזמן האמיתי (הסרט הנע של המציאות)
#     for t in range(max_steps):
#         print(f"\n--- Timestep {t} ---")
        
#         # שלב א': תכנון אינקרמנטלי.
#         # האלגוריתם מעדכן את הזמן, מסנן את הזיכרון, ומוצא מסלול מההווה אל המטרות החדשות.
#         path = planner.step(
#             grid=grid,
#             starts=current_starts,
#             goals=current_targets,
#             time_limit_ms=1000  # הגבלת זמן לכל צעד
#         )
        
#         if not path:
#             print("Failed to find a path. Simulation aborted.")
#             break
            
#         # בדיקת ניצחון: אם אורך המסלול הוא 1 והמיקום שווה ליעדים - תפסנו אותם!
#         # (path[0] הוא תמיד המיקום הנוכחי שלנו)
#         if len(path) == 1 and current_starts == current_targets:
#             print(f"Success! Agents caught all targets at timestep {t}.")
#             break
            
#         # שלב ב': הרובוטים עושים צעד פיזי אחד קדימה.
#         # למרות שהאלגוריתם תכנן מסלול שלם לעתיד, במציאות מתקדמים רק צעד אחד.
#         next_step_in_reality = path[1]
#         current_starts = next_step_in_reality
        
#         # שלב ג': המטרות זזות פיזית (MTS).
#         # פה את קוראת לפונקציה שלך שמייצרת את תנועת המטרות לצעד הבא
#         current_targets = move_targets_in_environment(current_targets, grid)
        
#     return current_starts

# # --- פונקציית דמה לדוגמה ---
# def move_targets_in_environment(current_targets: Config, grid: Grid) -> Config:
#     # כאן תהיה הלוגיקה שלך להזזת המטרות (למשל, הליכה אקראית, בריחה וכו')
#     # בסוף הפונקציה מחזירה Config חדש עם המיקומים המעודכנים.
#     return new_targets












###################################### VERSION 2 ###################################################
# from __future__ import annotations

# from collections import deque
# from dataclasses import dataclass, field

# import numpy as np
# from loguru import logger

# from .dist_table import DistTable
# from .mapf_utils import Config, Configs, Coord, Deadline, Grid, get_neighbors
# from .pibt import PIBT


# @dataclass
# class LowLevelNode:
#     who: list[int] = field(default_factory=lambda: []) 
#     where: list[Coord] = field(default_factory=lambda: []) 
#     depth: int = 0 

#     def get_child(self, who: int, where: Coord) -> LowLevelNode:
#         return LowLevelNode(
#             who=self.who + [who],
#             where=self.where + [where],
#             depth=self.depth + 1,
#         )


# @dataclass
# class HighLevelNode:
#     Q: Config
#     order: list[int]
#     parent: HighLevelNode | None = None
#     tree: deque[LowLevelNode] = field(default_factory=lambda: deque([LowLevelNode()]))
#     g: int = 0
#     h: int = 0
#     f: int = field(init=False)
#     neighbors: set[HighLevelNode] = field(default_factory=lambda: set())

#     # --- Incremental timestamps ---
#     expand_timestamp: int = -1
#     h_timestamp: int = -1

#     # --- Lazy Ancestry Check variables (NEW) ---
#     tree_depth: int = 0
#     validated_t: int = -1
#     is_valid_branch: bool = False

#     def __post_init__(self) -> None:
#         self.f = self.g + self.h

#     def __eq__(self, other) -> bool:
#         if isinstance(other, HighLevelNode):
#             return self.Q == other.Q
#         return False

#     def __hash__(self) -> int:
#         return self.Q.__hash__()


# class IncrementalLaCAM:
#     """
#     Incremental LaCAM* for the Moving Target Search (MTS) problem.
#     (Updated to the 'Frozen Tree' architecture with Amortized O(1) ancestry check).
#     """

#     def __init__(self) -> None:
#         self.OPEN: deque[HighLevelNode] = deque([])
#         self.EXPLORED: dict[Config, HighLevelNode] = {}
        
#         # New pointer to track the actual location of agents in reality
#         self.current_physical_node: HighLevelNode = None 

#         self.num_agents: int = 0
#         self.grid: Grid = None
#         self.goals: Config = None
#         self.deadline: Deadline = None
#         self.flg_star: bool = True
#         self.rng: np.random.Generator = None
#         self.verbose: int = 1
#         self.dist_tables: list[DistTable] = []
#         self.pibt: PIBT = None
#         self.current_t: int = -1
#         self._initialized: bool = False

#     def solve(
#         self,
#         grid: Grid,
#         starts: Config,
#         goals: Config,
#         timestep: int,
#         time_limit_ms: int = 3000,
#         flg_star: bool = True,
#         seed: int = 0,
#         verbose: int = 1,
#     ) -> Configs:
        
#         self.num_agents = len(starts)
#         self.grid = grid
#         self.goals = goals
#         self.deadline = Deadline(time_limit_ms)
#         self.flg_star = flg_star
#         self.verbose = verbose
#         self.current_t = timestep

#         if not self._initialized:
#             self.rng = np.random.default_rng(seed=seed)
#             self._initialized = True

#         self.info(1, f"--- [iLaCAM*] Timestep {timestep} ---")

#         self.dist_tables = [DistTable(self.grid, g) for g in self.goals]
#         self.pibt = PIBT(self.dist_tables, self.goals)

#         # Step 2 — Advance agents physically (DOES NOT wipe OPEN or reset g-values)
#         self._advance_agents(starts)

#         # Step 3 — Continue the search completely seamlessly
#         return self._search_loop()


#     # ------------------------------------------------------------------
#     # Incremental Mechanisms
#     # ------------------------------------------------------------------

#     def _advance_agents(self, new_starts: Config) -> None:
#         """
#         Updates the physical root pointer. Leaves OPEN and g-values completely intact.
#         """
#         if new_starts in self.EXPLORED:
#             self.current_physical_node = self.EXPLORED[new_starts]
#         else:
#             # First time running (t=0)
#             h = self.get_h_value(new_starts)
#             N_root = HighLevelNode(
#                 Q=new_starts,
#                 order=self.get_order(new_starts),
#                 g=0,
#                 h=h,
#                 tree_depth=0
#             )
#             N_root.h_timestamp = self.current_t
#             N_root.validated_t = self.current_t
#             N_root.is_valid_branch = True
            
#             self.EXPLORED[new_starts] = N_root
#             self.current_physical_node = N_root
            
#         # PUSH TO OPEN SO THE SEARCH CAN RESUME!
#         # This acts as the springboard. Since the tree is frozen, it will lightning-fast
#         # re-explore its existing valid descendants and update their heuristics.
#         self.OPEN.appendleft(self.current_physical_node)

#     def is_valid_descendant(self, N: HighLevelNode) -> bool:
#         """
#         Amortized O(1) check with path compression. 
#         Returns True if N is a valid future branch from the current physical agents' location.
#         """
#         if N.validated_t == self.current_t:
#             return N.is_valid_branch
            
#         if N == self.current_physical_node:
#             N.validated_t = self.current_t
#             N.is_valid_branch = True
#             return True
            
#         if N.parent is None or N.tree_depth <= self.current_physical_node.tree_depth:
#             N.validated_t = self.current_t
#             N.is_valid_branch = False
#             return False
            
#         is_valid = self.is_valid_descendant(N.parent)
        
#         N.validated_t = self.current_t
#         N.is_valid_branch = is_valid
#         return is_valid


#     # ------------------------------------------------------------------
#     # Main search loop
#     # ------------------------------------------------------------------

#     def _search_loop(self) -> Configs:
#         """
#         Incremental high-level search.  Continues from wherever OPEN was
#         left at the end of the previous timestep.
#         """
#         N_goal: HighLevelNode | None = None

#         while self.OPEN and not self.deadline.is_expired:
#             N: HighLevelNode = self.OPEN[0] # <--- FIX 1: PEEK ONLY! Do not pop yet.

#             # --- LAZY ANCESTRY FILTER ---
#             if not self.is_valid_descendant(N):
#                 self.OPEN.popleft() # Pop invalid alternate universes
#                 continue
                
#             # If we see this node for the first time in this timestep, reset its local constraint tree
#             if N.expand_timestamp < self.current_t:
#                 N.expand_timestamp = self.current_t
#                 N.tree = deque([LowLevelNode()])

#             # Lazy heuristic refresh
#             if N.h_timestamp < self.current_t:
#                 N.h = self.get_h_value(N.Q)
#                 N.h_timestamp = self.current_t
#                 N.f = N.g + N.h

#             # Goal check
#             if N_goal is None and N.Q == self.goals:
#                 N_goal = N
#                 self.info(1, f"Solution found, history cost={N_goal.g}")
#                 if not self.flg_star:
#                     self.OPEN.popleft()
#                     break

#             # Lower-bound pruning
#             if N_goal is not None and N_goal.g <= N.f:
#                 self.OPEN.popleft() # <--- FIX 2: Pop when pruned
#                 continue

#             # Low-level search exhausted for this node
#             if len(N.tree) == 0:
#                 self.OPEN.popleft() # <--- FIX 3: Pop only when all constraint children are generated
#                 continue

#             # Low-level search: expand one constraint node. (N stays in OPEN!)
#             C: LowLevelNode = N.tree.popleft()
#             if C.depth < self.num_agents:
#                 i = N.order[C.depth]
#                 v = N.Q[i]
#                 cands = [v] + get_neighbors(self.grid, v)
#                 self.rng.shuffle(cands)
#                 for u in cands:
#                     N.tree.append(C.get_child(i, u))

#             Q_to = self.configuration_generator(N, C)
#             if Q_to is None:
#                 continue

#             if Q_to in self.EXPLORED:
#                 N_known = self.EXPLORED[Q_to]
#                 is_known_valid = self.is_valid_descendant(N_known)

#                 N.neighbors.add(N_known)
                
#                 # Push the known node to the front of OPEN so we jump to it next
#                 self.OPEN.appendleft(N_known)

#                 # --- GHOST BRANCH ADOPTION ---
#                 if not is_known_valid:
#                     N_known.g = N.g + self.get_edge_cost(N.Q, Q_to)
#                     N_known.f = N_known.g + N_known.h
#                     N_known.parent = N
#                     N_known.tree_depth = N.tree_depth + 1
#                     N_known.validated_t = self.current_t
#                     N_known.is_valid_branch = True

#                 # Unified Dijkstra Propagation
#                 D: deque[HighLevelNode] = deque([N] if is_known_valid else [N_known])
#                 while D and self.flg_star:
#                     N_from = D.popleft()
#                     for N_to in N_from.neighbors:
#                         g = N_from.g + self.get_edge_cost(N_from.Q, N_to.Q)
#                         needs_adoption = not self.is_valid_descendant(N_to)

#                         # Relax if cheaper OR if we must forcefully update a ghost branch
#                         if g < N_to.g or needs_adoption:
#                             if N_goal is not None and N_to is N_goal:
#                                 self.info(2, f"Cost update: {N_goal.g:4d} -> {g:4d}")
#                             N_to.g = g
#                             N_to.f = N_to.g + N_to.h
#                             N_to.parent = N_from
#                             N_to.tree_depth = N_from.tree_depth + 1
                            
#                             if needs_adoption:
#                                 N_to.validated_t = self.current_t
#                                 N_to.is_valid_branch = True
                                
#                             D.append(N_to)
#                             if N_goal is not None and N_to.f < N_goal.g:
#                                 self.OPEN.appendleft(N_to)
#             else:
#                 N_new = HighLevelNode(
#                     Q=Q_to,
#                     parent=N,
#                     order=self.get_order(Q_to),
#                     g=N.g + self.get_edge_cost(N.Q, Q_to),
#                     h=self.get_h_value(Q_to),
#                     tree_depth=N.tree_depth + 1
#                 )
#                 N_new.h_timestamp = self.current_t
#                 N_new.validated_t = self.current_t     
#                 N_new.is_valid_branch = True           

#                 N.neighbors.add(N_new)
#                 self.OPEN.appendleft(N_new)
#                 self.EXPLORED[Q_to] = N_new

#         if N_goal is not None:
#             self.info(1, f"Solution found, total history cost={N_goal.g}")
#         elif not self.OPEN:
#             self.info(1, "Unsolvable instance")
#         else:
#             self.info(1, "Timeout — returning best solution found")

#         return self.backtrack(N_goal)


#     # ------------------------------------------------------------------
#     # Helpers
#     # ------------------------------------------------------------------

#     def backtrack(self, _N: HighLevelNode | None) -> Configs:
#         """
#         Traces back from the goal, BUT STOPS at the current physical location.
#         We only want the path for the future, not the entire simulation history.
#         """
#         configs: Configs = []
#         N = _N
#         while N is not None:
#             configs.append(N.Q)
#             if N == self.current_physical_node:
#                 break
#             N = N.parent
#         configs.reverse()
#         return configs

#     def get_edge_cost(self, Q_from: Config, Q_to: Config) -> int:
#         cost = 0
#         for i in range(self.num_agents):
#             if not (self.goals[i] == Q_from[i] == Q_to[i]):
#                 cost += 1
#         return cost

#     def get_h_value(self, Q: Config) -> int:
#         cost = 0
#         for agent_idx, loc in enumerate(Q):
#             c = self.dist_tables[agent_idx].get(loc)
#             if c is None:
#                 return np.iinfo(np.int32).max
#             cost += c
#         return cost

#     def get_order(self, Q: Config) -> list[int]:
#         order = list(range(self.num_agents))
#         self.rng.shuffle(order)
#         order.sort(key=lambda i: self.dist_tables[i].get(Q[i]), reverse=True)
#         return order

#     def configuration_generator(self, N: HighLevelNode, C: LowLevelNode) -> Config | None:
#         Q_to = Config([self.pibt.NIL_COORD for _ in range(self.num_agents)])
#         for k in range(C.depth):
#             Q_to[C.who[k]] = C.where[k]
#         success = self.pibt.step(N.Q, Q_to, N.order)
#         return Q_to if success else None

#     def info(self, level: int, msg: str) -> None:
#         if self.verbose < level:
#             return
#         logger.debug(f"{int(self.deadline.elapsed):4d}ms  {msg}")

###################################### VERSION 1 ###################################################
# from __future__ import annotations

# from collections import deque
# from dataclasses import dataclass, field

# import numpy as np
# from loguru import logger

# from .dist_table import DistTable
# from .mapf_utils import Config, Configs, Coord, Deadline, Grid, get_neighbors
# from .pibt import PIBT


# @dataclass
# class LowLevelNode:
#     who: list[int] = field(default_factory=lambda: []) # List of agents who have already received a location in this step.
#     where: list[Coord] = field(default_factory=lambda: []) # The locations they were given.
#     depth: int = 0 # How many agents have been processed so far.

#     # creates a continuation state where another agent has received a location.
#     def get_child(self, who: int, where: Coord) -> LowLevelNode:
#         return LowLevelNode(
#             who=self.who + [who],
#             where=self.where + [where],
#             depth=self.depth + 1,
#         )


# @dataclass
# class HighLevelNode:
#     Q: Config
#     order: list[int]
#     parent: HighLevelNode | None = None
#     tree: deque[LowLevelNode] = field(default_factory=lambda: deque([LowLevelNode()]))
#     g: int = 0
#     h: int = 0
#     f: int = field(init=False)
#     neighbors: set[HighLevelNode] = field(default_factory=lambda: set())

#     # --- Incremental timestamps ---
#     # Last timestep this node was popped and processed (prevents re-expansion within same t).
#     expand_timestamp: int = -1
#     # Last timestep h was computed (triggers lazy h refresh when goals move).
#     h_timestamp: int = -1

#     def __post_init__(self) -> None:
#         self.f = self.g + self.h

#     def __eq__(self, other) -> bool:
#         if isinstance(other, HighLevelNode):
#             return self.Q == other.Q
#         return False

#     def __hash__(self) -> int:
#         return self.Q.__hash__()


# class IncrementalLaCAM:
#     """
#     Incremental LaCAM* for the Moving Target Search (MTS) problem.

#     Two core mechanisms allow the search to resume across timesteps rather
#     than restarting from scratch:

#     1. Lazy h-value refresh (goal movement adaptation):
#        When targets move, dist_tables are rebuilt for new goals but node
#        h-values are NOT recomputed upfront.  Instead, each node carries an
#        h_timestamp.  When a node is popped from OPEN, if h_timestamp <
#        current_t the h-value is recomputed on the spot and f is updated.

#     2. Root shift + Dijkstra re-rooting (agent movement adaptation):
#        After agents take one step their new positions become the new search
#        root.  The node for new_starts is located (or created) in EXPLORED,
#        its g is set to 0 and parent to None, and a Dijkstra propagation
#        updates g/f/parent for all reachable neighbours in the existing
#        search graph.  OPEN is NOT cleared — remaining nodes from the
#        previous search continue to be explored.

#     An expand_timestamp on each node prevents the same node from being
#     expanded more than once per timestep even when it appears multiple
#     times in OPEN.
#     """

#     def __init__(self) -> None:
#         # Persistent across all timesteps.
#         self.OPEN: deque[HighLevelNode] = deque([])
#         self.EXPLORED: dict[Config, HighLevelNode] = {}

#         self.num_agents: int = 0
#         self.grid: Grid = None
#         self.goals: Config = None
#         self.deadline: Deadline = None
#         self.flg_star: bool = True
#         self.rng: np.random.Generator = None
#         self.verbose: int = 1
#         self.dist_tables: list[DistTable] = []
#         self.pibt: PIBT = None
#         self.current_t: int = -1
#         self._initialized: bool = False

#     # ------------------------------------------------------------------
#     # Public entry point
#     # ------------------------------------------------------------------

#     def solve(
#         self,
#         grid: Grid,
#         starts: Config,
#         goals: Config,
#         timestep: int,
#         time_limit_ms: int = 3000,
#         flg_star: bool = True,
#         seed: int = 0,
#         verbose: int = 1,
#     ) -> Configs:
#         """
#         Called once per simulation timestep.  Returns a full path from
#         'starts' to current 'goals' (or the best found within the time
#         budget), then suspends so the next call can resume from here.
#         """
#         self.num_agents = len(starts)
#         self.grid = grid
#         self.goals = goals
#         self.deadline = Deadline(time_limit_ms)
#         self.flg_star = flg_star
#         self.verbose = verbose
#         self.current_t = timestep

#         if not self._initialized:
#             self.rng = np.random.default_rng(seed=seed)
#             self._initialized = True

#         self.info(1, f"--- [iLaCAM*] Timestep {timestep} ---")

#         # Step 1 — Rebuild distance tables for (possibly new) goal positions.
#         # This invalidates every node's h-value; lazy refresh handles the rest.
#         self.dist_tables = [DistTable(self.grid, g) for g in self.goals]
#         self.pibt = PIBT(self.dist_tables, self.goals)

#         # Step 2 — Root shift: make agents' current position the new root.
#         self._reroot(starts)

#         # Step 3 — Continue the search (OPEN was cleared).
#         return self._search_loop()

#     # ------------------------------------------------------------------
#     # Root-shift logic (agent movement adaptation)
#     # ------------------------------------------------------------------

#     def _reroot(self, new_starts: Config) -> None:
#         """
#         Move the search root to new_starts (agents' positions after one step).

#         * If new_starts is already in EXPLORED, reuse and reset that node.
#         * Otherwise, create a fresh node and register it.
#         * Set g=0, parent=None so costs are measured from the new start.
#         * Reset the constraint tree so the root is re-expanded from scratch.
#         * Propagate the cheaper g-costs through existing neighbour edges
#           (Dijkstra update) so the rest of the search graph stays consistent.
#         * Push the root to the front of OPEN so it is processed first.
#         """
#         # Our agents have taken a step and arrived at a new configuration (new_starts).
#         # The algorithm checks: Is this configuration already known to us and in memory (EXPLORED)?
#         if new_starts in self.EXPLORED:
#             N_root = self.EXPLORED[new_starts]
#             N_root.g = 0
#             N_root.parent = None
#             N_root.tree = deque([LowLevelNode()])
#             N_root.f = N_root.h  # h will be lazily refreshed when popped
#         else:
#             h = self.get_h_value(new_starts)
#             N_root = HighLevelNode(
#                 Q=new_starts,
#                 order=self.get_order(new_starts),
#                 g=0,
#                 h=h,
#             )
#             N_root.h_timestamp = self.current_t
#             self.EXPLORED[new_starts] = N_root

#         # Dijkstra: propagate the g=0 re-rooting through the neighbour graph.
#         # Any node reachable via new_starts might now have a cheaper path.
#         frontier: deque[HighLevelNode] = deque([N_root])
#         while frontier:
#             N_from = frontier.popleft()
#             for N_to in N_from.neighbors:
#                 new_g = N_from.g + self.get_edge_cost(N_from.Q, N_to.Q)
#                 if new_g < N_to.g: # check Relaxation
#                     N_to.g = new_g
#                     N_to.f = N_to.g + N_to.h
#                     N_to.parent = N_from
#                     frontier.append(N_to)

#         # Clear stale nodes and re-seed from the new root.
#         # The incremental knowledge lives in EXPLORED + neighbors, not in OPEN.
#         # Keeping old nodes in OPEN causes the search to waste its entire time
#         # budget popping and discarding irrelevant nodes from previous timesteps.
#         self.OPEN = deque([N_root])

#     # ------------------------------------------------------------------
#     # Main search loop
#     # ------------------------------------------------------------------

#     def _search_loop(self) -> Configs:
#         """
#         Incremental high-level search.  Continues from wherever OPEN was
#         left at the end of the previous timestep.
#         """
#         N_goal: HighLevelNode | None = None

#         while self.OPEN and not self.deadline.is_expired:
#             N: HighLevelNode = self.OPEN[0] #The front is the most urgently added node.

#             # --- Timestep-based node expansion management ---
#             # Check if this is the first time we encounter this node in the current timestep 't'.
#             if N.expand_timestamp < self.current_t:
#                 # Update the timestamp to mark this node as processed in the current 't'.
#                 N.expand_timestamp = self.current_t
                
#                 N.tree = deque([LowLevelNode()])

#             # --- Goal-movement adaptation ---
#             # Lazily refresh stale h-values now that goals may have moved.
#             if N.h_timestamp < self.current_t:
#                 N.h = self.get_h_value(N.Q)
#                 N.h_timestamp = self.current_t
#                 N.f = N.g + N.h

#             # Goal check (against updated self.goals).
#             if N_goal is None and N.Q == self.goals:
#                 N_goal = N
#                 self.info(1, f"Solution found, cost={N_goal.g}")
#                 if not self.flg_star:
#                     break

#             # Lower-bound pruning.
#             if N_goal is not None and N_goal.g <= N.f:
#                 self.OPEN.popleft()
#                 continue

#             # Low-level search exhausted for this node.
#             if len(N.tree) == 0:
#                 self.OPEN.popleft()
#                 continue

#             # Low-level search: expand one constraint node.
#             C: LowLevelNode = N.tree.popleft()
#             if C.depth < self.num_agents:
#                 i = N.order[C.depth]
#                 v = N.Q[i]
#                 cands = [v] + get_neighbors(self.grid, v)
#                 self.rng.shuffle(cands)
#                 for u in cands:
#                     N.tree.append(C.get_child(i, u))

#             # Generate the next joint configuration via PIBT.
#             Q_to = self.configuration_generator(N, C)
#             if Q_to is None:
#                 continue

#             if Q_to in self.EXPLORED:
#                 # Known configuration — link and run Dijkstra cost update.
#                 N_known = self.EXPLORED[Q_to]
#                 N.neighbors.add(N_known)
#                 self.OPEN.appendleft(N_known)

#                 D: deque[HighLevelNode] = deque([N])
#                 while D and self.flg_star:
#                     N_from = D.popleft()
#                     for N_to in N_from.neighbors:
#                         g = N_from.g + self.get_edge_cost(N_from.Q, N_to.Q)
#                         if g < N_to.g:
#                             if N_goal is not None and N_to is N_goal:
#                                 self.info(2, f"Cost update: {N_goal.g:4d} -> {g:4d}")
#                             N_to.g = g
#                             N_to.f = N_to.g + N_to.h
#                             N_to.parent = N_from
#                             D.append(N_to)
#                             if N_goal is not None and N_to.f < N_goal.g:
#                                 self.OPEN.appendleft(N_to)
#             else:
#                 # New configuration — create node and add to the search graph.
#                 N_new = HighLevelNode(
#                     Q=Q_to,
#                     parent=N,
#                     order=self.get_order(Q_to),
#                     g=N.g + self.get_edge_cost(N.Q, Q_to),
#                     h=self.get_h_value(Q_to),
#                 )
#                 N_new.h_timestamp = self.current_t
#                 N.neighbors.add(N_new)
#                 self.OPEN.appendleft(N_new)
#                 self.EXPLORED[Q_to] = N_new

#         # Log outcome.
#         if N_goal is not None and not self.OPEN:
#             self.info(1, f"Optimal solution, cost={N_goal.g}")
#         elif N_goal is not None:
#             self.info(1, f"Suboptimal solution, cost={N_goal.g}")
#         elif not self.OPEN:
#             self.info(1, "Unsolvable instance")
#         else:
#             self.info(1, "Timeout — returning best solution found")

#         return self.backtrack(N_goal)

#     # ------------------------------------------------------------------
#     # Helpers (identical interface to LaCAM)
#     # ------------------------------------------------------------------

#     @staticmethod
#     def backtrack(_N: HighLevelNode | None) -> Configs:
#         configs: Configs = []
#         N = _N
#         while N is not None:
#             configs.append(N.Q)
#             N = N.parent
#         configs.reverse()
#         return configs

#     def get_edge_cost(self, Q_from: Config, Q_to: Config) -> int:
#         cost = 0
#         for i in range(self.num_agents):
#             if not (self.goals[i] == Q_from[i] == Q_to[i]):
#                 cost += 1
#         return cost

#     def get_h_value(self, Q: Config) -> int:
#         cost = 0
#         for agent_idx, loc in enumerate(Q):
#             c = self.dist_tables[agent_idx].get(loc)
#             if c is None:
#                 return np.iinfo(np.int32).max
#             cost += c
#         return cost

#     def get_order(self, Q: Config) -> list[int]:
#         order = list(range(self.num_agents))
#         self.rng.shuffle(order)
#         order.sort(key=lambda i: self.dist_tables[i].get(Q[i]), reverse=True)
#         return order

#     def configuration_generator(self, N: HighLevelNode, C: LowLevelNode) -> Config | None:
#         Q_to = Config([self.pibt.NIL_COORD for _ in range(self.num_agents)])
#         for k in range(C.depth):
#             Q_to[C.who[k]] = C.where[k]
#         success = self.pibt.step(N.Q, Q_to, N.order)
#         return Q_to if success else None

#     def info(self, level: int, msg: str) -> None:
#         if self.verbose < level:
#             return
#         logger.debug(f"{int(self.deadline.elapsed):4d}ms  {msg}")
