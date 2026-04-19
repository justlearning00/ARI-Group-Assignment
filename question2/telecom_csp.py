import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# =============================================================================
# Question 2: Optimisation - Telecommunication Tower Placement
# =============================================================================
# Problem:
#   MTC needs to place 8 signal-booster towers on a 10x10 grid.
#   This is modelled as a Constraint Satisfaction Problem (CSP).
#
# Constraints:
#   1. No two towers can share the same row or column (signal overlap).
#   2. No two towers can be placed in adjacent cells, including diagonals
#      (interference buffer — must be at least 2 cells apart).
#   3. Towers cannot be placed on "Mountain" cells (prohibited zones).
#
# Approach:
#   - Backtracking search (recursive trial-and-error)
#   - MRV heuristic (always try the most constrained tower next)
#   - Forward Checking (prune impossible cells early to avoid wasted work)
# =============================================================================


class Telecom_CSP_Solver:
    """
    Solves the tower placement problem using backtracking with MRV and
    forward checking as described in the assignment specification.
    """

    def __init__(self, mountains=None):
        """
        Initialise the solver with the grid size, number of towers,
        and the list of mountain (prohibited) cells.

        Parameters:
            mountains (list): List of (row, col) tuples for mountain cells.
        """
        self.grid_size  = 10        # 10x10 grid
        self.num_towers = 8         # we need to place exactly 8 towers
        self.mountains  = set(mountains) if mountains else set()

        # Build the initial domain — all cells that are NOT mountains.
        # Every tower starts with the same set of candidate positions.
        # As towers get placed, this domain gets pruned via forward checking.
        self.initial_domain = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in self.mountains   # exclude mountain cells
        ]

        self.solution = None   # will hold the final list of (row, col) placements


    # ─────────────────────────────────────────────────────────────────────────
    # is_consistent: checks if a candidate cell violates any active constraint
    # ─────────────────────────────────────────────────────────────────────────

    def is_consistent(self, assignment, cell):
        """
        Check whether placing a new tower at `cell` is valid given the
        towers already placed in `assignment`.

        This enforces two constraints:
          - No shared row or column with any existing tower.
          - No adjacency (including diagonal) with any existing tower.

        Parameters:
            assignment (list): Already placed tower positions [(row, col), ...].
            cell (tuple): The candidate position (row, col) for the new tower.

        Returns:
            bool: True if the placement is valid, False if it violates a constraint.
        """
        r1, c1 = cell

        for (r2, c2) in assignment:

            # Constraint 1: Signal Overlap
            # Two towers cannot share the same row OR the same column.
            if r1 == r2 or c1 == c2:
                return False

            # Constraint 2: Interference Buffer
            # Two towers cannot be in adjacent cells (horizontally, vertically,
            # or diagonally). We check this using Chebyshev distance:
            # if both row-distance and col-distance are <= 1, they are adjacent.
            if abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1:
                return False

        # No violations found — this placement is consistent
        return True


    # ─────────────────────────────────────────────────────────────────────────
    # forward_check: prune domains of remaining towers after a placement
    # ─────────────────────────────────────────────────────────────────────────

    def forward_check(self, domains, new_cell):
        """
        After placing a tower at `new_cell`, remove any cells from the
        remaining towers' domains that would now violate the constraints.

        This is called "forward checking" — we look ahead to detect dead ends
        early rather than discovering them deep in the recursion.

        If any tower's domain becomes completely empty, it means no valid
        placement exists for it — we return None to signal a dead end.

        Parameters:
            domains (list): Each element is a list of candidate cells for
                            one remaining (unplaced) tower.
            new_cell (tuple): The cell where we just placed a tower.

        Returns:
            list: Pruned domains if still solvable, or None if a dead end.
        """
        r1, c1 = new_cell
        new_domains = []

        for domain in domains:
            pruned = []

            for (r2, c2) in domain:
                # Remove cells that conflict with the newly placed tower:

                # Skip if same row or column (signal overlap)
                if r1 == r2 or c1 == c2:
                    continue

                # Skip if adjacent including diagonals (interference buffer)
                if abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1:
                    continue

                # This cell is still valid — keep it
                pruned.append((r2, c2))

            # If this tower has NO valid cells left, we've hit a dead end
            if not pruned:
                return None

            new_domains.append(pruned)

        return new_domains


    # ─────────────────────────────────────────────────────────────────────────
    # select_unassigned: MRV heuristic — pick the most constrained tower next
    # ─────────────────────────────────────────────────────────────────────────

    def select_unassigned(self, domains):
        """
        Minimum Remaining Values (MRV) heuristic:
        Select the tower whose domain has the fewest remaining valid cells.

        This is a smart ordering strategy — by tackling the most constrained
        tower first, we detect failures earlier and reduce wasted computation.

        Parameters:
            domains (list): List of candidate cell lists for each unplaced tower.

        Returns:
            int: Index of the tower with the smallest domain.
        """
        min_idx  = 0
        min_size = len(domains[0])

        for i, d in enumerate(domains[1:], 1):
            if len(d) < min_size:
                min_size = len(d)
                min_idx  = i

        return min_idx


    # ─────────────────────────────────────────────────────────────────────────
    # backtrack: the core recursive search function
    # ─────────────────────────────────────────────────────────────────────────

    def backtrack(self, assignment, domains):
        """
        Recursive backtracking search.

        At each step:
          1. If all towers are placed, we have a solution — store and return.
          2. Use MRV to pick the next tower to place.
          3. Try each candidate cell in that tower's domain.
          4. For each valid cell, apply forward checking to prune other domains.
          5. If forward checking succeeds, recurse deeper.
          6. If recursion fails, undo the placement (backtrack) and try the next cell.

        Parameters:
            assignment (list): Towers placed so far [(row, col), ...].
            domains (list): Remaining candidate cells for each unplaced tower.

        Returns:
            bool: True if a valid complete assignment was found, False otherwise.
        """

        # Base case: all 8 towers have been successfully placed
        if not domains:
            self.solution = assignment[:]   # save a copy of the solution
            return True

        # Step 1: Use MRV to select which tower to place next
        idx = self.select_unassigned(domains)
        domain = domains[idx]

        # Remove the selected tower's domain from the list — we are placing it now
        remaining_domains = domains[:idx] + domains[idx+1:]

        # Step 2: Try each candidate cell for the selected tower
        for cell in domain:

            # Check if this cell satisfies all constraints with placed towers
            if self.is_consistent(assignment, cell):

                # Place the tower at this cell
                assignment.append(cell)

                # Step 3: Forward check — prune other towers' domains
                pruned = self.forward_check(remaining_domains, cell)

                # If forward checking didn't produce a dead end, recurse
                if pruned is not None:
                    if self.backtrack(assignment, pruned):
                        return True   # solution found down this path

                # Step 4: Backtrack — this cell didn't lead to a solution
                assignment.pop()

        # No valid cell worked for this tower — backtrack further
        return False


    # ─────────────────────────────────────────────────────────────────────────
    # solve: public entry point
    # ─────────────────────────────────────────────────────────────────────────

    def solve(self):
        """
        Start the CSP solver.

        Each of the 8 towers begins with a full copy of the initial domain
        (all non-mountain cells). The backtracking search then progressively
        places towers, pruning domains along the way.

        Returns:
            list: Solution as [(row, col), ...] for T1..T8, or None if unsolvable.
        """
        # Give each of the 8 towers its own copy of the initial domain
        domains = [list(self.initial_domain) for _ in range(self.num_towers)]

        # Start backtracking with an empty assignment
        self.backtrack([], domains)

        return self.solution


    # ─────────────────────────────────────────────────────────────────────────
    # visualize: draw the grid using matplotlib
    # ─────────────────────────────────────────────────────────────────────────

    def visualize(self, title="Telecom Tower Placement"):
        """
        Generate a matplotlib plot of the 10x10 grid showing:
          - Tower positions (blue, labelled T1..T8)
          - Mountain cells (brown, labelled M)
          - Open cells (light grey)

        Parameters:
            title (str): Title shown at the top of the plot.

        Returns:
            matplotlib.figure.Figure: The generated figure (also saved as PNG).
        """
        fig, ax = plt.subplots(figsize=(7, 7))
        ax.set_title(title, fontsize=13, fontweight='bold', pad=12)

        # Draw every cell in the grid as a rectangle
        for r in range(self.grid_size):
            for c in range(self.grid_size):
                ax.add_patch(mpatches.Rectangle(
                    (c, self.grid_size - 1 - r), 1, 1,   # x, y, width, height
                    linewidth=0.5, edgecolor='#cccccc', facecolor='#f5f5f5'
                ))

        # Overlay mountain cells in brown with an 'M' label
        for (r, c) in self.mountains:
            ax.add_patch(mpatches.Rectangle(
                (c, self.grid_size - 1 - r), 1, 1,
                linewidth=0.5, edgecolor='#8B6914', facecolor='#C4A35A'
            ))
            ax.text(c + 0.5, self.grid_size - 0.5 - r, 'M',
                    ha='center', va='center', fontsize=10,
                    fontweight='bold', color='#5A3800')

        # Overlay tower cells in blue with a 'T#' label
        if self.solution:
            for i, (r, c) in enumerate(self.solution, 1):
                ax.add_patch(mpatches.Rectangle(
                    (c, self.grid_size - 1 - r), 1, 1,
                    linewidth=0.5, edgecolor='#1a4fa0', facecolor='#aec6f0'
                ))
                ax.text(c + 0.5, self.grid_size - 0.5 - r, f'T{i}',
                        ha='center', va='center', fontsize=9,
                        fontweight='bold', color='#0a2a6e')
        else:
            # If no solution was found, display a message in the centre
            ax.text(5, 5, 'No solution found', ha='center', va='center',
                    fontsize=14, color='red')

        # Configure axis ticks and limits to match grid coordinates
        ax.set_xlim(0, self.grid_size)
        ax.set_ylim(0, self.grid_size)
        ax.set_xticks(range(self.grid_size + 1))
        ax.set_yticks(range(self.grid_size + 1))
        ax.set_xticklabels(range(self.grid_size + 1))
        ax.set_yticklabels(range(self.grid_size, -1, -1))
        ax.tick_params(length=0, labelsize=8)

        # Add a legend explaining the cell colours
        legend_elements = [
            mpatches.Patch(facecolor='#aec6f0', edgecolor='#1a4fa0', label='Tower (T)'),
            mpatches.Patch(facecolor='#C4A35A', edgecolor='#8B6914', label='Mountain (M)'),
            mpatches.Patch(facecolor='#f5f5f5', edgecolor='#cccccc', label='Open cell'),
        ]
        ax.legend(handles=legend_elements, loc='upper right',
                  fontsize=8, framealpha=0.9)

        plt.tight_layout()
        return fig


# =============================================================================
# verify_solution: automated correctness check
# =============================================================================

def verify_solution(solution, mountains):
    """
    Verify that a solution satisfies all three constraints:
      1. All 8 towers are placed.
      2. No two towers share a row or column.
      3. No two towers are adjacent (including diagonally).
      4. No tower is placed on a mountain cell.

    Prints PASS or FAIL with details for each check.

    Parameters:
        solution (list): Solved tower positions [(row, col), ...].
        mountains (set): Set of mountain cell positions.
    """
    print("\n  --- Verification ---")

    # Check that exactly 8 towers were placed
    if not solution or len(solution) != 8:
        print("  FAIL: Not 8 towers placed")
        return

    errors = []

    for i, (r1, c1) in enumerate(solution):

        # Check: tower must not sit on a mountain cell
        if (r1, c1) in mountains:
            errors.append(f"T{i+1} at ({r1},{c1}) is on a mountain!")

        # Compare this tower against every other tower placed after it
        for j, (r2, c2) in enumerate(solution):
            if i >= j:
                continue   # avoid checking the same pair twice

            # Check: no shared row
            if r1 == r2:
                errors.append(f"T{i+1} and T{j+1} share row {r1}")

            # Check: no shared column
            if c1 == c2:
                errors.append(f"T{i+1} and T{j+1} share col {c1}")

            # Check: no adjacency (Chebyshev distance must be > 1)
            if abs(r1 - r2) <= 1 and abs(c1 - c2) <= 1:
                errors.append(
                    f"T{i+1} at ({r1},{c1}) and T{j+1} at ({r2},{c2}) are adjacent!"
                )

    # Print results
    if errors:
        for e in errors:
            print(f"  FAIL: {e}")
    else:
        print("  ALL CHECKS PASSED ✓")
        print("  - No shared rows or columns ✓")
        print("  - No adjacent towers ✓")
        print("  - No towers on mountains ✓")


# =============================================================================
# run_level: helper to solve, verify, and visualise one test scenario
# =============================================================================

def run_level(name, mountains, filename):
    """
    Run the CSP solver for one difficulty level, print results,
    verify correctness, show the plot, and save it as a PNG.

    Parameters:
        name (str): Display name for this level.
        mountains (list): Mountain cell positions for this scenario.
        filename (str): Output PNG filename.
    """
    print(f"\n{'='*55}")
    print(f"  {name}")
    print(f"{'='*55}")
    print(f"  Mountains: {mountains}")

    # Create the solver with the given mountain layout
    solver = Telecom_CSP_Solver(mountains=mountains)

    # Run the backtracking CSP search
    solution = solver.solve()

    # Print the solution coordinates
    if solution:
        print(f"\n  Solution found — {len(solution)} towers placed:")
        for i, (r, c) in enumerate(solution, 1):
            print(f"    T{i}: row={r}, col={c}")
    else:
        print("  No solution found for this configuration.")

    # Run the automated constraint verification
    verify_solution(solver.solution, solver.mountains)

    # Generate and save the visual grid plot
    fig = solver.visualize(title=name)
    fig.savefig(filename, dpi=120, bbox_inches='tight')
    print(f"\n  Saved → {filename}")
    plt.show()


# =============================================================================
# Main: run all three test scenarios
# =============================================================================

if __name__ == "__main__":

    # Level 1 – Coastal Region (Easy)
    # Only 3 mountain cells — tests basic row/column/diagonal logic
    run_level(
        name="Level 1: Coastal Region (Easy)",
        mountains=[(0, 0), (1, 1), (9, 9)],
        filename="telecom_level1_coastal.png"
    )

    # Level 2 – Highlands Region (Medium)
    # Mountain clusters at (2,2)-(3,3) and (7-8, 7-8) — tests cluster avoidance
    run_level(
        name="Level 2: Highlands Region (Medium)",
        mountains=[(2,2),(2,3),(3,2),(3,3),(7,8),(8,7),(8,8)],
        filename="telecom_level2_highlands.png"
    )

    # Level 3 – Brandberg Region (Hard)
    # Mountains form a partial wall — forces towers into high-constraint clusters
    run_level(
        name="Level 3: Brandberg Region (Hard)",
        mountains=[(0,5),(1,5),(2,5),(3,5),(4,5),
                   (5,0),(5,1),(5,2),(5,3),(5,4)],
        filename="telecom_level3_brandberg.png"
    )