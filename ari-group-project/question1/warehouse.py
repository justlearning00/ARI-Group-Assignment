import heapq
import math
import numpy as np
import matplotlib.pyplot as plt


# ── Node Class ──────────────────────────────────────────────
class Node:
    def __init__(self, state, parent=None, action=None, g=0):
        self.state = state      # (row, col)
        self.parent = parent    # parent Node
        self.action = action    # direction taken to get here
        self.g = g              # path cost so far

    def __lt__(self, other):
        return False            # tiebreaker for heapq


# ── Warehouse Class ──────────────────────────────────────────
class Warehouse:
    def __init__(self, filename):
        self.walls = set()
        self.start = None
        self.goal = None
        self.grid = []

        with open(filename) as f:
            lines = f.readlines()

        for row, line in enumerate(lines):
            line = line.rstrip('\n')
            self.grid.append(line)
            for col, char in enumerate(line):
                if char == '#':
                    self.walls.add((row, col))
                elif char == 'A':
                    self.start = (row, col)
                elif char == 'B':
                    self.goal = (row, col)

        self.rows = len(self.grid)
        self.cols = max(len(line) for line in self.grid)

        print(f"Grid size: {self.rows} x {self.cols}")
        print(f"Start: {self.start}")
        print(f"Goal:  {self.goal}")

    def heuristic(self, state):
        x1, y1 = state
        x2, y2 = self.goal
        return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

    def neighbors(self, state):
        row, col = state
        directions = [
            ("up",    row - 1, col),
            ("down",  row + 1, col),
            ("left",  row,     col - 1),
            ("right", row,     col + 1),
        ]
        result = []
        for action, r, c in directions:
            if 0 <= r < self.rows and 0 <= c < self.cols:
                if (r, c) not in self.walls:
                    result.append((action, (r, c)))
        return result

    def solve(self, algorithm="astar"):
        start_node = Node(state=self.start, g=0)
        counter = 0  # tiebreaker

        if algorithm == "greedy":
            priority = self.heuristic(self.start)
        else:  # astar
            priority = 0 + self.heuristic(self.start)

        frontier = []
        heapq.heappush(frontier, (priority, counter, start_node))

        explored = set()
        frontier_states = {self.start}

        while frontier:
            _, _, node = heapq.heappop(frontier)
            frontier_states.discard(node.state)

            # Goal check
            if node.state == self.goal:
                path = []
                while node.parent is not None:
                    path.append(node.state)
                    node = node.parent
                path.append(self.start)
                path.reverse()
                return path, explored

            explored.add(node.state)

            for action, neighbor_state in self.neighbors(node.state):
                if neighbor_state not in explored and neighbor_state not in frontier_states:
                    new_g = node.g + 1
                    new_node = Node(
                        state=neighbor_state,
                        parent=node,
                        action=action,
                        g=new_g
                    )
                    h = self.heuristic(neighbor_state)
                    if algorithm == "greedy":
                        priority = h
                    else:
                        priority = new_g + h

                    counter += 1
                    heapq.heappush(frontier, (priority, counter, new_node))
                    frontier_states.add(neighbor_state)

        return None, explored  # No path found

    def visualise(self, path, explored, filename="warehouse_path.png"):
        # Build grid array
        grid_array = np.zeros((self.rows, self.cols))

        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in self.walls:
                    grid_array[r][c] = 1  # wall

        for state in explored:
            if state != self.start and state != self.goal:
                grid_array[state[0]][state[1]] = 2  # explored

        for state in path:
            if state != self.start and state != self.goal:
                grid_array[state[0]][state[1]] = 3  # path

        # Start and goal
        grid_array[self.start[0]][self.start[1]] = 4
        grid_array[self.goal[0]][self.goal[1]] = 5

        # Colours: white, dark grey, light blue, green, red, yellow
        cmap = plt.cm.colors.ListedColormap(
            ['white', '#333333', '#aed6f1', '#2ecc71', '#e74c3c', '#f1c40f']
        )

        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(grid_array, cmap=cmap, vmin=0, vmax=5)

        # Legend
        from matplotlib.patches import Patch
        legend = [
            Patch(color='white',    label='Open aisle'),
            Patch(color='#333333',  label='Shelf (Wall)'),
            Patch(color='#aed6f1',  label='Explored'),
            Patch(color='#2ecc71',  label='Optimal path'),
            Patch(color='#e74c3c',  label='Start (A)'),
            Patch(color='#f1c40f',  label='Goal (B)'),
        ]
        ax.legend(handles=legend, loc='upper right', fontsize=8)
        ax.set_title(f"Warehouse Path — explored: {len(explored)} states, path length: {len(path)}")
        plt.tight_layout()
        plt.savefig(filename)
        plt.show()
        print(f"Saved to {filename}")


# ── Run ──────────────────────────────────────────────────────
if __name__ == "__main__":
    w = Warehouse("warehouse_hard.txt")

    print("\n--- Greedy Best-First Search ---")
    path_g, explored_g = w.solve(algorithm="greedy")
    if path_g:
        print(f"Path length: {len(path_g)} | States explored: {len(explored_g)}")
        w.visualise(path_g, explored_g, "warehouse_path_greedy.png")
    else:
        print("No path found!")

    print("\n--- A* Search ---")
    path_a, explored_a = w.solve(algorithm="astar")
    if path_a:
        print(f"Path length: {len(path_a)} | States explored: {len(explored_a)}")
        w.visualise(path_a, explored_a, "warehouse_path_astar.png")
    else:
        print("No path found!")