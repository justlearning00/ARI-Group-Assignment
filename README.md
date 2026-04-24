
# ARI711S — Artificial Intelligence Assignment 1

## Group Name: Cool Cats

## Group Members

| Student Number | Name |
|----------------|------|
| 224081772 | Alicia Sasamba |
| 224063596 | PJ-Amor Harakuta |
| 224009443 | Ravi Ngongo |
| 224063561 | Jian Cloete |
| 224064827 | Opomanga Kavela |

## Course Information

| | |
|---|---|
| **Qualification** | Bachelor of Computer Science (Software Development) |
| **Course** | Artificial Intelligence — ARI711S |
| **Institution** | Namibia University of Science and Technology |
| **Due Date** | 26 April 2026 @ 23:59 |

## Project Overview

This assignment implements four core Artificial Intelligence techniques:

| Question | Topic | Algorithm/Method |
|----------|-------|------------------|
| Q1 | Warehouse Logistics Bot | Greedy Best-First Search, A* Search |
| Q2 | Telecommunication Tower Placement | CSP with Backtracking, MRV, Forward Checking |
| Q3 | Tic-Tac-Toe | Minimax Algorithm |
| Q4 | Gridworld MDP | SARSA (On-Policy TD Control) |

## Repository Structure

```
ARI-Group-Assignment/
├── README.md
├── requirements.txt
├── assignment1.ipynb          # Main notebook with all solutions
│
├── warehouse.py               # Q1: Search algorithms
├── warehouse_small.txt        # Q1 test map
├── warehouse_medium.txt       # Q1 test map
├── warehouse_hard.txt         # Q1 test map
│
├── telecom_csp.py             # Q2: CSP solver
│
├── tictactoe.py               # Q3: Minimax functions
├── runner.py                  # Q3: Terminal game interface
│
├── gridworld_SARSA.py         # Q4: SARSA algorithm
│
└── *.png                      # Generated visualisation outputs
```

## How to Run

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Notebook

Open `assignment1.ipynb` in Jupyter Notebook or VSCode and run all cells:

```bash
jupyter notebook assignment1.ipynb
```

### 3. Run Individual Files

**Question 1 — Warehouse Search:**
```bash
python warehouse.py
```

**Question 2 — CSP Solver:**
```bash
python telecom_csp.py
```

**Question 3 — Tic-Tac-Toe:**
```bash
python runner.py
```

**Question 4 — SARSA:**
```bash
python gridworld_SARSA.py
```

## Results Summary

### Question 1 — Warehouse Logistics

| Warehouse | Greedy Path Length | A* Path Length | Greedy Explored | A* Explored |
|-----------|-------------------|----------------|-----------------|-------------|
| Small | 10 | 10 | 15 | 15 |
| Medium | 20 | 18 | 25 | 30 |
| Hard | 46 | 28 | 47 | 69 |

A* finds the shortest path while Greedy explores fewer states but may find longer paths.

### Question 2 — Tower Placement

The CSP solver successfully places all 8 towers on all three difficulty levels:
- **Level 1 (Easy)** — 3 mountains — solution found
- **Level 2 (Medium)** — 7 mountains — solution found
- **Level 3 (Hard)** — 10 mountains forming a wall — solution found

MRV heuristic and forward checking enable efficient backtracking.

### Question 3 — Tic-Tac-Toe

The Minimax AI is unbeatable. When playing as X, it will always win or draw. All required functions are implemented following the assignment specification:
- Actions as tuples `(row, col)`
- Utility: X win = 1, O win = -1, tie = 0
- Terminal interface provided via `runner.py`

### Question 4 — Gridworld SARSA

SARSA converges to a value function close to the optimal solution from value iteration. The learned policy directs the agent toward special states A and B to collect teleport rewards.

## Dependencies

- Python 3.7+
- numpy == 2.4.4
- matplotlib

## Copyright

© 2026 Cool Cats. All rights reserved.

## Contributors

- Alicia Sasamba — 224081772
- PJ-Amor Harakuta — 224063596
- Ravi Ngongo — 224009443
- Jian Cloete — 224063561
- Opomanga Kavela — 224064827

## License

This project is submitted for academic assessment as part of ARI711S Artificial Intelligence at NUST.
