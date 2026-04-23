import math
import copy

X = "X"
O = "O"
EMPTY = " "

def initial_state():
    """Returns the starting board state as a flat list of 9 empty cells."""
    return [EMPTY for _ in range(9)]

def player(board):
    """Returns which player's turn it is (X or O). X goes first."""
    if board.count(X) == board.count(O):
        return X
    else:
        return O

def actions(board):
    """
    Returns a set of all possible actions (row, col) available on the board.
    Converts flat list index to (row, col) tuple.
    """
    possible_actions = set()
    for i in range(9):
        if board[i] == EMPTY:
            row = i // 3
            col = i % 3
            possible_actions.add((row, col))
    return possible_actions

def result(board, action):
    """
    Returns a new board state after applying the action.
    Action is a tuple (row, col).
    """
    row, col = action
    index = row * 3 + col
    
    if board[index] != EMPTY:
        raise Exception("Invalid action")
    
    new_board = copy.deepcopy(board)
    new_board[index] = player(board)
    return new_board

def winner(board):
    """Returns the winner of the game (X, O, or None)."""
    combos = [
        [0,1,2], [3,4,5], [6,7,8],
        [0,3,6], [1,4,7], [2,5,8],
        [0,4,8], [2,4,6]
    ]
    
    for combo in combos:
        if board[combo[0]] == board[combo[1]] == board[combo[2]] and board[combo[0]] != EMPTY:
            return board[combo[0]]
    return None

def terminal(board):
    """Returns True if the game is over, False otherwise."""
    if winner(board) is not None:
        return True
    if EMPTY not in board:
        return True
    return False

def utility(board):
    """
    Returns the utility value of a terminal board.
    Follows assignment spec: X win = 1, O win = -1, tie = 0.
    """
    win = winner(board)
    if win == X:
        return 1
    elif win == O:
        return -1
    else:
        return 0

def minimax(board):
    """Returns the optimal action (row, col) for the current player."""
    if terminal(board):
        return None
    
    current_player = player(board)
    
    if current_player == X:
        # X wants to maximize utility
        best = -math.inf
        best_action = None
        for action in actions(board):
            val = min_value(result(board, action))
            if val > best:
                best = val
                best_action = action
        return best_action
    else:
        # O wants to minimize utility
        best = math.inf
        best_action = None
        for action in actions(board):
            val = max_value(result(board, action))
            if val < best:
                best = val
                best_action = action
        return best_action

def max_value(board):
    """Returns the maximum utility value for the maximizing player (X)."""
    if terminal(board):
        return utility(board)
    v = -math.inf
    for action in actions(board):
        v = max(v, min_value(result(board, action)))
    return v

def min_value(board):
    """Returns the minimum utility value for the minimizing player (O)."""
    if terminal(board):
        return utility(board)
    v = math.inf
    for action in actions(board):
        v = min(v, max_value(result(board, action)))
    return v