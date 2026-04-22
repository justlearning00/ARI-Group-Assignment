import math
import time

X = "X"
O = "O"
EMPTY = " "

board = [EMPTY for _ in range(9)]


def print_board():
    for i in range(0, 9, 3):
        print("|", board[i], "|", board[i+1], "|", board[i+2], "|")


def player(board):
    if board.count(X) == board.count(O):
        return X
    else:
        return O


def actions(board):
    moves = []
    for i in range(9):
        if board[i] == EMPTY:
            moves.append(i)
    return moves


def result(board, action):
    if board[action] != EMPTY:
        raise Exception("Invalid move")
    new_board = board[:]
    new_board[action] = player(board)
    return new_board


def winner(board):
    combos = [
        [0,1,2],[3,4,5],[6,7,8],
        [0,3,6],[1,4,7],[2,5,8],
        [0,4,8],[2,4,6]
    ]

    for c in combos:
        if board[c[0]] == board[c[1]] and board[c[1]] == board[c[2]] and board[c[0]] != EMPTY:
            return board[c[0]]
    return None


def terminal(board):
    if winner(board) != None:
        return True
    if EMPTY not in board:
        return True
    return False


def utility(board):
    if winner(board) == X:
        return -1
    elif winner(board) == O:
        return 1
    else:
        return 0


def minimax(board):
    if terminal(board):
        return None

    if player(board) == O:
        best = -math.inf
        move = None
        for a in actions(board):
            val = min_value(result(board, a))
            if val > best:
                best = val
                move = a
        return move
    else:
        best = math.inf
        move = None
        for a in actions(board):
            val = max_value(result(board, a))
            if val < best:
                best = val
                move = a
        return move


def max_value(board):
    if terminal(board):
        return utility(board)
    v = -math.inf
    for a in actions(board):
        v = max(v, min_value(result(board, a)))
    return v


def min_value(board):
    if terminal(board):
        return utility(board)
    v = math.inf
    for a in actions(board):
        v = min(v, max_value(result(board, a)))
    return v


def player_move():
    while True:
        try:
            move = int(input("Enter move (1-9): ")) - 1
            if move < 0 or move > 8:
                print("illegal move")
            elif board[move] != EMPTY:
                print("Cell occupied")
            else:
                board[move] = X
                break
        except:
            print("Enter a number")


print("Tic Tac Toe - You are X")
print_board()

while True:
    player_move()
    print_board()

    if terminal(board):
        break

    print("AI's turn...")
    time.sleep(1)

    m = minimax(board)
    board[m] = O
    print_board()

    if terminal(board):
        break


if winner(board) == X:
    print("Your victory")
elif winner(board) == O:
    print("AI victory")
else:
    print("tie")
