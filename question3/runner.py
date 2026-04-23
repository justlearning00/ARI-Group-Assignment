import time
from tictactoe import initial_state, result, winner, terminal, minimax, X, O, EMPTY

def print_board(board):
    """Prints the current board state."""
    for i in range(0, 9, 3):
        print("|", board[i], "|", board[i+1], "|", board[i+2], "|")

def player_move(board):
    """Gets a valid move from the human player (O). Returns tuple (row, col)."""
    while True:
        try:
            move = int(input("Enter move (1-9): ")) - 1
            if move < 0 or move > 8:
                print("Invalid move. Enter a number between 1 and 9.")
            elif board[move] != EMPTY:
                print("That cell is already occupied.")
            else:
                row = move // 3
                col = move % 3
                return (row, col)
        except ValueError:
            print("Invalid input. Enter a number between 1 and 9.")

def main():
    """Main game loop. AI is X (unbeatable), Human is O."""
    board = initial_state()
    
    print("=" * 40)
    print("TIC TAC TOE")
    print("AI is X (plays first and is unbeatable)")
    print("You are O")
    print("Position mapping:")
    print("1 2 3")
    print("4 5 6")
    print("7 8 9")
    print("=" * 40)
    
    print_board(board)
    
    while True:
        # AI turn (X) - goes first
        print("\nAI is thinking...")
        time.sleep(1)
        
        move = minimax(board)
        index = move[0] * 3 + move[1]
        print(f"AI plays: {index + 1}")
        
        board = result(board, move)
        print_board(board)
        
        if terminal(board):
            break
        
        # Human turn (O)
        print("\nYour turn...")
        move = player_move(board)
        board = result(board, move)
        print_board(board)
        
        if terminal(board):
            break
    
    print("\n" + "=" * 40)
    win = winner(board)
    if win == X:
        print("AI wins!")
    elif win == O:
        print("You win!")
    else:
        print("Tie game!")
    print("=" * 40)

if __name__ == "__main__":
    main()