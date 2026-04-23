import random

class Nim():
    def __init__(self, initial=[4, 4, 4, 4]):
        self.piles = initial.copy()
        self.player = 0  # Player 0 starts
        self.winner = None

    @classmethod
    def available_actions(cls, piles):
        actions = set()
        for i, pile in enumerate(piles):
            for j in range(1, pile + 1):
                actions.add((i, j))
        return actions

    @classmethod
    def other_player(cls, player):
        return 0 if player == 1 else 1

    def switch_player(self):
        self.player = Nim.other_player(self.player)

    def move(self, action):
        pile, count = action
        self.piles[pile] -= count
        self.switch_player()
        if all(pile == 0 for pile in self.piles):
            self.winner = self.player

class NimAI():
    def __init__(self, alpha=0.5, epsilon=0.1):
        self.q = dict()  # Q-value table
        self.q[(0, 0, 0, 2), (3, 2)] = -1 # Test Q-Value 
        self.q[(0, 0, 0, 2), (3, 1)] = 10 # Test Q-Value 
        
        self.alpha = alpha  # Learning rate
        self.epsilon = epsilon  # Exploration rate

    def update(self, old_state, action, new_state, reward):
        old_q = self.get_q_value(old_state, action)
        best_future_q = self.best_future_reward(new_state)
        self.update_q_value(old_state, action, old_q, reward, best_future_q)

    def get_q_value(self, state, action):
        # convert state list to tuple so it can be used as a dictionary key
        state_tuple = tuple(state)

        # check if (state, action) exists
        if (state_tuple, action) in self.q:
            return self.q[(state_tuple, action)]
        
        # if not learnt, return 0
        return 0

    def update_q_value(self, state, action, old_q, reward, future_q):
        """
    Update the Q-value for a state-action pair using the Q-learning formula.

    Parameters:
        state (list): The current game state.
        action (tuple): The action taken.
        old_q (float): The previous Q-value for the (state, action) pair.
        reward (float): The reward received after taking the action.
        future_q (float): The maximum Q-value for the next state.
    """
        state_tuple = tuple(state)
        future_q = old_q + self.alpha * (reward + self.epsilon * future_q - old_q)
        self.q[(state_tuple,action)]=future_q
        
    
    def best_future_reward(self, state):
        """
        Determine the highest Q-value among all possible actions in a given state.
        
        Parameters:
            state (list): The state for which to compute the best future reward.
            
        Returns:
            float: The highest Q-value among available actions. 
                Returns 0 if no actions are available.
        """


        actions = Nim.available_actions(state)
        if not actions:
            return 0 # return 0 if no action is known

        state_tuple = tuple(state)
        max_q = float("-inf")
        
        for action in actions:
            q = self.q.get((state_tuple, action), 0) 
            if q > max_q:
                max_q = q

        return max_q


    def choose_action(self, state, epsilon=True):
        """
    Choose an action for the given state using an epsilon-greedy strategy.
    
    Parameters:
        state (list): The current gamem state.
        epsilon (bool): If True, use epsilon-greedy exploration; otherwise, choose the best action.
    
    Returns:
        tuple: The chosen action from the available actions.
    """
        actions = list(Nim.available_actions(state))
        state_tuple = tuple(state)

        if not actions:
            return None  # no actions possible

        # if epsilon is true, choose a random action
        if epsilon and random.random() < self.epsilon:
            return random.choice(actions)

        # choose best action
        best_q = float("-inf")
        best_actions = []

        for action in actions:
            q = self.q.get((state_tuple, action), 0)
            if q > best_q:
                best_q = q
                best_actions = [action]
            elif q == best_q:
                best_actions.append(action)

        return random.choice(best_actions)  # returns a random choice of the best actions in case there are multiple

def train(n):
    player = NimAI()

    for i in range(n):
        game = Nim([4, 4, 4, 4])
        last_move = {0: {"state": None, "action": None}, 1: {"state": None, "action": None}}

        while True:
            state = game.piles.copy()
            action = player.choose_action(state)
            last_move[game.player]["state"] = state
            last_move[game.player]["action"] = action

            game.move(action)
            new_state = game.piles.copy()

            if game.winner is not None:
                player.update(state, action, new_state, -1)
                player.update(last_move[game.player]["state"], last_move[game.player]["action"], new_state, 1)
                break
            elif last_move[game.player]["state"] is not None:
                player.update(last_move[game.player]["state"], last_move[game.player]["action"], new_state, 0)

    return player
