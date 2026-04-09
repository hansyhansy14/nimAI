from nim import NimAI

def test_get_q_value(ai):
    print("\n--- Testing get_q_value ---")
    state = (0, 0, 0, 2)
    action = (3, 2)
    value = ai.get_q_value(state, action)
    print(f"Q-value for state {state}, action {action}: {value}")


def test_update_q_value(ai):
    print("\n--- Testing update_q_value ---")
    state=(2, 1, 1, 0)
    action=(0, 1)
    old_g=0.2
    reward=1
    future_q=0.8
    ai.update_q_value(state,action,old_g,reward,future_q)
    print(ai.get_q_value(state,action))

def test_best_future_reward(ai):
    print("\n--- Testing best_future_reward ---")
    
    state = [0, 0, 0, 2]
    
    result = ai.best_future_reward(state)
    
    print(f"Best future reward for state {state}: {result}")
    

def test_choose_action(ai):
    print("\n--- Testing choose_action ---")
    
    state = [0, 0, 0, 2]

    # Test: epsilon=False → beste Aktion
    action_best = ai.choose_action(state, epsilon=False)
    print(f"Chosen best action for state {state} (epsilon=False): {action_best}")

    # Test: epsilon=True → zufällige Aktion (mehrfach testen)
    random_actions = [ai.choose_action(state, epsilon=True) for _ in range(5)]
    print(f"Chosen random actions for state {state} (epsilon=True): {random_actions}")

    


if __name__ == "__main__":
    ai = NimAI()

    test_get_q_value(ai)
    test_update_q_value(ai)
    test_best_future_reward(ai)
    test_choose_action(ai)

    print("\nAll tests completed.")
