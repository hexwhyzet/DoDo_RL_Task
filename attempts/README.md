# 001

```python3
r_survival = original_reward

r_position = 1.0 - abs(state[0]) / 2.4 # as in hint

r_stability = -abs(state[3]) # as in hint

# some dummy balance
w1 = 0.3333
w2 = 0.3333
w3 = 0.3333

modified_reward = w1 * r_survival + w2 * r_position + w3 * r_stability
```

# 002
```python3
# Example Structure (Dummy components):
# 1. Survival Reward (Keep it alive)
r_survival = original_reward

# 2. Position Reward (Dummy placeholder - currently does nothing)
# Hint: Maybe 1.0 - abs(state[0]) / 2.4 ?
r_position = 1.0 - abs(state[0]) / 2.4

# 3. Stability Reward (Dummy placeholder - currently does nothing)
# Hint: Maybe -abs(state[3]) ?
r_stability = -abs(state[3])

# Combine them with weights (Tune these weights!)
w1 = 0.2
w2 = 0.7
w3 = 0.1

modified_reward = w1 * r_survival + w2 * r_position + w3 * r_stability
```

# 003
```python3
# Example Structure (Dummy components):
# 1. Survival Reward (Keep it alive)
r_survival = original_reward

# 2. Position Reward (Dummy placeholder - currently does nothing)
# Hint: Maybe 1.0 - abs(state[0]) / 2.4 ?
r_position = 1.0 - abs(state[0] / 2.4) ** 0.5

# 3. Stability Reward (Dummy placeholder - currently does nothing)
# Hint: Maybe -abs(state[3]) ?
r_stability = -abs(state[3])

# Combine them with weights (Tune these weights!)
w1 = 0.2
w2 = 0.7
w3 = 0.1

modified_reward = w1 * r_survival + w2 * r_position + w3 * r_stability

# Default is just survival (Agent learns basics but wobbles)
# Change this to 0.0 if you want to force yourself to write code immediately!
# modified_reward = 0.0
```

# 004
```python3
# Example Structure (Dummy components):
# 1. Survival Reward (Keep it alive)
r_survival = original_reward

# 2. Position Reward (Dummy placeholder - currently does nothing)
# Hint: Maybe 1.0 - abs(state[0]) / 2.4 ?
r_position = 1.0 - abs(state[0] / 2.4) ** 0.5

# 3. Stability Reward (Dummy placeholder - currently does nothing)
# Hint: Maybe -abs(state[3]) ?
r_stability = -abs(state[3]) ** 2

# Combine them with weights (Tune these weights!)
w1 = 0.2
w2 = 0.7
w3 = 0.1

modified_reward = w1 * r_survival + w2 * r_position + w3 * r_stability

# Default is just survival (Agent learns basics but wobbles)
# Change this to 0.0 if you want to force yourself to write code immediately!
# modified_reward = 0.0
```

========================================
       PERFORMANCE REPORT      
========================================
Metrics (Average over 50 episodes):
  - Reward (Survival):  500.00 / 500.0
  - Success Rate:       100.0%
  - Centering Error:    0.1012 (Target < 0.2)
  - Smoothness Error:   0.4688 (Target < 0.2)
----------------------------------------
Scoring Breakdown:
  [+] Survival Score:   40.0 / 40
  [+] Centering Score:  14.8 / 30
  [+] Smoothness Score: 0.0 / 30
========================================
  FINAL SCORE: 54.8 / 100
========================================



    # Example Structure (Dummy components):
    # 1. Survival Reward (Keep it alive)
    r_survival = original_reward

    # 2. Position Reward (Dummy placeholder - currently does nothing)
    # Hint: Maybe 1.0 - abs(state[0]) / 2.4 ?
    r_position = 1.0 - abs(state[0] / 2.4) ** 0.1
    r_angle = 1.0 - abs(state[2] / 2.095) ** 0.5

    # 3. Stability Reward (Dummy placeholder - currently does nothing)
    # Hint: Maybe -abs(state[3]) ?
    r_stability = -(abs(state[3]) ** 0.5)

    # Combine them with weights (Tune these weights!)
    w1 = 0.1
    w2_1 = 0.6
    w2_2 = 0.1
    w3 = 0.6


perfect centering, bad stability
