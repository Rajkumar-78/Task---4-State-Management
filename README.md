# Week 8 Day 1 - Task 2: State Management

Run:
```bash
python state_management.py
```

The state dictionary contains `goal`, `messages`, `steps`, `tokens_used`, and `status`. The agent supports a token budget and stops with `budget_exceeded` when reached. Finished state is saved to `finished_state.json` and reloaded.

The program prints two runs:
1. A successful March sales calculation.
2. A run stopped at the maximum iteration limit, including its final state.

The bonus summary prints step number, tool name, duration, and tokens. Durations vary slightly by computer.
