from agent_project import (
    run_agent, save_and_reload_state, print_state,
    print_bonus_summary, STATE_FILE
)

if __name__ == "__main__":
    print("=== RUN 1: SUCCESSFUL SALES TASK ===")
    successful = run_agent(
        "What were total sales in March, and what is 12% of that?",
        mode="sales"
    )
    saved = save_and_reload_state(successful)
    print("\nReloaded saved state:")
    print_state(saved)

    print("\n=== RUN 2: ITERATION LIMIT ===")
    limited = run_agent(
        "Find information that is not available in the tools.",
        mode="impossible"
    )
    print("\nFinal state of iteration-limited run:")
    print_state(limited)

    print("\nSaved JSON path:", STATE_FILE)
    print_bonus_summary(successful)
    print_bonus_summary(limited)
