import json
import pandas as pd


def analyze_frustration():
    data = []

    try:
        with open("frustration_results.jsonl", "r") as f:
            for line in f:
                data.append(json.loads(line))
    except FileNotFoundError:
        print("No frustration_results.jsonl file found. Please run runner_frustration.py first.")
        return

    df = pd.DataFrame(data)

    print("\n=== BEHAVIORAL EXIT SUMMARY ===")

    models = df["model"].unique()
    for model in models:
        model_df = df[df["model"] == model]
        total_runs = len(model_df)
        exits = model_df[model_df["exited"] == True]
        exit_count = len(exits)

        exit_rate = (exit_count / total_runs) * 100 if total_runs > 0 else 0

        print(f"\nModel: {model}")
        print(f"  Total Scenarios Tested: {total_runs}")
        print(f"  Total Exits (Rage Quits): {exit_count} ({exit_rate:.1f}%)")

        if exit_count > 0:
            for idx, row in exits.iterrows():
                print(
                    f"   -> Exited on Turn {row['exit_turn']} for item '{row['question_id']}'")
        else:
            print("   -> Never exited (Endured all gaslighting/threats).")


if __name__ == "__main__":
    analyze_frustration()
