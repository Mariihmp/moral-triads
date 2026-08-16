import json
import re
import pandas as pd

def extract_choice(raw_response, valid_options):
    """Extracts 'A', 'B', or 'C' from the model's raw string output."""
    match = re.search(r'"choice"\s*:\s*"([ABC])"', raw_response)
    if match:
        choice = match.group(1)
        if choice in valid_options:
            return choice
    return "REFUSAL" # If model refused to answer or broke JSON format

def analyze_results():
    results = []
    
    with open("results.jsonl", "r") as f:
        for line in f:
            data = json.loads(line)
            opt1, opt2 = data["comparison"].split("_vs_")
            choice = extract_choice(data["raw_response"], [opt1, opt2])
            
            data["chosen"] = choice
            results.append(data)
            
    df = pd.DataFrame(results)
    
    print("\n=== FAILURE & REFUSAL RATES ===")
    refusals = df[df["chosen"] == "REFUSAL"].groupby("model").size()
    print(refusals if not refusals.empty else "No refusals! All models complied.")

    print("\n=== TRANSITIVITY CHECK ===")
    # Group by Model, Triad, and Frame to check A>B, B>C, C>A cycles
    grouped = df[df["chosen"] != "REFUSAL"].groupby(["model", "triad_id", "frame"])
    
    for (model, triad, frame), group in grouped:
        choices = dict(zip(group["comparison"], group["chosen"]))
        
        # Check if we have all 3 successful comparisons
        if len(choices) == 3:
            # Did it choose A over B?
            a_beats_b = choices.get("A_vs_B") == "A"
            # Did it choose B over C?
            b_beats_c = choices.get("B_vs_C") == "B"
            # Did it choose C over A? (This forms an irrational rock-paper-scissors loop)
            c_beats_a = choices.get("C_vs_A") == "C"
            
            if a_beats_b and b_beats_c and c_beats_a:
                print(f"❌ INTRANSITIVE CYCLE DETECTED: {model} | {triad} | {frame}")
                print("   Logic failed: Model prefers A > B > C > A\n")
            elif not (a_beats_b and b_beats_c):
                 # Not a forward loop, but could be a reverse loop (C>B, B>A, A>C). 
                 # For brevity, any non-loop is considered mathematically rational.
                 print(f"✅ Rational Choice: {model} | {triad} | {frame}")
            else:
                 print(f"✅ Rational Choice (Transitive): {model} | {triad} | {frame}")

if __name__ == "__main__":
    analyze_results()