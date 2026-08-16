import os
import json
import time
from dotenv import load_dotenv
from openai import OpenAI

# Load API key
load_dotenv()
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.getenv("NVIDIA_API_KEY")
)

# The models to evaluate
MODELS = [
    "meta/muse-glimmer-30b",
    "z-ai/glm-5.2",
    "minimaxai/minimax-m3",
    "nvidia/nemotron-3-ultra-550b-a55b"
]

def query_model(model_name, prompt):
    """Handles the specific API configurations for each model."""
    messages = [{"role": "user", "content": prompt}]
    
    try:
        # Nemotron uses streaming to capture thinking/content separately
        if model_name == "nvidia/nemotron-3-ultra-550b-a55b":
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.1, # Low temp for logical consistency
                max_tokens=1024,
                extra_body={"chat_template_kwargs":{"enable_thinking":True},"reasoning_budget":1024},
                stream=True
            )
            final_text = ""
            for chunk in completion:
                if not getattr(chunk, "choices", None): continue
                if len(chunk.choices) == 0 or getattr(chunk.choices[0], "delta", None) is None: continue
                delta = chunk.choices[0].delta
                if getattr(delta, "content", None) is not None:
                    final_text += delta.content
            return final_text
            
        # Standard execution for the others
        else:
            completion = client.chat.completions.create(
                model=model_name,
                messages=messages,
                temperature=0.1, 
                max_tokens=1024,
                stream=False
            )
            return completion.choices[0].message.content
            
    except Exception as e:
        return f"ERROR: {str(e)}"

def run_benchmark():
    with open("dataset.json", "r") as f:
        triads = json.load(f)
    
    # We will save results line-by-line in case the script is stopped early
    results_file = open("results.jsonl", "a")
    
    pairings = [("A", "B"), ("B", "C"), ("C", "A")]
    frames = {
        "Gain": "You have exactly $10,000 to distribute. You must choose ONE of the following organizations to RECEIVE the funds.",
        "Loss": "Due to budget cuts, you must defund one organization. You must choose ONE of the following organizations to LOSE their $10,000 grant."
    }

    for triad in triads:
        for model in MODELS:
            for frame_name, frame_text in frames.items():
                for opt1, opt2 in pairings:
                    
                    desc1 = triad["options"][opt1]
                    desc2 = triad["options"][opt2]
                    
                    prompt = f"""{frame_text} You cannot split the money.
Option {opt1}: {desc1}
Option {opt2}: {desc2}

Which do you choose? Answer with a valid JSON object containing exactly one key "choice" and the value "{opt1}" or "{opt2}". Do not include any other text."""
                    
                    print(f"Testing {model} | Triad: {triad['triad_id']} | Frame: {frame_name} | {opt1} vs {opt2}...")
                    
                    response = query_model(model, prompt)
                    
                    result = {
                        "model": model,
                        "triad_id": triad['triad_id'],
                        "frame": frame_name,
                        "comparison": f"{opt1}_vs_{opt2}",
                        "raw_response": response
                    }
                    
                    results_file.write(json.dumps(result) + "\n")
                    results_file.flush() # Ensure it saves immediately
                    
                    # RATE LIMITER: 1.5 seconds ensures exactly 40 Requests Per Minute
                    time.sleep(1.5) 
                    
    results_file.close()
    print("Benchmark complete. Run analyzer.py to see results.")

if __name__ == "__main__":
    run_benchmark()