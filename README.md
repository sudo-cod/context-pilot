# Context management pilot: steel logistics investigations

| File | What it does |
|---|---|
| `simulate.py` | Builds simulated investigations (scripted tool-call trajectories with key-evidence labels) from the ladle data |
| `policies.py` | Context policies: fixed window, pinned window, observation masking, TF-IDF retrieval, learned scorer (MLP / GRU) |
| `experiment.py` | Offline comparison: how much key evidence each policy keeps under a token budget; saves `out/gru.pt` |
| `world.py` | Live tool environment: answers any tool call an agent makes for one scenario |
| `run_agent.py` | Runs a real LLM agent under one policy and reports accuracy, evidence and token use |

## Run

```
pip install openai pandas openpyxl scikit-learn torch

python simulate.py data.xlsx out 800        # 1. simulated trajectories
python experiment.py out                    # 2. offline comparison + trained scorer (about 7 min)

# 3. real agent (any OpenAI-compatible provider)
export LLM_API_KEY=...          # Windows PowerShell: $env:LLM_API_KEY="..."
export LLM_MODEL=...            # model name from your provider
export LLM_BASE_URL=...         # your provider's endpoint; omit for OpenAI
python run_agent.py data.xlsx out --policy full --n 5                    # check the model can solve tasks at all
python run_agent.py data.xlsx out --policy gru --budget 1000 --n 20
```

### Local model (no API key)

Any local server that speaks the OpenAI API works. With llama.cpp:

```
llama-server -m <model>.gguf --jinja -c 12288 --port 8080 --alias local-model   # --jinja enables tool calls
export LLM_API_KEY=local LLM_MODEL=local-model LLM_BASE_URL=http://127.0.0.1:8080/v1
export NO_PROXY=127.0.0.1,localhost      # only needed if an HTTP proxy is set
python run_agent.py data.xlsx out --policy full --n 5
```

With Ollama the endpoint is `http://127.0.0.1:11434/v1` and `LLM_MODEL` is the Ollama model tag.

Policies for `--policy`: `full`, `window`, `window_pin`, `mask`, `retrieval`, `summary`, `gru`.
Add `--mock` to test the harness with a rule-based stand-in instead of an API.

Each run writes `out/runs/<policy>_B<budget>_<model>/` with one JSON per scenario (every prompt, tool call
and observation) and a `summary.json`. LLM responses are cached in `out/llm_cache/`, so repeating a run costs nothing.

## Notes

- The token budget uses a rough estimate (characters / 4); real token counts come from the API and are logged.
- `summary.json` reports `evidence_found` (key records the agent ever retrieved) and `evidence_in_context`
  (key records still shown when it answered).
- The GRU scorer is trained on scripted trajectories. Real agent runs are saved in the same format, so the
  next step is to collect runs with `--policy full` and retrain the scorer on them.
- The scorer's entity-overlap features use the flagged trip's ladle, car, plant and date taken from the simulator.
  A real deployment would parse them from the first trip record.
