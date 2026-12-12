# How Fusion-in-Thought handles a request

[Overview](../README.md) · [Model guide](models/README.md) · [Run locally](RUN.md)

```mermaid
flowchart LR
  A[Audio] --> G[Gipformer · CPU]
  A --> W[Whisper · GPU]
  G --> C{Same after normalisation?}
  W --> C
  C -->|yes| S[One transcript]
  C -->|no| D[Both labelled transcripts]
  S --> L[Qwen3.5-4B]
  D --> L
  H[Conversation and tool schemas] --> L
  L --> T[Validate and execute a call]
  T -->|Observation| L
  L --> R[Reply or clarification]
```

### A fictional example

Suppose the user wants to log a design session with Leo Park. One recogniser hears a Vietnamese approximation and the other hears Lee Park. Both could be wrong. An earlier conversation mentions Leo, Figma and the start and end times. The agent can resolve the name from the chat, calculate the duration and look up the course identifier before recording progress. Without a unique match it should ask for clarification.

### Follow the code

1. [The entry point](../inference_pipeline/run.py) creates one tool environment per request. The caller supplies the licensed implementation separately.
2. [The ASR pipeline](../modules/asr/pipeline.py) decodes speech. [The renderer](../modules/asr/user_speech.py) keeps both original readings when the normalised text differs.
3. [The agent](../modules/agent/lifemate.py) loads the AOD2 profile. [The contract](../modules/agent/v9/contract.py) defines prompt rendering, time resolution and tool handling.
4. [The ReAct loop](../modules/agent/react/loop.py) alternates model decisions with tool observations. [The backend](../modules/llm/vllm_local.py) serves a single merged text model.

The released profile uses a 16,384-token context and a 1,024-token reasoning budget per round. For deployments outside the challenge, put permission checks and confirmation for consequential actions in the tool environment.
