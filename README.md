# ZAIC 2026 · LifeMate Winner Solution

**Fusion-in-Thought** · Team TrustedAI<br>
Nguyễn Chí Nguyện · Võ Hoàng Minh Trí · Nguyễn Trung Hậu · Lê Văn Duy

[Quick start](#quick-start) · [Models](docs/models/README.md) · [Architecture](docs/ARCHITECTURE.md) · [Training](training_code/README.md) · [Team history](docs/HISTORY.md)

Two speech recognisers can disagree about a name and still give a phone assistant enough information to act. In **Fusion-in-Thought**, a single 4B agent checks the two readings against the conversation and the tools installed on the phone. It decides which details are supported, which ones need a lookup and when to ask the user.

**82.76** on the Zalo AI Challenge 2026 LifeMate public leaderboard.

[![LifeMate winner poster featuring a fictional study session and the dual-ASR agent](poster/poster.png)](poster/poster.png)

## Quick start

Use Python 3.12. Run the tests on CPU without a model, a token or a competition dataset.

```bash
git clone https://github.com/UnternAI/ZAIC2026-LifeMate.git
cd ZAIC2026-LifeMate
python -m unittest discover -s tests
```

To download the public weights and build the final text checkpoint, allow about 25 GB for caches and model files.

```bash
python -m pip install huggingface_hub torch safetensors
python scripts/fetch_weights.py
```

| Model | Role | Download |
|---|---|---|
| Gipformer v3 | CPU speech recognition with contextual hotwords | [ONNX weights](https://huggingface.co/UnternAI/gipformer-v3-vi-zac2026) |
| Whisper large-v3-turbo | Second transcript with English names and terms | [Transformers weights](https://huggingface.co/UnternAI/whisper-large-v3-turbo-LifeMate) |
| Fusion-in-Thought | Qwen3.5-4B with the rank-96 `t_3m` adapter | [Rank-96 LoRA](https://huggingface.co/UnternAI/Qwen3.5-4B-LifeMate-t3m-LoRA) |

The helper verifies hashes and merges the rank-96 adapter on CPU. [Run the offline container](docs/RUN.md) with one NVIDIA GPU and a separately authorised input package. The organisers’ training set, public and private tests, tools and reference outputs are excluded. Please keep them out of issues, pull requests and logs.

## What moved the score

| Step | Public score | Gain |
|---|---:|---:|
| No CoT, fine-tuned 4B | 62.15 | |
| + teacher CoT (Efficient CoT) | 67.64 | +5.49 |
| + CoT on ASR, budget-capped (Efficient CoT) | 70.43 | +2.79 |
| + both ears, Whisper added (Fusion) | 72.63 | +2.20 |
| + hard cases, free text (Efficient CoT) | 78.19 | +5.56 |
| + guided CoT, notes and gates (Efficient CoT) | 80.20 | +2.01 |
| + merge of 3 runs into 1 model (Merge) | **82.76** | +2.56 |

The changes accumulated across submissions. A difference between rows can reflect several changes at once. For the final merge we combined three LoRA updates, so inference still runs one agent.

## How we worked

Four teammates, **21 days** from kickoff to submission, and **110 pull requests** during the competition. Three later poster revisions bring the [team timeline](docs/HISTORY.md) to 113 pull requests.

### Teaching a 4B model when to ask

Imagine Gipformer hears “Lan” and Whisper hears “Lam”. A contact lookup returns both names. Which one should the assistant call? Unless the conversation settles it, the right next step is to ask.

A frontier model can often work that out from a prompt. We wanted our 4B model to make the same call reliably, even when the transcripts were noisy. We used distillation. The part that saved us time was automating how we built and checked the examples.

We put the [generation recipes](modules/datagen/contracts/recipes.py) in the repo. A larger model wrote a short explanation for each decision. Our [checks](modules/datagen/checks/teacher.py) flagged problems such as a detail that the user never supplied and no tool returned. We tracked where each example came from and could resume interrupted batches. When the same mistake kept turning up, we could write one check and run it across the batch.

The teacher was only needed during data preparation. At inference time, the 4B model sees both transcripts and decides what to do next. The public repo includes the checks and [training code](training_code/README.md). The original examples, private prompts and teacher outputs are excluded.

### Debugging the gap between text and audio

All four of us had full-time jobs. One evening we were looking at a score of **80.20** from cached transcripts. Running the same checkpoint on audio inside Docker gave us **78.19**. Before changing the agent, we needed to find out what it actually heard.

**Hậu** traced the inputs through the container and compared them with the outputs **Nguyện** had saved. Gipformer was consistent. Whisper sometimes changed a word. That mattered most when the word was a name. Nguyện's [transcript renderer](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/4) gave the model one line on agreement and two labelled lines otherwise. Hậu's [container work](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/18) made the decoding settings explicit.

**Trí** worked on the reasoning and the calendar rules. Even a clean transcript leaves a question like “next Monday” dependent on the phone's clock. The [time resolver](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/15) let Python handle the arithmetic while the agent decided which date the user meant.

**Duy** brought the speech and agent paths together and combined the three adapters into [the final checkpoint](https://github.com/UnternAI/ZAIC2026-LifeMate/pull/19). We kept cached and live results separate. Some predictions still changed even with matching transcripts, so blaming the entire gap on speech recognition would have been too easy.

[Explore the contribution timeline](docs/HISTORY.md) · [Read the release notes](https://github.com/UnternAI/ZAIC2026-LifeMate/releases)

## Award ceremony

![Team TrustedAI on stage with the winner’s plaque and USD 3,500 prize at Zalo AI Challenge 2026](poster/lifemate-winners.jpg)

Team TrustedAI won first place in the LifeMate track at Zalo AI Challenge 2026. [Photo shared by Chí Nguyện](https://www.facebook.com/photo/?fbid=3559290587606559).

<div align="center">
<h3>Congratulations to the winners!</h3>
<p>
  <strong>LifeMate</strong> · Agentic AI That Turns Your Voice Into Action<br>
  <strong>DataMate</strong> · Talking To Your Data Through Agentic AI
</p>
<h4>LifeMate · Top 2</h4>
<table>
  <tr>
    <td align="center" valign="top" width="360">
      <img src="docs/archive/trusted-ai.png" height="48" alt="TrustedAI"><br>
      <strong>🥇 TrustedAI</strong><br>
      Nguyễn Chí Nguyện<br>
      Lê Văn Duy<br>
      Nguyễn Trung Hậu<br>
      Võ Hoàng Minh Trí
    </td>
    <td align="center" valign="top" width="360">
      <img src="docs/archive/oldschool.jpg" height="48" alt="Oldschool"><br>
      <strong>🥈 Oldschool</strong><br>
      Đặng Phương Nam<br>
      Nguyễn Duy Dũng<br>
      Nguyễn Thị Uyên<br>
      Nguyễn Văn Tuệ<br>
      Lê Bá Hoài
    </td>
  </tr>
</table>
<p>
  <a href="https://challenge.zalo.ai/#winners">Official results</a> ·
  <a href="https://github.com/UnternAI/ZAIC2026-LifeMate/raw/main/docs/archive/zaic-2026-12-21.html">Download homepage snapshot (HTML, 21 Dec 2026)</a>
</p>
</div>
