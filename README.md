<h1 align="center">REMORY</h1>

<p align="center"><strong>Learning Residual Memory for Context Compaction</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.11287"><img src="https://img.shields.io/badge/arXiv-2610.11287-bb9af7?style=flat-square&amp;logo=arxiv&amp;logoColor=white&amp;labelColor=1a1b26" alt="Paper on arXiv"></a>
  <a href="https://github.com/fudan-generative-vision/Remory"><img src="https://img.shields.io/badge/GitHub-Code-7aa2f7?style=flat-square&amp;logo=github&amp;logoColor=white&amp;labelColor=1a1b26" alt="Code on GitHub"></a>
  <a href="#models"><img src="https://img.shields.io/badge/Hugging_Face-Models-e0af68?style=flat-square&amp;logo=huggingface&amp;logoColor=white&amp;labelColor=1a1b26" alt="Models on Hugging Face"></a>
</p>

**Remory** supplements an agent's compaction summary with learned soft memory
from its history. The memory is conditioned on the summary and appended after
it, helping the frozen model continue its work across compactions.

## News

- **2026-12-23** — GLM-5.3-Flash now uses [dense REMORY step 3343](https://huggingface.co/fudan-generative-ai/GLM-5.3-Flash-REMORY-1.24B/tree/777487b8254f9fc058aa07af75c6543ef2570958).
  The frozen reader supplies 4,096-dimensional states to five dense layers.
  [GLM deployment](docs/deployment.md#glm-53-flash).

- **2026-12-23** — The default Qwen runtime now uses
  [REMORY step 1387](https://huggingface.co/fudan-generative-ai/Qwen3.8-27B-REMORY-1.9B/tree/118b85230b4dc0bcf9c86ec87eaf6cb59448351f).
  Each summary token contributes one residual embedding. The reader stays frozen.
  [Upgrade instructions](docs/deployment.md#qwen-step-1387).

- **2026-11-09** — **Shared inference with server-owned memory:** local block
  batching, TP-parallel residual encoding, and a mixed local/H20 pool. Remote
  soft tokens stay on the inference host; compact and resume exchange references.
  [Setup, measurements and limits](serving/server-memory/docs/inference-pool.md).

- **2026-10-31** — **29.3328 on ASI-Bench with just Qwen3.8-27B + REMORY-1.9B!**
  Our small open model surpasses the [published scores](https://asibench.apexin.ai/leaderboard/)
  of trillion-parameter models **Kimi-K2.7 (27.34), DeepSeek-V4-Pro (24.98),
  and MiMo-V2.5-Pro (23.25)**.
  [Scored result](assets/asi-bench-result.pdf) · [Comparison sources](assets/README.md#asi-bench-result).

- **2026-10-18** — **Online training in r-codex:** `/remory train` learns from
  ongoing Qwen sessions; `/remory load` opens the memory-checkpoint picker.
  Use `/remory status` to follow progress and `/remory stop` to save and stop.
  Qwen stays frozen; selected memory weights apply at the next successful
  compaction. [Setup and commands](integrations/codex/online-training.md).

https://github.com/user-attachments/assets/b83e4d92-2b32-4f7c-9a8e-cb7e44078955

<sub>Music: <a href="https://www.scottbuckley.com.au/library/electric-dreams/">Electric Dreams</a> by Scott Buckley · <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a> · <a href="NOTICES.md#video-credits">Credits</a></sub>

## How Qwen remembers a conversation

The frozen reader encodes the full history and the summary in separate causal
passes with the same system and tools prefix. The [memory module](src/remory/models/summary_concat.py)
uses the summary states as queries for five cross-attention reads over the
history. A summary of *S* tokens gives *S* residual rows, each 5,120 values wide.
The reader receives the summary followed by those rows in a single message.

```text
history states   [B, H, 5120] ─┐
                               ├─ REMORY ── residual embeddings [B, S, 5120]
summary states   [B, S, 5120] ─┘

next input    prefix | summary opening | summary | residuals | closing | new turns
```

At the next compaction, the history includes the restored rows and new turns.
The runtime writes a fresh set of rows conditioned on the new summary.

## Models

| Base model | Memory checkpoint | Deployment |
| --- | --- | --- |
| Qwen3.8-27B | [Qwen3.8-27B-REMORY-1.9B](https://huggingface.co/fudan-generative-ai/Qwen3.8-27B-REMORY-1.9B) | [SGLang](docs/deployment.md#launch), [Transformers](docs/deployment.md#transformers) |
| GLM-5.3-Flash | [REMORY 1.01B · step 3343](https://huggingface.co/fudan-generative-ai/GLM-5.3-Flash-REMORY-1.24B) | [SGLang](docs/deployment.md#glm-53-flash) |

For GLM, the [five-layer module](src/remory/models/glm_summary_concat.py)
returns one 4,096-dimensional residual embedding per summary token. Older
experiments used the [legacy 1.24B checkpoint](https://huggingface.co/fudan-generative-ai/GLM-5.3-Flash-REMORY-1.24B/tree/0156850bef757c1e90274d5d005dbf1967702421).
Both model families share the same SGLang revision and launcher. The quick
start below uses Qwen.

## Quick Start

Plan for **at least 2 × 80 GB GPUs** to deploy **Qwen3.8-27B + Remory** with
SGLang. The command below loads both models and serves generation and compaction
through one endpoint. See [deployment](docs/deployment.md) for more options.

### 1. Install

```bash
git clone https://github.com/fudan-generative-vision/Remory.git
cd Remory
python deploy/install.py
source .remory/venv/bin/activate
```

The installer prepares a local environment with the pinned SGLang version,
Remory hook, and CUDA compiler components.

### 2. Launch SGLang with Remory

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m remory.launch_server \
  --model-path Qwen/Qwen3.8-27B \
  --remory-checkpoint fudan-generative-ai/Qwen3.8-27B-REMORY-1.9B \
  --tp 2 \
  --host 127.0.0.1 \
  --port 8421
```

`--tp 2` splits the LLM across the two GPUs; each worker also loads Remory.
The context window defaults to the model maximum (256K for Qwen3.8-27B).
The first run downloads weights and compiles GPU kernels.

For an existing clone, follow the [upgrade instructions](docs/deployment.md#upgrade).
The launcher downloads the pinned checkpoint automatically.

### 3. Open Codex

In another terminal:

```bash
source .remory/venv/bin/activate
r-codex -C /path/to/project
```

This opens the native Codex UI with Remory compaction. Use `/compact` during a
session and `r-codex resume --last` to return later. Codex is installed on first
use. See [Codex](integrations/codex) for sessions, sub-agents, and MCP tools.

For web search and document tools, enable
`--research-tools`. This requires **`SERPER_API_KEY`** and **`MINERU_API_KEY`**
(`MINERU_API_TOKEN` is also accepted), plus the separate Docling/MinerU tool
environment. Run `r-codex tools` to check your setup. See
[research tools and API keys](integrations/codex/README.md#research-tools-and-api-keys)
for installation and configuration; local chat and shell/file tools need no
external API key.

### Generate and compact through the API

```bash
curl http://127.0.0.1:8421/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is", "sampling_params":{"temperature":0,"max_new_tokens":16}}'
```

In another terminal, run the full compaction example from the repository root:

```bash
source .remory/venv/bin/activate
python examples/quickstart.py
```

The example generates an answer, creates a summary and residual memory, then
continues from that checkpoint. All model calls use the same SGLang `/generate`
endpoint. During residual encoding, the Remory hook reads the actor's hidden
states and runs the memory network. During continuation, it inserts the saved
soft tokens after the summary.

## Replace compact

[`Harness.compact`](src/remory/adapters/harness.py) is the compaction method to
connect to your agent: generate a summary, encode residual memory, then return
the new checkpoint. The agent retains its own tools and compaction trigger.

```python
from remory.adapters import Harness
from remory.client import Client

with Client("http://127.0.0.1:8421", session_id="my-session") as client:
    agent = Harness(client, codec)  # The actor's native chat template
    checkpoint = agent.compact(
        prefix_messages=prefix,    # System prompt, tools, and original task
        removed_messages=history,
        summary_prompt=summary_prompt,
        summary_schema=summary_schema,
    )
    result = agent.generate(
        checkpoint=checkpoint, prefix_messages=prefix, messages=new_messages,
    )
```

The [complete example](examples/quickstart.py) loads the tokenizer and summary
prompt from the released checkpoint. If your harness already generates a
summary, use `on_compact(..., summary=summary)` to add residual memory.

Save the checkpoint with the conversation. For the next compaction, pass it as
`previous` and supply the newly removed history. Memory is stored in
`.remory/memory.sqlite`. The [Codex integration](integrations/codex) provides a
complete Responses provider and an interactive launcher.
See the [API reference](docs/api.md) for native SGLang requests with memory.

## Training

The [current Qwen objective](src/remory/online/writeback.py) freezes the
reader and trains only REMORY. The raw reader first generates an action.
During training both contexts condition on that same action with causal
teacher forcing. The loss is full-vocabulary forward KL from the raw
distribution to the compact distribution, averaged over action tokens.
See [online training](integrations/codex/online-training.md) for setup.

The [original two-stage recipe](training) and its
[architecture figure](assets/remory.png) remain available for legacy checkpoints.

## Results from the paper

![BrowseComp and Terminal-Bench 2.1 scores for Qwen3.8-27B and GLM-5.3-Flash, with and without residual memory.](assets/benchmarks.png)

Qwen3.8-27B and GLM-5.3-Flash improve across long-horizon agent benchmarks.
Residual memory also reduces repeated tool outputs and tool errors on BrowseComp
and Terminal-Bench 2.1. On SummHay, it approaches the full-context joint score
using 5.2% of the input positions.

Gray bars show published frontier results under their respective evaluation
protocols. Full results and settings are in the [paper](https://arxiv.org/pdf/2610.11287).

## Acknowledgements

The original Qwen memory network builds on [DFlash](https://github.com/z-lab/dflash)
and [SpecForge](https://github.com/sgl-project/SpecForge).
Inference uses [SGLang](https://github.com/sgl-project/sglang)
and [Transformers](https://github.com/huggingface/transformers).

## Citation

```bibtex
@misc{xia2026remory,
  title  = {Remory: Learning Residual Memory for Context Compaction},
  author = {Xia, Hanchen and Chen, Baoyou and Ge, Yutang and Deng, Naihao and
            Yang, Senqiao and Dong, Zilong and Yuan, Weihao and Zhu, Siyu},
  year   = {2026},
  eprint = {2610.11287},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url    = {https://arxiv.org/abs/2610.11287}
}
```

[Development](docs/development.md) · [Online-250 serving pool](serving/server-memory/docs/h20-public-deployment.md) · [MIT License](LICENSE) · [Third-party notices](NOTICES.md)
