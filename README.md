# libmir

Libmir is a native Rust library for embedding local language-model inference in
applications. It turns Hugging Face-format checkpoints and llama.cpp's GGUF
files into backend-neutral models and sessions backed by Apple Metal or NVIDIA
CUDA.

Use libmir when an application needs direct ownership of model loading,
generation, scheduling, cache policy, and telemetry without running a separate
inference service or adding a Python runtime.

## What it provides

- checkpoint, tokenizer, chat-template, and architecture discovery;
- GGUF import: configuration, tokenizer, chat template and generation settings
  derived from the file's metadata, with the weights executing in place in
  their GGML block types (legacy Q4/Q5/Q8, K-quants, IQ1–IQ4, MXFP4 and
  NVFP4), split files, and an optional `mmproj` vision tower;
- text, vision, embedding, reranking, and typed Laya decision tasks;
- streamed generation, sampling, cancellation, and reasoning channels;
- independent sessions and concurrent request scheduling;
- paged K/V storage, prefix caching, sliding windows, and quantized caches;
- explicit memory estimation and runtime telemetry;
- Metal execution through `mirtal`;
- CUDA execution through `mircuda`;
- CPU decisions through `mircup` (not a general CPU generation backend).

Model admission is derived from checkpoint configuration, tensor layout,
quantization, and backend capabilities rather than a model-name allowlist.

## Add it to a project

For Apple Metal:

```toml
[dependencies]
libmir = { version = "0.7.0", features = ["metal"] }
```

With `metal` alone, device telemetry reads GPU utilization from public `IOKit`
registry properties. Add `metal-telemetry` for temperature and power as well;
it samples them through private macOS interfaces (`IOReport` and `IOHID`), so
leave it out of Mac App Store builds.

For NVIDIA CUDA:

```toml
[dependencies]
libmir = { version = "0.7.0", default-features = false, features = ["cuda"] }
```

## Generate from a local checkpoint

The public API covers the complete lifecycle: create a runtime, load a model,
submit a chat request, and consume generated tokens as they arrive.

```rust,no_run
use libmir::{
    Conversation, GenerationOverrides, GenerationRequest, Library, Message,
    RuntimeConfig,
};

fn main() -> libmir::Result<()> {
    let checkpoint = std::env::args_os()
        .nth(1)
        .expect("pass a local model directory");

    let library = Library::new(RuntimeConfig::default());
    let model = library.load(
        checkpoint,
        GenerationOverrides::default(),
        &mut |_| {},
    )?;

    let request = GenerationRequest {
        conversation: Conversation {
            messages: vec![Message {
                role: "user".into(),
                content: "Explain paged K/V caching in one paragraph.".into(),
                reasoning_content: None,
                tool_calls: None,
                tool_call_id: None,
            }],
            tools: Vec::new(),
            tool_choice: Default::default(),
        },
        options: GenerationOverrides {
            max_tokens: Some(256),
            temperature: Some(0.2),
            top_p: Some(0.9),
            ..GenerationOverrides::default()
        },
        seed: None,
        ..GenerationRequest::default()
    };

    model.generate(
        &request,
        &mut |_| {},
        &mut |token| print!("{}", token.text),
    )?;
    Ok(())
}
```

Set `GenerationRequest::reasoning` to `ReasoningMode::Enabled` or
`ReasoningMode::Disabled` to select a text request’s thinking template switch.
The default preserves existing model rendering. Explicit modes require a
Jinja `enable_thinking` input or a supported built-in Qwen/Gemma template;
unsupported templates and image requests reject explicit modes.
`GenerationOverrides::max_tokens` counts all generated tokens, including
reasoning and final content. For enabled, schema-constrained native tools (Qwen-style
XML or Gemma 4 calls) on Metal or CUDA,
`GenerationRequest::reasoning_token_budget` optionally caps reasoning inside that
total. At the cap, a device mask selects only the native reasoning delimiter;
the tool grammar owns all following tokens. Natural early exits are unchanged.
The cap must reserve the delimiter and tool output in the total budget. It does
not guarantee that a large tool result will fit, and unsupported modes reject it.
The default reasoning-cycle exit requires three consecutive repeated token
cycles after its minimum-token gate. Nonconsecutive repetitions, such as quoting
the same source while comparing claims, do not force a reasoning delimiter.
The total completion limit still bounds reasoning that never reaches an answer.
The separate repetition-penalty recovery policy retains its phrase detection.

Run it with a local Hugging Face-format model directory:

```sh
cargo run --release -- /path/to/model
```

## Load a GGUF file

A GGUF file loads through an import: a directory with the `config.json`,
tokenizer and generation settings derived from the file's metadata and a link
to the file, whose tensors then run in place. Import once, then load the
directory like any checkpoint:

```rust,no_run
use std::path::Path;

use libmir::{GenerationOverrides, Library, RuntimeConfig, gguf::{GgufModel, Import}};

fn main() -> libmir::Result<()> {
    let file = GgufModel::open("Qwen3-8B-Q4_K_M.gguf")?;
    let directory = Path::new("models/qwen3-8b-q4_k_m");
    Import::derive(&file)?.publish(directory)?;

    let library = Library::new(RuntimeConfig::default());
    let _model = library.load(directory, GenerationOverrides::default(), &mut |_| {})?;
    Ok(())
}
```

`GgufModel::open` takes any shard of a split model and opens them all;
`Import::with_vision` adds an `mmproj` file's vision tower. See
[model compatibility](https://docs.mirmir.tech/reference/model-compatibility.html)
for the supported block types and architectures.

Libmir does not select models from environment variables or command-line
arguments. The embedding application owns configuration and uses the public
`Library`, `Model`, and `Session` APIs to build the desired lifecycle.

## Structured output and Nemotron-H

`GenerationRequest::response_format = ResponseFormat::JsonSchema(schema)`
constrains final JSON content on Metal or CUDA. Native reasoning remains a
separate channel, and literal protocol markers in JSON strings are preserved.
JSON content rejects schema-tool mode and required/named tool choices. Sampling
requires repetition penalty 1, minimum tokens 0, and normal EOS handling.
The original schema is checked at completion; invalid or truncated content
returns `Error::InvalidResponseFormat`. Streaming callbacks may already have
received partial content. See the [JSON guide](https://docs.mirmir.tech/api/structured-output.html).

Nemotron-H text generation uses CUDA Mamba-2, attention without `RoPE`, and
latent routed experts. Optional `RuntimeConfig::scheduler.speculation` enables
MTP with the checkpoint's prediction head, including grammar-masked verification.
This does not enable the checkpoint's vision tower or Metal state-space execution.
Gemma 4 CUDA gains sliding-window and 512-wide global-head prefill paths.
Historical performance measurements remain tied to their recorded revisions.

`Speculation::draft_tokens` uses `DraftTokens::try_from(count)` to enforce the
1–8-token rollback window. Speculative residency is estimated only for CUDA.
`GenerationRequest::validate()` checks model-independent output constraints before
work starts; HTTP adapters can use it before opening streams. Schema mode uses
neutral repetition/EOS/minimum-token defaults and rejects explicit incompatible
values. Token masks and completed-output schema validation remain active.

For Rust source changes from 0.5.5 (new enum variants and request/backend
fields), see the [migration guide](https://docs.mirmir.tech/getting-started/upgrade-0.6.1.html);
from 0.5.2 or earlier, apply the
[0.5.5 guide](https://docs.mirmir.tech/getting-started/upgrade-0.5.5.html) first.
Sampled MTP verification currently copies target logits to the host; greedy
and masked paths have different costs. MTP is not a throughput guarantee.

## Laya decisions

`libmir::decision::DecisionModel` loads a Laya checkpoint independently of the
chat scheduler. Its typed questions return options, probabilities, boolean
verdicts, and scale scores; `decide_schema` projects a supported flat schema.
Enable `cpu`, `metal`, or `cuda`, then choose `DecisionBackend::Cpu`, `Metal`,
or `Cuda(DecisionPrecision::F32)` / `Bf16`. The CPU backend uses Apple Accelerate
on macOS and multithreaded GEMM elsewhere. See the
[decision guide](https://docs.mirmir.tech/libmir/decisions.html).

## Typical uses

- add local generation to a native Rust application;
- build an inference server with application-specific transport and policy;
- run many independent conversations over one loaded model;
- expose embeddings or reranking without a hosted dependency;
- inspect model compatibility and memory requirements before loading.

## Performance

Libmir owns `MiRMiR`'s inference performance work across Metal and CUDA. We are
actively improving throughput and latency with the goal of catching up to and
then outperforming established inference engines, including
[vLLM](https://github.com/vllm-project/vllm) and
[MLX-LM](https://github.com/ml-explore/mlx-lm). See the
[benchmark index](benchmarks/index.md) for the current comparisons and test
methodology.

## Links

- [Guide](https://docs.mirmir.tech/libmir/index.html)
- [Getting started](https://docs.mirmir.tech/libmir/getting-started.html)
- [crates.io](https://crates.io/crates/libmir)
- [Rust API documentation](https://docs.rs/libmir)
- [Source and issues](https://github.com/mirmir-tech/libmir)

Licensed under Apache-2.0.

### Cached prefill admission

`RuntimeConfig::scheduler.cached_prefill_policy` defaults to
`CachedPrefillPolicy::BackendDefault`. The opt-in `InterleaveOneBlock` admits one
cached continuation at the queue head while a backend normally defers prefill
until resident decode finishes. It requires a free request slot, estimated work
within one KV block and remaining token/memory capacity. Actual prefill work is
also capped at one block per step if a backend snapshot has disappeared.
Long queue heads and existing cohorts retain their normal ordering.

This is a latency tradeoff, not a throughput optimization: the Qwen diagnostic
reduced refill first-token latency from about 1 s to 47 ms while increasing
survivor decode time by about 22%. The backend default remains unchanged.
CUDA's normal interleaving is unaffected; GPT-OSS has not yet been measured
with this opt-in policy.

### CUDA prefill completion and short admission

Mixed-attention runners whose rows can join combined ragged steps, dense or
routed, use completion-first prefill, retaining device
state between chunks and publishing completed rows before the batch ends.
Automatic terminal checkpoints below 128 tokens do not force an extra forward;
explicitly requested checkpoints remain honored. Idle all-short queues cap the
configured collection quiet window at 3 ms; a newly arriving long prompt widens
that window using the original arrival timestamps.

`RuntimeConfig::scheduler.prefill_refill_policy` defaults to
`PrefillRefillPolicy::Closed`. Explicit `ShortPrompt` lets queue-head prompts of
at most 128 tokens join a running long prefill at chunk boundaries. It requires
such a completion-first CUDA runner and rejects `CompleteCohort`. Available
request slots, resident KV pages and half the step token budget bound admission.
The policy trades long-request first-token latency for shorter waiting by new
short requests. Other CUDA runners retain round-robin prefill, and Metal retains
its existing admission and completion policy.
