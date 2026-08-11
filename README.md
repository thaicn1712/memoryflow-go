# memoryflow-go

[![CI](https://github.com/thaicn1712/memoryflow-go/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/thaicn1712/memoryflow-go/actions/workflows/ci.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/thaicn1712/memoryflow-go.svg)](https://pkg.go.dev/github.com/thaicn1712/memoryflow-go)
[![Go Report Card](https://goreportcard.com/badge/github.com/thaicn1712/memoryflow-go)](https://goreportcard.com/report/github.com/thaicn1712/memoryflow-go)
[![license](https://img.shields.io/github/license/thaicn1712/memoryflow-go.svg?style=flat)](LICENSE)

Long-term semantic memory for Go LLM agents, in Go. The Go port of [`memoryflow`](https://crates.io/crates/memoryflow) (Rust) — same idea, adapted to Go idioms: no graph-framework dependency, just an `http`-middleware-style decorator around whatever `func(ctx, input) (string, error)` you already call your LLM with.

Follows the retrieve → inject → extract → resolve loop [Mem0](https://arxiv.org/abs/2504.19413) popularized in Python: search past memories relevant to what's happening now, hand them to the handler, then decide whether whatever the handler produced is worth remembering (`Add`), refines something already stored (`Update`), contradicts it (`Delete`), or changes nothing (`Noop`).

## Install

```bash
go get github.com/thaicn1712/memoryflow-go
```

## Usage

Wrap any handler so it retrieves relevant memories before running and stores what it learns afterward:

```go
store := memoryflow.NewInMemoryStore(myEmbedder)
resolver := memoryflow.DedupeBySimilarityResolver{Threshold: 0.92}

agent := memoryflow.WithMemory(myLLMHandler, store, func(input string) string {
    return input // search using the input verbatim
}, resolver, 5) // top 5 most similar memories

output, err := agent(ctx, "what theme should this app use?")
```

`myLLMHandler` is any `func(ctx context.Context, input string) (string, error)` — the shape most LLM call wrappers in Go already have. No interface to implement, no framework to adopt.

On each call, `WithMemory`:

1. Searches `store` for memories relevant to `queryFn(input)` and injects their text into `ctx`, readable inside your handler (or after the call) via `memoryflow.Retrieved(ctx)` — ground your handler's answer in what it already knows.
2. Runs the wrapped handler.
3. Treats the handler's output as a candidate memory, asks the `MemoryResolver` what to do with it against the memories retrieved in step 1, and applies `Add`/`Update`/`Delete`/`Noop` accordingly.

## Bring your own embedder and resolver

```go
type myEmbedder struct{ client *embeddings.Client }

func (e myEmbedder) Embed(ctx context.Context, text string) []float32 {
    // call an embeddings API, or a local model
    return e.client.Embed(ctx, text)
}
```

`DedupeBySimilarityResolver` ships built in — no LLM required, consolidates near-duplicates by cosine similarity alone. For the full Mem0-style reasoning (an LLM deciding Add vs. Update vs. Delete vs. Noop by actually reading the candidate against what's stored), implement `MemoryResolver` yourself:

```go
type llmResolver struct{ client *llm.Client }

func (r llmResolver) Resolve(ctx context.Context, candidate string, similar []memoryflow.ScoredMemory) memoryflow.Resolution {
    // ask an LLM whether candidate should replace/augment one of similar,
    // contradict and delete one, or stand alone as a new memory
    return r.client.Decide(ctx, candidate, similar)
}
```

`MemoryStore` is a plain interface — `InMemoryStore` ships built in, implement it yourself against Postgres/pgvector/Qdrant for memory that survives a restart.

## Examples

```bash
go run ./examples/remember_a_preference
```

## Benchmarks

`go test -bench=.`:

| Scenario | Time |
|---|---|
| `InMemoryStore.Search`, 500 stored memories | ~80 µs |

## License

MIT
