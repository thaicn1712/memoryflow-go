// Tell the agent something once; ask an unrelated question later and the
// answer is grounded in what it remembers, not a fresh blank slate.
package main

import (
	"context"
	"fmt"
	"strings"

	"github.com/thaicn1712/memoryflow-go"
)

// toyEmbedder is a tiny stand-in for a real embeddings API: word count and
// length are enough to make "similar" queries land close together for this
// demo.
type toyEmbedder struct{}

func (toyEmbedder) Embed(ctx context.Context, text string) []float32 {
	return []float32{float32(len(strings.Fields(text))), float32(len(text))}
}

// answerWithContext echoes the input back as its response, but first prints
// whatever memoryflow.Retrieved surfaces for this call — that's the memory
// WithMemory injected into ctx before running us. The response we return
// becomes the candidate memory WithMemory offers to the resolver
// afterwards, so keep it to the fact itself — not a formatted reply — or
// every turn would store its own scaffolding text instead of the thing
// worth remembering.
func answerWithContext(ctx context.Context, input string) (string, error) {
	if recalled := memoryflow.Retrieved(ctx); len(recalled) > 0 {
		fmt.Printf("  recalled while answering %q: %v\n", input, recalled)
	}
	return input, nil
}

func main() {
	store := memoryflow.NewInMemoryStore(toyEmbedder{})
	agent := memoryflow.WithMemory(
		answerWithContext,
		store,
		func(input string) string { return input },
		memoryflow.DedupeBySimilarityResolver{Threshold: 0.95},
		5,
	)

	ctx := context.Background()

	fmt.Println(`turn 1: "I prefer dark mode in every app I use"`)
	if _, err := agent(ctx, "I prefer dark mode in every app I use"); err != nil {
		panic(err)
	}

	fmt.Println(`turn 2: "what theme should this app use?"`)
	if _, err := agent(ctx, "what theme should this app use?"); err != nil {
		panic(err)
	}
}
