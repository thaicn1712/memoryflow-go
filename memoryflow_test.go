package memoryflow

import (
	"context"
	"fmt"
	"strings"
	"testing"
)

// wordCountEmbedder is a small deterministic stand-in for a real embeddings
// API: word count and length are enough to make "similar" queries land
// close together in these tests, without any network call.
type wordCountEmbedder struct{}

func (wordCountEmbedder) Embed(ctx context.Context, text string) []float32 {
	return []float32{float32(len(strings.Fields(text))), float32(len(text))}
}

func echoHandler(ctx context.Context, input string) (string, error) {
	return input, nil
}

func TestWithMemoryInjectsRetrievedBeforeNextRuns(t *testing.T) {
	store := NewInMemoryStore(wordCountEmbedder{})
	store.Add(context.Background(), "user prefers dark mode")

	var sawRetrieved []string
	inner := Handler(func(ctx context.Context, input string) (string, error) {
		sawRetrieved = Retrieved(ctx)
		return input, nil
	})

	guarded := WithMemory(inner, store, func(input string) string { return "user prefers dark mode" }, AlwaysAddResolver{}, 5)
	if _, err := guarded(context.Background(), "hello"); err != nil {
		t.Fatal(err)
	}

	want := []string{"user prefers dark mode"}
	if len(sawRetrieved) != len(want) || sawRetrieved[0] != want[0] {
		t.Fatalf("expected inner to see retrieved %v, got %v", want, sawRetrieved)
	}
}

func TestWithMemoryAlwaysAddStoresEveryResponse(t *testing.T) {
	store := NewInMemoryStore(wordCountEmbedder{})
	guarded := WithMemory(Handler(echoHandler), store, func(input string) string { return "" }, AlwaysAddResolver{}, 5)

	if _, err := guarded(context.Background(), "remember this"); err != nil {
		t.Fatal(err)
	}

	found := store.Search(context.Background(), "remember this", 5)
	if len(found) != 1 {
		t.Fatalf("expected 1 stored memory, got %d", len(found))
	}
	if found[0].Memory.Text != "remember this" {
		t.Fatalf("unexpected stored text: %q", found[0].Memory.Text)
	}
}

func TestDedupeBySimilarityUpdatesInsteadOfDuplicating(t *testing.T) {
	store := NewInMemoryStore(wordCountEmbedder{})
	original := store.Add(context.Background(), "the sky is blue")

	similar := []ScoredMemory{{Memory: original, Similarity: 0.99}}
	resolver := DedupeBySimilarityResolver{Threshold: 0.95}
	got := resolver.Resolve(context.Background(), "the sky is very blue", similar)

	want := Resolution{Op: OpUpdate, MemoryID: original.ID}
	if got != want {
		t.Fatalf("Resolve() = %+v, want %+v", got, want)
	}
}

func TestDedupeBySimilarityAddsWhenNothingIsCloseEnough(t *testing.T) {
	resolver := DedupeBySimilarityResolver{Threshold: 0.95}
	got := resolver.Resolve(context.Background(), "completely new fact", nil)

	want := Resolution{Op: OpAdd}
	if got != want {
		t.Fatalf("Resolve() = %+v, want %+v", got, want)
	}
}

func TestStoreUpdateChangesTextAndDeleteRemovesIt(t *testing.T) {
	store := NewInMemoryStore(wordCountEmbedder{})
	memory := store.Add(context.Background(), "draft fact")

	store.Update(context.Background(), memory.ID, "confirmed fact")
	found := store.Search(context.Background(), "confirmed fact", 5)
	if len(found) == 0 || found[0].Memory.Text != "confirmed fact" {
		t.Fatalf("expected updated text to be found, got %+v", found)
	}

	store.Delete(context.Background(), memory.ID)
	found = store.Search(context.Background(), "confirmed fact", 5)
	if len(found) != 0 {
		t.Fatalf("expected deleted memory to be gone, got %+v", found)
	}
}

func TestSearchRespectsTopK(t *testing.T) {
	store := NewInMemoryStore(wordCountEmbedder{})
	for i := 0; i < 10; i++ {
		store.Add(context.Background(), fmt.Sprintf("fact number %d", i))
	}

	found := store.Search(context.Background(), "fact number 5", 3)
	if len(found) != 3 {
		t.Fatalf("expected 3 results, got %d", len(found))
	}
}

func TestWithMemoryPropagatesHandlerError(t *testing.T) {
	store := NewInMemoryStore(wordCountEmbedder{})
	boom := fmt.Errorf("boom")
	failing := Handler(func(ctx context.Context, input string) (string, error) {
		return "", boom
	})

	guarded := WithMemory(failing, store, func(input string) string { return input }, AlwaysAddResolver{}, 5)
	_, err := guarded(context.Background(), "irrelevant")
	if err != boom {
		t.Fatalf("expected boom error, got %v", err)
	}

	if found := store.Search(context.Background(), "irrelevant", 5); len(found) != 0 {
		t.Fatalf("expected nothing stored on error, got %+v", found)
	}
}

func TestRetrievedReturnsNilWhenNothingInjected(t *testing.T) {
	if got := Retrieved(context.Background()); got != nil {
		t.Fatalf("expected nil, got %v", got)
	}
}
