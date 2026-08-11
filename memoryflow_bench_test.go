package memoryflow

import (
	"context"
	"fmt"
	"testing"
)

func BenchmarkInMemoryStoreSearch500Memories(b *testing.B) {
	store := NewInMemoryStore(wordCountEmbedder{})
	ctx := context.Background()
	for i := 0; i < 500; i++ {
		store.Add(ctx, fmt.Sprintf("memory number %d about something", i))
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		store.Search(ctx, "memory number 250 about something", 5)
	}
}
