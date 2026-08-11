// Package memoryflow provides long-term semantic memory for Go LLM agents,
// following the retrieve -> inject -> extract -> resolve loop Mem0
// popularized: search past memories relevant to what's happening now, hand
// them to the handler, then decide whether whatever the handler produced is
// worth remembering (Add), refines something already stored (Update),
// contradicts it (Delete), or changes nothing (Noop).
package memoryflow

import (
	"context"
	"math"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

// Memory is a single stored fact the agent has previously decided is worth
// keeping, plus when it was created and last touched.
type Memory struct {
	ID        string
	Text      string
	CreatedAt time.Time
	UpdatedAt time.Time
}

// ScoredMemory is a Memory returned from MemoryStore.Search, with how
// similar it was to the query.
type ScoredMemory struct {
	Memory     Memory
	Similarity float32
}

// Embedder turns text into a vector for semantic search. Bring your own —
// an OpenAI/Cohere embeddings call, a local model, anything.
type Embedder interface {
	Embed(ctx context.Context, text string) []float32
}

// Operation is what to do with a candidate memory, per Mem0's
// extraction/update loop.
type Operation int

const (
	// OpAdd stores the candidate as a new memory: nothing similar exists yet.
	OpAdd Operation = iota
	// OpUpdate refines or supersedes an existing memory's text.
	OpUpdate
	// OpDelete removes an existing memory instead of storing anything: the
	// candidate contradicts it.
	OpDelete
	// OpNoop leaves the store as is: the candidate adds nothing new.
	OpNoop
)

// Resolution is what a MemoryResolver decides for one candidate: an
// Operation plus, for Update and Delete, which existing memory it applies
// to. MemoryID is unused for Add and Noop.
type Resolution struct {
	Op       Operation
	MemoryID string
}

// MemoryResolver decides how a new candidate memory relates to what's
// already stored. DedupeBySimilarityResolver is a similarity-only default;
// implement this yourself for the full Mem0-style version where an LLM
// reads the candidate against similar and actually reasons about Add vs.
// Update vs. Delete vs. Noop.
type MemoryResolver interface {
	Resolve(ctx context.Context, candidate string, similar []ScoredMemory) Resolution
}

// AlwaysAddResolver always adds the candidate as a new memory, regardless
// of what's already stored. Simplest possible resolver — no deduplication
// at all.
type AlwaysAddResolver struct{}

// Resolve always returns OpAdd.
func (AlwaysAddResolver) Resolve(ctx context.Context, candidate string, similar []ScoredMemory) Resolution {
	return Resolution{Op: OpAdd}
}

// DedupeBySimilarityResolver consolidates near-duplicates by cosine
// similarity alone, no LLM call: if the closest existing memory is at or
// above Threshold, the candidate updates it in place; otherwise it's added
// as new.
type DedupeBySimilarityResolver struct {
	Threshold float32
}

// Resolve returns OpUpdate against the closest memory in similar when its
// Similarity is at or above r.Threshold, otherwise OpAdd.
func (r DedupeBySimilarityResolver) Resolve(ctx context.Context, candidate string, similar []ScoredMemory) Resolution {
	var top *ScoredMemory
	for i := range similar {
		if top == nil || similar[i].Similarity > top.Similarity {
			top = &similar[i]
		}
	}
	if top != nil && top.Similarity >= r.Threshold {
		return Resolution{Op: OpUpdate, MemoryID: top.Memory.ID}
	}
	return Resolution{Op: OpAdd}
}

// MemoryStore is where memories live. InMemoryStore ships built in;
// implement this yourself against Postgres/pgvector/Qdrant for memory that
// survives a restart.
type MemoryStore interface {
	Add(ctx context.Context, text string) Memory
	Update(ctx context.Context, id, text string)
	Delete(ctx context.Context, id string)
	Search(ctx context.Context, query string, topK int) []ScoredMemory
}

type storedMemory struct {
	memory    Memory
	embedding []float32
}

// InMemoryStore is a single-process MemoryStore: embeds on write,
// brute-force cosine similarity on search. Fine at the scale a
// single-process store is meant for, not a vector-DB replacement.
// Safe for concurrent use.
type InMemoryStore struct {
	embedder Embedder
	mu       sync.Mutex
	memories []storedMemory
	nextID   atomic.Uint64
}

// NewInMemoryStore creates an InMemoryStore that embeds text with embedder.
func NewInMemoryStore(embedder Embedder) *InMemoryStore {
	return &InMemoryStore{embedder: embedder}
}

// Add embeds text and stores it as a new Memory.
func (s *InMemoryStore) Add(ctx context.Context, text string) Memory {
	embedding := s.embedder.Embed(ctx, text)
	id := s.nextID.Add(1) - 1
	now := time.Now()
	memory := Memory{
		ID:        uintToString(id),
		Text:      text,
		CreatedAt: now,
		UpdatedAt: now,
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	s.memories = append(s.memories, storedMemory{memory: memory, embedding: embedding})
	return memory
}

// Update replaces the text (and embedding) of the memory with the given id,
// if it exists.
func (s *InMemoryStore) Update(ctx context.Context, id, text string) {
	embedding := s.embedder.Embed(ctx, text)

	s.mu.Lock()
	defer s.mu.Unlock()
	for i := range s.memories {
		if s.memories[i].memory.ID == id {
			s.memories[i].memory.Text = text
			s.memories[i].memory.UpdatedAt = time.Now()
			s.memories[i].embedding = embedding
			return
		}
	}
}

// Delete removes the memory with the given id, if it exists.
func (s *InMemoryStore) Delete(ctx context.Context, id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	kept := s.memories[:0]
	for _, m := range s.memories {
		if m.memory.ID != id {
			kept = append(kept, m)
		}
	}
	s.memories = kept
}

// Search embeds query, scores every stored memory by cosine similarity,
// and returns the topK most similar, sorted descending.
func (s *InMemoryStore) Search(ctx context.Context, query string, topK int) []ScoredMemory {
	queryEmbedding := s.embedder.Embed(ctx, query)

	s.mu.Lock()
	scored := make([]ScoredMemory, len(s.memories))
	for i, m := range s.memories {
		scored[i] = ScoredMemory{
			Memory:     m.memory,
			Similarity: cosineSimilarity(queryEmbedding, m.embedding),
		}
	}
	s.mu.Unlock()

	sort.Slice(scored, func(i, j int) bool { return scored[i].Similarity > scored[j].Similarity })
	if topK < len(scored) {
		scored = scored[:topK]
	}
	return scored
}

func cosineSimilarity(a, b []float32) float32 {
	var dot, normA, normB float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	for _, x := range a {
		normA += float64(x) * float64(x)
	}
	for _, x := range b {
		normB += float64(x) * float64(x)
	}
	if normA == 0 || normB == 0 {
		return 0
	}
	return float32(dot / (math.Sqrt(normA) * math.Sqrt(normB)))
}

func uintToString(n uint64) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	for n > 0 {
		i--
		buf[i] = byte('0' + n%10)
		n /= 10
	}
	return string(buf[i:])
}

type retrievedKey struct{}

// Retrieved reads the memory texts WithMemory injected into ctx for the
// current call, if any. The Go equivalent of Rust's RETRIEVED_KEY context
// read.
func Retrieved(ctx context.Context) []string {
	texts, _ := ctx.Value(retrievedKey{}).([]string)
	return texts
}

// WithMemory wraps next with the retrieve -> inject -> run -> extract ->
// resolve loop:
//
//  1. query = queryFn(input)
//  2. retrieved = store.Search(ctx, query, topK)
//  3. retrieved memory text is injected into ctx (readable via Retrieved)
//     before next is called
//  4. output, err = next(ctx, input)
//  5. if output is non-empty, resolver.Resolve is called against it as a
//     candidate memory relative to retrieved, and the resulting Operation
//     is applied to store (Add -> store.Add, Update -> store.Update,
//     Delete -> store.Delete, Noop -> nothing)
//
// queryFn derives the search query from the input string — pass
// `func(input string) string { return input }` to search using the input
// verbatim, the common case.
func WithMemory(next Handler, store MemoryStore, queryFn func(input string) string, resolver MemoryResolver, topK int) Handler {
	return func(ctx context.Context, input string) (string, error) {
		query := queryFn(input)
		retrieved := store.Search(ctx, query, topK)

		texts := make([]string, len(retrieved))
		for i, r := range retrieved {
			texts[i] = r.Memory.Text
		}
		ctx = context.WithValue(ctx, retrievedKey{}, texts)

		output, err := next(ctx, input)
		if err != nil {
			return "", err
		}

		if output != "" {
			switch resolution := resolver.Resolve(ctx, output, retrieved); resolution.Op {
			case OpAdd:
				store.Add(ctx, output)
			case OpUpdate:
				store.Update(ctx, resolution.MemoryID, output)
			case OpDelete:
				store.Delete(ctx, resolution.MemoryID)
			case OpNoop:
			}
		}

		return output, nil
	}
}
