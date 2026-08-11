package memoryflow

import "context"

type Handler func(ctx context.Context, input string) (string, error)
