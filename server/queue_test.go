package main

import (
	"context"
	"sync"
	"testing"
	"time"
)

func TestQueueFIFOAndLimit(t *testing.T) {
	q := NewQueue(3)
	rel0, err := q.Acquire(context.Background())
	if err != nil || q.InFlight() != 1 {
		t.Fatal(err)
	}
	var mu sync.Mutex
	var order []int
	var wg sync.WaitGroup
	for i := 1; i <= 3; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			rel, err := q.Acquire(context.Background())
			if err != nil {
				t.Error(err)
				return
			}
			mu.Lock()
			order = append(order, i)
			mu.Unlock()
			rel()
		}(i)
		for q.Depth() != i { // enqueue in a known order
			time.Sleep(time.Millisecond)
		}
	}
	if _, err := q.Acquire(context.Background()); err != errQueueFull {
		t.Fatalf("4th waiter: %v, want errQueueFull", err)
	}
	rel0()
	rel0() // release is idempotent
	wg.Wait()
	if len(order) != 3 || order[0] != 1 || order[1] != 2 || order[2] != 3 {
		t.Fatalf("order %v", order)
	}
	if q.InFlight() != 0 || q.Depth() != 0 {
		t.Fatalf("inflight %d depth %d", q.InFlight(), q.Depth())
	}
}

func TestQueueZeroWaiters(t *testing.T) {
	q := NewQueue(0)
	rel, err := q.Acquire(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if _, err := q.Acquire(context.Background()); err != errQueueFull {
		t.Fatalf("got %v", err)
	}
	rel()
	if rel2, err := q.Acquire(context.Background()); err != nil {
		t.Fatal(err)
	} else {
		rel2()
	}
}

func TestQueueCancelWhileWaiting(t *testing.T) {
	q := NewQueue(2)
	rel, _ := q.Acquire(context.Background())
	ctx, cancel := context.WithCancel(context.Background())
	errc := make(chan error)
	go func() {
		_, err := q.Acquire(ctx)
		errc <- err
	}()
	for q.Depth() != 1 {
		time.Sleep(time.Millisecond)
	}
	cancel()
	if err := <-errc; err != context.Canceled {
		t.Fatalf("got %v", err)
	}
	if q.Depth() != 0 {
		t.Fatalf("depth %d after cancel", q.Depth())
	}
	rel()
	if q.InFlight() != 0 {
		t.Fatal("engine still owned")
	}
}

func TestQueueGrantRaceWithCancel(t *testing.T) {
	// Many rounds of: holder releases while the waiter's context ends. The
	// engine must never stay owned by nobody.
	for i := 0; i < 500; i++ {
		q := NewQueue(1)
		rel, _ := q.Acquire(context.Background())
		ctx, cancel := context.WithCancel(context.Background())
		res := make(chan func())
		go func() {
			r, err := q.Acquire(ctx)
			if err != nil {
				r = nil
			}
			res <- r
		}()
		for q.Depth() != 1 {
			time.Sleep(10 * time.Microsecond)
		}
		go cancel()
		rel()
		if r := <-res; r != nil {
			r()
		}
		if q.InFlight() != 0 || q.Depth() != 0 {
			t.Fatalf("round %d: inflight %d depth %d", i, q.InFlight(), q.Depth())
		}
	}
}
