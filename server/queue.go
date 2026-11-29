package main

import (
	"container/list"
	"context"
	"errors"
	"sync"
)

var errQueueFull = errors.New("queue full")

// Queue admits one request to the engine at a time and keeps at most max
// waiting requests in FIFO order.
type Queue struct {
	mu      sync.Mutex
	busy    bool
	max     int
	waiters list.List // of *waiter
}

type waiter struct {
	ch      chan struct{}
	granted bool
}

func NewQueue(max int) *Queue { return &Queue{max: max} }

// Acquire blocks until the caller owns the engine, the queue is full
// (errQueueFull, immediately) or ctx ends (ctx.Err()). On success the caller
// must call the returned release exactly once.
func (q *Queue) Acquire(ctx context.Context) (func(), error) {
	q.mu.Lock()
	if !q.busy && q.waiters.Len() == 0 {
		q.busy = true
		q.mu.Unlock()
		return q.releaseOnce(), nil
	}
	if q.waiters.Len() >= q.max {
		q.mu.Unlock()
		return nil, errQueueFull
	}
	w := &waiter{ch: make(chan struct{})}
	e := q.waiters.PushBack(w)
	q.mu.Unlock()
	select {
	case <-w.ch:
		return q.releaseOnce(), nil
	case <-ctx.Done():
		q.mu.Lock()
		if w.granted { // handed over just as ctx ended: pass it on
			q.mu.Unlock()
			q.release()
		} else {
			q.waiters.Remove(e)
			q.mu.Unlock()
		}
		return nil, ctx.Err()
	}
}

func (q *Queue) releaseOnce() func() {
	var once sync.Once
	return func() { once.Do(q.release) }
}

func (q *Queue) release() {
	q.mu.Lock()
	defer q.mu.Unlock()
	if e := q.waiters.Front(); e != nil {
		w := q.waiters.Remove(e).(*waiter)
		w.granted = true
		close(w.ch)
		return
	}
	q.busy = false
}

// Depth is the number of waiting requests; InFlight is 1 while the engine is owned.
func (q *Queue) Depth() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.waiters.Len()
}

func (q *Queue) InFlight() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	if q.busy {
		return 1
	}
	return 0
}
