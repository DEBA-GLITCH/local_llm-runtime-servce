//! One active generation, a bounded FIFO of waiters, and a 429 when full.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use swr_core::{Result, SwatantraError};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

/// Bounded generation queue.
#[derive(Debug)]
pub struct GenerationQueue {
    semaphore: Arc<Semaphore>,
    waiting: AtomicUsize,
    max_waiting: usize,
}

impl GenerationQueue {
    /// `max_waiting` is the number of requests allowed to wait behind the one
    /// active generation. A request beyond that gets [`SwatantraError::QueueFull`].
    #[must_use]
    pub fn new(max_waiting: usize) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(1)),
            waiting: AtomicUsize::new(0),
            max_waiting,
        }
    }

    /// Wait for the generation slot. The permit is released on drop.
    ///
    /// The first request takes the free permit immediately, so `max_waiting`
    /// only limits the requests that actually have to queue behind an active
    /// generation. `max_waiting == 0` therefore means "no queueing": one
    /// active request, and a 429 for anything that arrives while it runs.
    pub async fn acquire(&self) -> Result<QueuePermit> {
        match self.semaphore.clone().try_acquire_owned() {
            Ok(permit) => return Ok(QueuePermit { _permit: permit }),
            Err(tokio::sync::TryAcquireError::NoPermits) => {}
            Err(tokio::sync::TryAcquireError::Closed) => {
                return Err(SwatantraError::Internal("generation queue closed".into()))
            }
        }

        let previous = self.waiting.fetch_add(1, Ordering::SeqCst);
        if previous >= self.max_waiting {
            self.waiting.fetch_sub(1, Ordering::SeqCst);
            return Err(SwatantraError::QueueFull);
        }

        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| SwatantraError::Internal("generation queue closed".into()))?;
        self.waiting.fetch_sub(1, Ordering::SeqCst);
        Ok(QueuePermit { _permit: permit })
    }

    /// How many requests are waiting (not counting the active one).
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.waiting.load(Ordering::SeqCst)
    }
}

/// Holds the single generation slot.
#[derive(Debug)]
pub struct QueuePermit {
    _permit: OwnedSemaphorePermit,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[tokio::test]
    async fn one_active_and_bounded_waiters() {
        let queue = Arc::new(GenerationQueue::new(1));
        let first = queue.acquire().await.expect("first");
        assert_eq!(queue.waiting(), 0);

        let waiting_queue = queue.clone();
        let waiter = tokio::spawn(async move { waiting_queue.acquire().await });
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(queue.waiting(), 1);

        // The queue is full: one active + one waiter.
        let third = queue.acquire().await;
        assert!(matches!(third, Err(SwatantraError::QueueFull)));

        drop(first);
        let second = waiter.await.expect("join").expect("second");
        drop(second);
    }
}
